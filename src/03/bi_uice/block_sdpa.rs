//! `Bi-UICE` Unmasked Intra-Block Bidirectional `Spin-VO-RoPE` Attention Wrapper (`Section 3.2`, Eq. 1):
//!   - Reuses `Galois-02` / `GOPA` `Spin-VO-RoPE` (`transport_v_mode = 3`: Fixed RoPE QK + `Spin(4)` VO)
//!     weights with **zero** extra parameters (`0` param delta, Table 2).
//!   - Drops the causal mask inside the active block `B_g` (`W_blk <= 64`) so future slots `m' > m`
//!     transport back to past slots `m` via the inverse relative `Spin(4)` parallel transport
//!     `U_{m <- m'} = U_{m'} \overline{U_m}`!

use crate::backend::{self, Buf, SpinRopeTape};

use super::super::galois_02::ffi::G02RawDev;
use super::super::galois_02::spec::G02Param;
use super::ffi;

pub struct BlockBiSpinSdpaTape {
    pub n_blks: usize,
    pub w_blk: usize,
    pub h_in: Buf,
    pub q_raw: Buf,
    pub k_raw: Buf,
    pub v_raw: Buf,
    pub omega_raw: Buf,
    pub spin_tape: SpinRopeTape,
    pub q_spin: Buf,
    pub k_spin: Buf,
    pub v_spin: Buf,
    pub o_sdpa: Buf,
    pub lse: Buf,
    pub o_pull: Buf,
    pub fast_bf16: bool,
}

/// Executes unmasked bidirectional `Spin-VO-RoPE` SDPA inside each active block `[n_blks, w_blk, dim]`,
/// sharing the exact `w_qkv`, `w_omega`, `w_o_swa` weights of a `LoopedCoreBlock` (`0` added params!).
#[allow(clippy::too_many_arguments)]
pub fn forward_block_bi_spin_sdpa(
    h1: &Buf,
    w_qkv: &G02Param,
    w_omega: &G02Param,
    w_o_swa: &G02Param,
    blk_valid_len: Option<&G02RawDev>,
    n_blks: usize,
    w_blk: usize,
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    omega_dim: usize,
    rope_base: f32,
    allow_bf16_flash64: bool,
    keep_tape: bool,
) -> (Buf, Option<BlockBiSpinSdpaTape>) {
    let rows = n_blks * w_blk;
    let fast = backend::is_fast_gemm() && rows > 0 && (dim % 8 == 0);
    let (q_raw, k_raw, v_raw, omega_raw) = if fast {
        let mut qr = Buf::uninit(rows * dim);
        let mut kr = Buf::uninit(rows * dim);
        let mut vr = Buf::uninit(rows * dim);
        let mut om = Buf::uninit(rows * omega_dim);
        backend::multi_linear_fwd_bf16(
            h1,
            &[(&w_qkv.w, 3 * dim), (&w_omega.w, omega_dim)],
            &mut [
                (&mut qr, dim),
                (&mut kr, dim),
                (&mut vr, dim),
                (&mut om, omega_dim),
            ],
            rows,
            dim,
        );
        (qr, kr, vr, om)
    } else {
        let qkv = backend::linear(h1, &w_qkv.w, rows, dim, 3 * dim);
        let (qr, kr, vr) = backend::qkv_split(&qkv, rows, dim);
        let om = backend::linear(h1, &w_omega.w, rows, dim, omega_dim);
        (qr, kr, vr, om)
    };

    // Spin-VO-RoPE (`transport_v_mode = 3`):
    //   Q_m = U^Q_m q_m,  K_{m'} = U^Q_{m'} k_{m'},  V_{m'} = P_{m'} v_{m'}
    //   Unmasked attention over m' in 0..vlen followed by pullback P_m^{-1} O_m
    //   applies exact relative Spin(4) parallel transport U_{m <- m'} = P_m^{-1} P_{m'} for BOTH m' <= m and m' > m!
    let (q_spin, k_spin, v_spin, spin_tape) = backend::spin_qkv_fwd_mode(
        &q_raw, &k_raw, &v_raw, &omega_raw, None, None, n_blks, w_blk, n_heads, n_heads, head_dim,
        rope_base, 1, 0.25, 3,
    );

    let use_bf16 = allow_bf16_flash64 || fast;
    let (o_sdpa, lse) = ffi::unmasked_sdpa_fwd(
        &q_spin,
        &k_spin,
        &v_spin,
        blk_valid_len,
        n_blks,
        w_blk,
        n_heads,
        head_dim,
        use_bf16,
    );
    let o_pull =
        backend::spin_o_pullback_fwd(&o_sdpa, &spin_tape, n_blks, w_blk, n_heads, head_dim);
    let attn_proj = if fast {
        let mut ap = Buf::uninit(rows * dim);
        backend::multi_linear_fwd_bf16(
            &o_pull,
            &[(&w_o_swa.w, dim)],
            &mut [(&mut ap, dim)],
            rows,
            dim,
        );
        ap
    } else {
        backend::linear(&o_pull, &w_o_swa.w, rows, dim, dim)
    };

    let tape = if keep_tape {
        Some(BlockBiSpinSdpaTape {
            n_blks,
            w_blk,
            h_in: super::super::galois_02::blocks::clone_buf(h1),
            q_raw,
            k_raw,
            v_raw,
            omega_raw,
            spin_tape,
            q_spin,
            k_spin,
            v_spin,
            o_sdpa,
            lse,
            o_pull,
            fast_bf16: fast,
        })
    } else {
        None
    };
    (attn_proj, tape)
}

#[allow(clippy::too_many_arguments)]
pub fn backward_block_bi_spin_sdpa(
    dattn_proj: &Buf,
    w_qkv: &mut G02Param,
    w_omega: &mut G02Param,
    w_o_swa: &mut G02Param,
    blk_valid_len: Option<&G02RawDev>,
    tp: &BlockBiSpinSdpaTape,
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    omega_dim: usize,
    rope_base: f32,
) -> Buf {
    let rows = tp.n_blks * tp.w_blk;
    let do_pull = if tp.fast_bf16 {
        let mut dop = Buf::uninit(rows * dim);
        backend::multi_linear_bwd_bf16(
            &tp.o_pull,
            &mut [(&w_o_swa.w, &mut w_o_swa.g, dim)],
            &[(dattn_proj, dim)],
            &mut dop,
            0.0,
            rows,
            dim,
        );
        dop
    } else {
        backend::linear_backward(
            dattn_proj,
            &tp.o_pull,
            &w_o_swa.w,
            &mut w_o_swa.g,
            rows,
            dim,
            dim,
        )
    };
    let do_sdpa = backend::spin_o_pullback_bwd_pre(
        &do_pull,
        &tp.spin_tape,
        tp.n_blks,
        tp.w_blk,
        n_heads,
        head_dim,
    );
    let (dq_spin, dk_spin, dv_spin) = ffi::unmasked_sdpa_bwd(
        &tp.q_spin,
        &tp.k_spin,
        &tp.v_spin,
        &tp.o_sdpa,
        &do_sdpa,
        &tp.lse,
        blk_valid_len,
        tp.n_blks,
        tp.w_blk,
        n_heads,
        head_dim,
    );
    let (dq_raw, dk_raw, dv_raw, domega) = backend::spin_qkv_bwd_mode(
        &tp.q_raw,
        &tp.k_raw,
        &tp.v_raw,
        Some(&tp.o_sdpa),
        Some(&do_pull),
        &tp.omega_raw,
        None,
        &tp.spin_tape,
        &dq_spin,
        &dk_spin,
        &dv_spin,
        tp.n_blks,
        tp.w_blk,
        n_heads,
        n_heads,
        head_dim,
        rope_base,
        1,
        0.25,
        3,
    );
    if tp.fast_bf16 {
        let mut dh1_out = Buf::uninit(rows * dim);
        backend::multi_linear_bwd_bf16(
            &tp.h_in,
            &mut [
                (&w_qkv.w, &mut w_qkv.g, 3 * dim),
                (&w_omega.w, &mut w_omega.g, omega_dim),
            ],
            &[
                (&dq_raw, dim),
                (&dk_raw, dim),
                (&dv_raw, dim),
                (&domega, omega_dim),
            ],
            &mut dh1_out,
            0.0,
            rows,
            dim,
        );
        dh1_out
    } else {
        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, dim);
        let dh1_qkv =
            backend::linear_backward(&dqkv, &tp.h_in, &w_qkv.w, &mut w_qkv.g, rows, dim, 3 * dim);
        let dh1_om = backend::linear_backward(
            &domega,
            &tp.h_in,
            &w_omega.w,
            &mut w_omega.g,
            rows,
            dim,
            omega_dim,
        );
        backend::axpy(&dh1_qkv, &dh1_om, 1.0)
    }
}
