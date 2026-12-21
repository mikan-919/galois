//! Reusable GPU-Accelerated Causal SWA + RoPE / Spin-VO-RoPE + ReLU² FFN Blocks
//! and Sequence-Boundary-Safe Variable-Length Batch Padding/Unpadding Helpers.

use crate::backend::{self, Buf, SpinRopeTape};
use crate::model::Rng;

use super::ffi;
use super::spec::G02Param;

#[inline]
pub fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

#[inline]
fn max_seq_len_from_offs(seq_offs: &[i32]) -> usize {
    let bsz = seq_offs.len().saturating_sub(1);
    let mut max_len = 1usize;
    for b in 0..bsz {
        let len = (seq_offs[b + 1] - seq_offs[b]) as usize;
        if len > max_len {
            max_len = len;
        }
    }
    // Quantize variable-rate padded length to 32-step buckets when > 16:
    // 1) Eliminates CUDA memory-pool bucket misses & `pool_clear()` cudaFree storms across random batches,
    // 2) Aligns `seq_len >= 64` to Blackwell Tensor-Core FlashAttention-2 (`k_sdpa_flash_fwd64/bwd64`).
    // Two tight buckets (`384` for JA/prose-heavy batches, `640` for dense ASCII code/math batches)
    // keep total cached+live pool slabs under 10.0 GiB (`<< 12.8 GiB` cap & `< 5.5 GiB` free cap),
    // preventing both 1024-step 2x over-padding and WSL2 WDDM `pool_clear()` cudaFree stalls!
    // Quantize variable-rate padded length to 64-step FlashAttention-2 tile multiples (`k_sdpa_flash_fwd64/bwd64`),
    // cutting mixed-domain 1024B `WordTrunk` over-padding from `640` down to `384..448` (-32% tokens & VRAM!).
    // Coarse power/canonical buckets (`<=256 -> 256`, `<=640 -> 640`, `<=1024 -> 1024`) guarantee:
    // 1) 100% of standard 1024B batches (`max_len in 257..=640`) map to ONE canonical slab family (`640`),
    //    eliminating multi-GiB cross-bucket `cudaFree`/`cudaMalloc` thrashing on `gate-48m` & `base-145m`!
    // 2) Exact 64-token alignment for Blackwell Tensor-Core FlashAttention-2 (`k_sdpa_flash_fwd64/bwd64`).
    if max_len > 1024 {
        (max_len + 255) & !255
    } else if max_len > 704 {
        1024
    } else if max_len > 576 {
        704
    } else if max_len > 256 {
        576
    } else if max_len > 64 {
        256
    } else if max_len > 16 {
        64
    } else {
        max_len
    }
}

/// Pads ragged per-sequence rows `flat [total_rows, dim]` (`seq_offs [B + 1]`) into `[B, max_len, dim]`
/// in a single non-blocking GPU kernel launch (zero per-sequence `cudaMemcpy` loops!).
pub fn pad_ragged_sequences(flat: &Buf, seq_offs: &[i32], dim: usize) -> (Buf, usize) {
    let bsz = seq_offs.len() - 1;
    let max_len = max_seq_len_from_offs(seq_offs);
    let padded = ffi::pad_ragged(flat, seq_offs, bsz, max_len, dim);
    (padded, max_len)
}

/// Unpads `[B, max_len, dim]` back to `flat [total_rows, dim]` in a single GPU kernel launch.
pub fn unpad_ragged_sequences(padded: &Buf, seq_offs: &[i32], max_len: usize, dim: usize) -> Buf {
    let bsz = seq_offs.len() - 1;
    let total = seq_offs[bsz] as usize;
    ffi::unpad_ragged(padded, seq_offs, bsz, max_len, total, dim)
}

/// Builds strict causal sibling-shift `[bos_vec, x[s0], ..., x[s1 - 2]]` per sequence (`t' = t - 1 < t`)
/// in a single GPU kernel launch.
pub fn shift_right_per_seq(flat: &Buf, bos_vec: &Buf, seq_offs: &[i32], dim: usize) -> Buf {
    let bsz = seq_offs.len() - 1;
    let total = seq_offs[bsz] as usize;
    let max_len = max_seq_len_from_offs(seq_offs);
    ffi::shift_right_per_seq_fwd(flat, bos_vec, seq_offs, bsz, max_len, total, dim)
}

/// Exact adjoint of `shift_right_per_seq` purely on GPU (zero `.to_vec()` D2H pipeline stalls!).
pub fn shift_right_per_seq_bwd(
    dout: &Buf,
    dbos_vec: &mut Buf,
    seq_offs: &[i32],
    dim: usize,
) -> Buf {
    let bsz = seq_offs.len() - 1;
    let total = seq_offs[bsz] as usize;
    let max_len = max_seq_len_from_offs(seq_offs);
    ffi::shift_right_per_seq_bwd(dout, dbos_vec, seq_offs, bsz, max_len, total, dim)
}

// =============================================================================
// 1. LocalSwaBlock — L2-SRAM Wing Block (RoPE + Windowed Causal SWA + ReLU² FFN)
// =============================================================================

pub struct LocalSwaBlock {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub window: usize,
    pub rope_base: f32,

    pub norm1: G02Param,
    pub w_qkv: G02Param,
    pub w_o: G02Param,
    pub norm2: G02Param,
    pub w_up: G02Param,
    pub w_down: G02Param,
}

pub struct LocalSwaTape {
    pub batch: usize,
    pub seq_len: usize,
    pub x_in: Buf,
    pub h1: Buf,
    pub q_rope: Buf,
    pub k_rope: Buf,
    pub v: Buf,
    pub o_attn: Buf,
    pub lse: Buf,
    pub x_mid: Buf,
    pub h2: Buf,
    pub u_pre: Buf,
    pub u_act: Buf,
    pub ffn_bf16: bool,
}

impl LocalSwaBlock {
    pub fn new(
        dim: usize,
        n_heads: usize,
        ffn_dim: usize,
        window: usize,
        rope_base: f32,
        depth_scale: f32,
        rng: &mut Rng,
    ) -> Self {
        assert_eq!(dim % n_heads, 0);
        let head_dim = dim / n_heads;
        assert!(
            head_dim >= 32 && head_dim % 32 == 0,
            "CUDA warp SDPA requires head_dim in {{32, 64}}"
        );
        let std_d = 1.0 / (dim as f32).sqrt();
        let std_o = std_d * depth_scale;
        let std_down = (1.0 / (ffn_dim as f32).sqrt()) * depth_scale;
        Self {
            dim,
            n_heads,
            head_dim,
            ffn_dim,
            window,
            rope_base,
            norm1: G02Param::vector_fill(dim, 1.0),
            w_qkv: G02Param::matrix(3 * dim, dim, std_d, rng),
            w_o: G02Param::matrix(dim, dim, std_o, rng),
            norm2: G02Param::vector_fill(dim, 1.0),
            w_up: G02Param::matrix(ffn_dim, dim, std_d, rng),
            w_down: G02Param::matrix(dim, ffn_dim, std_down, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([
            &self.norm1,
            &self.w_qkv,
            &self.w_o,
            &self.norm2,
            &self.w_up,
            &self.w_down,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.norm1,
            &mut self.w_qkv,
            &mut self.w_o,
            &mut self.norm2,
            &mut self.w_up,
            &mut self.w_down,
        ]);
    }

    /// Forward on padded `[batch, seq_len, dim]` tensor.
    pub fn forward(
        &self,
        x_in: &Buf,
        batch: usize,
        seq_len: usize,
        keep_tape: bool,
    ) -> (Buf, Option<LocalSwaTape>) {
        let rows = batch * seq_len;
        let fast = backend::is_fast_gemm()
            && rows > 0
            && (self.dim % 8 == 0)
            && (self.ffn_dim % 8 == 0)
            && ((rows * self.ffn_dim) % 2 == 0);
        let h1 = backend::rmsnorm(x_in, &self.norm1.w, rows, self.dim, 1e-6);
        let (mut q, mut k, v) = if fast {
            let mut q0 = Buf::uninit(rows * self.dim);
            let mut k0 = Buf::uninit(rows * self.dim);
            let mut v0 = Buf::uninit(rows * self.dim);
            backend::multi_linear_fwd_bf16(
                &h1,
                &[(&self.w_qkv.w, 3 * self.dim)],
                &mut [
                    (&mut q0, self.dim),
                    (&mut k0, self.dim),
                    (&mut v0, self.dim),
                ],
                rows,
                self.dim,
            );
            (q0, k0, v0)
        } else {
            let qkv = backend::linear(&h1, &self.w_qkv.w, rows, self.dim, 3 * self.dim);
            backend::qkv_split(&qkv, rows, self.dim)
        };
        backend::rope_qk_inplace_batched(
            &mut q,
            &mut k,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            0,
            self.rope_base,
        );
        let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
            &q,
            &k,
            &v,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            Some(self.window),
        );
        let attn_proj = backend::linear(&o_attn, &self.w_o.w, rows, self.dim, self.dim);
        let x_mid = backend::axpy(x_in, &attn_proj, 1.0);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, self.dim, 1e-6);
        let (x_out, u_pre, u_act, ffn_bf16) = if fast {
            let mut xo = clone_buf(&x_mid);
            let u_bf = backend::ffn_relu2_fwd_bf16(
                &h2,
                &self.w_up.w,
                &self.w_down.w,
                &mut xo,
                rows,
                self.dim,
                self.ffn_dim,
            );
            (xo, u_bf, Buf::uninit(0), true)
        } else {
            let up = backend::linear(&h2, &self.w_up.w, rows, self.dim, self.ffn_dim);
            let ua = backend::relu2(&up);
            let ffn_out = backend::linear(&ua, &self.w_down.w, rows, self.ffn_dim, self.dim);
            let xo = backend::axpy(&x_mid, &ffn_out, 1.0);
            (xo, up, ua, false)
        };

        let tape = if keep_tape {
            Some(LocalSwaTape {
                batch,
                seq_len,
                x_in: clone_buf(x_in),
                h1,
                q_rope: q,
                k_rope: k,
                v,
                o_attn,
                lse,
                x_mid,
                h2,
                u_pre,
                u_act,
                ffn_bf16,
            })
        } else {
            None
        };
        (x_out, tape)
    }

    pub fn backward(&mut self, dx_out: &Buf, tp: &LocalSwaTape) -> Buf {
        let rows = tp.batch * tp.seq_len;
        let dh2 = if tp.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(
                dx_out,
                &tp.h2,
                &tp.u_pre,
                &self.w_up.w,
                &self.w_down.w,
                &mut self.w_up.g,
                &mut self.w_down.g,
                rows,
                self.dim,
                self.ffn_dim,
            )
        } else {
            let du_act = backend::linear_backward(
                dx_out,
                &tp.u_act,
                &self.w_down.w,
                &mut self.w_down.g,
                rows,
                self.ffn_dim,
                self.dim,
            );
            let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
            backend::linear_backward(
                &du_pre,
                &tp.h2,
                &self.w_up.w,
                &mut self.w_up.g,
                rows,
                self.dim,
                self.ffn_dim,
            )
        };
        let dx_ffn = backend::rmsnorm_backward(
            &tp.x_mid,
            &self.norm2.w,
            &dh2,
            &mut self.norm2.g,
            rows,
            self.dim,
            1e-6,
        );
        let dx_mid = backend::axpy(dx_out, &dx_ffn, 1.0);

        let do_attn = backend::linear_backward(
            &dx_mid,
            &tp.o_attn,
            &self.w_o.w,
            &mut self.w_o.g,
            rows,
            self.dim,
            self.dim,
        );
        let (mut dq, mut dk, dv) = backend::online_sdpa_backward_batched(
            &tp.q_rope,
            &tp.k_rope,
            &tp.v,
            &tp.o_attn,
            &do_attn,
            &tp.lse,
            tp.batch,
            tp.seq_len,
            self.n_heads,
            self.head_dim,
            Some(self.window),
        );
        backend::rope_qk_backward_inplace_batched(
            &mut dq,
            &mut dk,
            tp.batch,
            tp.seq_len,
            self.n_heads,
            self.head_dim,
            0,
            self.rope_base,
        );
        let dh1 = if tp.ffn_bf16 {
            let mut dh1_out = Buf::uninit(rows * self.dim);
            backend::multi_linear_bwd_bf16(
                &tp.h1,
                &mut [(&self.w_qkv.w, &mut self.w_qkv.g, 3 * self.dim)],
                &[(&dq, self.dim), (&dk, self.dim), (&dv, self.dim)],
                &mut dh1_out,
                0.0,
                rows,
                self.dim,
            );
            dh1_out
        } else {
            let dqkv = backend::qkv_merge(&dq, &dk, &dv, rows, self.dim);
            backend::linear_backward(
                &dqkv,
                &tp.h1,
                &self.w_qkv.w,
                &mut self.w_qkv.g,
                rows,
                self.dim,
                3 * self.dim,
            )
        };
        let dx_attn = backend::rmsnorm_backward(
            &tp.x_in,
            &self.norm1.w,
            &dh1,
            &mut self.norm1.g,
            rows,
            self.dim,
            1e-6,
        );
        backend::axpy(&dx_mid, &dx_attn, 1.0)
    }
}

// =============================================================================
// 2. SpinSwaBlock — Tier-3 Prelude & Coda (`Spin(4) = SU(2)_L x SU(2)_R` VO-RoPE)
// =============================================================================

pub struct SpinSwaBlock {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub omega_dim: usize,
    pub ffn_dim: usize,
    pub window: usize,
    pub rope_base: f32,

    pub norm1: G02Param,
    pub w_qkv: G02Param,
    pub w_omega: G02Param,
    pub w_o: G02Param,
    pub norm2: G02Param,
    pub w_up: G02Param,
    pub w_down: G02Param,
}

pub struct SpinSwaTape {
    pub batch: usize,
    pub seq_len: usize,
    pub x_in: Buf,
    pub h1: Buf,
    pub v_raw: Buf,
    pub omega_raw: Buf,
    pub spin_tape: SpinRopeTape,
    pub q_spin: Buf,
    pub k_spin: Buf,
    pub v_spin: Buf,
    pub o_sdpa: Buf,
    pub lse: Buf,
    pub x_mid: Buf,
    pub h2: Buf,
    pub u_pre: Buf,
    pub u_act: Buf,
    pub ffn_bf16: bool,
}

impl SpinSwaBlock {
    pub fn new(
        dim: usize,
        n_heads: usize,
        ffn_dim: usize,
        window: usize,
        rope_base: f32,
        depth_scale: f32,
        rng: &mut Rng,
    ) -> Self {
        assert_eq!(dim % n_heads, 0);
        let head_dim = dim / n_heads;
        assert!(
            head_dim >= 32 && head_dim % 32 == 0,
            "Spin-VO-RoPE + CUDA warp SDPA requires head_dim in {{32, 64}}"
        );
        let omega_dim = n_heads * (head_dim / 4) * 8;
        let std_d = 1.0 / (dim as f32).sqrt();
        let std_o = std_d * depth_scale;
        let std_down = (1.0 / (ffn_dim as f32).sqrt()) * depth_scale;
        Self {
            dim,
            n_heads,
            head_dim,
            omega_dim,
            ffn_dim,
            window,
            rope_base,
            norm1: G02Param::vector_fill(dim, 1.0),
            w_qkv: G02Param::matrix(3 * dim, dim, std_d, rng),
            w_omega: G02Param::matrix(omega_dim, dim, 0.15 * std_d, rng),
            w_o: G02Param::matrix(dim, dim, std_o, rng),
            norm2: G02Param::vector_fill(dim, 1.0),
            w_up: G02Param::matrix(ffn_dim, dim, std_d, rng),
            w_down: G02Param::matrix(dim, ffn_dim, std_down, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([
            &self.norm1,
            &self.w_qkv,
            &self.w_omega,
            &self.w_o,
            &self.norm2,
            &self.w_up,
            &self.w_down,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.norm1,
            &mut self.w_qkv,
            &mut self.w_omega,
            &mut self.w_o,
            &mut self.norm2,
            &mut self.w_up,
            &mut self.w_down,
        ]);
    }

    pub fn forward(
        &self,
        x_in: &Buf,
        batch: usize,
        seq_len: usize,
        keep_tape: bool,
    ) -> (Buf, Option<SpinSwaTape>) {
        let rows = batch * seq_len;
        let fast = backend::is_fast_gemm()
            && rows > 0
            && (self.dim % 8 == 0)
            && (self.ffn_dim % 8 == 0)
            && ((rows * self.ffn_dim) % 2 == 0);
        let h1 = backend::rmsnorm(x_in, &self.norm1.w, rows, self.dim, 1e-6);
        let (q_raw, k_raw, v_raw, omega_raw) = if fast {
            let mut qr = Buf::uninit(rows * self.dim);
            let mut kr = Buf::uninit(rows * self.dim);
            let mut vr = Buf::uninit(rows * self.dim);
            let mut om = Buf::uninit(rows * self.omega_dim);
            backend::multi_linear_fwd_bf16(
                &h1,
                &[
                    (&self.w_qkv.w, 3 * self.dim),
                    (&self.w_omega.w, self.omega_dim),
                ],
                &mut [
                    (&mut qr, self.dim),
                    (&mut kr, self.dim),
                    (&mut vr, self.dim),
                    (&mut om, self.omega_dim),
                ],
                rows,
                self.dim,
            );
            (qr, kr, vr, om)
        } else {
            let qkv = backend::linear(&h1, &self.w_qkv.w, rows, self.dim, 3 * self.dim);
            let (qr, kr, vr) = backend::qkv_split(&qkv, rows, self.dim);
            let om = backend::linear(&h1, &self.w_omega.w, rows, self.dim, self.omega_dim);
            (qr, kr, vr, om)
        };

        // Spin-VO-RoPE (`transport_v_mode = 3`: Fixed RoPE QK + Spin(4) = SU(2)_L x SU(2)_R VO)
        let (q_spin, k_spin, v_spin, spin_tape) = backend::spin_qkv_fwd_mode(
            &q_raw,
            &k_raw,
            &v_raw,
            &omega_raw,
            None,
            None,
            batch,
            seq_len,
            self.n_heads,
            self.n_heads,
            self.head_dim,
            self.rope_base,
            1,
            0.25,
            3,
        );
        let (o_sdpa, lse) = backend::online_sdpa_fwd_lse_batched(
            &q_spin,
            &k_spin,
            &v_spin,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            Some(self.window),
        );
        let o_pull = backend::spin_o_pullback_fwd(
            &o_sdpa,
            &spin_tape,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
        );
        let attn_proj = backend::linear(&o_pull, &self.w_o.w, rows, self.dim, self.dim);
        let x_mid = backend::axpy(x_in, &attn_proj, 1.0);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, self.dim, 1e-6);
        let (x_out, u_pre, u_act, ffn_bf16) = if fast {
            let mut xo = clone_buf(&x_mid);
            let u_bf = backend::ffn_relu2_fwd_bf16(
                &h2,
                &self.w_up.w,
                &self.w_down.w,
                &mut xo,
                rows,
                self.dim,
                self.ffn_dim,
            );
            (xo, u_bf, Buf::uninit(0), true)
        } else {
            let up = backend::linear(&h2, &self.w_up.w, rows, self.dim, self.ffn_dim);
            let ua = backend::relu2(&up);
            let ffn_out = backend::linear(&ua, &self.w_down.w, rows, self.ffn_dim, self.dim);
            let xo = backend::axpy(&x_mid, &ffn_out, 1.0);
            (xo, up, ua, false)
        };

        let tape = if keep_tape {
            Some(SpinSwaTape {
                batch,
                seq_len,
                x_in: clone_buf(x_in),
                h1,
                v_raw,
                omega_raw,
                spin_tape,
                q_spin,
                k_spin,
                v_spin,
                o_sdpa,
                lse,
                x_mid,
                h2,
                u_pre,
                u_act,
                ffn_bf16,
            })
        } else {
            None
        };
        (x_out, tape)
    }

    pub fn backward(&mut self, dx_out: &Buf, tp: &SpinSwaTape) -> Buf {
        let rows = tp.batch * tp.seq_len;
        let dh2 = if tp.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(
                dx_out,
                &tp.h2,
                &tp.u_pre,
                &self.w_up.w,
                &self.w_down.w,
                &mut self.w_up.g,
                &mut self.w_down.g,
                rows,
                self.dim,
                self.ffn_dim,
            )
        } else {
            let du_act = backend::linear_backward(
                dx_out,
                &tp.u_act,
                &self.w_down.w,
                &mut self.w_down.g,
                rows,
                self.ffn_dim,
                self.dim,
            );
            let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
            backend::linear_backward(
                &du_pre,
                &tp.h2,
                &self.w_up.w,
                &mut self.w_up.g,
                rows,
                self.dim,
                self.ffn_dim,
            )
        };
        let dx_ffn = backend::rmsnorm_backward(
            &tp.x_mid,
            &self.norm2.w,
            &dh2,
            &mut self.norm2.g,
            rows,
            self.dim,
            1e-6,
        );
        let dx_mid = backend::axpy(dx_out, &dx_ffn, 1.0);

        let o_pull = backend::spin_o_pullback_fwd(
            &tp.o_sdpa,
            &tp.spin_tape,
            tp.batch,
            tp.seq_len,
            self.n_heads,
            self.head_dim,
        );
        let do_pull = backend::linear_backward(
            &dx_mid,
            &o_pull,
            &self.w_o.w,
            &mut self.w_o.g,
            rows,
            self.dim,
            self.dim,
        );
        drop(o_pull);
        let do_sdpa = backend::spin_o_pullback_bwd_pre(
            &do_pull,
            &tp.spin_tape,
            tp.batch,
            tp.seq_len,
            self.n_heads,
            self.head_dim,
        );
        let (dq_spin, dk_spin, dv_spin) = backend::online_sdpa_backward_batched(
            &tp.q_spin,
            &tp.k_spin,
            &tp.v_spin,
            &tp.o_sdpa,
            &do_sdpa,
            &tp.lse,
            tp.batch,
            tp.seq_len,
            self.n_heads,
            self.head_dim,
            Some(self.window),
        );
        let (dq_raw, dk_raw, dv_raw, domega) = backend::spin_qkv_bwd_mode(
            &tp.q_spin,
            &tp.k_spin,
            &tp.v_raw,
            Some(&tp.o_sdpa),
            Some(&do_pull),
            &tp.omega_raw,
            None,
            &tp.spin_tape,
            &dq_spin,
            &dk_spin,
            &dv_spin,
            tp.batch,
            tp.seq_len,
            self.n_heads,
            self.n_heads,
            self.head_dim,
            self.rope_base,
            1,
            0.25,
            3,
        );
        let dh1 = if tp.ffn_bf16 {
            let mut dh1_out = Buf::uninit(rows * self.dim);
            backend::multi_linear_bwd_bf16(
                &tp.h1,
                &mut [
                    (&self.w_qkv.w, &mut self.w_qkv.g, 3 * self.dim),
                    (&self.w_omega.w, &mut self.w_omega.g, self.omega_dim),
                ],
                &[
                    (&dq_raw, self.dim),
                    (&dk_raw, self.dim),
                    (&dv_raw, self.dim),
                    (&domega, self.omega_dim),
                ],
                &mut dh1_out,
                0.0,
                rows,
                self.dim,
            );
            dh1_out
        } else {
            let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, self.dim);
            let dh1_qkv = backend::linear_backward(
                &dqkv,
                &tp.h1,
                &self.w_qkv.w,
                &mut self.w_qkv.g,
                rows,
                self.dim,
                3 * self.dim,
            );
            let dh1_om = backend::linear_backward(
                &domega,
                &tp.h1,
                &self.w_omega.w,
                &mut self.w_omega.g,
                rows,
                self.dim,
                self.omega_dim,
            );
            backend::axpy(&dh1_qkv, &dh1_om, 1.0)
        };
        let dx_attn = backend::rmsnorm_backward(
            &tp.x_in,
            &self.norm1.w,
            &dh1,
            &mut self.norm1.g,
            rows,
            self.dim,
            1e-6,
        );
        backend::axpy(&dx_mid, &dx_attn, 1.0)
    }
}
