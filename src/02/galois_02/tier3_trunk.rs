//! Tier 3 — Shared-Bank Looped 4-Expert MES-MoE Thinking Trunk (`~14–16 B/step`, `~3.5x BPE`):
//!   - Clause Pool (`2..=5` Tier-2 words -> Macro-Clause `x_M`) + Strict Causal Macro Shift (`z_bos`).
//!   - Prelude (`2L`): `Spin(4) = SU(2)_L x SU(2)_R` Fiber-Bundle `VO-RoPE` Causal SWA + `ReLU²` FFN.
//!   - Weight-Tied Looped Core (`6 Blocks x R_M Loops`, dynamic `R_M in {1..6}`):
//!     Intra-block `Spin-VO-RoPE` Causal SWA + 4-Expert Shared-Bank Memory MoE
//!     (`E1: MES-KV Fast`, `E2: MES-KV Slow`, `E3: MES-TPR Fast Delta`, `E4: MES-TPR Slow Overflow`)
//!     sharing & updating ONE unified O(1) memory bank across loops `r = 1..R_M` via 2D Causal Lattice!
//!   - Coda (`2L`): `Spin-VO-RoPE` Causal SWA + Plan Projection `Emit z_M -> Tier 2 Right`.

use crate::backend::{self, Buf, SpinRopeTape};
use crate::model::Rng;

use super::blocks::{
    clone_buf, pad_ragged_sequences, shift_right_per_seq, shift_right_per_seq_bwd,
    unpad_ragged_sequences, SpinSwaBlock, SpinSwaTape,
};
use super::cutter::TreeBatch;
use super::ffi::{self, TreeBatchDev};
use super::spec::{G02Param, Galois02Spec, MAX_B_PER_WORD, MAX_LOOPS, MAX_W_PER_MACRO};

#[derive(Clone, Debug, Default)]
pub struct TrunkTelemetry {
    pub active_loops: usize,
    pub expert_util: [f32; 4],
    pub per_blk_expert_util: Vec<[f32; 4]>,
    pub loop_rel_residuals: Vec<f32>,
}

pub struct LoopedCoreBlock {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub omega_dim: usize,
    pub h_mem: usize,
    pub d_mem: usize,
    pub ffn_dim: usize,
    pub window: usize,
    pub rope_base: f32,

    // Spin-VO-RoPE Local Causal SWA
    pub norm1: G02Param,
    pub w_qkv: G02Param,
    pub w_omega: G02Param,
    pub w_o_swa: G02Param,

    // Shared-Bank 4-Expert Memory MoE + QAKS + Router
    pub w_q_mem: G02Param,
    pub w_k_mem: G02Param,
    pub w_v_mem: G02Param,
    pub theta_qaks: G02Param,
    pub w_router: G02Param,
    pub w_write_gate: G02Param,
    pub w_o_mem: G02Param,

    // Shared ReLU² FFN (or optional Fine-Grained Aux-Loss-Free `1 Shared + E Routed Top-2` Coarse-MoE FFN)
    pub norm2: G02Param,
    pub w_up: G02Param,
    pub w_down: G02Param,
    pub depth_scale: f32,
    pub topk_moe_ffn: Option<CoarseTopKMoEFFN>,
}

pub struct CoarseTopKMoEFFN {
    pub dim: usize,
    pub f_shared: usize,
    pub n_routed: usize,
    pub f_exp: usize,
    pub w_up_sh: G02Param,
    pub w_down_sh: G02Param,
    pub w_router_ffn: G02Param,
    pub router_bias: Buf,
    pub w_up_exp: G02Param,
    pub w_down_exp: G02Param,
}

pub struct CoarseTopKMoETape {
    pub m_cap: usize,
    pub u_bkt: Buf,
    pub y_bkt: Buf,
    pub top_idx_slot: Buf,
    pub top_gate_sig: Buf,
    pub moe_bf16: bool,
}

pub struct LoopedCoreStepTape {
    pub loop_idx: usize,
    pub block_idx: usize,
    pub lambda_raw: f32,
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

    pub q_mem: Buf,
    pub k_mem: Buf,
    pub v_mem: Buf,
    pub router_raw: Buf,
    pub write_raw: Buf,
    pub y_mem: Buf,
    pub probs4: Buf,
    pub bank_out: Buf,

    pub x_mid: Buf,
    pub h2: Buf,
    pub u_pre: Buf,
    pub u_act: Buf,
    pub ffn_bf16: bool,
    pub moe_tape: Option<CoarseTopKMoETape>,
}

impl LoopedCoreBlock {
    pub fn new(spec: &Galois02Spec, depth_scale: f32, rng: &mut Rng) -> Self {
        let dim = spec.d3;
        let n_heads = spec.h3;
        let head_dim = dim / n_heads;
        assert_eq!(head_dim % 4, 0);
        let omega_dim = n_heads * (head_dim / 4) * 8;
        let h_mem = spec.h3_mem;
        let d_mem = h_mem * 16;
        let ffn_dim = spec.ffn3_core;
        let std_d = 1.0 / (dim as f32).sqrt();
        let std_o = std_d * depth_scale;
        let std_mem = (1.0 / (d_mem as f32).sqrt()) * depth_scale;
        let std_down = (1.0 / (ffn_dim as f32).sqrt()) * depth_scale;

        let mut w_router = G02Param::embed_or_head(4, dim, 0.15 * std_d, rng);
        w_router.wd_mult = 1.0;

        Self {
            dim,
            n_heads,
            head_dim,
            omega_dim,
            h_mem,
            d_mem,
            ffn_dim,
            window: spec.swa_t3,
            rope_base: spec.rope_base,
            norm1: G02Param::vector_fill(dim, 1.0),
            w_qkv: G02Param::matrix(3 * dim, dim, std_d, rng),
            w_omega: G02Param::matrix(omega_dim, dim, 0.15 * std_d, rng),
            w_o_swa: G02Param::matrix(dim, dim, std_o, rng),
            w_q_mem: G02Param::matrix(d_mem, dim, std_d, rng),
            w_k_mem: G02Param::matrix(d_mem, dim, std_d, rng),
            w_v_mem: G02Param::matrix(d_mem, dim, std_d, rng),
            theta_qaks: G02Param::vector_fill(h_mem, 0.35),
            w_router,
            w_write_gate: G02Param::embed_or_head(h_mem, dim, 0.25 * std_d, rng),
            w_o_mem: G02Param::matrix(dim, d_mem, std_mem, rng),
            norm2: G02Param::vector_fill(dim, 1.0),
            w_up: G02Param::matrix(ffn_dim, dim, std_d, rng),
            w_down: G02Param::matrix(dim, ffn_dim, std_down, rng),
            depth_scale,
            topk_moe_ffn: None,
        }
    }

    pub fn enable_topk_moe(
        &mut self,
        n_routed: usize,
        f_shared: usize,
        f_exp: usize,
        router_std_scale: f32,
        rng: &mut Rng,
    ) {
        assert!(n_routed >= 2 && f_shared >= 8 && f_exp >= 8);
        let std_d = 1.0 / (self.dim as f32).sqrt();
        let std_dn_sh = (1.0 / (f_shared as f32).sqrt()) * self.depth_scale;
        let std_dn_ex = (1.0 / (f_exp as f32).sqrt()) * self.depth_scale;
        let mut w_router_ffn =
            G02Param::embed_or_head(n_routed, self.dim, router_std_scale * std_d, rng);
        w_router_ffn.wd_mult = 1.0;

        self.topk_moe_ffn = Some(CoarseTopKMoEFFN {
            dim: self.dim,
            f_shared,
            n_routed,
            f_exp,
            w_up_sh: G02Param::matrix(f_shared, self.dim, std_d, rng),
            w_down_sh: G02Param::matrix(self.dim, f_shared, std_dn_sh, rng),
            w_router_ffn,
            router_bias: Buf::zeros(n_routed),
            w_up_exp: G02Param::expert_batched_matrix(n_routed, f_exp, self.dim, std_d, rng),
            w_down_exp: G02Param::expert_batched_matrix(n_routed, self.dim, f_exp, std_dn_ex, rng),
        });
        self.w_up = G02Param::vector_fill(0, 0.0);
        self.w_down = G02Param::vector_fill(0, 0.0);
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([
            &self.norm1,
            &self.w_qkv,
            &self.w_omega,
            &self.w_o_swa,
            &self.w_q_mem,
            &self.w_k_mem,
            &self.w_v_mem,
            &self.theta_qaks,
            &self.w_router,
            &self.w_write_gate,
            &self.w_o_mem,
            &self.norm2,
        ]);
        if let Some(ref moe) = self.topk_moe_ffn {
            out.extend([
                &moe.w_up_sh,
                &moe.w_down_sh,
                &moe.w_router_ffn,
                &moe.w_up_exp,
                &moe.w_down_exp,
            ]);
        } else {
            out.extend([&self.w_up, &self.w_down]);
        }
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.norm1,
            &mut self.w_qkv,
            &mut self.w_omega,
            &mut self.w_o_swa,
            &mut self.w_q_mem,
            &mut self.w_k_mem,
            &mut self.w_v_mem,
            &mut self.theta_qaks,
            &mut self.w_router,
            &mut self.w_write_gate,
            &mut self.w_o_mem,
            &mut self.norm2,
        ]);
        if let Some(ref mut moe) = self.topk_moe_ffn {
            out.extend([
                &mut moe.w_up_sh,
                &mut moe.w_down_sh,
                &mut moe.w_router_ffn,
                &mut moe.w_up_exp,
                &mut moe.w_down_exp,
            ]);
        } else {
            out.extend([&mut self.w_up, &mut self.w_down]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_fast(
        &self,
        x_in: &Buf,
        loop_emb_all: &Buf,    // [MAX_LOOPS * dim]
        beta_write_all: &Buf,  // [MAX_LOOPS * 4]
        lambda_loop_all: &Buf, // [MAX_LOOPS]
        router_bal_bias: &Buf, // [n_core * 4] (or [4] fallback)
        prev_step_bank: Option<&Buf>,
        batch: usize,
        seq_len: usize,
        loop_idx: usize,
        block_idx: usize,
        keep_tape: bool,
    ) -> (Buf, Buf, Buf, Option<LoopedCoreStepTape>) {
        self.forward_step_inner(
            x_in,
            loop_emb_all,
            beta_write_all,
            lambda_loop_all,
            router_bal_bias,
            prev_step_bank,
            batch,
            seq_len,
            loop_idx,
            block_idx,
            keep_tape,
            true,
            true,
            None,
        )
    }

    /// Zero-duplicate-bank variant for `WordTrunk`: moves `bank_out` directly into `tape.bank_out`
    /// without a `clone_buf(&bank_out)` D2D copy, and skips allocating `bank_out` on the final eval block.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_owned(
        &self,
        x_in: &Buf,
        loop_emb_all: &Buf,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        router_bal_bias: &Buf,
        prev_step_bank: Option<&Buf>,
        batch: usize,
        seq_len: usize,
        loop_idx: usize,
        block_idx: usize,
        keep_tape: bool,
        need_eval_bank: bool,
    ) -> (Buf, Option<Buf>, Buf, Option<LoopedCoreStepTape>) {
        self.forward_step_owned_ragged(
            x_in,
            loop_emb_all,
            beta_write_all,
            lambda_loop_all,
            router_bal_bias,
            prev_step_bank,
            None,
            batch,
            seq_len,
            loop_idx,
            block_idx,
            keep_tape,
            need_eval_bank,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_owned_ragged(
        &self,
        x_in: &Buf,
        loop_emb_all: &Buf,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        router_bal_bias: &Buf,
        prev_step_bank: Option<&Buf>,
        ragged_offs: Option<(&ffi::G02RawDev, usize)>,
        batch: usize,
        seq_len: usize,
        loop_idx: usize,
        block_idx: usize,
        keep_tape: bool,
        need_eval_bank: bool,
    ) -> (Buf, Option<Buf>, Buf, Option<LoopedCoreStepTape>) {
        let (x_out, bank_ret, probs4, tape) = self.forward_step_inner(
            x_in,
            loop_emb_all,
            beta_write_all,
            lambda_loop_all,
            router_bal_bias,
            prev_step_bank,
            batch,
            seq_len,
            loop_idx,
            block_idx,
            keep_tape,
            false,
            need_eval_bank,
            ragged_offs,
        );
        let bank_opt = if !keep_tape && need_eval_bank {
            Some(bank_ret)
        } else {
            None
        };
        (x_out, bank_opt, probs4, tape)
    }

    /// Re-materializes a single `LoopedCoreStepTape` during checkpointed backward without
    /// allocating or rewriting `bank_out` (`want_bank = false`, attaching `saved_bank_out` in O(1)).
    #[allow(clippy::too_many_arguments)]
    pub fn recompute_step_tape_with_saved_bank(
        &self,
        x_in: &Buf,
        loop_emb_all: &Buf,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        router_bal_bias: &Buf,
        prev_step_bank: Option<&Buf>,
        saved_bank_out: Buf,
        ragged_offs: Option<(&ffi::G02RawDev, usize)>,
        batch: usize,
        seq_len: usize,
        loop_idx: usize,
        block_idx: usize,
    ) -> LoopedCoreStepTape {
        let (_, _, _, tape) = self.forward_step_inner_ex(
            x_in,
            loop_emb_all,
            beta_write_all,
            lambda_loop_all,
            router_bal_bias,
            prev_step_bank,
            batch,
            seq_len,
            loop_idx,
            block_idx,
            true,
            false,
            false,
            ragged_offs,
            Some(saved_bank_out),
        );
        tape.expect("recomputed LoopedCoreStepTape")
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step_inner(
        &self,
        x_in: &Buf,
        loop_emb_all: &Buf,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        router_bal_bias: &Buf,
        prev_step_bank: Option<&Buf>,
        batch: usize,
        seq_len: usize,
        loop_idx: usize,
        block_idx: usize,
        keep_tape: bool,
        dup_bank_when_taped: bool,
        need_eval_bank: bool,
        ragged_offs: Option<(&ffi::G02RawDev, usize)>,
    ) -> (Buf, Buf, Buf, Option<LoopedCoreStepTape>) {
        self.forward_step_inner_ex(
            x_in,
            loop_emb_all,
            beta_write_all,
            lambda_loop_all,
            router_bal_bias,
            prev_step_bank,
            batch,
            seq_len,
            loop_idx,
            block_idx,
            keep_tape,
            dup_bank_when_taped,
            need_eval_bank,
            ragged_offs,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step_inner_ex(
        &self,
        x_in: &Buf,
        loop_emb_all: &Buf,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        router_bal_bias: &Buf,
        prev_step_bank: Option<&Buf>,
        batch: usize,
        seq_len: usize,
        loop_idx: usize,
        block_idx: usize,
        keep_tape: bool,
        dup_bank_when_taped: bool,
        need_eval_bank: bool,
        ragged_offs: Option<(&ffi::G02RawDev, usize)>,
        precomputed_bank: Option<Buf>,
    ) -> (Buf, Buf, Buf, Option<LoopedCoreStepTape>) {
        let rows = batch * seq_len;
        let fast = backend::is_fast_gemm()
            && rows > 0
            && (self.dim % 8 == 0)
            && (self.ffn_dim % 8 == 0)
            && ((rows * self.ffn_dim) % 2 == 0);
        let bal_slice_idx = if router_bal_bias.len() >= (block_idx + 1) * 4 {
            block_idx
        } else {
            0
        };
        let h1 = backend::rmsnorm(x_in, &self.norm1.w, rows, self.dim, 1e-6);

        // Broadcast `loop_emb[r]` onto `h1` directly on GPU (zero host sync!)
        let h_routed_in = ffi::add_row_slice(&h1, loop_emb_all, loop_idx, rows, self.dim);

        let (q_raw, k_raw, v_raw, omega_raw, k_mem, v_mem, q_mem, router_raw, write_raw) = if fast {
            let mut qr = Buf::uninit(rows * self.dim);
            let mut kr = Buf::uninit(rows * self.dim);
            let mut vr = Buf::uninit(rows * self.dim);
            let mut om = Buf::uninit(rows * self.omega_dim);
            let mut km = Buf::uninit(rows * self.d_mem);
            let mut vm = Buf::uninit(rows * self.d_mem);
            backend::multi_linear_fwd_bf16(
                &h1,
                &[
                    (&self.w_qkv.w, 3 * self.dim),
                    (&self.w_omega.w, self.omega_dim),
                    (&self.w_k_mem.w, self.d_mem),
                    (&self.w_v_mem.w, self.d_mem),
                ],
                &mut [
                    (&mut qr, self.dim),
                    (&mut kr, self.dim),
                    (&mut vr, self.dim),
                    (&mut om, self.omega_dim),
                    (&mut km, self.d_mem),
                    (&mut vm, self.d_mem),
                ],
                rows,
                self.dim,
            );

            let mut qm = Buf::uninit(rows * self.d_mem);
            let mut rr = Buf::uninit(rows * 4);
            let mut wr = Buf::uninit(rows * self.h_mem);
            backend::multi_linear_fwd_bf16(
                &h_routed_in,
                &[
                    (&self.w_q_mem.w, self.d_mem),
                    (&self.w_router.w, 4),
                    (&self.w_write_gate.w, self.h_mem),
                ],
                &mut [(&mut qm, self.d_mem), (&mut rr, 4), (&mut wr, self.h_mem)],
                rows,
                self.dim,
            );
            (qr, kr, vr, om, km, vm, qm, rr, wr)
        } else {
            let qkv = backend::linear(&h1, &self.w_qkv.w, rows, self.dim, 3 * self.dim);
            let (qr, kr, vr) = backend::qkv_split(&qkv, rows, self.dim);
            let om = backend::linear(&h1, &self.w_omega.w, rows, self.dim, self.omega_dim);
            let km = backend::linear(&h1, &self.w_k_mem.w, rows, self.dim, self.d_mem);
            let vm = backend::linear(&h1, &self.w_v_mem.w, rows, self.dim, self.d_mem);
            let qm = backend::linear(&h_routed_in, &self.w_q_mem.w, rows, self.dim, self.d_mem);
            let rr = backend::linear(&h_routed_in, &self.w_router.w, rows, self.dim, 4);
            let wr = backend::linear(
                &h_routed_in,
                &self.w_write_gate.w,
                rows,
                self.dim,
                self.h_mem,
            );
            (qr, kr, vr, om, km, vm, qm, rr, wr)
        };

        // 1. Intra-Block Spin(4) = SU(2)_L x SU(2)_R Fiber-Bundle VO-RoPE Local Causal SWA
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
        let swa_proj = backend::linear(&o_pull, &self.w_o_swa.w, rows, self.dim, self.dim);

        // 2. Shared-Bank Read/Write 4-Expert Memory MoE (`E1..E4` across 2D Causal Lattice)
        let router_cap = ffi::tanh_cap_fwd(&router_raw, 2.5);
        let router_logits =
            ffi::add_row_slice(&router_cap, router_bal_bias, bal_slice_idx, rows, 4);

        let want_bank = precomputed_bank.is_none() && (keep_tape || need_eval_bank);
        let (y_mem, probs4, bank_opt) = ffi::looped_moe4_rw_fwd_ragged(
            &q_mem,
            &k_mem,
            &v_mem,
            &self.theta_qaks.w,
            &router_logits,
            &write_raw,
            beta_write_all,
            prev_step_bank,
            None,
            lambda_loop_all,
            loop_idx,
            ragged_offs,
            None,
            batch,
            seq_len,
            self.h_mem,
            want_bank,
        );
        let mem_proj = backend::linear(&y_mem, &self.w_o_mem.w, rows, self.d_mem, self.dim);

        // Union merge of Local Spin-VO-RoPE SWA + Global Shared-Bank 4-Expert Memory MoE
        let x_after_swa = backend::axpy(x_in, &swa_proj, 1.0);
        let x_mid = backend::axpy(&x_after_swa, &mem_proj, 1.0);

        // 3. Shared ReLU² FFN or Fine-Grained Aux-Loss-Free `1 Shared + E Routed Top-2` Coarse-MoE FFN
        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, self.dim, 1e-6);
        let (x_out, u_pre, u_act, ffn_bf16, moe_tape) = if let Some(ref moe) = self.topk_moe_ffn {
            let sh_bf16 = backend::is_fast_gemm()
                && rows > 0
                && (self.dim % 8 == 0)
                && (moe.f_shared % 8 == 0)
                && ((rows * moe.f_shared) % 2 == 0);
            let (mut xo, u_sh_pre, u_sh_act) = if sh_bf16 {
                let mut dst = clone_buf(&x_mid);
                let u_bf = backend::ffn_relu2_fwd_bf16(
                    &h2,
                    &moe.w_up_sh.w,
                    &moe.w_down_sh.w,
                    &mut dst,
                    rows,
                    self.dim,
                    moe.f_shared,
                );
                (dst, u_bf, Buf::uninit(0))
            } else {
                let up = backend::linear(&h2, &moe.w_up_sh.w, rows, self.dim, moe.f_shared);
                let ua = backend::relu2(&up);
                let sh_out = backend::linear(&ua, &moe.w_down_sh.w, rows, moe.f_shared, self.dim);
                let dst = backend::axpy(&x_mid, &sh_out, 1.0);
                (dst, up, ua)
            };

            let moe_bf16 = backend::is_fast_gemm() && (self.dim % 8 == 0) && (moe.f_exp % 8 == 0);
            let record_load = keep_tape;
            let roffs_dev = ragged_offs.map(|(d, _)| d);
            let mtp = ffi::moe_routed_top2_fwd(
                &h2,
                &moe.w_router_ffn.w,
                &moe.router_bias,
                &moe.w_up_exp.w,
                &moe.w_down_exp.w,
                &mut xo,
                roffs_dev,
                rows,
                seq_len,
                self.dim,
                moe.n_routed,
                moe.f_exp,
                block_idx,
                moe_bf16,
                keep_tape,
                record_load,
            )
            .map(|(m_cap, u_bkt, y_bkt, top_idx_slot, top_gate_sig)| {
                CoarseTopKMoETape {
                    m_cap,
                    u_bkt,
                    y_bkt,
                    top_idx_slot,
                    top_gate_sig,
                    moe_bf16,
                }
            });
            (xo, u_sh_pre, u_sh_act, sh_bf16, mtp)
        } else if fast {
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
            (xo, u_bf, Buf::uninit(0), true, None)
        } else {
            let up = backend::linear(&h2, &self.w_up.w, rows, self.dim, self.ffn_dim);
            let ua = backend::relu2(&up);
            let ffn_out = backend::linear(&ua, &self.w_down.w, rows, self.ffn_dim, self.dim);
            let xo = backend::axpy(&x_mid, &ffn_out, 1.0);
            (xo, up, ua, false, None)
        };

        drop(q_raw);
        drop(k_raw);
        drop(o_pull);
        drop(h_routed_in);

        let (bank_ret, probs_ret, tape) = if keep_tape {
            let b_owned = match precomputed_bank {
                Some(pb) => pb,
                None => bank_opt.expect("bank_out returned"),
            };
            let b_for_caller = if dup_bank_when_taped {
                clone_buf(&b_owned)
            } else {
                Buf::uninit(0)
            };
            let pr_for_caller = if dup_bank_when_taped {
                clone_buf(&probs4)
            } else {
                Buf::uninit(0)
            };
            (
                b_for_caller,
                pr_for_caller,
                Some(LoopedCoreStepTape {
                    loop_idx,
                    block_idx,
                    lambda_raw: 0.0,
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
                    q_mem,
                    k_mem,
                    v_mem,
                    router_raw,
                    write_raw,
                    y_mem,
                    probs4,
                    bank_out: b_owned,
                    x_mid,
                    h2,
                    u_pre,
                    u_act,
                    ffn_bf16,
                    moe_tape,
                }),
            )
        } else {
            (bank_opt.unwrap_or_else(|| Buf::uninit(0)), probs4, None)
        };
        (x_out, bank_ret, probs_ret, tape)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_step(
        &self,
        x_in: &Buf,
        loop_emb_r: &Buf,      // [dim]
        beta_write_r: &Buf,    // [4]
        router_bal_bias: &Buf, // [4]
        prev_step_bank: Option<&Buf>,
        lambda_raw: f32,
        batch: usize,
        seq_len: usize,
        loop_idx: usize,
        block_idx: usize,
        keep_tape: bool,
    ) -> (Buf, Buf, Buf, Option<LoopedCoreStepTape>) {
        let lam_buf = Buf::from_slice(&[lambda_raw]);
        let (x_out, bank_out, probs4, mut tape) = self.forward_step_fast(
            x_in,
            loop_emb_r,
            beta_write_r,
            &lam_buf,
            router_bal_bias,
            prev_step_bank,
            batch,
            seq_len,
            0,
            block_idx,
            keep_tape,
        );
        if let Some(ref mut tp) = tape {
            tp.loop_idx = loop_idx;
            tp.lambda_raw = lambda_raw;
        }
        (x_out, bank_out, probs4, tape)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_step_fast(
        &mut self,
        dx_out: &Buf,
        dbank_ext: Option<&Buf>,
        prev_step_bank: Option<&Buf>,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        dbeta_write_all: &mut Buf,
        dloop_emb_all: &mut Buf,
        dlambda_loop_all: &mut Buf,
        tp: &LoopedCoreStepTape,
        slice_loop_idx: usize,
        batch: usize,
        seq_len: usize,
    ) -> (Buf, Option<Buf>) {
        let zero_loop = Buf::zeros((slice_loop_idx + 1) * self.dim);
        self.backward_step_fast_ragged(
            dx_out,
            dbank_ext,
            prev_step_bank,
            &zero_loop,
            beta_write_all,
            lambda_loop_all,
            None,
            dbeta_write_all,
            dloop_emb_all,
            dlambda_loop_all,
            tp,
            slice_loop_idx,
            batch,
            seq_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_step_fast_ragged(
        &mut self,
        dx_out: &Buf,
        dbank_ext: Option<&Buf>,
        prev_step_bank: Option<&Buf>,
        loop_emb_all: &Buf,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        ragged_offs: Option<(&ffi::G02RawDev, usize)>,
        dbeta_write_all: &mut Buf,
        dloop_emb_all: &mut Buf,
        dlambda_loop_all: &mut Buf,
        tp: &LoopedCoreStepTape,
        slice_loop_idx: usize,
        batch: usize,
        seq_len: usize,
    ) -> (Buf, Option<Buf>) {
        let rows = batch * seq_len;

        // 3. Shared ReLU² FFN or Fine-Grained Aux-Loss-Free `1 Shared + E Routed Top-2` Coarse-MoE FFN backward
        let dh2 = if let (Some(ref mut moe), Some(ref mtp)) = (&mut self.topk_moe_ffn, &tp.moe_tape)
        {
            let mut dh2_acc = if tp.ffn_bf16 {
                backend::ffn_relu2_bwd_bf16(
                    dx_out,
                    &tp.h2,
                    &tp.u_pre,
                    &moe.w_up_sh.w,
                    &moe.w_down_sh.w,
                    &mut moe.w_up_sh.g,
                    &mut moe.w_down_sh.g,
                    rows,
                    self.dim,
                    moe.f_shared,
                )
            } else {
                let du_act = backend::linear_backward(
                    dx_out,
                    &tp.u_act,
                    &moe.w_down_sh.w,
                    &mut moe.w_down_sh.g,
                    rows,
                    moe.f_shared,
                    self.dim,
                );
                let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
                backend::linear_backward(
                    &du_pre,
                    &tp.h2,
                    &moe.w_up_sh.w,
                    &mut moe.w_up_sh.g,
                    rows,
                    self.dim,
                    moe.f_shared,
                )
            };
            ffi::moe_routed_top2_bwd(
                dx_out,
                &tp.h2,
                &moe.w_router_ffn.w,
                &moe.w_up_exp.w,
                &moe.w_down_exp.w,
                &mtp.u_bkt,
                &mtp.y_bkt,
                &mtp.top_idx_slot,
                &mtp.top_gate_sig,
                &mut dh2_acc,
                &mut moe.w_router_ffn.g,
                &mut moe.w_up_exp.g,
                &mut moe.w_down_exp.g,
                rows,
                moe.n_routed,
                mtp.m_cap,
                self.dim,
                moe.f_exp,
                mtp.moe_bf16,
            );
            dh2_acc
        } else if tp.ffn_bf16 {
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

        // 2. Shared-Bank 4-Expert Memory MoE backward
        let dy_mem = backend::linear_backward(
            &dx_mid,
            &tp.y_mem,
            &self.w_o_mem.w,
            &mut self.w_o_mem.g,
            rows,
            self.d_mem,
            self.dim,
        );
        let (dq_mem, dk_mem, dv_mem, drouter_logits, dwrite_raw, dprev_step_bank) =
            ffi::looped_moe4_rw_bwd_ragged(
                &tp.q_mem,
                &tp.k_mem,
                &tp.v_mem,
                &self.theta_qaks.w,
                &tp.probs4,
                &tp.write_raw,
                beta_write_all,
                prev_step_bank,
                None,
                &tp.bank_out,
                &dy_mem,
                dbank_ext,
                lambda_loop_all,
                slice_loop_idx,
                ragged_offs,
                &mut self.theta_qaks.g,
                dbeta_write_all,
                dlambda_loop_all,
                batch,
                seq_len,
                self.h_mem,
            );

        let drouter_raw = ffi::tanh_cap_bwd(&tp.router_raw, &drouter_logits, 2.5);

        // 1. Spin-VO-RoPE Local Causal SWA backward
        let o_pull = backend::spin_o_pullback_fwd(
            &tp.o_sdpa,
            &tp.spin_tape,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
        );
        let do_pull = backend::linear_backward(
            &dx_mid,
            &o_pull,
            &self.w_o_swa.w,
            &mut self.w_o_swa.g,
            rows,
            self.dim,
            self.dim,
        );
        drop(o_pull);
        let do_sdpa = backend::spin_o_pullback_bwd_pre(
            &do_pull,
            &tp.spin_tape,
            batch,
            seq_len,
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
            batch,
            seq_len,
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

        let h_routed_in = ffi::add_row_slice(&tp.h1, loop_emb_all, slice_loop_idx, rows, self.dim);
        let fast_h1 = backend::is_fast_gemm()
            && rows > 0
            && (self.dim % 8 == 0)
            && (self.ffn_dim % 8 == 0)
            && ((rows * self.ffn_dim) % 2 == 0);
        let dh1 = if fast_h1 {
            let mut dh_routed = Buf::uninit(rows * self.dim);
            backend::multi_linear_bwd_bf16(
                &h_routed_in,
                &mut [
                    (&self.w_q_mem.w, &mut self.w_q_mem.g, self.d_mem),
                    (&self.w_router.w, &mut self.w_router.g, 4),
                    (&self.w_write_gate.w, &mut self.w_write_gate.g, self.h_mem),
                ],
                &[
                    (&dq_mem, self.d_mem),
                    (&drouter_raw, 4),
                    (&dwrite_raw, self.h_mem),
                ],
                &mut dh_routed,
                0.0,
                rows,
                self.dim,
            );
            ffi::reduce_rows_to_slice(&dh_routed, dloop_emb_all, slice_loop_idx, rows, self.dim);

            // Accumulate all 4 h1 projections directly onto `dh_routed` (`dx_beta = 1.0`) in ONE fused GEMM!
            backend::multi_linear_bwd_bf16(
                &tp.h1,
                &mut [
                    (&self.w_qkv.w, &mut self.w_qkv.g, 3 * self.dim),
                    (&self.w_omega.w, &mut self.w_omega.g, self.omega_dim),
                    (&self.w_k_mem.w, &mut self.w_k_mem.g, self.d_mem),
                    (&self.w_v_mem.w, &mut self.w_v_mem.g, self.d_mem),
                ],
                &[
                    (&dq_raw, self.dim),
                    (&dk_raw, self.dim),
                    (&dv_raw, self.dim),
                    (&domega, self.omega_dim),
                    (&dk_mem, self.d_mem),
                    (&dv_mem, self.d_mem),
                ],
                &mut dh_routed,
                1.0,
                rows,
                self.dim,
            );
            dh_routed
        } else {
            let dhr_q = backend::linear_backward(
                &dq_mem,
                &h_routed_in,
                &self.w_q_mem.w,
                &mut self.w_q_mem.g,
                rows,
                self.dim,
                self.d_mem,
            );
            let dhr_r = backend::linear_backward(
                &drouter_raw,
                &h_routed_in,
                &self.w_router.w,
                &mut self.w_router.g,
                rows,
                self.dim,
                4,
            );
            let dhr_w = backend::linear_backward(
                &dwrite_raw,
                &h_routed_in,
                &self.w_write_gate.w,
                &mut self.w_write_gate.g,
                rows,
                self.dim,
                self.h_mem,
            );
            let mut dh_routed = backend::axpy(&dhr_q, &dhr_r, 1.0);
            dh_routed = backend::axpy(&dh_routed, &dhr_w, 1.0);
            ffi::reduce_rows_to_slice(&dh_routed, dloop_emb_all, slice_loop_idx, rows, self.dim);

            let dh1_k = backend::linear_backward(
                &dk_mem,
                &tp.h1,
                &self.w_k_mem.w,
                &mut self.w_k_mem.g,
                rows,
                self.dim,
                self.d_mem,
            );
            let dh1_v = backend::linear_backward(
                &dv_mem,
                &tp.h1,
                &self.w_v_mem.w,
                &mut self.w_v_mem.g,
                rows,
                self.dim,
                self.d_mem,
            );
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
            let mut dh1_acc = backend::axpy(&dh_routed, &dh1_k, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_v, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_qkv, 1.0);
            backend::axpy(&dh1_acc, &dh1_om, 1.0)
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
        (backend::axpy(&dx_mid, &dx_attn, 1.0), dprev_step_bank)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_step(
        &mut self,
        dx_out: &Buf,
        dbank_ext: Option<&Buf>,
        prev_step_bank: Option<&Buf>,
        beta_write_r: &Buf,
        dbeta_write_r: &mut Buf,
        dloop_emb_r: &mut [f32],
        dlambda_r: &mut f32,
        tp: &LoopedCoreStepTape,
        batch: usize,
        seq_len: usize,
    ) -> (Buf, Option<Buf>) {
        let lam_buf = Buf::from_slice(&[tp.lambda_raw]);
        let mut dlam_buf = Buf::zeros(1);
        let mut dle_buf = Buf::zeros(self.dim);
        let res = self.backward_step_fast(
            dx_out,
            dbank_ext,
            prev_step_bank,
            beta_write_r,
            &lam_buf,
            dbeta_write_r,
            &mut dle_buf,
            &mut dlam_buf,
            tp,
            0,
            batch,
            seq_len,
        );
        let dle_v = dle_buf.to_vec();
        for (dst, &src) in dloop_emb_r.iter_mut().zip(dle_v.iter()) {
            *dst += src;
        }
        *dlambda_r += dlam_buf.to_vec()[0];
        res
    }
}

pub struct Tier3Trunk {
    pub d1: usize,
    pub d2: usize,
    pub d3: usize,

    pub w_clause_pack: G02Param, // [d3, 5 * d2]
    pub norm_clause: G02Param,   // [d3]
    pub z_bos: G02Param,         // [d3]

    pub prelude: Vec<SpinSwaBlock>,
    pub core_blocks: Vec<LoopedCoreBlock>,
    pub loop_emb: G02Param,        // [MAX_LOOPS * d3]
    pub beta_write: G02Param,      // [MAX_LOOPS * 4]
    pub lambda_loop: G02Param,     // [MAX_LOOPS]
    pub alpha_loop: G02Param, // [MAX_LOOPS] gated per-loop residual scale `tanh(alpha_loop[r])`
    pub router_bal_bias: G02Param, // [n_core * 4] per-block loss-free 4-Expert balance bias
    pub coda: Vec<SpinSwaBlock>,

    pub norm_out: G02Param,       // [d3]
    pub w_to_t2_slots: G02Param,  // [MAX_W_PER_MACRO * d2, d3] slot-specific word plan unpacker
    pub w_to_t1_direct: G02Param, // [MAX_W_PER_MACRO * d1, d3] 1-hop Direct Tier-3 -> Tier-1 Highway
    pub w_to_t2: G02Param,        // [d2, d3] macro context projection
}

pub struct Tier3Tape {
    pub m_packed: Buf,
    pub x_macro_raw: Buf,
    pub m_max: usize,
    pub prelude_tapes: Vec<SpinSwaTape>,
    pub core_step_tapes: Vec<LoopedCoreStepTape>,
    pub loop_h_before: Vec<Buf>,
    pub loop_h_core: Vec<Buf>,
    pub coda_tapes: Vec<SpinSwaTape>,
    pub h_unpad: Buf,
    pub h_norm: Buf,
}

impl Tier3Trunk {
    pub fn new(spec: &Galois02Spec, rng: &mut Rng) -> Self {
        let d1 = spec.d1;
        let d2 = spec.d2;
        let d3 = spec.d3;
        let std_d3 = 1.0 / (d3 as f32).sqrt();
        let std_pack = 1.0 / ((MAX_W_PER_MACRO * d2) as f32).sqrt();
        let eff_layers = spec.n_prelude + spec.n_core * spec.default_loops.max(1) + spec.n_coda;
        let dscale = 1.0 / ((2 * eff_layers.max(1)) as f32).sqrt();

        let mut prelude = Vec::with_capacity(spec.n_prelude);
        for _ in 0..spec.n_prelude {
            prelude.push(SpinSwaBlock::new(
                d3,
                spec.h3,
                spec.ffn3_outer,
                spec.swa_t3,
                spec.rope_base,
                dscale,
                rng,
            ));
        }
        let mut core_blocks = Vec::with_capacity(spec.n_core);
        for _ in 0..spec.n_core {
            core_blocks.push(LoopedCoreBlock::new(spec, dscale, rng));
        }
        let mut coda = Vec::with_capacity(spec.n_coda);
        for _ in 0..spec.n_coda {
            coda.push(SpinSwaBlock::new(
                d3,
                spec.h3,
                spec.ffn3_outer,
                spec.swa_t3,
                spec.rope_base,
                dscale,
                rng,
            ));
        }

        // Initialize `beta_write[r, 0..4]` so Loop 0 leans episodic recall/write & Loop 1+ boosts TPR relational consolidation
        let mut bw_init = vec![0.0f32; MAX_LOOPS * 4];
        for r in 0..MAX_LOOPS {
            bw_init[r * 4] = if r == 0 { 0.4 } else { 0.0 };
            bw_init[r * 4 + 1] = 0.2;
            bw_init[r * 4 + 2] = if r >= 1 { 0.5 } else { 0.1 };
            bw_init[r * 4 + 3] = if r >= 1 { 0.4 } else { 0.1 };
        }
        let beta_write = G02Param {
            w: Buf::from_slice(&bw_init),
            g: Buf::zeros(MAX_LOOPS * 4),
            m: Buf::zeros(MAX_LOOPS * 4),
            v: Buf::zeros(MAX_LOOPS * 4),
            rows: MAX_LOOPS,
            cols: 4,
            use_rc_muon: false,
            wd_mult: 0.0,
            muon_chunks: 1,
        };

        // Per-loop gated refinement: Loop 0 establishes macro representation (`tanh(1.3) ≈ 0.86`),
        // Loops 1..5 apply smooth iterative refinements (`tanh(0.32..0.15)`) so increasing R_M never shocks Coda!
        let alpha_init = [1.30f32, 0.32, 0.24, 0.18, 0.15, 0.12];
        let alpha_loop = G02Param {
            w: Buf::from_slice(&alpha_init),
            g: Buf::zeros(MAX_LOOPS),
            m: Buf::zeros(MAX_LOOPS),
            v: Buf::zeros(MAX_LOOPS),
            rows: 1,
            cols: MAX_LOOPS,
            use_rc_muon: false,
            wd_mult: 0.0,
            muon_chunks: 1,
        };

        Self {
            d1,
            d2,
            d3,
            w_clause_pack: G02Param::matrix(d3, MAX_W_PER_MACRO * d2, std_pack, rng),
            norm_clause: G02Param::vector_fill(d3, 1.0),
            z_bos: G02Param::vector_normal(d3, std_d3, rng),
            prelude,
            core_blocks,
            loop_emb: G02Param::vector_normal(MAX_LOOPS * d3, 0.25 * std_d3, rng),
            beta_write,
            lambda_loop: G02Param::vector_fill(MAX_LOOPS, 0.65),
            alpha_loop,
            router_bal_bias: G02Param::vector_fill(spec.n_core.max(1) * 4, 0.0),
            coda,
            norm_out: G02Param::vector_fill(d3, 1.0),
            w_to_t2_slots: G02Param::matrix(MAX_W_PER_MACRO * d2, d3, std_d3, rng),
            w_to_t1_direct: G02Param::matrix(MAX_W_PER_MACRO * d1, d3, std_d3, rng),
            w_to_t2: G02Param::matrix(d2, d3, std_d3, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([&self.w_clause_pack, &self.norm_clause, &self.z_bos]);
        for blk in &self.prelude {
            blk.collect_params(out);
        }
        for blk in &self.core_blocks {
            blk.collect_params(out);
        }
        out.extend([
            &self.loop_emb,
            &self.beta_write,
            &self.lambda_loop,
            &self.alpha_loop,
            &self.router_bal_bias,
        ]);
        for blk in &self.coda {
            blk.collect_params(out);
        }
        out.extend([
            &self.norm_out,
            &self.w_to_t2_slots,
            &self.w_to_t1_direct,
            &self.w_to_t2,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.w_clause_pack,
            &mut self.norm_clause,
            &mut self.z_bos,
        ]);
        for blk in &mut self.prelude {
            blk.collect_params_mut(out);
        }
        for blk in &mut self.core_blocks {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.loop_emb,
            &mut self.beta_write,
            &mut self.lambda_loop,
            &mut self.alpha_loop,
            &mut self.router_bal_bias,
        ]);
        for blk in &mut self.coda {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.norm_out,
            &mut self.w_to_t2_slots,
            &mut self.w_to_t1_direct,
            &mut self.w_to_t2,
        ]);
    }

    /// DeepSeek-V3 style auxiliary-loss-free per-block 4-Expert load-balancing bias update.
    /// Each core block `ell in 0..n_core` independently balances its own 4-float slice `[ell*4 .. ell*4+4]`
    /// around 25% (`±2%` deadband, clamped to `[-4.5, 4.5]`) so individual blocks cannot collapse one-hot.
    pub fn update_router_balance_blocks(&mut self, per_blk_util: &[[f32; 4]], step_rate: f32) {
        let mut b = self.router_bal_bias.w.to_vec();
        let n_blk = self.core_blocks.len().min(per_blk_util.len());
        let mut changed = false;
        for (ell, util) in per_blk_util.iter().take(n_blk).enumerate() {
            let base = ell * 4;
            let mut blk_changed = false;
            for k in 0..4 {
                let err = 0.25 - util[k];
                if err.abs() > 0.02 {
                    b[base + k] += step_rate * err;
                    blk_changed = true;
                }
            }
            if blk_changed {
                let mean = 0.25 * (b[base] + b[base + 1] + b[base + 2] + b[base + 3]);
                for k in 0..4 {
                    b[base + k] = (b[base + k] - mean).clamp(-4.0, 4.0);
                }
                changed = true;
            }
        }
        if changed {
            self.router_bal_bias.w = Buf::from_slice(&b);
        }
    }

    fn forward_h_norm(
        &self,
        w_left: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        r_loops: usize,
        keep_tape: bool,
        collect_telemetry: bool,
    ) -> (Buf, Option<Tier3Tape>, TrunkTelemetry) {
        let d2 = self.d2;
        let d3 = self.d3;
        let nm = tb.total_macros;
        let r_active = r_loops.clamp(1, MAX_LOOPS);

        let m_packed = ffi::slot_pack_fwd(
            w_left,
            &tdev.word_to_macro,
            &tdev.word_slot,
            tb.total_words,
            nm,
            MAX_W_PER_MACRO,
            d2,
        );
        let x_macro_raw = backend::linear(
            &m_packed,
            &self.w_clause_pack.w,
            nm,
            MAX_W_PER_MACRO * d2,
            d3,
        );
        let x_macro = backend::rmsnorm(&x_macro_raw, &self.norm_clause.w, nm, d3, 1e-6);

        // Strict Macro Shift: index `M` sees `[z_bos, x_macro[0], ..., x_macro[M - 1]]` (`0.000000e0` leak)
        let x_shifted = shift_right_per_seq(&x_macro, &self.z_bos.w, &tb.seq_macro_offs, d3);
        let (mut h_pad, m_max) = pad_ragged_sequences(&x_shifted, &tb.seq_macro_offs, d3);

        let mut prelude_tapes = if keep_tape {
            Vec::with_capacity(self.prelude.len())
        } else {
            Vec::new()
        };
        for blk in &self.prelude {
            let (nh, tp) = blk.forward(&h_pad, tb.batch_size, m_max, keep_tape);
            h_pad = nh;
            if let Some(t) = tp {
                prelude_tapes.push(t);
            }
        }

        let mut core_step_tapes: Vec<LoopedCoreStepTape> = if keep_tape {
            Vec::with_capacity(r_active * self.core_blocks.len())
        } else {
            Vec::new()
        };
        let mut loop_h_before = if keep_tape {
            Vec::with_capacity(r_active)
        } else {
            Vec::new()
        };
        let mut loop_h_core = if keep_tape {
            Vec::with_capacity(r_active)
        } else {
            Vec::new()
        };

        let track_util = keep_tape || collect_telemetry;
        if track_util {
            ffi::zero_expert_util();
        }

        let mut prev_bank: Option<Buf> = None;
        let mut loop_rel_residuals = Vec::with_capacity(r_active);

        for r in 0..r_active {
            let h_before_buf = clone_buf(&h_pad);
            let h_loop_start = if collect_telemetry {
                Some(h_before_buf.to_vec())
            } else {
                None
            };

            for (ell, blk) in self.core_blocks.iter().enumerate() {
                let prev_ref = if keep_tape {
                    core_step_tapes.last().map(|t| &t.bank_out)
                } else {
                    prev_bank.as_ref()
                };
                let (nh, bank_out, probs4, tp) = blk.forward_step_fast(
                    &h_pad,
                    &self.loop_emb.w,
                    &self.beta_write.w,
                    &self.lambda_loop.w,
                    &self.router_bal_bias.w,
                    prev_ref,
                    tb.batch_size,
                    m_max,
                    r,
                    ell,
                    keep_tape,
                );
                h_pad = nh;
                if !keep_tape {
                    prev_bank = Some(bank_out);
                } else {
                    drop(bank_out);
                }
                if track_util {
                    ffi::accum_expert_probs4(
                        &probs4,
                        &tdev.seq_macro_offs,
                        ell,
                        tb.batch_size,
                        m_max,
                    );
                }
                if let Some(t) = tp {
                    core_step_tapes.push(t);
                }
            }

            // Gated per-loop interpolation on GPU: `h_after = (1 - g_r) * h_before + g_r * h_core`
            let h_core_buf = h_pad;
            h_pad = ffi::gated_lerp_fwd(&h_before_buf, &h_core_buf, &self.alpha_loop.w, r);
            if keep_tape {
                loop_h_before.push(h_before_buf);
                loop_h_core.push(h_core_buf);
            }

            if let Some(h0) = h_loop_start {
                let h1 = h_pad.to_vec();
                let mut diff_sq = 0.0f64;
                let mut base_sq = 0.0f64;
                for b in 0..tb.batch_size {
                    let m_len = (tb.seq_macro_offs[b + 1] - tb.seq_macro_offs[b]) as usize;
                    let start = b * m_max * d3;
                    let end = start + m_len * d3;
                    for i in start..end {
                        let df = (h1[i] - h0[i]) as f64;
                        let bs = h0[i] as f64;
                        diff_sq += df * df;
                        base_sq += bs * bs;
                    }
                }
                let rel = (diff_sq.sqrt() / (base_sq.sqrt() + 1e-6)) as f32;
                loop_rel_residuals.push(rel);
            }
        }

        let mut coda_tapes = if keep_tape {
            Vec::with_capacity(self.coda.len())
        } else {
            Vec::new()
        };
        for blk in &self.coda {
            let (nh, tp) = blk.forward(&h_pad, tb.batch_size, m_max, keep_tape);
            h_pad = nh;
            if let Some(t) = tp {
                coda_tapes.push(t);
            }
        }

        let h_unpad = unpad_ragged_sequences(&h_pad, &tb.seq_macro_offs, m_max, d3);
        let h_norm = backend::rmsnorm(&h_unpad, &self.norm_out.w, nm, d3, 1e-6);

        // When `keep_tape == true`, `model.rs` reads back expert_util AFTER backward completes
        // so forward + backward stays 100% async with zero mid-pass sync!
        let (expert_util, per_blk_expert_util) = if collect_telemetry && !keep_tape {
            ffi::read_expert_util_blocks(self.core_blocks.len())
        } else {
            ([0.25; 4], vec![[0.25; 4]; self.core_blocks.len()])
        };
        let telem = TrunkTelemetry {
            active_loops: r_active,
            expert_util,
            per_blk_expert_util,
            loop_rel_residuals,
        };

        let tape = if keep_tape {
            Some(Tier3Tape {
                m_packed,
                x_macro_raw,
                m_max,
                prelude_tapes,
                core_step_tapes,
                loop_h_before,
                loop_h_core,
                coda_tapes,
                h_unpad,
                h_norm: clone_buf(&h_norm),
            })
        } else {
            None
        };
        (h_norm, tape, telem)
    }

    pub fn forward(
        &self,
        w_left: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        r_loops: usize,
        keep_tape: bool,
        collect_telemetry: bool,
    ) -> (Buf, Option<Tier3Tape>, TrunkTelemetry) {
        let (h_norm, tape, telem) =
            self.forward_h_norm(w_left, tb, tdev, r_loops, keep_tape, collect_telemetry);
        let z_macro_d2 =
            backend::linear(&h_norm, &self.w_to_t2.w, tb.total_macros, self.d3, self.d2);
        (z_macro_d2, tape, telem)
    }

    /// Slot-specific 3-Tier macro readout + 1-Hop Direct Tier-3 -> Tier-1 Highway:
    /// Returns `(z_macro_d2 [nm, d2], z_word_slot_d2 [nw, d2], z_word_t1_direct [nw, d1], tape, telem)`.
    pub fn forward_slotted(
        &self,
        w_left: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        r_loops: usize,
        keep_tape: bool,
        collect_telemetry: bool,
    ) -> (Buf, Buf, Buf, Option<Tier3Tape>, TrunkTelemetry) {
        let (h_norm, tape, telem) =
            self.forward_h_norm(w_left, tb, tdev, r_loops, keep_tape, collect_telemetry);
        let nm = tb.total_macros;
        let nw = tb.total_words;
        let d1 = self.d1;
        let d2 = self.d2;
        let d3 = self.d3;

        let z_macro_d2 = backend::linear(&h_norm, &self.w_to_t2.w, nm, d3, d2);
        let z_slots_d2 =
            backend::linear(&h_norm, &self.w_to_t2_slots.w, nm, d3, MAX_W_PER_MACRO * d2);
        let z_word_slot_d2 = ffi::slot_pack_bwd(
            &z_slots_d2,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            MAX_W_PER_MACRO,
            d2,
        );
        let z_slots_d1 = backend::linear(
            &h_norm,
            &self.w_to_t1_direct.w,
            nm,
            d3,
            MAX_W_PER_MACRO * d1,
        );
        let z_word_t1_direct = ffi::slot_pack_bwd(
            &z_slots_d1,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            MAX_W_PER_MACRO,
            d1,
        );
        (z_macro_d2, z_word_slot_d2, z_word_t1_direct, tape, telem)
    }

    pub fn backward(
        &mut self,
        dz_macro_d2: &Buf,
        tp: &Tier3Tape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        let dh_norm = backend::linear_backward(
            dz_macro_d2,
            &tp.h_norm,
            &self.w_to_t2.w,
            &mut self.w_to_t2.g,
            tb.total_macros,
            self.d3,
            self.d2,
        );
        self.backward_from_h_norm(&dh_norm, tp, tb, tdev)
    }

    pub fn backward_slotted(
        &mut self,
        dz_macro_d2: &Buf,
        dz_word_slot_d2: &Buf,
        dz_word_t1_direct: &Buf,
        tp: &Tier3Tape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        let nm = tb.total_macros;
        let nw = tb.total_words;
        let d1 = self.d1;
        let d2 = self.d2;
        let d3 = self.d3;

        let dh_ctx = backend::linear_backward(
            dz_macro_d2,
            &tp.h_norm,
            &self.w_to_t2.w,
            &mut self.w_to_t2.g,
            nm,
            d3,
            d2,
        );
        let dz_slots_d2 = ffi::slot_pack_fwd(
            dz_word_slot_d2,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            nm,
            MAX_W_PER_MACRO,
            d2,
        );
        let dh_slots_d2 = backend::linear_backward(
            &dz_slots_d2,
            &tp.h_norm,
            &self.w_to_t2_slots.w,
            &mut self.w_to_t2_slots.g,
            nm,
            d3,
            MAX_W_PER_MACRO * d2,
        );
        let dz_slots_d1 = ffi::slot_pack_fwd(
            dz_word_t1_direct,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            nm,
            MAX_W_PER_MACRO,
            d1,
        );
        let dh_slots_d1 = backend::linear_backward(
            &dz_slots_d1,
            &tp.h_norm,
            &self.w_to_t1_direct.w,
            &mut self.w_to_t1_direct.g,
            nm,
            d3,
            MAX_W_PER_MACRO * d1,
        );
        let dh_12 = backend::axpy(&dh_ctx, &dh_slots_d2, 1.0);
        let dh_norm = backend::axpy(&dh_12, &dh_slots_d1, 1.0);
        self.backward_from_h_norm(&dh_norm, tp, tb, tdev)
    }

    fn backward_from_h_norm(
        &mut self,
        dh_norm: &Buf,
        tp: &Tier3Tape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        let d2 = self.d2;
        let d3 = self.d3;
        let nm = tb.total_macros;

        let dh_unpad = backend::rmsnorm_backward(
            &tp.h_unpad,
            &self.norm_out.w,
            dh_norm,
            &mut self.norm_out.g,
            nm,
            d3,
            1e-6,
        );

        let (mut dh_pad, m_max) = pad_ragged_sequences(&dh_unpad, &tb.seq_macro_offs, d3);
        debug_assert_eq!(m_max, tp.m_max);

        for (blk, blk_tp) in self.coda.iter_mut().rev().zip(tp.coda_tapes.iter().rev()) {
            dh_pad = blk.backward(&dh_pad, blk_tp);
        }

        // Reverse across all `r = R_M - 1 .. 0` gated loops and their `n_core` Shared-Bank blocks purely on GPU!
        let mut dbank_carry: Option<Buf> = None;
        let n_core = self.core_blocks.len();
        let r_active = tp.loop_h_before.len();

        for r in (0..r_active).rev() {
            let (dh_bypass, dh_core_in) = ffi::gated_lerp_bwd(
                &dh_pad,
                &tp.loop_h_before[r],
                &tp.loop_h_core[r],
                &self.alpha_loop.w,
                &mut self.alpha_loop.g,
                r,
            );
            dh_pad = dh_core_in;

            for ell in (0..n_core).rev() {
                let s_rev = r * n_core + ell;
                let st = &tp.core_step_tapes[s_rev];
                let prev_bank_ref = if s_rev > 0 {
                    Some(&tp.core_step_tapes[s_rev - 1].bank_out)
                } else {
                    None
                };

                let (dx_prev, dprev_bank) = self.core_blocks[ell].backward_step_fast(
                    &dh_pad,
                    dbank_carry.as_ref(),
                    prev_bank_ref,
                    &self.beta_write.w,
                    &self.lambda_loop.w,
                    &mut self.beta_write.g,
                    &mut self.loop_emb.g,
                    &mut self.lambda_loop.g,
                    st,
                    r,
                    tb.batch_size,
                    tp.m_max,
                );
                dh_pad = dx_prev;
                dbank_carry = dprev_bank;
            }
            dh_pad = backend::axpy(&dh_pad, &dh_bypass, 1.0);
        }

        for (blk, blk_tp) in self
            .prelude
            .iter_mut()
            .rev()
            .zip(tp.prelude_tapes.iter().rev())
        {
            dh_pad = blk.backward(&dh_pad, blk_tp);
        }

        let dx_shifted = unpad_ragged_sequences(&dh_pad, &tb.seq_macro_offs, tp.m_max, d3);
        let dx_macro =
            shift_right_per_seq_bwd(&dx_shifted, &mut self.z_bos.g, &tb.seq_macro_offs, d3);
        let dx_macro_raw = backend::rmsnorm_backward(
            &tp.x_macro_raw,
            &self.norm_clause.w,
            &dx_macro,
            &mut self.norm_clause.g,
            nm,
            d3,
            1e-6,
        );
        let dm_packed = backend::linear_backward(
            &dx_macro_raw,
            &tp.m_packed,
            &self.w_clause_pack.w,
            &mut self.w_clause_pack.g,
            nm,
            MAX_W_PER_MACRO * d2,
            d3,
        );
        ffi::slot_pack_bwd(
            &dm_packed,
            &tdev.word_to_macro,
            &tdev.word_slot,
            tb.total_words,
            MAX_W_PER_MACRO,
            d2,
        )
    }
}

// =============================================================================
// Plan-A Word-Rate (`~4.20 B/word`) Shared-Bank Looped 4-Expert MES-MoE Trunk
// =============================================================================

pub struct WordTrunk {
    pub d_byte: usize,
    pub d3: usize,

    pub w_word_in: G02Param,    // [d3, d_byte]
    pub norm_word_in: G02Param, // [d3]
    pub z_bos: G02Param,        // [d3]

    pub prelude: Vec<SpinSwaBlock>,
    pub core_blocks: Vec<LoopedCoreBlock>,
    pub loop_emb: G02Param,        // [MAX_LOOPS * d3]
    pub beta_write: G02Param,      // [MAX_LOOPS * 4]
    pub lambda_loop: G02Param,     // [MAX_LOOPS]
    pub alpha_loop: G02Param,      // [MAX_LOOPS]
    pub router_bal_bias: G02Param, // [n_core * 4]
    pub coda: Vec<SpinSwaBlock>,

    pub norm_out: G02Param,             // [d3]
    pub w_word_to_byte_slots: G02Param, // [MAX_B_PER_WORD * d_byte, d3]
    pub w_to_byte_ctx: G02Param,        // [d_byte, d3]
}

pub struct LoopedCoreCkpt {
    pub x_in: Buf,
    pub bank_out: Buf,
}

pub struct WordTrunkTape {
    pub x_word_raw: Buf,
    pub w_max: usize,
    pub prelude_tapes: Vec<SpinSwaTape>,
    pub core_step_tapes: Vec<LoopedCoreStepTape>,
    pub core_ckpts: Vec<LoopedCoreCkpt>,
    pub loop_h_before: Vec<Buf>,
    pub loop_h_core: Vec<Buf>,
    pub coda_tapes: Vec<SpinSwaTape>,
    pub h_unpad: Buf,
    pub h_norm: Buf,
}

impl WordTrunk {
    pub fn new(spec: &Galois02Spec, rng: &mut Rng) -> Self {
        let db = spec.d2;
        let d3 = spec.d3;
        let std_db = 1.0 / (db as f32).sqrt();
        let std_d3 = 1.0 / (d3 as f32).sqrt();
        let eff_layers = spec.n_prelude + spec.n_core * spec.default_loops.max(1) + spec.n_coda;
        let dscale = 1.0 / ((2 * eff_layers.max(1)) as f32).sqrt();

        let mut prelude = Vec::with_capacity(spec.n_prelude);
        for _ in 0..spec.n_prelude {
            prelude.push(SpinSwaBlock::new(
                d3,
                spec.h3,
                spec.ffn3_outer,
                spec.swa_t3,
                spec.rope_base,
                dscale,
                rng,
            ));
        }
        let mut core_blocks = Vec::with_capacity(spec.n_core);
        for _ in 0..spec.n_core {
            core_blocks.push(LoopedCoreBlock::new(spec, dscale, rng));
        }
        let mut coda = Vec::with_capacity(spec.n_coda);
        for _ in 0..spec.n_coda {
            coda.push(SpinSwaBlock::new(
                d3,
                spec.h3,
                spec.ffn3_outer,
                spec.swa_t3,
                spec.rope_base,
                dscale,
                rng,
            ));
        }

        let mut bw_init = vec![0.0f32; MAX_LOOPS * 4];
        for r in 0..MAX_LOOPS {
            bw_init[r * 4] = if r == 0 { 0.4 } else { 0.0 };
            bw_init[r * 4 + 1] = 0.25;
            bw_init[r * 4 + 2] = if r >= 1 { 0.5 } else { 0.1 };
            bw_init[r * 4 + 3] = if r >= 1 { 0.4 } else { 0.1 };
        }
        let beta_write = G02Param {
            w: Buf::from_slice(&bw_init),
            g: Buf::zeros(MAX_LOOPS * 4),
            m: Buf::zeros(MAX_LOOPS * 4),
            v: Buf::zeros(MAX_LOOPS * 4),
            rows: MAX_LOOPS,
            cols: 4,
            use_rc_muon: false,
            wd_mult: 0.0,
            muon_chunks: 1,
        };

        let alpha_init = [1.30f32, 0.35, 0.20, -1.50, -1.80, -2.00];
        let alpha_loop = G02Param {
            w: Buf::from_slice(&alpha_init),
            g: Buf::zeros(MAX_LOOPS),
            m: Buf::zeros(MAX_LOOPS),
            v: Buf::zeros(MAX_LOOPS),
            rows: 1,
            cols: MAX_LOOPS,
            use_rc_muon: false,
            wd_mult: 0.0,
            muon_chunks: 1,
        };

        let mut w_word_to_byte_slots =
            G02Param::embed_or_head(MAX_B_PER_WORD * db, d3, std_d3, rng);
        w_word_to_byte_slots.wd_mult = 1.0;

        Self {
            d_byte: db,
            d3,
            w_word_in: G02Param::matrix(d3, db, std_db, rng),
            norm_word_in: G02Param::vector_fill(d3, 1.0),
            z_bos: G02Param::vector_normal(d3, std_d3, rng),
            prelude,
            core_blocks,
            loop_emb: G02Param::vector_normal(MAX_LOOPS * d3, 0.25 * std_d3, rng),
            beta_write,
            lambda_loop: G02Param::vector_fill(MAX_LOOPS, 0.65),
            alpha_loop,
            router_bal_bias: G02Param::vector_fill(spec.n_core.max(1) * 4, 0.0),
            coda,
            norm_out: G02Param::vector_fill(d3, 1.0),
            w_word_to_byte_slots,
            w_to_byte_ctx: G02Param::matrix(db, d3, std_d3, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([&self.w_word_in, &self.norm_word_in, &self.z_bos]);
        for blk in &self.prelude {
            blk.collect_params(out);
        }
        for blk in &self.core_blocks {
            blk.collect_params(out);
        }
        out.extend([
            &self.loop_emb,
            &self.beta_write,
            &self.lambda_loop,
            &self.alpha_loop,
            &self.router_bal_bias,
        ]);
        for blk in &self.coda {
            blk.collect_params(out);
        }
        out.extend([
            &self.norm_out,
            &self.w_word_to_byte_slots,
            &self.w_to_byte_ctx,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([&mut self.w_word_in, &mut self.norm_word_in, &mut self.z_bos]);
        for blk in &mut self.prelude {
            blk.collect_params_mut(out);
        }
        for blk in &mut self.core_blocks {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.loop_emb,
            &mut self.beta_write,
            &mut self.lambda_loop,
            &mut self.alpha_loop,
            &mut self.router_bal_bias,
        ]);
        for blk in &mut self.coda {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.norm_out,
            &mut self.w_word_to_byte_slots,
            &mut self.w_to_byte_ctx,
        ]);
    }

    pub fn update_router_balance_blocks(&mut self, per_blk_util: &[[f32; 4]], step_rate: f32) {
        let mut b = self.router_bal_bias.w.to_vec();
        let n_blk = self.core_blocks.len().min(per_blk_util.len());
        let mut changed = false;
        for (ell, util) in per_blk_util.iter().take(n_blk).enumerate() {
            let base = ell * 4;
            let mut blk_changed = false;
            for k in 0..4 {
                let err = 0.25 - util[k];
                if err.abs() > 0.02 {
                    b[base + k] += step_rate * err;
                    blk_changed = true;
                }
            }
            if blk_changed {
                let mean = 0.25 * (b[base] + b[base + 1] + b[base + 2] + b[base + 3]);
                for k in 0..4 {
                    b[base + k] = (b[base + k] - mean).clamp(-4.0, 4.0);
                }
                changed = true;
            }
        }
        if changed {
            self.router_bal_bias.w = Buf::from_slice(&b);
        }
    }

    /// Replaces dense `ReLU²` core FFNs with Fine-Grained Aux-Loss-Free `1 Shared + n_routed Top-2` Coarse-MoE FFNs.
    pub fn enable_coarse_topk_moe(
        &mut self,
        n_routed: usize,
        f_shared: usize,
        f_exp: usize,
        router_std_scale: f32,
        seed: u64,
    ) {
        let mut rng = Rng::new(seed ^ 0xA0E2_1415_2026_1220);
        for blk in &mut self.core_blocks {
            blk.enable_topk_moe(n_routed, f_shared, f_exp, router_std_scale, &mut rng);
        }
        ffi::moe_clear_cache();
        ffi::moe_zero_load();
    }

    /// Reads current accumulated routed expert load fractions (`[n_core][n_routed]`, sum = 2.0 per block)
    /// without mutating biases or zeroing the device load buffer.
    pub fn peek_topk_moe_load(&self) -> Option<Vec<Vec<f32>>> {
        let n_blk = self.core_blocks.len();
        let n_exp = self
            .core_blocks
            .first()
            .and_then(|b| b.topk_moe_ffn.as_ref().map(|m| m.n_routed))?;
        Some(ffi::moe_read_load(n_blk, n_exp))
    }

    /// Aux-Loss-Free DeepSeek-V3 / Noesis v2 bias update (`target = 2.0 / n_routed` per expert, zero loss distortion).
    /// Returns `(min_load_frac, max_load_frac)` across all blocks & experts.
    pub fn update_topk_moe_balance(&mut self, gamma_bias: f32) -> (f32, f32) {
        let n_blk = self.core_blocks.len();
        let Some(n_exp) = self
            .core_blocks
            .first()
            .and_then(|b| b.topk_moe_ffn.as_ref().map(|m| m.n_routed))
        else {
            return (0.0, 0.0);
        };
        let loads = ffi::moe_read_load(n_blk, n_exp);
        self.update_topk_moe_balance_from_loads(&loads, gamma_bias)
    }

    pub fn update_topk_moe_balance_from_loads(
        &mut self,
        loads: &[Vec<f32>],
        gamma_bias: f32,
    ) -> (f32, f32) {
        let Some(n_exp) = self
            .core_blocks
            .first()
            .and_then(|b| b.topk_moe_ffn.as_ref().map(|m| m.n_routed))
        else {
            return (0.0, 0.0);
        };
        let target = 2.0f32 / (n_exp as f32);
        let mut min_f = 1.0f32;
        let mut max_f = 0.0f32;
        for (ell, blk) in self.core_blocks.iter_mut().enumerate() {
            if let Some(ref mut moe) = blk.topk_moe_ffn {
                let mut b = moe.router_bias.to_vec();
                let mut changed = false;
                for e in 0..n_exp {
                    let f = loads[ell][e];
                    min_f = min_f.min(f);
                    max_f = max_f.max(f);
                    let err = target - f;
                    if err.abs() > 0.004 {
                        let prop = (err / target.max(1e-4)).clamp(-1.5, 1.5);
                        b[e] += gamma_bias * (0.30 * err.signum() + 0.70 * prop);
                        changed = true;
                    }
                }
                if changed {
                    let mean: f32 = b.iter().sum::<f32>() / (n_exp as f32);
                    for v in &mut b {
                        *v = (*v - mean).clamp(-1.0, 1.0);
                    }
                    moe.router_bias = Buf::from_slice(&b);
                }
            }
        }
        (min_f, max_f)
    }

    /// Runs the Word-Rate (`~4.20 B/word`) Shared-Bank Looped 4-Expert MES-MoE Trunk and returns
    /// `(z_word_d2 [nw, d_byte], z_byte_slot_d2 [nb, d_byte], Option<WordTrunkTape>, TrunkTelemetry)`.
    pub fn forward(
        &self,
        w_left: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        r_loops: usize,
        keep_tape: bool,
        collect_telemetry: bool,
    ) -> (Buf, Buf, Option<WordTrunkTape>, TrunkTelemetry) {
        let db = self.d_byte;
        let d3 = self.d3;
        let nw = tb.total_words;
        let nb = tb.total_bytes;
        let r_active = r_loops.clamp(1, MAX_LOOPS);

        let x_word_raw = backend::linear(w_left, &self.w_word_in.w, nw, db, d3);
        let x_word = backend::rmsnorm(&x_word_raw, &self.norm_word_in.w, nw, d3, 1e-6);

        // Strict Word Shift (`W' = W - 1 < W`): word `W` sees `[z_bos, x_word[0], ..., x_word[W - 1]]` (`0.00e0` leak)
        let x_shifted = shift_right_per_seq(&x_word, &self.z_bos.w, &tb.seq_word_offs, d3);
        let (mut h_pad, w_max) = pad_ragged_sequences(&x_shifted, &tb.seq_word_offs, d3);

        let mut prelude_tapes = if keep_tape {
            Vec::with_capacity(self.prelude.len())
        } else {
            Vec::new()
        };
        for blk in &self.prelude {
            let (nh, tp) = blk.forward(&h_pad, tb.batch_size, w_max, keep_tape);
            h_pad = nh;
            if let Some(t) = tp {
                prelude_tapes.push(t);
            }
        }

        let use_core_ckpt = keep_tape && (d3 >= 512 || r_active * self.core_blocks.len() > 12);
        let mut core_step_tapes: Vec<LoopedCoreStepTape> = if keep_tape && !use_core_ckpt {
            Vec::with_capacity(r_active * self.core_blocks.len())
        } else {
            Vec::new()
        };
        let mut core_ckpts: Vec<LoopedCoreCkpt> = if use_core_ckpt {
            Vec::with_capacity(r_active * self.core_blocks.len())
        } else {
            Vec::new()
        };
        let mut loop_h_before = if keep_tape {
            Vec::with_capacity(r_active)
        } else {
            Vec::new()
        };
        let mut loop_h_core = if keep_tape {
            Vec::with_capacity(r_active)
        } else {
            Vec::new()
        };

        let track_util = keep_tape || collect_telemetry;
        if track_util {
            ffi::zero_expert_util();
        }

        let mut prev_bank: Option<Buf> = None;
        let mut loop_rel_residuals = Vec::with_capacity(r_active);

        for r in 0..r_active {
            let h_before_buf = clone_buf(&h_pad);
            let h_loop_start = if collect_telemetry {
                Some(h_before_buf.to_vec())
            } else {
                None
            };

            let n_core = self.core_blocks.len();
            for (ell, blk) in self.core_blocks.iter().enumerate() {
                if use_core_ckpt {
                    let x_step_in = clone_buf(&h_pad);
                    let prev_ref = core_ckpts.last().map(|c| &c.bank_out);
                    let (nh, bank_opt, probs4, _) = blk.forward_step_owned_ragged(
                        &h_pad,
                        &self.loop_emb.w,
                        &self.beta_write.w,
                        &self.lambda_loop.w,
                        &self.router_bal_bias.w,
                        prev_ref,
                        Some((&tdev.seq_word_offs, nw)),
                        tb.batch_size,
                        w_max,
                        r,
                        ell,
                        false,
                        true,
                    );
                    h_pad = nh;
                    if track_util {
                        ffi::accum_expert_probs4(
                            &probs4,
                            &tdev.seq_word_offs,
                            ell,
                            tb.batch_size,
                            w_max,
                        );
                    }
                    core_ckpts.push(LoopedCoreCkpt {
                        x_in: x_step_in,
                        bank_out: bank_opt.expect("ckpt bank_out"),
                    });
                } else {
                    let prev_ref = if keep_tape {
                        core_step_tapes.last().map(|t| &t.bank_out)
                    } else {
                        prev_bank.as_ref()
                    };
                    let need_eval_bank = (r + 1 < r_active) || (ell + 1 < n_core);
                    let (nh, bank_opt, probs4, tp) = blk.forward_step_owned_ragged(
                        &h_pad,
                        &self.loop_emb.w,
                        &self.beta_write.w,
                        &self.lambda_loop.w,
                        &self.router_bal_bias.w,
                        prev_ref,
                        Some((&tdev.seq_word_offs, nw)),
                        tb.batch_size,
                        w_max,
                        r,
                        ell,
                        keep_tape,
                        need_eval_bank,
                    );
                    h_pad = nh;
                    if !keep_tape {
                        prev_bank = bank_opt;
                    }
                    if let Some(t) = tp {
                        if track_util {
                            ffi::accum_expert_probs4(
                                &t.probs4,
                                &tdev.seq_word_offs,
                                ell,
                                tb.batch_size,
                                w_max,
                            );
                        }
                        core_step_tapes.push(t);
                    } else if track_util {
                        ffi::accum_expert_probs4(
                            &probs4,
                            &tdev.seq_word_offs,
                            ell,
                            tb.batch_size,
                            w_max,
                        );
                    }
                }
            }

            let h_core_buf = h_pad;
            h_pad = ffi::gated_lerp_fwd(&h_before_buf, &h_core_buf, &self.alpha_loop.w, r);
            if keep_tape {
                loop_h_before.push(h_before_buf);
                loop_h_core.push(h_core_buf);
            }

            if let Some(h0) = h_loop_start {
                let h1 = h_pad.to_vec();
                let mut diff_sq = 0.0f64;
                let mut base_sq = 0.0f64;
                for b in 0..tb.batch_size {
                    let w_len = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                    let start = b * w_max * d3;
                    let end = start + w_len * d3;
                    for i in start..end {
                        let df = (h1[i] - h0[i]) as f64;
                        let bs = h0[i] as f64;
                        diff_sq += df * df;
                        base_sq += bs * bs;
                    }
                }
                let rel = (diff_sq.sqrt() / (base_sq.sqrt() + 1e-6)) as f32;
                loop_rel_residuals.push(rel);
            }
        }

        let mut coda_tapes = if keep_tape {
            Vec::with_capacity(self.coda.len())
        } else {
            Vec::new()
        };
        for blk in &self.coda {
            let (nh, tp) = blk.forward(&h_pad, tb.batch_size, w_max, keep_tape);
            h_pad = nh;
            if let Some(t) = tp {
                coda_tapes.push(t);
            }
        }

        let h_unpad = unpad_ragged_sequences(&h_pad, &tb.seq_word_offs, w_max, d3);
        let h_norm = backend::rmsnorm(&h_unpad, &self.norm_out.w, nw, d3, 1e-6);

        let (z_word_d2, z_byte_slots_packed) = if backend::is_fast_gemm() && nw > 0 && (d3 % 8 == 0)
        {
            let nw_cap = if nw >= 256 { (nw + 4095) & !4095 } else { nw };
            let mut zw = Buf::uninit(nw * db);
            let mut zs = Buf::uninit(nw_cap * MAX_B_PER_WORD * db);
            backend::multi_linear_fwd_bf16(
                &h_norm,
                &[
                    (&self.w_to_byte_ctx.w, db),
                    (&self.w_word_to_byte_slots.w, MAX_B_PER_WORD * db),
                ],
                &mut [(&mut zw, db), (&mut zs, MAX_B_PER_WORD * db)],
                nw,
                d3,
            );
            (zw, zs)
        } else {
            let zw = backend::linear(&h_norm, &self.w_to_byte_ctx.w, nw, d3, db);
            let zs = backend::linear(
                &h_norm,
                &self.w_word_to_byte_slots.w,
                nw,
                d3,
                MAX_B_PER_WORD * db,
            );
            (zw, zs)
        };
        let z_byte_slot_d2 = ffi::slot_pack_bwd(
            &z_byte_slots_packed,
            &tdev.byte_to_word,
            &tdev.byte_word_slot,
            nb,
            MAX_B_PER_WORD,
            db,
        );

        let (expert_util, per_blk_expert_util) = if collect_telemetry && !keep_tape {
            ffi::read_expert_util_blocks(self.core_blocks.len())
        } else {
            ([0.25; 4], vec![[0.25; 4]; self.core_blocks.len()])
        };
        let telem = TrunkTelemetry {
            active_loops: r_active,
            expert_util,
            per_blk_expert_util,
            loop_rel_residuals,
        };

        let tape = if keep_tape {
            Some(WordTrunkTape {
                x_word_raw,
                w_max,
                prelude_tapes,
                core_step_tapes,
                core_ckpts,
                loop_h_before,
                loop_h_core,
                coda_tapes,
                h_unpad,
                h_norm,
            })
        } else {
            None
        };
        (z_word_d2, z_byte_slot_d2, tape, telem)
    }

    pub fn backward(
        &mut self,
        dz_word_d2: &Buf,
        dz_byte_slot_d2: &Buf,
        w_left: &Buf,
        tp: &mut WordTrunkTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        let db = self.d_byte;
        let d3 = self.d3;
        let nw = tb.total_words;
        let nb = tb.total_bytes;

        let dz_slots_packed = ffi::slot_pack_fwd(
            dz_byte_slot_d2,
            &tdev.byte_to_word,
            &tdev.byte_word_slot,
            nb,
            nw,
            MAX_B_PER_WORD,
            db,
        );
        let dh_norm = if backend::is_fast_gemm() && nw > 0 && (d3 % 8 == 0) {
            let mut dhn = Buf::uninit(nw * d3);
            backend::multi_linear_bwd_bf16(
                &tp.h_norm,
                &mut [
                    (&self.w_to_byte_ctx.w, &mut self.w_to_byte_ctx.g, db),
                    (
                        &self.w_word_to_byte_slots.w,
                        &mut self.w_word_to_byte_slots.g,
                        MAX_B_PER_WORD * db,
                    ),
                ],
                &[(dz_word_d2, db), (&dz_slots_packed, MAX_B_PER_WORD * db)],
                &mut dhn,
                0.0,
                nw,
                d3,
            );
            dhn
        } else {
            let dh_ctx = backend::linear_backward(
                dz_word_d2,
                &tp.h_norm,
                &self.w_to_byte_ctx.w,
                &mut self.w_to_byte_ctx.g,
                nw,
                d3,
                db,
            );
            let dh_slots = backend::linear_backward(
                &dz_slots_packed,
                &tp.h_norm,
                &self.w_word_to_byte_slots.w,
                &mut self.w_word_to_byte_slots.g,
                nw,
                d3,
                MAX_B_PER_WORD * db,
            );
            backend::axpy(&dh_ctx, &dh_slots, 1.0)
        };

        let dh_unpad = backend::rmsnorm_backward(
            &tp.h_unpad,
            &self.norm_out.w,
            &dh_norm,
            &mut self.norm_out.g,
            nw,
            d3,
            1e-6,
        );
        let (mut dh_pad, w_max) = pad_ragged_sequences(&dh_unpad, &tb.seq_word_offs, d3);
        debug_assert_eq!(w_max, tp.w_max);

        for blk in self.coda.iter_mut().rev() {
            let blk_tp = tp.coda_tapes.pop().expect("coda tape");
            dh_pad = blk.backward(&dh_pad, &blk_tp);
        }

        let mut dbank_carry: Option<Buf> = None;
        let n_core = self.core_blocks.len();
        let r_active = tp.loop_h_before.len();

        for r in (0..r_active).rev() {
            let h_before_r = tp.loop_h_before.pop().expect("loop_h_before");
            let h_core_r = tp.loop_h_core.pop().expect("loop_h_core");
            let (dh_bypass, dh_core_in) = ffi::gated_lerp_bwd(
                &dh_pad,
                &h_before_r,
                &h_core_r,
                &self.alpha_loop.w,
                &mut self.alpha_loop.g,
                r,
            );
            drop(h_before_r);
            drop(h_core_r);
            dh_pad = dh_core_in;

            for ell in (0..n_core).rev() {
                let (dx_prev, dprev_bank) = if !tp.core_ckpts.is_empty() {
                    let ck = tp.core_ckpts.pop().expect("core_ckpt");
                    let prev_bank_ref = tp.core_ckpts.last().map(|p| &p.bank_out);
                    let st = self.core_blocks[ell].recompute_step_tape_with_saved_bank(
                        &ck.x_in,
                        &self.loop_emb.w,
                        &self.beta_write.w,
                        &self.lambda_loop.w,
                        &self.router_bal_bias.w,
                        prev_bank_ref,
                        ck.bank_out,
                        Some((&tdev.seq_word_offs, nw)),
                        tb.batch_size,
                        tp.w_max,
                        r,
                        ell,
                    );
                    drop(ck.x_in);
                    let res = self.core_blocks[ell].backward_step_fast_ragged(
                        &dh_pad,
                        dbank_carry.as_ref(),
                        prev_bank_ref,
                        &self.loop_emb.w,
                        &self.beta_write.w,
                        &self.lambda_loop.w,
                        Some((&tdev.seq_word_offs, nw)),
                        &mut self.beta_write.g,
                        &mut self.loop_emb.g,
                        &mut self.lambda_loop.g,
                        &st,
                        r,
                        tb.batch_size,
                        tp.w_max,
                    );
                    drop(st);
                    res
                } else {
                    let st = tp.core_step_tapes.pop().expect("core_step_tape");
                    let prev_bank_ref = tp.core_step_tapes.last().map(|p| &p.bank_out);
                    let res = self.core_blocks[ell].backward_step_fast_ragged(
                        &dh_pad,
                        dbank_carry.as_ref(),
                        prev_bank_ref,
                        &self.loop_emb.w,
                        &self.beta_write.w,
                        &self.lambda_loop.w,
                        Some((&tdev.seq_word_offs, nw)),
                        &mut self.beta_write.g,
                        &mut self.loop_emb.g,
                        &mut self.lambda_loop.g,
                        &st,
                        r,
                        tb.batch_size,
                        tp.w_max,
                    );
                    drop(st);
                    res
                };
                dh_pad = dx_prev;
                dbank_carry = dprev_bank;
            }
            dh_pad = backend::axpy(&dh_pad, &dh_bypass, 1.0);
        }

        for blk in self.prelude.iter_mut().rev() {
            let blk_tp = tp.prelude_tapes.pop().expect("prelude tape");
            dh_pad = blk.backward(&dh_pad, &blk_tp);
        }

        let dx_shifted = unpad_ragged_sequences(&dh_pad, &tb.seq_word_offs, tp.w_max, d3);
        let dx_word =
            shift_right_per_seq_bwd(&dx_shifted, &mut self.z_bos.g, &tb.seq_word_offs, d3);
        let dx_word_raw = backend::rmsnorm_backward(
            &tp.x_word_raw,
            &self.norm_word_in.w,
            &dx_word,
            &mut self.norm_word_in.g,
            nw,
            d3,
            1e-6,
        );
        backend::linear_backward(
            &dx_word_raw,
            w_left,
            &self.w_word_in.w,
            &mut self.w_word_in.g,
            nw,
            db,
            d3,
        )
    }
}
