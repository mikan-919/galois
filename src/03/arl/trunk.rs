//! ARL (`Adaptive Reasoning Loop`) Dual-Register Write-on-Ready WordTrunk:
//!   - **Working Thought `z^(r)` vs. Committed Readout `y^(r)`** (`Write-on-Ready`):
//!     Decouples multi-hop latent exploration (`z^(r)`, free to detour non-monotonically across
//!     `Spin(4) VO-RoPE` + `4-Expert 2D-Lattice Shared-Bank MoE`) from the output-manifold buffer
//!     `y^(r) = (1 - c^(r)) y^(r-1) + c^(r) \psi(z^(r))`.
//!   - **Reducible-Loss (`\Delta^\star_r`) Calibrated Router + Loss-Free Occupancy Controller**:
//!     Predicts realizable future BPB drop `\hat{\Delta}_r \approx max(0, \ell_r - min_{k>r} \ell_k)`
//!     from detached `(z^(r-1), z^(r-1) - y^(r-1))` with zero task-loss tug-of-war and `0.000000e0` causal leak.
//!   - **Physical Active-Row GPU Compaction**:
//!     Gathers only surviving tokens `S^(r)_i > 0` for the heavy `ReLU^2 FFN` (`>61%` of core FLOPs)
//!     and `Bridge \psi` projections, and short-circuits entire loops in `O(1)` when `n_act == 0`.

use crate::backend::{self, Buf, SpinRopeTape};
use crate::model::Rng;

use super::super::galois_02::blocks::{
    clone_buf, pad_ragged_sequences, shift_right_per_seq, shift_right_per_seq_bwd,
    unpad_ragged_sequences, SpinSwaBlock, SpinSwaTape,
};
use super::super::galois_02::cutter::TreeBatch;
use super::super::galois_02::ffi::{self as g02_ffi, G02RawDev, TreeBatchDev};
use super::super::galois_02::spec::{G02Param, Galois02Spec, MAX_B_PER_WORD, MAX_LOOPS};
use super::super::galois_02::tier3_trunk::LoopedCoreBlock;
use super::ffi as arl_ffi;

#[derive(Clone, Debug)]
pub enum ArlExecPolicy {
    /// Standard single-register loop (`y_r == z_r`), used for `C0: Fixed-R` & `C1: Uniform-EE` controls.
    SingleRegister { r_loops: usize },
    /// Dual-register Write-on-Ready (`z_r`, `y_r`) with all valid words active (`S^(r) == 1`).
    DualUnthrottled {
        r_loops: usize,
        use_compaction: bool,
    },
    /// Dual-register adaptive budget routing (`delta_hat + budget_bias[r] > tau_target`) with GPU FFN/Bridge compaction.
    DualAdaptiveBudget { r_max: usize, tau_target: f32 },
    /// Calibrated test-time threshold halting (`delta_hat > tau_bpb`, `0` budget bias offset) with GPU compaction.
    DualThresholdInfer { r_max: usize, tau_bpb: f32 },
    /// Explicit per-loop survival masks (used for exact finite-difference gradcheck & controlled ablations).
    DualFixedSurvival {
        r_max: usize,
        surv_per_loop: Vec<Vec<f32>>,
        use_compaction: bool,
    },
}

#[derive(Clone, Debug, Default)]
pub struct ArlTelemetry {
    pub r_executed: usize,
    pub mean_loops_per_word: f32,
    pub active_ffn_frac: f32,
    pub depth_occupancy: Vec<f32>,
    pub mean_commit_gate: Vec<f32>,
    pub mean_delta_hat: Vec<f32>,
    pub z_rel_residuals: Vec<f32>,
    pub y_rel_residuals: Vec<f32>,
    pub z_y_divergence: Vec<f32>,
    pub expert_util: [f32; 4],
    pub per_blk_expert_util: Vec<[f32; 4]>,
    pub per_word_loops: Vec<f32>,
}

pub struct CompactCoreStepTape {
    pub loop_idx: usize,
    pub block_idx: usize,
    pub x_in: Buf,
    pub h1: Buf,
    pub h_routed_in: Buf,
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
    pub q_mem: Buf,
    pub k_mem: Buf,
    pub v_mem: Buf,
    pub router_raw: Buf,
    pub write_raw: Buf,
    pub y_mem: Buf,
    pub probs4: Buf,
    pub bank_out: Buf,
    pub x_mid_ffn_in: Buf, // `[rows, dim]` if dense, or `[n_act, dim]` if compacted
    pub h2_ffn_in: Buf,    // `[rows, dim]` if dense, or `[n_act, dim]` if compacted
    pub u_pre: Buf,
    pub u_act: Buf,
    pub ffn_bf16: bool,
    pub n_ffn_rows: usize,
    pub compacted: bool,
}

pub struct BridgeStepTape {
    pub z_in_act: Buf, // `[n_rows, d3]`
    pub h_pre: Buf,    // `[n_rows, r_bridge]`
    pub h_act: Buf,    // `[n_rows, r_bridge]`
    pub n_rows: usize,
    pub compacted: bool,
}

pub struct DualLoopStepTape {
    pub skipped: bool,
    pub n_act: usize,
    pub act_idx_dev: Option<G02RawDev>,
    pub surv_buf: Buf,
    pub z_prev: Buf,
    pub y_prev: Buf,
    pub z_core: Buf,
    pub z_new: Buf,
    pub p_buf: Buf,
    pub c_tilde: Buf,
    pub bridge_tape: Option<BridgeStepTape>,
    pub core_tapes: Vec<CompactCoreStepTape>,
    pub router_q: Option<Buf>,
    pub router_delta_hat: Option<Buf>,
}

pub struct SingleLoopStepTape {
    pub z_prev: Buf,
    pub z_core: Buf,
    pub core_tapes: Vec<CompactCoreStepTape>,
}

pub enum ArlLoopTapes {
    Single(Vec<SingleLoopStepTape>),
    Dual(Vec<DualLoopStepTape>),
}

pub struct ArlTrunkTape {
    pub x_word_raw: Buf,
    pub w_max: usize,
    pub d_seq_word_offs: G02RawDev,
    pub prelude_tapes: Vec<SpinSwaTape>,
    pub loop_tapes: ArlLoopTapes,
}

pub struct ReadoutProjTape {
    pub w_max: usize,
    pub coda_tapes: Vec<SpinSwaTape>,
    pub h_unpad: Buf,
    pub h_norm: Buf,
}

pub struct ArlWordTrunk {
    pub d_byte: usize,
    pub d3: usize,
    pub r_bridge: usize,

    // Exact Galois-02 v5 Plan-A WordTrunk backbone (identical initialization order & parameter shapes!)
    pub w_word_in: G02Param,
    pub norm_word_in: G02Param,
    pub z_bos: G02Param,
    pub prelude: Vec<SpinSwaBlock>,
    pub core_blocks: Vec<LoopedCoreBlock>,
    pub loop_emb: G02Param,
    pub beta_write: G02Param,
    pub lambda_loop: G02Param,
    pub alpha_loop: G02Param,
    pub router_bal_bias: G02Param,
    pub coda: Vec<SpinSwaBlock>,
    pub norm_out: G02Param,
    pub w_word_to_byte_slots: G02Param,
    pub w_to_byte_ctx: G02Param,

    // ARL Write-on-Ready Bridge `\psi(z) = z + U_2 SiLU(U_1 z)`
    pub w_bridge_down: G02Param, // [r_bridge, d3]
    pub w_bridge_up: G02Param,   // [d3, r_bridge]

    // ARL Token-Wise Commit Head `c^(r) = surv * sigmoid(inv_sqrt_d * (w_p . p + w_d . (p - y_prev)) + b_c)`
    pub w_commit_p: G02Param,     // [MAX_LOOPS, d3]
    pub w_commit_delta: G02Param, // [MAX_LOOPS, d3]
    pub b_commit: G02Param,       // [MAX_LOOPS]

    // ARL Reducible-Loss (`\Delta^\star_r`) Router Head (`stop_grad` from trunk)
    pub w_route_z: G02Param,       // [MAX_LOOPS, d3]
    pub w_route_gap: G02Param,     // [MAX_LOOPS, d3]
    pub scale_route_gap: G02Param, // [MAX_LOOPS]
    pub bias_route: G02Param,      // [MAX_LOOPS]

    // Loss-free depth occupancy controller biases (`r = 0..MAX_LOOPS`, updated outside optimizer)
    pub budget_bias: [f32; MAX_LOOPS],
    pub target_occupancy: [f32; MAX_LOOPS],
    pub force_fp32: bool,
}

impl ArlWordTrunk {
    pub fn new(spec: &Galois02Spec, rng: &mut Rng) -> Self {
        let db = spec.d2;
        let d3 = spec.d3;
        let r_bridge = (d3 / 8).clamp(8, 64);
        let std_db = 1.0 / (db as f32).sqrt();
        let std_d3 = 1.0 / (d3 as f32).sqrt();
        let std_br = 1.0 / (r_bridge as f32).sqrt();
        let eff_layers = spec.n_prelude + spec.n_core * spec.default_loops.max(1) + spec.n_coda;
        let dscale = 1.0 / ((2 * eff_layers.max(1)) as f32).sqrt();

        // 1. Backbone initialized in exact `WordTrunk::new` RNG sequence for apples-to-apples seeding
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

        let alpha_init = [1.30f32, 0.35, 0.20, 0.10, 0.0, -0.20];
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

        let w_word_in = G02Param::matrix(d3, db, std_db, rng);
        let norm_word_in = G02Param::vector_fill(d3, 1.0);
        let z_bos = G02Param::vector_normal(d3, std_d3, rng);
        let loop_emb = G02Param::vector_normal(MAX_LOOPS * d3, 0.25 * std_d3, rng);
        let lambda_loop = G02Param::vector_fill(MAX_LOOPS, 0.65);
        let router_bal_bias = G02Param::vector_fill(spec.n_core.max(1) * 4, 0.0);
        let norm_out = G02Param::vector_fill(d3, 1.0);
        let w_to_byte_ctx = G02Param::matrix(db, d3, std_d3, rng);

        // 2. ARL Dual-State Bridge, Commit Gate & Reducible-Loss Router
        let w_bridge_down = G02Param::matrix(r_bridge, d3, std_d3, rng);
        // Near-identity warm start on U_2 so \psi(z) starts close to z while carrying non-zero gradients
        let w_bridge_up = G02Param::matrix(d3, r_bridge, 0.08 * std_br, rng);

        let mut w_commit_p = G02Param::embed_or_head(MAX_LOOPS, d3, 0.25 * std_d3, rng);
        w_commit_p.wd_mult = 0.2;
        let mut w_commit_delta = G02Param::embed_or_head(MAX_LOOPS, d3, 0.25 * std_d3, rng);
        w_commit_delta.wd_mult = 0.2;
        // Additive Write-on-Ready commit biases (`y_new = y_prev + surv * sigmoid(v) * (dz_step + adapter(z_new))`):
        // Loops 0..2 start open (~90%..77%, matching Galois-02 v5 bandwidth) while able to close to ~0% on detours;
        // Loops 3..5 start conservative (~23%..10%) so deeper loops refine unresolved words without overshooting R3!
        let b_commit_init = [2.20f32, 1.60, 1.20, -1.20, -1.80, -2.20];
        let b_commit = G02Param {
            w: Buf::from_slice(&b_commit_init),
            g: Buf::zeros(MAX_LOOPS),
            m: Buf::zeros(MAX_LOOPS),
            v: Buf::zeros(MAX_LOOPS),
            rows: 1,
            cols: MAX_LOOPS,
            use_rc_muon: false,
            wd_mult: 0.0,
            muon_chunks: 1,
        };

        let mut w_route_z = G02Param::embed_or_head(MAX_LOOPS, d3, 0.20 * std_d3, rng);
        w_route_z.wd_mult = 0.2;
        let mut w_route_gap = G02Param::embed_or_head(MAX_LOOPS, d3, 0.25 * std_d3, rng);
        w_route_gap.wd_mult = 0.2;
        let scale_route_gap = G02Param::vector_fill(MAX_LOOPS, 0.35);
        let bias_route_init = [0.08f32, 0.04, -0.02, -0.08, -0.14, -0.20];
        let bias_route = G02Param {
            w: Buf::from_slice(&bias_route_init),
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
            d_byte: db,
            d3,
            r_bridge,
            w_word_in,
            norm_word_in,
            z_bos,
            prelude,
            core_blocks,
            loop_emb,
            beta_write,
            lambda_loop,
            alpha_loop,
            router_bal_bias,
            coda,
            norm_out,
            w_word_to_byte_slots,
            w_to_byte_ctx,
            w_bridge_down,
            w_bridge_up,
            w_commit_p,
            w_commit_delta,
            b_commit,
            w_route_z,
            w_route_gap,
            scale_route_gap,
            bias_route,
            budget_bias: [0.0; MAX_LOOPS],
            // Default training survival curve across R=1..4: 100% -> 75% -> 50% -> 25% (2.50 avg loops < 3.0!)
            target_occupancy: [1.00, 0.75, 0.50, 0.25, 0.15, 0.10],
            force_fp32: false,
        }
    }

    pub fn collect_backbone_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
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

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        self.collect_backbone_params(out);
        out.extend([
            &self.w_bridge_down,
            &self.w_bridge_up,
            &self.w_commit_p,
            &self.w_commit_delta,
            &self.b_commit,
            &self.w_route_z,
            &self.w_route_gap,
            &self.scale_route_gap,
            &self.bias_route,
        ]);
    }

    pub fn collect_task_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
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
            &mut self.w_bridge_down,
            &mut self.w_bridge_up,
            &mut self.w_commit_p,
            &mut self.w_commit_delta,
            &mut self.b_commit,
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
            &mut self.w_bridge_down,
            &mut self.w_bridge_up,
            &mut self.w_commit_p,
            &mut self.w_commit_delta,
            &mut self.b_commit,
            &mut self.w_route_z,
            &mut self.w_route_gap,
            &mut self.scale_route_gap,
            &mut self.bias_route,
        ]);
    }

    pub fn arl_overhead_params(&self) -> usize {
        [
            &self.w_bridge_down,
            &self.w_bridge_up,
            &self.w_commit_p,
            &self.w_commit_delta,
            &self.b_commit,
            &self.w_route_z,
            &self.w_route_gap,
            &self.scale_route_gap,
            &self.bias_route,
        ]
        .iter()
        .map(|p| p.w.len())
        .sum()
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

    /// Auxiliary-loss-free dual ascent on depth occupancy (`r >= 1`):
    /// Locks average active fraction at depth `r` to `target_occupancy[r]` with zero task-loss collapse!
    pub fn update_depth_budget_bias(&mut self, actual_occ: &[f32], step_rate: f32) {
        for r in 1..actual_occ.len().min(MAX_LOOPS) {
            let err = self.target_occupancy[r] - actual_occ[r];
            if err.abs() > 0.015 {
                self.budget_bias[r] = (self.budget_bias[r] + step_rate * err).clamp(-1.5, 1.5);
            }
        }
    }

    fn bridge_fwd(
        &self,
        dz_step: &Buf,
        z_new: &Buf,
        act_opt: Option<(&G02RawDev, usize)>,
        n_pad: usize,
        keep_tape: bool,
    ) -> (Buf, Option<BridgeStepTape>) {
        let d3 = self.d3;
        let rb = self.r_bridge;
        match act_opt {
            Some((d_idx, n_act)) => {
                let mut p_out = clone_buf(dz_step);
                if n_act == 0 {
                    let tp = if keep_tape {
                        Some(BridgeStepTape {
                            z_in_act: Buf::uninit(1),
                            h_pre: Buf::uninit(1),
                            h_act: Buf::uninit(1),
                            n_rows: 0,
                            compacted: true,
                        })
                    } else {
                        None
                    };
                    return (p_out, tp);
                }
                let z_act = arl_ffi::gather_rows(z_new, d_idx, n_act, d3);
                let h_pre = backend::linear(&z_act, &self.w_bridge_down.w, n_act, d3, rb);
                let h_act = arl_ffi::silu_fwd(&h_pre);
                let delta_act = backend::linear(&h_act, &self.w_bridge_up.w, n_act, rb, d3);
                arl_ffi::scatter_add_rows(&delta_act, d_idx, &mut p_out, n_act, d3);
                let tp = if keep_tape {
                    Some(BridgeStepTape {
                        z_in_act: z_act,
                        h_pre,
                        h_act,
                        n_rows: n_act,
                        compacted: true,
                    })
                } else {
                    None
                };
                (p_out, tp)
            }
            None => {
                let h_pre = backend::linear(z_new, &self.w_bridge_down.w, n_pad, d3, rb);
                let h_act = arl_ffi::silu_fwd(&h_pre);
                let delta = backend::linear(&h_act, &self.w_bridge_up.w, n_pad, rb, d3);
                let p_out = backend::axpy(dz_step, &delta, 1.0);
                let tp = if keep_tape {
                    Some(BridgeStepTape {
                        z_in_act: clone_buf(z_new),
                        h_pre,
                        h_act,
                        n_rows: n_pad,
                        compacted: false,
                    })
                } else {
                    None
                };
                (p_out, tp)
            }
        }
    }

    fn bridge_bwd(
        &mut self,
        dp: &Buf,
        act_idx_dev: Option<&G02RawDev>,
        tp: &BridgeStepTape,
        n_pad: usize,
    ) -> Buf {
        let d3 = self.d3;
        let rb = self.r_bridge;
        if tp.compacted {
            let mut dz_adapter = Buf::zeros((n_pad * d3).max(1));
            if tp.n_rows == 0 {
                return dz_adapter;
            }
            let d_idx = act_idx_dev.expect("act_idx_dev present for compacted bridge");
            let dp_act = arl_ffi::gather_rows(dp, d_idx, tp.n_rows, d3);
            let dh_act = backend::linear_backward(
                &dp_act,
                &tp.h_act,
                &self.w_bridge_up.w,
                &mut self.w_bridge_up.g,
                tp.n_rows,
                rb,
                d3,
            );
            let dh_pre = arl_ffi::silu_bwd(&tp.h_pre, &dh_act);
            let dz_act = backend::linear_backward(
                &dh_pre,
                &tp.z_in_act,
                &self.w_bridge_down.w,
                &mut self.w_bridge_down.g,
                tp.n_rows,
                d3,
                rb,
            );
            arl_ffi::scatter_add_rows(&dz_act, d_idx, &mut dz_adapter, tp.n_rows, d3);
            dz_adapter
        } else {
            let dh_act = backend::linear_backward(
                dp,
                &tp.h_act,
                &self.w_bridge_up.w,
                &mut self.w_bridge_up.g,
                tp.n_rows,
                rb,
                d3,
            );
            let dh_pre = arl_ffi::silu_bwd(&tp.h_pre, &dh_act);
            backend::linear_backward(
                &dh_pre,
                &tp.z_in_act,
                &self.w_bridge_down.w,
                &mut self.w_bridge_down.g,
                tp.n_rows,
                d3,
                rb,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn core_block_fwd_compacted(
        blk: &LoopedCoreBlock,
        x_in: &Buf,
        loop_emb_all: &Buf,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        router_bal_bias: &Buf,
        prev_step_bank: Option<&Buf>,
        act_opt: Option<(&G02RawDev, usize)>,
        batch: usize,
        seq_len: usize,
        loop_idx: usize,
        block_idx: usize,
        keep_tape: bool,
        need_eval_bank: bool,
        force_fp32: bool,
    ) -> (Buf, Option<Buf>, Buf, Option<CompactCoreStepTape>) {
        let rows = batch * seq_len;
        let fast_proj = !force_fp32 && backend::is_fast_gemm() && rows > 0 && (blk.dim % 8 == 0);
        let bal_slice_idx = if router_bal_bias.len() >= (block_idx + 1) * 4 {
            block_idx
        } else {
            0
        };
        let h1 = backend::rmsnorm(x_in, &blk.norm1.w, rows, blk.dim, 1e-6);
        let h_routed_in = g02_ffi::add_row_slice(&h1, loop_emb_all, loop_idx, rows, blk.dim);

        let (q_raw, k_raw, v_raw, omega_raw, k_mem, v_mem, q_mem, router_raw, write_raw) =
            if fast_proj {
                let mut qr = Buf::uninit(rows * blk.dim);
                let mut kr = Buf::uninit(rows * blk.dim);
                let mut vr = Buf::uninit(rows * blk.dim);
                let mut om = Buf::uninit(rows * blk.omega_dim);
                let mut km = Buf::uninit(rows * blk.d_mem);
                let mut vm = Buf::uninit(rows * blk.d_mem);
                backend::multi_linear_fwd_bf16(
                    &h1,
                    &[
                        (&blk.w_qkv.w, 3 * blk.dim),
                        (&blk.w_omega.w, blk.omega_dim),
                        (&blk.w_k_mem.w, blk.d_mem),
                        (&blk.w_v_mem.w, blk.d_mem),
                    ],
                    &mut [
                        (&mut qr, blk.dim),
                        (&mut kr, blk.dim),
                        (&mut vr, blk.dim),
                        (&mut om, blk.omega_dim),
                        (&mut km, blk.d_mem),
                        (&mut vm, blk.d_mem),
                    ],
                    rows,
                    blk.dim,
                );
                let mut qm = Buf::uninit(rows * blk.d_mem);
                let mut rr = Buf::uninit(rows * 4);
                let mut wr = Buf::uninit(rows * blk.h_mem);
                backend::multi_linear_fwd_bf16(
                    &h_routed_in,
                    &[
                        (&blk.w_q_mem.w, blk.d_mem),
                        (&blk.w_router.w, 4),
                        (&blk.w_write_gate.w, blk.h_mem),
                    ],
                    &mut [(&mut qm, blk.d_mem), (&mut rr, 4), (&mut wr, blk.h_mem)],
                    rows,
                    blk.dim,
                );
                (qr, kr, vr, om, km, vm, qm, rr, wr)
            } else {
                let qkv = backend::linear(&h1, &blk.w_qkv.w, rows, blk.dim, 3 * blk.dim);
                let (qr, kr, vr) = backend::qkv_split(&qkv, rows, blk.dim);
                let om = backend::linear(&h1, &blk.w_omega.w, rows, blk.dim, blk.omega_dim);
                let km = backend::linear(&h1, &blk.w_k_mem.w, rows, blk.dim, blk.d_mem);
                let vm = backend::linear(&h1, &blk.w_v_mem.w, rows, blk.dim, blk.d_mem);
                let qm = backend::linear(&h_routed_in, &blk.w_q_mem.w, rows, blk.dim, blk.d_mem);
                let rr = backend::linear(&h_routed_in, &blk.w_router.w, rows, blk.dim, 4);
                let wr =
                    backend::linear(&h_routed_in, &blk.w_write_gate.w, rows, blk.dim, blk.h_mem);
                (qr, kr, vr, om, km, vm, qm, rr, wr)
            };

        let (q_spin, k_spin, v_spin, spin_tape) = backend::spin_qkv_fwd_mode(
            &q_raw,
            &k_raw,
            &v_raw,
            &omega_raw,
            None,
            None,
            batch,
            seq_len,
            blk.n_heads,
            blk.n_heads,
            blk.head_dim,
            blk.rope_base,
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
            blk.n_heads,
            blk.head_dim,
            Some(blk.window),
        );
        let o_pull = backend::spin_o_pullback_fwd(
            &o_sdpa,
            &spin_tape,
            batch,
            seq_len,
            blk.n_heads,
            blk.head_dim,
        );
        let swa_proj = backend::linear(&o_pull, &blk.w_o_swa.w, rows, blk.dim, blk.dim);

        let router_cap = g02_ffi::tanh_cap_fwd(&router_raw, 2.5);
        let router_logits =
            g02_ffi::add_row_slice(&router_cap, router_bal_bias, bal_slice_idx, rows, 4);

        let want_bank = keep_tape || need_eval_bank;
        let (y_mem, probs4, bank_opt) = g02_ffi::looped_moe4_rw_fwd(
            &q_mem,
            &k_mem,
            &v_mem,
            &blk.theta_qaks.w,
            &router_logits,
            &write_raw,
            beta_write_all,
            prev_step_bank,
            None,
            lambda_loop_all,
            loop_idx,
            None,
            batch,
            seq_len,
            blk.h_mem,
            want_bank,
        );
        let mem_proj = backend::linear(&y_mem, &blk.w_o_mem.w, rows, blk.d_mem, blk.dim);
        let x_after_swa = backend::axpy(x_in, &swa_proj, 1.0);
        let x_mid = backend::axpy(&x_after_swa, &mem_proj, 1.0);

        // Active-Row Compacted ReLU^2 FFN (>61% of LoopedCoreBlock FLOPs!)
        let (x_out, x_mid_ffn_in, h2_ffn_in, u_pre, u_act, ffn_bf16, n_ffn_rows, compacted) =
            match act_opt {
                Some((d_idx, n_act)) => {
                    let mut xo = clone_buf(&x_mid);
                    if n_act == 0 {
                        (
                            xo,
                            Buf::uninit(1),
                            Buf::uninit(1),
                            Buf::uninit(1),
                            Buf::uninit(1),
                            false,
                            0,
                            true,
                        )
                    } else {
                        let xm_act = arl_ffi::gather_rows(&x_mid, d_idx, n_act, blk.dim);
                        let h2_act = backend::rmsnorm(&xm_act, &blk.norm2.w, n_act, blk.dim, 1e-6);
                        let use_bf16 =
                            fast_proj && (blk.ffn_dim % 8 == 0) && ((n_act * blk.ffn_dim) % 2 == 0);
                        if use_bf16 {
                            let mut ffn_delta = Buf::zeros(n_act * blk.dim);
                            let u_bf = backend::ffn_relu2_fwd_bf16(
                                &h2_act,
                                &blk.w_up.w,
                                &blk.w_down.w,
                                &mut ffn_delta,
                                n_act,
                                blk.dim,
                                blk.ffn_dim,
                            );
                            arl_ffi::scatter_add_rows(&ffn_delta, d_idx, &mut xo, n_act, blk.dim);
                            (xo, xm_act, h2_act, u_bf, Buf::uninit(1), true, n_act, true)
                        } else {
                            let up =
                                backend::linear(&h2_act, &blk.w_up.w, n_act, blk.dim, blk.ffn_dim);
                            let ua = backend::relu2(&up);
                            let ffn_delta =
                                backend::linear(&ua, &blk.w_down.w, n_act, blk.ffn_dim, blk.dim);
                            arl_ffi::scatter_add_rows(&ffn_delta, d_idx, &mut xo, n_act, blk.dim);
                            (xo, xm_act, h2_act, up, ua, false, n_act, true)
                        }
                    }
                }
                None => {
                    let h2 = backend::rmsnorm(&x_mid, &blk.norm2.w, rows, blk.dim, 1e-6);
                    let use_bf16 =
                        fast_proj && (blk.ffn_dim % 8 == 0) && ((rows * blk.ffn_dim) % 2 == 0);
                    if use_bf16 {
                        let mut xo = clone_buf(&x_mid);
                        let u_bf = backend::ffn_relu2_fwd_bf16(
                            &h2,
                            &blk.w_up.w,
                            &blk.w_down.w,
                            &mut xo,
                            rows,
                            blk.dim,
                            blk.ffn_dim,
                        );
                        (xo, x_mid, h2, u_bf, Buf::uninit(1), true, rows, false)
                    } else {
                        let up = backend::linear(&h2, &blk.w_up.w, rows, blk.dim, blk.ffn_dim);
                        let ua = backend::relu2(&up);
                        let ffn_out =
                            backend::linear(&ua, &blk.w_down.w, rows, blk.ffn_dim, blk.dim);
                        let xo = backend::axpy(&x_mid, &ffn_out, 1.0);
                        (xo, x_mid, h2, up, ua, false, rows, false)
                    }
                }
            };

        if keep_tape {
            let b_owned = bank_opt.expect("bank_out returned");
            let tp = CompactCoreStepTape {
                loop_idx,
                block_idx,
                x_in: clone_buf(x_in),
                h1,
                h_routed_in,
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
                q_mem,
                k_mem,
                v_mem,
                router_raw,
                write_raw,
                y_mem,
                probs4: clone_buf(&probs4),
                bank_out: b_owned,
                x_mid_ffn_in,
                h2_ffn_in,
                u_pre,
                u_act,
                ffn_bf16,
                n_ffn_rows,
                compacted,
            };
            (x_out, None, probs4, Some(tp))
        } else {
            (x_out, bank_opt, probs4, None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn core_block_bwd_compacted(
        blk: &mut LoopedCoreBlock,
        dx_out: &Buf,
        dbank_ext: Option<&Buf>,
        prev_step_bank: Option<&Buf>,
        act_idx_dev: Option<&G02RawDev>,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        dbeta_write_all: &mut Buf,
        dloop_emb_all: &mut Buf,
        dlambda_loop_all: &mut Buf,
        tp: &CompactCoreStepTape,
        slice_loop_idx: usize,
        batch: usize,
        seq_len: usize,
        force_fp32: bool,
    ) -> (Buf, Option<Buf>) {
        let rows = batch * seq_len;

        let dx_mid = if tp.compacted {
            let mut dxm = clone_buf(dx_out);
            if tp.n_ffn_rows > 0 {
                let d_idx = act_idx_dev.expect("act_idx_dev for compacted FFN bwd");
                let dx_act = arl_ffi::gather_rows(dx_out, d_idx, tp.n_ffn_rows, blk.dim);
                let dh2_act = if tp.ffn_bf16 {
                    backend::ffn_relu2_bwd_bf16(
                        &dx_act,
                        &tp.h2_ffn_in,
                        &tp.u_pre,
                        &blk.w_up.w,
                        &blk.w_down.w,
                        &mut blk.w_up.g,
                        &mut blk.w_down.g,
                        tp.n_ffn_rows,
                        blk.dim,
                        blk.ffn_dim,
                    )
                } else {
                    let du_act = backend::linear_backward(
                        &dx_act,
                        &tp.u_act,
                        &blk.w_down.w,
                        &mut blk.w_down.g,
                        tp.n_ffn_rows,
                        blk.ffn_dim,
                        blk.dim,
                    );
                    let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
                    backend::linear_backward(
                        &du_pre,
                        &tp.h2_ffn_in,
                        &blk.w_up.w,
                        &mut blk.w_up.g,
                        tp.n_ffn_rows,
                        blk.dim,
                        blk.ffn_dim,
                    )
                };
                let dx_ffn_act = backend::rmsnorm_backward(
                    &tp.x_mid_ffn_in,
                    &blk.norm2.w,
                    &dh2_act,
                    &mut blk.norm2.g,
                    tp.n_ffn_rows,
                    blk.dim,
                    1e-6,
                );
                arl_ffi::scatter_add_rows(&dx_ffn_act, d_idx, &mut dxm, tp.n_ffn_rows, blk.dim);
            }
            dxm
        } else {
            let dh2 = if tp.ffn_bf16 {
                backend::ffn_relu2_bwd_bf16(
                    dx_out,
                    &tp.h2_ffn_in,
                    &tp.u_pre,
                    &blk.w_up.w,
                    &blk.w_down.w,
                    &mut blk.w_up.g,
                    &mut blk.w_down.g,
                    rows,
                    blk.dim,
                    blk.ffn_dim,
                )
            } else {
                let du_act = backend::linear_backward(
                    dx_out,
                    &tp.u_act,
                    &blk.w_down.w,
                    &mut blk.w_down.g,
                    rows,
                    blk.ffn_dim,
                    blk.dim,
                );
                let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
                backend::linear_backward(
                    &du_pre,
                    &tp.h2_ffn_in,
                    &blk.w_up.w,
                    &mut blk.w_up.g,
                    rows,
                    blk.dim,
                    blk.ffn_dim,
                )
            };
            let dx_ffn = backend::rmsnorm_backward(
                &tp.x_mid_ffn_in,
                &blk.norm2.w,
                &dh2,
                &mut blk.norm2.g,
                rows,
                blk.dim,
                1e-6,
            );
            backend::axpy(dx_out, &dx_ffn, 1.0)
        };

        let dy_mem = backend::linear_backward(
            &dx_mid,
            &tp.y_mem,
            &blk.w_o_mem.w,
            &mut blk.w_o_mem.g,
            rows,
            blk.d_mem,
            blk.dim,
        );
        let (dq_mem, dk_mem, dv_mem, drouter_logits, dwrite_raw, dprev_step_bank) =
            g02_ffi::looped_moe4_rw_bwd(
                &tp.q_mem,
                &tp.k_mem,
                &tp.v_mem,
                &blk.theta_qaks.w,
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
                &mut blk.theta_qaks.g,
                dbeta_write_all,
                dlambda_loop_all,
                batch,
                seq_len,
                blk.h_mem,
            );
        let drouter_raw = g02_ffi::tanh_cap_bwd(&tp.router_raw, &drouter_logits, 2.5);

        let do_pull = backend::linear_backward(
            &dx_mid,
            &tp.o_pull,
            &blk.w_o_swa.w,
            &mut blk.w_o_swa.g,
            rows,
            blk.dim,
            blk.dim,
        );
        let do_sdpa = backend::spin_o_pullback_bwd_pre(
            &do_pull,
            &tp.spin_tape,
            batch,
            seq_len,
            blk.n_heads,
            blk.head_dim,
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
            blk.n_heads,
            blk.head_dim,
            Some(blk.window),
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
            batch,
            seq_len,
            blk.n_heads,
            blk.n_heads,
            blk.head_dim,
            blk.rope_base,
            1,
            0.25,
            3,
        );

        let fast_bwd = !force_fp32 && backend::is_fast_gemm() && rows > 0 && (blk.dim % 8 == 0);
        let dh1 = if fast_bwd {
            let mut dh_routed = Buf::uninit(rows * blk.dim);
            backend::multi_linear_bwd_bf16(
                &tp.h_routed_in,
                &mut [
                    (&blk.w_q_mem.w, &mut blk.w_q_mem.g, blk.d_mem),
                    (&blk.w_router.w, &mut blk.w_router.g, 4),
                    (&blk.w_write_gate.w, &mut blk.w_write_gate.g, blk.h_mem),
                ],
                &[
                    (&dq_mem, blk.d_mem),
                    (&drouter_raw, 4),
                    (&dwrite_raw, blk.h_mem),
                ],
                &mut dh_routed,
                0.0,
                rows,
                blk.dim,
            );
            g02_ffi::reduce_rows_to_slice(&dh_routed, dloop_emb_all, slice_loop_idx, rows, blk.dim);
            backend::multi_linear_bwd_bf16(
                &tp.h1,
                &mut [
                    (&blk.w_qkv.w, &mut blk.w_qkv.g, 3 * blk.dim),
                    (&blk.w_omega.w, &mut blk.w_omega.g, blk.omega_dim),
                    (&blk.w_k_mem.w, &mut blk.w_k_mem.g, blk.d_mem),
                    (&blk.w_v_mem.w, &mut blk.w_v_mem.g, blk.d_mem),
                ],
                &[
                    (&dq_raw, blk.dim),
                    (&dk_raw, blk.dim),
                    (&dv_raw, blk.dim),
                    (&domega, blk.omega_dim),
                    (&dk_mem, blk.d_mem),
                    (&dv_mem, blk.d_mem),
                ],
                &mut dh_routed,
                1.0,
                rows,
                blk.dim,
            );
            dh_routed
        } else {
            let dhr_q = backend::linear_backward(
                &dq_mem,
                &tp.h_routed_in,
                &blk.w_q_mem.w,
                &mut blk.w_q_mem.g,
                rows,
                blk.dim,
                blk.d_mem,
            );
            let dhr_r = backend::linear_backward(
                &drouter_raw,
                &tp.h_routed_in,
                &blk.w_router.w,
                &mut blk.w_router.g,
                rows,
                blk.dim,
                4,
            );
            let dhr_w = backend::linear_backward(
                &dwrite_raw,
                &tp.h_routed_in,
                &blk.w_write_gate.w,
                &mut blk.w_write_gate.g,
                rows,
                blk.dim,
                blk.h_mem,
            );
            let mut dh_routed = backend::axpy(&dhr_q, &dhr_r, 1.0);
            dh_routed = backend::axpy(&dh_routed, &dhr_w, 1.0);
            g02_ffi::reduce_rows_to_slice(&dh_routed, dloop_emb_all, slice_loop_idx, rows, blk.dim);

            let dh1_k = backend::linear_backward(
                &dk_mem,
                &tp.h1,
                &blk.w_k_mem.w,
                &mut blk.w_k_mem.g,
                rows,
                blk.dim,
                blk.d_mem,
            );
            let dh1_v = backend::linear_backward(
                &dv_mem,
                &tp.h1,
                &blk.w_v_mem.w,
                &mut blk.w_v_mem.g,
                rows,
                blk.dim,
                blk.d_mem,
            );
            let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, blk.dim);
            let dh1_qkv = backend::linear_backward(
                &dqkv,
                &tp.h1,
                &blk.w_qkv.w,
                &mut blk.w_qkv.g,
                rows,
                blk.dim,
                3 * blk.dim,
            );
            let dh1_om = backend::linear_backward(
                &domega,
                &tp.h1,
                &blk.w_omega.w,
                &mut blk.w_omega.g,
                rows,
                blk.dim,
                blk.omega_dim,
            );
            let mut dh1_acc = backend::axpy(&dh_routed, &dh1_k, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_v, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_qkv, 1.0);
            backend::axpy(&dh1_acc, &dh1_om, 1.0)
        };

        let dx_attn = backend::rmsnorm_backward(
            &tp.x_in,
            &blk.norm1.w,
            &dh1,
            &mut blk.norm1.g,
            rows,
            blk.dim,
            1e-6,
        );
        (backend::axpy(&dx_mid, &dx_attn, 1.0), dprev_step_bank)
    }

    /// Runs `Prelude` + `Looped Core` (`SingleRegister` or `Dual` Write-on-Ready + Active Compaction)
    /// and returns `(y_pad_per_loop, w_max, Option<ArlTrunkTape>, ArlTelemetry)`.
    pub fn forward_trajectory(
        &self,
        w_left: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        policy: &ArlExecPolicy,
        keep_tape: bool,
        collect_telemetry: bool,
    ) -> (Vec<Buf>, usize, Option<ArlTrunkTape>, ArlTelemetry) {
        let db = self.d_byte;
        let d3 = self.d3;
        let nw = tb.total_words;
        let bsz = tb.batch_size;

        let x_word_raw = backend::linear(w_left, &self.w_word_in.w, nw, db, d3);
        let x_word = backend::rmsnorm(&x_word_raw, &self.norm_word_in.w, nw, d3, 1e-6);
        let x_shifted = shift_right_per_seq(&x_word, &self.z_bos.w, &tb.seq_word_offs, d3);
        let (mut h_pad, w_max) = pad_ragged_sequences(&x_shifted, &tb.seq_word_offs, d3);
        let n_pad = bsz * w_max;
        let d_seq_word_offs = G02RawDev::from_i32(&tb.seq_word_offs);

        let mut prelude_tapes = if keep_tape {
            Vec::with_capacity(self.prelude.len())
        } else {
            Vec::new()
        };
        for blk in &self.prelude {
            let (nh, tp) = blk.forward(&h_pad, bsz, w_max, keep_tape);
            h_pad = nh;
            if let Some(t) = tp {
                prelude_tapes.push(t);
            }
        }

        let track_util = keep_tape || collect_telemetry;
        if track_util {
            g02_ffi::zero_expert_util();
        }

        let mut telem = ArlTelemetry::default();
        let n_core = self.core_blocks.len();

        match policy {
            ArlExecPolicy::SingleRegister { r_loops } => {
                let r_active = (*r_loops).clamp(1, MAX_LOOPS);
                let mut z_pad = h_pad;
                let mut y_pad_hist = Vec::with_capacity(r_active);
                let mut single_tapes = if keep_tape {
                    Vec::with_capacity(r_active)
                } else {
                    Vec::new()
                };
                let mut prev_bank: Option<Buf> = None;

                for r in 0..r_active {
                    let z_before = clone_buf(&z_pad);
                    let z0_host = if collect_telemetry {
                        Some(z_before.to_vec())
                    } else {
                        None
                    };
                    let mut core_tapes = if keep_tape {
                        Vec::with_capacity(n_core)
                    } else {
                        Vec::new()
                    };

                    for (ell, blk) in self.core_blocks.iter().enumerate() {
                        let prev_ref: Option<&Buf> = if keep_tape {
                            if ell > 0 {
                                core_tapes.last().map(|t: &CompactCoreStepTape| &t.bank_out)
                            } else {
                                single_tapes
                                    .last()
                                    .and_then(|lt: &SingleLoopStepTape| lt.core_tapes.last())
                                    .map(|t| &t.bank_out)
                            }
                        } else {
                            prev_bank.as_ref()
                        };
                        let need_bank = (r + 1 < r_active) || (ell + 1 < n_core);
                        let (nh, bank_opt, probs4, tp) = Self::core_block_fwd_compacted(
                            blk,
                            &z_pad,
                            &self.loop_emb.w,
                            &self.beta_write.w,
                            &self.lambda_loop.w,
                            &self.router_bal_bias.w,
                            prev_ref,
                            None,
                            bsz,
                            w_max,
                            r,
                            ell,
                            keep_tape,
                            need_bank,
                            self.force_fp32,
                        );
                        z_pad = nh;
                        if !keep_tape {
                            prev_bank = bank_opt;
                        }
                        if track_util {
                            g02_ffi::accum_expert_probs4(
                                &probs4,
                                &tdev.seq_word_offs,
                                ell,
                                bsz,
                                w_max,
                            );
                        }
                        if let Some(t) = tp {
                            core_tapes.push(t);
                        }
                    }

                    let z_core = z_pad;
                    z_pad = g02_ffi::gated_lerp_fwd(&z_before, &z_core, &self.alpha_loop.w, r);
                    y_pad_hist.push(clone_buf(&z_pad));

                    if let Some(h0) = z0_host {
                        let rel = compute_masked_rel_residual(
                            &h0,
                            &z_pad.to_vec(),
                            &tb.seq_word_offs,
                            w_max,
                            d3,
                        );
                        telem.z_rel_residuals.push(rel);
                        telem.y_rel_residuals.push(rel);
                        telem.z_y_divergence.push(0.0);
                    }
                    if keep_tape {
                        single_tapes.push(SingleLoopStepTape {
                            z_prev: z_before,
                            z_core,
                            core_tapes,
                        });
                    }
                }

                telem.r_executed = r_active;
                telem.mean_loops_per_word = r_active as f32;
                telem.active_ffn_frac = 1.0;
                telem.depth_occupancy = vec![1.0; r_active];
                telem.per_word_loops = vec![r_active as f32; nw];
                if collect_telemetry && !keep_tape {
                    let (eu, pbu) = g02_ffi::read_expert_util_blocks(n_core);
                    telem.expert_util = eu;
                    telem.per_blk_expert_util = pbu;
                }

                let tape = if keep_tape {
                    Some(ArlTrunkTape {
                        x_word_raw,
                        w_max,
                        d_seq_word_offs,
                        prelude_tapes,
                        loop_tapes: ArlLoopTapes::Single(single_tapes),
                    })
                } else {
                    None
                };
                (y_pad_hist, w_max, tape, telem)
            }

            _ => {
                let (r_max, use_compaction) = match policy {
                    ArlExecPolicy::DualUnthrottled {
                        r_loops,
                        use_compaction,
                    } => ((*r_loops).clamp(1, MAX_LOOPS), *use_compaction),
                    ArlExecPolicy::DualAdaptiveBudget { r_max, .. } => {
                        ((*r_max).clamp(1, MAX_LOOPS), true)
                    }
                    ArlExecPolicy::DualThresholdInfer { r_max, .. } => {
                        ((*r_max).clamp(1, MAX_LOOPS), true)
                    }
                    ArlExecPolicy::DualFixedSurvival {
                        r_max,
                        use_compaction,
                        ..
                    } => ((*r_max).clamp(1, MAX_LOOPS), *use_compaction),
                    ArlExecPolicy::SingleRegister { .. } => unreachable!(),
                };

                let mut z_pad = clone_buf(&h_pad);
                let mut y_pad = h_pad;
                let mut y_pad_hist = Vec::with_capacity(r_max);
                let mut dual_tapes: Vec<DualLoopStepTape> = if keep_tape {
                    Vec::with_capacity(r_max)
                } else {
                    Vec::new()
                };
                let mut prev_bank: Option<Buf> = None;

                // Track cumulative survival per padded slot (`1.0` for valid words at r=0, `0.0` for padding)
                let mut alive = vec![0.0f32; n_pad];
                for b in 0..bsz {
                    let w_len = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                    for t in 0..w_len {
                        alive[b * w_max + t] = 1.0;
                    }
                }
                let mut per_word_loops = vec![0.0f32; nw];
                let mut total_active_word_steps = 0.0f32;

                for r in 0..r_max {
                    // 1. Router prediction (`r >= 1`) & survival mask determination
                    let (router_q_opt, router_dh_opt) = if r >= 1 {
                        let (rq, rdh) = arl_ffi::router_fwd(
                            &z_pad,
                            &y_pad,
                            &self.w_route_z.w,
                            &self.w_route_gap.w,
                            &self.scale_route_gap.w,
                            &self.bias_route.w,
                            &d_seq_word_offs,
                            r,
                            bsz,
                            w_max,
                            d3,
                        );
                        (Some(rq), Some(rdh))
                    } else {
                        (None, None)
                    };

                    let mut mean_dh_r = 0.0f32;
                    if let Some(ref rdh) = router_dh_opt {
                        let dh_host = rdh.to_vec();
                        let mut sum_dh = 0.0f32;
                        for b in 0..bsz {
                            let w_len = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                            for t in 0..w_len {
                                sum_dh += dh_host[b * w_max + t];
                            }
                        }
                        mean_dh_r = if nw > 0 { sum_dh / (nw as f32) } else { 0.0 };

                        match policy {
                            ArlExecPolicy::DualAdaptiveBudget { tau_target, .. } => {
                                let b_off = self.budget_bias[r];
                                for b in 0..bsz {
                                    let w_len =
                                        (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                                    for t in 0..w_len {
                                        let idx = b * w_max + t;
                                        if alive[idx] > 0.5 && (dh_host[idx] + b_off <= *tau_target)
                                        {
                                            alive[idx] = 0.0;
                                        }
                                    }
                                }
                            }
                            ArlExecPolicy::DualThresholdInfer { tau_bpb, .. } => {
                                for b in 0..bsz {
                                    let w_len =
                                        (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                                    for t in 0..w_len {
                                        let idx = b * w_max + t;
                                        if alive[idx] > 0.5 && (dh_host[idx] <= *tau_bpb) {
                                            alive[idx] = 0.0;
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    if let ArlExecPolicy::DualFixedSurvival { surv_per_loop, .. } = policy {
                        if r < surv_per_loop.len() {
                            if surv_per_loop[r].len() == n_pad {
                                alive.copy_from_slice(&surv_per_loop[r]);
                            } else if bsz == 1 && surv_per_loop[r].len() <= n_pad {
                                alive.fill(0.0);
                                let sl = &surv_per_loop[r];
                                alive[..sl.len()].copy_from_slice(sl);
                            }
                        }
                    }

                    // Collect active padded row indices (`alive[row] > 0.0`)
                    let mut act_rows: Vec<i32> = Vec::with_capacity(nw);
                    let mut sum_surv = 0.0f32;
                    for b in 0..bsz {
                        let w_off = tb.seq_word_offs[b] as usize;
                        let w_len = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                        for t in 0..w_len {
                            let row = b * w_max + t;
                            let sv = alive[row];
                            if sv > 0.0 {
                                act_rows.push(row as i32);
                                sum_surv += sv;
                                per_word_loops[w_off + t] += sv;
                            }
                        }
                    }
                    let n_act = act_rows.len();
                    let occ_r = if nw > 0 { sum_surv / (nw as f32) } else { 0.0 };
                    total_active_word_steps += sum_surv;
                    telem.depth_occupancy.push(occ_r);
                    if r >= 1 {
                        telem.mean_delta_hat.push(mean_dh_r);
                    }

                    // Full loop short-circuit when all words have halted (`n_act == 0`)!
                    if use_compaction && n_act == 0 {
                        y_pad_hist.push(clone_buf(&y_pad));
                        telem.mean_commit_gate.push(0.0);
                        if collect_telemetry {
                            telem.z_rel_residuals.push(0.0);
                            telem.y_rel_residuals.push(0.0);
                            telem.z_y_divergence.push(0.0);
                        }
                        if keep_tape {
                            dual_tapes.push(DualLoopStepTape {
                                skipped: true,
                                n_act: 0,
                                act_idx_dev: None,
                                surv_buf: Buf::from_slice(&alive),
                                z_prev: clone_buf(&z_pad),
                                y_prev: clone_buf(&y_pad),
                                z_core: Buf::uninit(1),
                                z_new: Buf::uninit(1),
                                p_buf: Buf::uninit(1),
                                c_tilde: Buf::uninit(1),
                                bridge_tape: None,
                                core_tapes: Vec::new(),
                                router_q: router_q_opt,
                                router_delta_hat: router_dh_opt,
                            });
                        }
                        continue;
                    }

                    let surv_buf = Buf::from_slice(&alive);
                    let act_idx_dev = if use_compaction {
                        Some(G02RawDev::from_i32(&act_rows))
                    } else {
                        None
                    };
                    let act_ref = act_idx_dev.as_ref().map(|d| (d, n_act));

                    let z_prev_saved = clone_buf(&z_pad);
                    let y_prev_saved = clone_buf(&y_pad);
                    let z0_host = if collect_telemetry {
                        Some(z_prev_saved.to_vec())
                    } else {
                        None
                    };
                    let y0_host = if collect_telemetry {
                        Some(y_prev_saved.to_vec())
                    } else {
                        None
                    };

                    let mut core_tapes: Vec<CompactCoreStepTape> = if keep_tape {
                        Vec::with_capacity(n_core)
                    } else {
                        Vec::new()
                    };
                    let mut z_cur = z_pad;
                    for (ell, blk) in self.core_blocks.iter().enumerate() {
                        let prev_ref: Option<&Buf> = if keep_tape {
                            if ell > 0 {
                                core_tapes.last().map(|t| &t.bank_out)
                            } else {
                                dual_tapes
                                    .iter()
                                    .rev()
                                    .find(|lt| !lt.skipped && !lt.core_tapes.is_empty())
                                    .and_then(|lt| lt.core_tapes.last())
                                    .map(|t| &t.bank_out)
                            }
                        } else {
                            prev_bank.as_ref()
                        };
                        let need_bank = (r + 1 < r_max) || (ell + 1 < n_core);
                        let (nh, bank_opt, probs4, tp) = Self::core_block_fwd_compacted(
                            blk,
                            &z_cur,
                            &self.loop_emb.w,
                            &self.beta_write.w,
                            &self.lambda_loop.w,
                            &self.router_bal_bias.w,
                            prev_ref,
                            act_ref,
                            bsz,
                            w_max,
                            r,
                            ell,
                            keep_tape,
                            need_bank,
                            self.force_fp32,
                        );
                        z_cur = nh;
                        if !keep_tape {
                            prev_bank = bank_opt;
                        }
                        if track_util {
                            g02_ffi::accum_expert_probs4(
                                &probs4,
                                &tdev.seq_word_offs,
                                ell,
                                bsz,
                                w_max,
                            );
                        }
                        if let Some(t) = tp {
                            core_tapes.push(t);
                        }
                    }

                    // Working thought update (`z_new` — free to detour!)
                    let z_core = z_cur;
                    let (z_next, dz_step) = arl_ffi::z_update_fwd(
                        &z_prev_saved,
                        &z_core,
                        &surv_buf,
                        &self.alpha_loop.w,
                        r,
                        n_pad,
                        d3,
                    );
                    z_pad = z_next;

                    // Additive Write-on-Ready Commit `p = dz_step + adapter(z_new)`, `y_new = y_prev + c * p`
                    let (p_buf, bridge_tape) =
                        self.bridge_fwd(&dz_step, &z_pad, act_ref, n_pad, keep_tape);
                    let (y_new, c_tilde) = arl_ffi::commit_fwd(
                        &y_prev_saved,
                        &z_pad,
                        &p_buf,
                        &surv_buf,
                        &self.w_commit_p.w,
                        &self.w_commit_delta.w,
                        &self.b_commit.w,
                        &d_seq_word_offs,
                        r,
                        bsz,
                        w_max,
                        d3,
                    );
                    y_pad = y_new;
                    y_pad_hist.push(clone_buf(&y_pad));

                    if collect_telemetry {
                        let sig_host = c_tilde.to_vec();
                        let mut c_sum = 0.0f32;
                        let mut c_cnt = 0usize;
                        for b in 0..bsz {
                            let w_len = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                            for t in 0..w_len {
                                let row = b * w_max + t;
                                if alive[row] > 0.0 {
                                    c_sum += alive[row] * sig_host[row];
                                    c_cnt += 1;
                                }
                            }
                        }
                        telem.mean_commit_gate.push(if c_cnt > 0 {
                            c_sum / (c_cnt as f32)
                        } else {
                            0.0
                        });

                        let z1_host = z_pad.to_vec();
                        let y1_host = y_pad.to_vec();
                        if let Some(z0) = z0_host {
                            telem.z_rel_residuals.push(compute_masked_rel_residual(
                                &z0,
                                &z1_host,
                                &tb.seq_word_offs,
                                w_max,
                                d3,
                            ));
                        }
                        if let Some(y0) = y0_host {
                            telem.y_rel_residuals.push(compute_masked_rel_residual(
                                &y0,
                                &y1_host,
                                &tb.seq_word_offs,
                                w_max,
                                d3,
                            ));
                        }
                        telem.z_y_divergence.push(compute_masked_rel_residual(
                            &y1_host,
                            &z1_host,
                            &tb.seq_word_offs,
                            w_max,
                            d3,
                        ));
                    }

                    if keep_tape {
                        dual_tapes.push(DualLoopStepTape {
                            skipped: false,
                            n_act,
                            act_idx_dev,
                            surv_buf,
                            z_prev: z_prev_saved,
                            y_prev: y_prev_saved,
                            z_core,
                            z_new: clone_buf(&z_pad),
                            p_buf,
                            c_tilde,
                            bridge_tape,
                            core_tapes,
                            router_q: router_q_opt,
                            router_delta_hat: router_dh_opt,
                        });
                    }
                }

                telem.r_executed = r_max;
                telem.mean_loops_per_word = if nw > 0 {
                    total_active_word_steps / (nw as f32)
                } else {
                    0.0
                };
                telem.active_ffn_frac = if nw > 0 && r_max > 0 {
                    total_active_word_steps / ((nw * r_max) as f32)
                } else {
                    0.0
                };
                telem.per_word_loops = per_word_loops;
                if collect_telemetry && !keep_tape {
                    let (eu, pbu) = g02_ffi::read_expert_util_blocks(n_core);
                    telem.expert_util = eu;
                    telem.per_blk_expert_util = pbu;
                }

                let tape = if keep_tape {
                    Some(ArlTrunkTape {
                        x_word_raw,
                        w_max,
                        d_seq_word_offs,
                        prelude_tapes,
                        loop_tapes: ArlLoopTapes::Dual(dual_tapes),
                    })
                } else {
                    None
                };
                (y_pad_hist, w_max, tape, telem)
            }
        }
    }

    /// Projects any committed padded state `y_pad [bsz * w_max, d3]` through `Coda -> norm_out -> ByteWing slots`.
    pub fn project_readout(
        &self,
        y_pad: &Buf,
        w_max: usize,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        keep_tape: bool,
    ) -> (Buf, Buf, Option<ReadoutProjTape>) {
        let db = self.d_byte;
        let d3 = self.d3;
        let nw = tb.total_words;
        let nb = tb.total_bytes;

        let mut c_pad = clone_buf(y_pad);
        let mut coda_tapes = if keep_tape {
            Vec::with_capacity(self.coda.len())
        } else {
            Vec::new()
        };
        for blk in &self.coda {
            let (nh, tp) = blk.forward(&c_pad, tb.batch_size, w_max, keep_tape);
            c_pad = nh;
            if let Some(t) = tp {
                coda_tapes.push(t);
            }
        }

        let h_unpad = unpad_ragged_sequences(&c_pad, &tb.seq_word_offs, w_max, d3);
        let h_norm = backend::rmsnorm(&h_unpad, &self.norm_out.w, nw, d3, 1e-6);

        let (z_word_d2, z_byte_slots_packed) =
            if !self.force_fp32 && backend::is_fast_gemm() && nw > 0 && (d3 % 8 == 0) {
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
        let z_byte_slot_d2 = g02_ffi::slot_pack_bwd(
            &z_byte_slots_packed,
            &tdev.byte_to_word,
            &tdev.byte_word_slot,
            nb,
            MAX_B_PER_WORD,
            db,
        );

        let tape = if keep_tape {
            Some(ReadoutProjTape {
                w_max,
                coda_tapes,
                h_unpad,
                h_norm,
            })
        } else {
            None
        };
        (z_word_d2, z_byte_slot_d2, tape)
    }

    pub fn backward_readout(
        &mut self,
        dz_word_d2: &Buf,
        dz_byte_slot_d2: &Buf,
        tp: &ReadoutProjTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        let db = self.d_byte;
        let d3 = self.d3;
        let nw = tb.total_words;
        let nb = tb.total_bytes;

        let dz_slots_packed = g02_ffi::slot_pack_fwd(
            dz_byte_slot_d2,
            &tdev.byte_to_word,
            &tdev.byte_word_slot,
            nb,
            nw,
            MAX_B_PER_WORD,
            db,
        );
        let dh_norm = if !self.force_fp32 && backend::is_fast_gemm() && nw > 0 && (d3 % 8 == 0) {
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
        let (mut dy_pad, w_max) = pad_ragged_sequences(&dh_unpad, &tb.seq_word_offs, d3);
        debug_assert_eq!(w_max, tp.w_max);

        for (blk, blk_tp) in self.coda.iter_mut().rev().zip(tp.coda_tapes.iter().rev()) {
            dy_pad = blk.backward(&dy_pad, blk_tp);
        }
        dy_pad
    }

    /// Backpropagates multi-horizon readout gradients `dy_at_loops[0..r_active]` through
    /// Dual Write-on-Ready (`y^(r) <-> z^(r)`) or SingleRegister loops + Prelude -> `dw_left [nw, db]`.
    pub fn backward_loops(
        &mut self,
        dy_at_loops: &[Option<Buf>],
        w_left: &Buf,
        tp: &ArlTrunkTape,
        tb: &TreeBatch,
    ) -> Buf {
        let db = self.d_byte;
        let d3 = self.d3;
        let nw = tb.total_words;
        let bsz = tb.batch_size;
        let n_pad = bsz * tp.w_max;
        let n_core = self.core_blocks.len();

        let mut dh_pad = match &tp.loop_tapes {
            ArlLoopTapes::Single(st_list) => {
                let r_active = st_list.len();
                let mut dz_carry = Buf::zeros(n_pad * d3);
                let mut dbank_carry: Option<Buf> = None;

                for r in (0..r_active).rev() {
                    if let Some(Some(ref dy_ext)) = dy_at_loops.get(r) {
                        dz_carry = backend::axpy(&dz_carry, dy_ext, 1.0);
                    }
                    let lt = &st_list[r];
                    let (dh_bypass, mut dh_core) = g02_ffi::gated_lerp_bwd(
                        &dz_carry,
                        &lt.z_prev,
                        &lt.z_core,
                        &self.alpha_loop.w,
                        &mut self.alpha_loop.g,
                        r,
                    );
                    for ell in (0..n_core).rev() {
                        let prev_bank_ref = if ell > 0 {
                            Some(&lt.core_tapes[ell - 1].bank_out)
                        } else if r > 0 {
                            st_list[r - 1].core_tapes.last().map(|t| &t.bank_out)
                        } else {
                            None
                        };
                        let (dx_prev, dprev_bank) = Self::core_block_bwd_compacted(
                            &mut self.core_blocks[ell],
                            &dh_core,
                            dbank_carry.as_ref(),
                            prev_bank_ref,
                            None,
                            &self.beta_write.w,
                            &self.lambda_loop.w,
                            &mut self.beta_write.g,
                            &mut self.loop_emb.g,
                            &mut self.lambda_loop.g,
                            &lt.core_tapes[ell],
                            r,
                            bsz,
                            tp.w_max,
                            self.force_fp32,
                        );
                        dh_core = dx_prev;
                        dbank_carry = dprev_bank;
                    }
                    dz_carry = backend::axpy(&dh_core, &dh_bypass, 1.0);
                }
                dz_carry
            }

            ArlLoopTapes::Dual(dt_list) => {
                let r_active = dt_list.len();
                let mut dz_carry = Buf::zeros(n_pad * d3);
                let mut dy_carry = Buf::zeros(n_pad * d3);
                let mut dbank_carry: Option<Buf> = None;

                for r in (0..r_active).rev() {
                    if let Some(Some(ref dy_ext)) = dy_at_loops.get(r) {
                        dy_carry = backend::axpy(&dy_carry, dy_ext, 1.0);
                    }
                    let lt = &dt_list[r];
                    if lt.skipped {
                        continue;
                    }

                    let (dy_prev, dp, dz_from_v) = arl_ffi::commit_bwd(
                        &dy_carry,
                        &lt.y_prev,
                        &lt.z_new,
                        &lt.p_buf,
                        &lt.surv_buf,
                        &lt.c_tilde,
                        &self.w_commit_p.w,
                        &self.w_commit_delta.w,
                        &mut self.w_commit_p.g,
                        &mut self.w_commit_delta.g,
                        &mut self.b_commit.g,
                        &tp.d_seq_word_offs,
                        r,
                        bsz,
                        tp.w_max,
                        d3,
                    );
                    dy_carry = dy_prev;

                    let br_tp = lt.bridge_tape.as_ref().expect("bridge_tape present");
                    let dz_from_adapter =
                        self.bridge_bwd(&dp, lt.act_idx_dev.as_ref(), br_tp, n_pad);
                    let mut dz_new_tot = backend::axpy(&dz_carry, &dz_from_v, 1.0);
                    dz_new_tot = backend::axpy(&dz_new_tot, &dz_from_adapter, 1.0);

                    let (dz_bypass, mut dh_core) = arl_ffi::z_update_bwd(
                        &dz_new_tot,
                        &dp,
                        &lt.z_prev,
                        &lt.z_core,
                        &lt.surv_buf,
                        &self.alpha_loop.w,
                        &mut self.alpha_loop.g,
                        r,
                        n_pad,
                        d3,
                    );

                    for ell in (0..n_core).rev() {
                        let prev_bank_ref = if ell > 0 {
                            Some(&lt.core_tapes[ell - 1].bank_out)
                        } else {
                            dt_list[..r]
                                .iter()
                                .rev()
                                .find(|prev_lt| !prev_lt.skipped && !prev_lt.core_tapes.is_empty())
                                .and_then(|prev_lt| prev_lt.core_tapes.last())
                                .map(|t| &t.bank_out)
                        };
                        let (dx_prev, dprev_bank) = Self::core_block_bwd_compacted(
                            &mut self.core_blocks[ell],
                            &dh_core,
                            dbank_carry.as_ref(),
                            prev_bank_ref,
                            lt.act_idx_dev.as_ref(),
                            &self.beta_write.w,
                            &self.lambda_loop.w,
                            &mut self.beta_write.g,
                            &mut self.loop_emb.g,
                            &mut self.lambda_loop.g,
                            &lt.core_tapes[ell],
                            r,
                            bsz,
                            tp.w_max,
                            self.force_fp32,
                        );
                        dh_core = dx_prev;
                        dbank_carry = dprev_bank;
                    }
                    dz_carry = backend::axpy(&dh_core, &dz_bypass, 1.0);
                }

                // At r = 0, both z^(0)_prev and y^(0)_prev branched from h_prelude!
                backend::axpy(&dz_carry, &dy_carry, 1.0)
            }
        };

        for (blk, blk_tp) in self
            .prelude
            .iter_mut()
            .rev()
            .zip(tp.prelude_tapes.iter().rev())
        {
            dh_pad = blk.backward(&dh_pad, blk_tp);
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

    /// Computes non-monotonic horizon-minimum reducible BPB targets
    /// `\Delta^\star_{r, w} = max(0, \ell^{(r-1)}_w - min_{k >= r} \ell^{(k)}_w)`
    /// and accumulates exact Smooth-L1 (Huber) gradients into `ArlRouter` parameters.
    pub fn backward_router_oracle(
        &mut self,
        word_bpb_per_loop: &[Vec<f32>],
        beta_route: f32,
        tp: &ArlTrunkTape,
        tb: &TreeBatch,
        accumulate_grad: bool,
    ) -> f64 {
        let ArlLoopTapes::Dual(ref dt_list) = tp.loop_tapes else {
            return 0.0;
        };
        let r_active = dt_list.len().min(word_bpb_per_loop.len());
        if r_active <= 1 || tb.total_words == 0 || beta_route <= 0.0 {
            return 0.0;
        }
        let bsz = tb.batch_size;
        let w_max = tp.w_max;
        let n_pad = bsz * w_max;
        let n_route_loops = r_active - 1;
        let loss_scale = beta_route / ((tb.total_words * n_route_loops) as f32);

        let mut total_route_loss = 0.0f64;
        let mut dummy_wz = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.w_route_z.g.len())
        };
        let mut dummy_wg = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.w_route_gap.g.len())
        };
        let mut dummy_sg = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.scale_route_gap.g.len())
        };
        let mut dummy_br = if accumulate_grad {
            Buf::uninit(1)
        } else {
            Buf::zeros(self.bias_route.g.len())
        };

        for r in 1..r_active {
            let lt = &dt_list[r];
            let (Some(ref rq), Some(ref rdh)) = (&lt.router_q, &lt.router_delta_hat) else {
                continue;
            };

            let mut tgt_pad = vec![0.0f32; n_pad];
            for b in 0..bsz {
                let w_off = tb.seq_word_offs[b] as usize;
                let w_len = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                for t in 0..w_len {
                    let w_idx = w_off + t;
                    let prev_bpb = word_bpb_per_loop[r - 1][w_idx];
                    let mut future_min = word_bpb_per_loop[r][w_idx];
                    for k in (r + 1)..r_active {
                        future_min = future_min.min(word_bpb_per_loop[k][w_idx]);
                    }
                    tgt_pad[b * w_max + t] = (prev_bpb - future_min).max(0.0);
                }
            }
            let tgt_buf = Buf::from_slice(&tgt_pad);

            let (dwz, dwg, dsg, dbr) = if accumulate_grad {
                (
                    &mut self.w_route_z.g,
                    &mut self.w_route_gap.g,
                    &mut self.scale_route_gap.g,
                    &mut self.bias_route.g,
                )
            } else {
                (&mut dummy_wz, &mut dummy_wg, &mut dummy_sg, &mut dummy_br)
            };

            total_route_loss += arl_ffi::router_loss_bwd(
                &lt.z_prev,
                &lt.y_prev,
                rq,
                rdh,
                &tgt_buf,
                &tp.d_seq_word_offs,
                r,
                loss_scale,
                dwz,
                dwg,
                dsg,
                dbr,
                bsz,
                w_max,
                self.d3,
            );
        }
        total_route_loss
    }
}

fn compute_masked_rel_residual(
    a: &[f32],
    b: &[f32],
    seq_offs: &[i32],
    w_max: usize,
    d3: usize,
) -> f32 {
    let bsz = seq_offs.len().saturating_sub(1);
    let mut diff_sq = 0.0f64;
    let mut base_sq = 0.0f64;
    for s in 0..bsz {
        let w_len = (seq_offs[s + 1] - seq_offs[s]) as usize;
        let start = s * w_max * d3;
        let end = start + w_len * d3;
        for i in start..end {
            let df = (b[i] - a[i]) as f64;
            let bs = a[i] as f64;
            diff_sq += df * df;
            base_sq += bs * bs;
        }
    }
    (diff_sq.sqrt() / (base_sq.sqrt() + 1e-6)) as f32
}
