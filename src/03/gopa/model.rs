//! Unified `GOPA` (`Gauge-Operator Predictive Architecture`) End-to-End Model:
//!   - 100% shared `Galois-02` `Tier1Wing`, `Tier2Wing` (`m' <= M - 2` Delayed 128-slot `U-MES-KV`),
//!     and 3-Tier Self-Sync `UICE-Net` Cutter (`0%` phase drift).
//!   - GOPA Tier-3 Thinking Trunk:
//!     * `ClauseFiberEncoder` `E_cl -> e_M in (S^3_2)^B subset H^B`
//!     * `Prelude` + Weight-Tied Shared-Bank `LoopedCore` (`[MES-KV x2, MES-TPR x2]`)
//!       + Stick-Breaking Dynamic Halting Head (`p^{halt}_{M,r}`, Ponder loss `L_ponder`) + `Coda`
//!     * Multi-Mode `Spin(4)` `GaugeOperatorHead` (`K_hyp in {1, 4}`)
//!     * `S_ro`-Step Differentiable Closed-Loop Self-Rollout + `SIGReg` Epps-Pulley Quadrature
//!     * Inference-time Reversible Shared-Bank Orbit Planning (`Undo Rewind`, `Algorithm 1`).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::super::galois_02::blocks::{
    clone_buf, pad_ragged_sequences, shift_right_per_seq, shift_right_per_seq_bwd,
    unpad_ragged_sequences, SpinSwaBlock, SpinSwaTape,
};
use super::super::galois_02::cutter::{StreamCutterState, TreeBatch, UTF8_DFA};
use super::super::galois_02::ffi::{self as g02_ffi, TreeBatchDev};
use super::super::galois_02::spec::{
    resolve_preset, G02Param, Galois02Spec, MAX_LOOPS, MAX_W_PER_MACRO, UMES_TOTAL_DIM,
};
use super::super::galois_02::tier1_char::Tier1Wing;
use super::super::galois_02::tier2_word::{Tier2RightTape, Tier2Wing};
use super::super::galois_02::tier3_trunk::{LoopedCoreBlock, LoopedCoreStepTape};
use super::ffi;
use super::operator_head::{
    host_mode_probs, ClauseFiberEncoder, GaugeOperatorHead, ModeSelectTape, OperatorStepTape,
};
use super::rewind_plan::{OrbitPlanConfig, OrbitPlanDecision, ReversibleSharedBank};
use super::sigreg::{
    audit_representation_health, compute_dual_sigreg_loss_ex, sample_unit_directions,
    RepresentationHealth, SIGREG_NUM_DIRS,
};

pub const GOPA_CKPT_MAGIC: &[u8; 8] = b"GOPACK01";
pub const GOPA_CKPT_VERSION: u32 = 3;

/// Experimental conditions from Section 6 (`C0` Vanilla vs `C1` Unimodal JEPA vs `C2`/`C3` GOPA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GopaMode {
    /// `(C0)` Galois-02 Vanilla control: surface byte-CE only (`lambda_op = 0, lambda_sig = 0`).
    C0Vanilla,
    /// `(C1)` Unimodal MSE-JEPA (`K_hyp = 1`) + `SIGReg` (reproduces single-point centroid collapse).
    C1UnimodalJepa,
    /// `(C2/C3)` Multi-Mode `Spin(4)` Gauge-Operator (`K_hyp = 4`) + `S_ro` Self-Rollout + `SIGReg`.
    GopaMultiMode,
}

#[derive(Clone, Copy, Debug)]
pub struct GopaHyperParams {
    pub mode: GopaMode,
    pub k_hyp: usize,
    pub tau_op: f32,
    pub rollout_steps: usize, // S_ro (default 3; 0 disables rollout stages s >= 1)
    pub t_warm: usize,        // T_warm = 2000 steps
    pub lambda_max: f32,      // 0.22 (balanced with byte CE under max_grad_norm = 1.0)
    pub lambda_bal: f32,      // 0.05
    pub lambda_sig: f32,      // 0.05
    pub lambda_ver: f32,      // 0.15 (GOPA v0.2 Contrastive Transition-Consistency Verifier)
    pub tau_ver: f32,         // 0.15
    pub lambda_pond: f32,     // 0.02
    pub p_drop_word: f32,     // 0.05 during training, 0.0 during eval/gradcheck
    pub p_pred_max: f32,      // 0.12 scheduled rollout plan injection probability cap
    pub st_1hot_commitment: bool, // GOPA v0.2 Discrete ST 1-Hot Mode Commitment on (S^3_2)^B
}

impl Default for GopaHyperParams {
    fn default() -> Self {
        Self {
            mode: GopaMode::GopaMultiMode,
            k_hyp: 4,
            tau_op: 0.25,
            rollout_steps: 3,
            t_warm: 2000,
            lambda_max: 0.22,
            lambda_bal: 0.05,
            lambda_sig: 0.05,
            lambda_ver: 0.15,
            tau_ver: 0.15,
            lambda_pond: 0.02,
            p_drop_word: 0.05,
            p_pred_max: 0.12,
            st_1hot_commitment: true,
        }
    }
}

impl GopaHyperParams {
    pub fn c0_vanilla() -> Self {
        Self {
            mode: GopaMode::C0Vanilla,
            k_hyp: 1,
            rollout_steps: 0,
            lambda_max: 0.0,
            lambda_bal: 0.0,
            lambda_sig: 0.0,
            lambda_ver: 0.0,
            lambda_pond: 0.0,
            p_drop_word: 0.0,
            p_pred_max: 0.0,
            st_1hot_commitment: false,
            ..Self::default()
        }
    }

    pub fn c1_unimodal_jepa() -> Self {
        Self {
            mode: GopaMode::C1UnimodalJepa,
            k_hyp: 1,
            rollout_steps: 3,
            lambda_max: 0.22,
            lambda_bal: 0.0,
            lambda_sig: 0.05,
            lambda_ver: 0.15,
            lambda_pond: 0.02,
            p_drop_word: 0.05,
            p_pred_max: 0.12,
            st_1hot_commitment: false,
            ..Self::default()
        }
    }

    #[inline]
    pub fn lambda_op_at_step(&self, step: usize) -> f32 {
        if self.mode == GopaMode::C0Vanilla || self.lambda_max <= 0.0 {
            return 0.0;
        }
        if self.t_warm == 0 {
            return self.lambda_max;
        }
        let frac = ((step.max(1) as f32) / (self.t_warm as f32)).min(1.0);
        self.lambda_max * frac
    }

    #[inline]
    pub fn lambda_ver_at_step(&self, step: usize) -> f32 {
        if self.mode == GopaMode::C0Vanilla || self.lambda_ver <= 0.0 {
            return 0.0;
        }
        if self.t_warm == 0 {
            return self.lambda_ver;
        }
        let frac = ((step.max(1) as f32) / (self.t_warm as f32)).min(1.0);
        self.lambda_ver * frac
    }

    #[inline]
    pub fn p_pred_at_step(&self, step: usize) -> f32 {
        if self.mode == GopaMode::C0Vanilla || self.rollout_steps == 0 || self.p_pred_max <= 0.0 {
            return 0.0;
        }
        if self.t_warm == 0 {
            return self.p_pred_max;
        }
        let half = self.t_warm / 2;
        if step <= half {
            return 0.0;
        }
        let span = (self.t_warm - half).max(1) as f32;
        let frac = (((step - half) as f32) / span).clamp(0.0, 1.0);
        self.p_pred_max * frac
    }
}

/// Optional causal audit intervention on the committed Tier-3 latent orbit `\hat{z}_{1:M}` (`Gate G4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrbitIntervention {
    None,
    ZeroOrbit,
    ShuffleAcrossMacros(u64),
}

#[derive(Clone, Debug, Default)]
pub struct GopaStepStats {
    pub total_loss: f64,
    pub byte_ce_nats: f64,
    pub bpb: f64,
    pub l_op_base: f64,
    pub l_op_rollout: f64,
    pub l_bal: f64,
    pub l_sigreg: f64,
    pub l_verifier: f64,
    pub l_ponder: f64,
    pub avg_ponder_loops: f64,
    pub mode_usage: Vec<f32>,
    pub expert_util: [f32; 4],
    pub avg_b_per_macro: f64,
    pub rep_health: Option<RepresentationHealth>,
}

pub struct TrunkStageTape {
    pub m_max: usize,
    pub r_active: usize,
    pub prelude_tapes: Vec<SpinSwaTape>,
    pub core_step_tapes: Vec<LoopedCoreStepTape>,
    pub loop_unpad_states: Vec<Buf>,    // [r_active][nm * d3]
    pub loop_halt_normed: Vec<Buf>,     // [r_active][nm * d3]
    pub halt_lambdas: Vec<Vec<f32>>,    // [r_active][nm]
    pub halt_survivals: Vec<Vec<f32>>,  // [r_active][nm]
    pub halt_step_probs: Vec<Vec<f32>>, // [r_active][nm]
    pub h_core_mix: Buf,                // [nm * d3]
    pub coda_tapes: Vec<SpinSwaTape>,
    pub h_coda_unpad: Buf, // [nm * d3]
    pub h_trk: Buf,        // [nm * d3]
}

/// GOPA v0.2 Trunk-Decoupled Lightweight Latent Rollout Predictor (`s = 1 ..= S_ro`):
/// Advances latent context state `h_state` on `[nm, d3]` in pure Tensor-Core GEMMs (`0` Flash-SDPA,
/// `0` Shared-Bank MoE re-execution, `0` D2H syncs) so multi-step `Spin(4)` self-rollout incurs `< 8%` wall-clock cost!
pub struct LatentRolloutPredictor {
    pub d3: usize,
    pub norm_z: G02Param,   // [1, d3]
    pub norm_h: G02Param,   // [1, d3]
    pub w_z: G02Param,      // [d3, d3] (RC-Muon)
    pub w_h: G02Param,      // [d3, d3] (RC-Muon)
    pub w_out: G02Param,    // [d3, d3] (RC-Muon)
    pub norm_out: G02Param, // [1, d3]
}

pub struct LatentRolloutTape {
    pub z_in: Buf,
    pub h_in: Buf,
    pub zn: Buf,
    pub hn: Buf,
    pub u_pre: Buf,
    pub u_act: Buf,
    pub h_res: Buf,
}

impl LatentRolloutPredictor {
    pub fn new(d3: usize, rng: &mut Rng) -> Self {
        let std_d3 = 1.0 / (d3 as f32).sqrt();
        Self {
            d3,
            norm_z: G02Param::vector_fill(d3, 1.0),
            norm_h: G02Param::vector_fill(d3, 1.0),
            w_z: G02Param::matrix(d3, d3, std_d3, rng),
            w_h: G02Param::matrix(d3, d3, std_d3, rng),
            w_out: G02Param::matrix(d3, d3, 0.5 * std_d3, rng),
            norm_out: G02Param::vector_fill(d3, 1.0),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([
            &self.norm_z,
            &self.norm_h,
            &self.w_z,
            &self.w_h,
            &self.w_out,
            &self.norm_out,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.norm_z,
            &mut self.norm_h,
            &mut self.w_z,
            &mut self.w_h,
            &mut self.w_out,
            &mut self.norm_out,
        ]);
    }

    pub fn forward(
        &self,
        z_in: &Buf,
        h_in: &Buf,
        n_rows: usize,
        keep_tape: bool,
    ) -> (Buf, Option<LatentRolloutTape>) {
        let d3 = self.d3;
        let zn = backend::rmsnorm(z_in, &self.norm_z.w, n_rows, d3, 1e-6);
        let hn = backend::rmsnorm(h_in, &self.norm_h.w, n_rows, d3, 1e-6);
        let uz = backend::linear(&zn, &self.w_z.w, n_rows, d3, d3);
        let uh = backend::linear(&hn, &self.w_h.w, n_rows, d3, d3);
        let u_pre = backend::axpy(&uz, &uh, 1.0);
        let u_act = backend::relu2(&u_pre);
        let delta_h = backend::linear(&u_act, &self.w_out.w, n_rows, d3, d3);
        let h_res = backend::axpy(h_in, &delta_h, 1.0);
        let h_next = backend::rmsnorm(&h_res, &self.norm_out.w, n_rows, d3, 1e-6);

        let tape = if keep_tape {
            Some(LatentRolloutTape {
                z_in: clone_buf(z_in),
                h_in: clone_buf(h_in),
                zn,
                hn,
                u_pre,
                u_act,
                h_res,
            })
        } else {
            None
        };
        (h_next, tape)
    }

    pub fn backward(&mut self, dh_next: &Buf, tp: &LatentRolloutTape, n_rows: usize) -> (Buf, Buf) {
        let d3 = self.d3;
        let dh_res = backend::rmsnorm_backward(
            &tp.h_res,
            &self.norm_out.w,
            dh_next,
            &mut self.norm_out.g,
            n_rows,
            d3,
            1e-6,
        );
        let du_act = backend::linear_backward(
            &dh_res,
            &tp.u_act,
            &self.w_out.w,
            &mut self.w_out.g,
            n_rows,
            d3,
            d3,
        );
        let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
        let dzn = backend::linear_backward(
            &du_pre,
            &tp.zn,
            &self.w_z.w,
            &mut self.w_z.g,
            n_rows,
            d3,
            d3,
        );
        let dhn = backend::linear_backward(
            &du_pre,
            &tp.hn,
            &self.w_h.w,
            &mut self.w_h.g,
            n_rows,
            d3,
            d3,
        );
        let dz_in = backend::rmsnorm_backward(
            &tp.z_in,
            &self.norm_z.w,
            &dzn,
            &mut self.norm_z.g,
            n_rows,
            d3,
            1e-6,
        );
        let dh_in_branch = backend::rmsnorm_backward(
            &tp.h_in,
            &self.norm_h.w,
            &dhn,
            &mut self.norm_h.g,
            n_rows,
            d3,
            1e-6,
        );
        let dh_in = backend::axpy(&dh_res, &dh_in_branch, 1.0);
        (dz_in, dh_in)
    }
}

pub struct RolloutStageRecord {
    pub trunk_tape: Option<TrunkStageTape>,
    pub ro_tape: Option<LatentRolloutTape>,
    pub op_tape: OperatorStepTape,
    pub pi: Buf,
    pub de_hat_loss: Buf,
    pub dlogits_loss: Buf,
    pub prior_sel_tape: Option<ModeSelectTape>,
}

pub struct GopaTier3Trunk {
    pub d1: usize,
    pub d2: usize,
    pub d3: usize,
    pub n_blocks: usize,

    pub encoder: ClauseFiberEncoder,
    pub z_bos_raw: G02Param, // [1, d3] -> projected onto (S^3_2)^B

    pub prelude: Vec<SpinSwaBlock>,
    pub core_blocks: Vec<LoopedCoreBlock>,
    pub loop_emb: G02Param,    // [MAX_LOOPS * d3]
    pub beta_write: G02Param,  // [MAX_LOOPS * 4]
    pub lambda_loop: G02Param, // [MAX_LOOPS]

    // Stick-Breaking Dynamic Halting Head
    pub norm_halt: G02Param, // [1, d3]
    pub w_halt: G02Param,    // [1, d3]
    pub b_halt: G02Param,    // [1, MAX_LOOPS]

    pub coda: Vec<SpinSwaBlock>,
    pub norm_out: G02Param, // [1, d3]

    pub ro_pred: LatentRolloutPredictor,
    pub op_head: GaugeOperatorHead,
    pub w_to_t2: G02Param,        // [d2, d3] (RC-Muon)
    pub w_to_t2_slots: G02Param,  // [MAX_W_PER_MACRO * d2, d3] (RC-Muon)
    pub w_to_t1_direct: G02Param, // [MAX_W_PER_MACRO * d1, d3] (RC-Muon)
}

impl GopaTier3Trunk {
    pub fn new(spec: &Galois02Spec, k_hyp: usize, rng: &mut Rng) -> Self {
        let d1 = spec.d1;
        let d2 = spec.d2;
        let d3 = spec.d3;
        assert_eq!(d3 % 4, 0);
        let n_blocks = d3 / 4;
        let std_d3 = 1.0 / (d3 as f32).sqrt();
        let eff_layers = spec.n_prelude + spec.n_core * spec.default_loops.max(1) + spec.n_coda;
        let dscale = 1.0 / ((2 * eff_layers.max(1)) as f32).sqrt();

        let encoder = ClauseFiberEncoder::new(d2, d3, rng);
        let z_bos_raw = G02Param::vector_normal(d3, std_d3, rng);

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

        let ro_pred = LatentRolloutPredictor::new(d3, rng);
        let op_head = GaugeOperatorHead::new(d3, k_hyp, rng);

        Self {
            d1,
            d2,
            d3,
            n_blocks,
            encoder,
            z_bos_raw,
            prelude,
            core_blocks,
            loop_emb: G02Param::vector_normal(MAX_LOOPS * d3, 0.25 * std_d3, rng),
            beta_write,
            lambda_loop: G02Param::vector_fill(MAX_LOOPS, 0.65),
            norm_halt: G02Param::vector_fill(d3, 1.0),
            w_halt: G02Param::embed_or_head(1, d3, 0.15 * std_d3, rng),
            b_halt: G02Param::vector_fill(MAX_LOOPS, -0.4),
            coda,
            norm_out: G02Param::vector_fill(d3, 1.0),
            ro_pred,
            op_head,
            w_to_t2: G02Param::matrix(d2, d3, std_d3, rng),
            w_to_t2_slots: G02Param::matrix(MAX_W_PER_MACRO * d2, d3, std_d3, rng),
            w_to_t1_direct: G02Param::matrix(MAX_W_PER_MACRO * d1, d3, std_d3, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        self.encoder.collect_params(out);
        out.push(&self.z_bos_raw);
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
            &self.norm_halt,
            &self.w_halt,
            &self.b_halt,
        ]);
        for blk in &self.coda {
            blk.collect_params(out);
        }
        out.push(&self.norm_out);
        self.ro_pred.collect_params(out);
        self.op_head.collect_params(out);
        out.extend([&self.w_to_t2, &self.w_to_t2_slots, &self.w_to_t1_direct]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        self.encoder.collect_params_mut(out);
        out.push(&mut self.z_bos_raw);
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
            &mut self.norm_halt,
            &mut self.w_halt,
            &mut self.b_halt,
        ]);
        for blk in &mut self.coda {
            blk.collect_params_mut(out);
        }
        out.push(&mut self.norm_out);
        self.ro_pred.collect_params_mut(out);
        self.op_head.collect_params_mut(out);
        out.extend([
            &mut self.w_to_t2,
            &mut self.w_to_t2_slots,
            &mut self.w_to_t1_direct,
        ]);
    }

    /// Slot-specific macro readout + 1-Hop Direct Tier-3 -> Tier-1 Highway matching Galois-02 backbone.
    pub fn forward_readout_slotted(
        &self,
        z_plan: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> (Buf, Buf, Buf) {
        let nm = tb.total_macros;
        let nw = tb.total_words;
        let d1 = self.d1;
        let d2 = self.d2;
        let d3 = self.d3;
        let z_macro_d2 = backend::linear(z_plan, &self.w_to_t2.w, nm, d3, d2);
        let z_slots_d2 =
            backend::linear(z_plan, &self.w_to_t2_slots.w, nm, d3, MAX_W_PER_MACRO * d2);
        let z_word_slot_d2 = g02_ffi::slot_pack_bwd(
            &z_slots_d2,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            MAX_W_PER_MACRO,
            d2,
        );
        let z_slots_d1 =
            backend::linear(z_plan, &self.w_to_t1_direct.w, nm, d3, MAX_W_PER_MACRO * d1);
        let z_word_t1_direct = g02_ffi::slot_pack_bwd(
            &z_slots_d1,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            MAX_W_PER_MACRO,
            d1,
        );
        (z_macro_d2, z_word_slot_d2, z_word_t1_direct)
    }

    pub fn backward_readout_slotted(
        &mut self,
        z_plan: &Buf,
        dz_macro_d2: &Buf,
        dz_word_slot_d2: &Buf,
        dz_word_t1_direct: &Buf,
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
            z_plan,
            &self.w_to_t2.w,
            &mut self.w_to_t2.g,
            nm,
            d3,
            d2,
        );
        let dz_slots_d2 = g02_ffi::slot_pack_fwd(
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
            z_plan,
            &self.w_to_t2_slots.w,
            &mut self.w_to_t2_slots.g,
            nm,
            d3,
            MAX_W_PER_MACRO * d2,
        );
        let dz_slots_d1 = g02_ffi::slot_pack_fwd(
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
            z_plan,
            &self.w_to_t1_direct.w,
            &mut self.w_to_t1_direct.g,
            nm,
            d3,
            MAX_W_PER_MACRO * d1,
        );
        let dh_sum = backend::axpy(&dh_ctx, &dh_slots_d2, 1.0);
        backend::axpy(&dh_sum, &dh_slots_d1, 1.0)
    }

    /// Runs 1 complete causal Trunk stage (`Prelude -> LoopedCore + ACT Halting -> Coda`)
    /// returning `(z_prev [nm, d3] in (S^3_2)^B, h_trk [nm, d3], l_ponder, expert_util, Option<TrunkStageTape>)`.
    pub fn forward_trunk_stage(
        &self,
        x_shifted: &Buf,
        tb: &TreeBatch,
        r_loops: usize,
        keep_tape: bool,
        collect_telem: bool,
    ) -> (Buf, Buf, f64, [f32; 4], Option<TrunkStageTape>) {
        let d3 = self.d3;
        let nm = tb.total_macros;
        let r_active = r_loops.clamp(1, MAX_LOOPS);

        let (mut h_pad, m_max) = pad_ragged_sequences(x_shifted, &tb.seq_macro_offs, d3);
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

        let b_halt_all = if r_active > 1 {
            self.b_halt.w.to_vec()
        } else {
            Vec::new()
        };

        let mut core_step_tapes = if keep_tape {
            Vec::with_capacity(r_active * self.core_blocks.len())
        } else {
            Vec::new()
        };
        let mut loop_unpad_states = Vec::with_capacity(r_active);
        let mut loop_halt_normed = Vec::with_capacity(r_active);
        let mut halt_lambdas = Vec::with_capacity(r_active);

        let mut prev_bank: Option<Buf> = None;
        let zero_bal_bias = Buf::zeros(4);
        let mut expert_acc = [0.0f64; 4];
        let mut expert_cnt = 0usize;

        for r in 0..r_active {
            for (ell, blk) in self.core_blocks.iter().enumerate() {
                let (nh, bank_out, probs4, tp) = blk.forward_step_fast(
                    &h_pad,
                    &self.loop_emb.w,
                    &self.beta_write.w,
                    &self.lambda_loop.w,
                    &zero_bal_bias,
                    prev_bank.as_ref(),
                    tb.batch_size,
                    m_max,
                    r,
                    ell,
                    keep_tape,
                );
                h_pad = nh;
                prev_bank = Some(bank_out);
                if collect_telem {
                    let pv = probs4.to_vec();
                    for b in 0..tb.batch_size {
                        let m_len = (tb.seq_macro_offs[b + 1] - tb.seq_macro_offs[b]) as usize;
                        for m in 0..m_len {
                            let idx = (b * m_max + m) * 4;
                            for e in 0..4 {
                                expert_acc[e] += pv[idx + e] as f64;
                            }
                            expert_cnt += 1;
                        }
                    }
                }
                if let Some(t) = tp {
                    core_step_tapes.push(t);
                }
            }

            let h_r_unpad = unpad_ragged_sequences(&h_pad, &tb.seq_macro_offs, m_max, d3);
            if r_active > 1 {
                let h_r_hn = backend::rmsnorm(&h_r_unpad, &self.norm_halt.w, nm, d3, 1e-6);
                let raw_h = backend::linear(&h_r_hn, &self.w_halt.w, nm, d3, 1).to_vec();
                let bh_r = b_halt_all[r];
                let lam_vec: Vec<f32> = raw_h
                    .into_iter()
                    .map(|x| 1.0 / (1.0 + (-(x + bh_r)).exp()))
                    .collect();
                loop_halt_normed.push(h_r_hn);
                halt_lambdas.push(lam_vec);
            }
            loop_unpad_states.push(h_r_unpad);
        }

        // Stick-breaking ACT weighting across loops r = 0..r_active (`0` host sync when `r_active == 1`!)
        let (h_core_mix, l_ponder, halt_survivals, halt_step_probs) = if r_active == 1 {
            (
                clone_buf(&loop_unpad_states[0]),
                1.0f64,
                Vec::new(),
                Vec::new(),
            )
        } else {
            let mut surv = vec![1.0f32; nm];
            let mut halt_survivals = Vec::with_capacity(r_active);
            let mut halt_step_probs = Vec::with_capacity(r_active);
            let mut ponder_sum = 0.0f64;

            for r in 0..r_active {
                halt_survivals.push(surv.clone());
                let mut pr = vec![0.0f32; nm];
                if r + 1 < r_active {
                    for m in 0..nm {
                        let s_m = surv[m];
                        let l_m = halt_lambdas[r][m];
                        pr[m] = s_m * l_m;
                        surv[m] = s_m * (1.0 - l_m);
                        ponder_sum += ((r + 1) as f64) * (pr[m] as f64);
                    }
                } else {
                    for m in 0..nm {
                        pr[m] = surv[m];
                        ponder_sum += ((r + 1) as f64) * (pr[m] as f64);
                    }
                }
                halt_step_probs.push(pr);
            }
            let l_ponder = ponder_sum / (nm.max(1) as f64);

            let mut h_core_host = vec![0.0f32; nm * d3];
            for r in 0..r_active {
                let hr_v = loop_unpad_states[r].to_vec();
                let pr = &halt_step_probs[r];
                for m in 0..nm {
                    let w_m = pr[m];
                    let row_dst = &mut h_core_host[m * d3..(m + 1) * d3];
                    let row_src = &hr_v[m * d3..(m + 1) * d3];
                    for d in 0..d3 {
                        row_dst[d] += w_m * row_src[d];
                    }
                }
            }
            (
                Buf::from_slice(&h_core_host),
                l_ponder,
                halt_survivals,
                halt_step_probs,
            )
        };
        let z_prev = ffi::sphere2_norm_fwd(&h_core_mix, nm * self.n_blocks);

        // Coda blocks on h_core_mix -> h_trk
        let (mut h_coda_pad, m_max2) = pad_ragged_sequences(&h_core_mix, &tb.seq_macro_offs, d3);
        debug_assert_eq!(m_max2, m_max);
        let mut coda_tapes = if keep_tape {
            Vec::with_capacity(self.coda.len())
        } else {
            Vec::new()
        };
        for blk in &self.coda {
            let (nh, tp) = blk.forward(&h_coda_pad, tb.batch_size, m_max, keep_tape);
            h_coda_pad = nh;
            if let Some(t) = tp {
                coda_tapes.push(t);
            }
        }
        let h_coda_unpad = unpad_ragged_sequences(&h_coda_pad, &tb.seq_macro_offs, m_max, d3);
        let h_trk = backend::rmsnorm(&h_coda_unpad, &self.norm_out.w, nm, d3, 1e-6);

        let inv_ec = if expert_cnt > 0 {
            1.0 / (expert_cnt as f64)
        } else {
            0.25
        };
        let expert_util = if expert_cnt > 0 {
            [
                (expert_acc[0] * inv_ec) as f32,
                (expert_acc[1] * inv_ec) as f32,
                (expert_acc[2] * inv_ec) as f32,
                (expert_acc[3] * inv_ec) as f32,
            ]
        } else {
            [0.25; 4]
        };

        let tape = if keep_tape {
            Some(TrunkStageTape {
                m_max,
                r_active,
                prelude_tapes,
                core_step_tapes,
                loop_unpad_states,
                loop_halt_normed,
                halt_lambdas,
                halt_survivals,
                halt_step_probs,
                h_core_mix,
                coda_tapes,
                h_coda_unpad,
                h_trk: clone_buf(&h_trk),
            })
        } else {
            None
        };
        (z_prev, h_trk, l_ponder, expert_util, tape)
    }

    /// Exact analytical adjoint of `forward_trunk_stage` (`dz_prev_opt`, `dh_trk`, `lambda_pond` -> `dx_shifted`).
    pub fn backward_trunk_stage(
        &mut self,
        dz_prev_opt: Option<&Buf>,
        dh_trk: &Buf,
        lambda_pond: f32,
        tp: &TrunkStageTape,
        tb: &TreeBatch,
    ) -> Buf {
        let d3 = self.d3;
        let nm = tb.total_macros;
        let r_active = tp.r_active;

        // 1. Coda & norm_out backward -> dh_core_from_coda
        let dh_coda_unpad = backend::rmsnorm_backward(
            &tp.h_coda_unpad,
            &self.norm_out.w,
            dh_trk,
            &mut self.norm_out.g,
            nm,
            d3,
            1e-6,
        );
        let (mut dh_coda_pad, m_max) = pad_ragged_sequences(&dh_coda_unpad, &tb.seq_macro_offs, d3);
        debug_assert_eq!(m_max, tp.m_max);
        for (blk, blk_tp) in self.coda.iter_mut().rev().zip(tp.coda_tapes.iter().rev()) {
            dh_coda_pad = blk.backward(&dh_coda_pad, blk_tp);
        }
        let mut dh_core_mix =
            unpad_ragged_sequences(&dh_coda_pad, &tb.seq_macro_offs, tp.m_max, d3);

        // Add gradient from z_prev = Sphere_2(h_core_mix) if active
        if let Some(dz_prev) = dz_prev_opt {
            let dh_from_z = ffi::sphere2_norm_bwd(&tp.h_core_mix, dz_prev, nm * self.n_blocks);
            dh_core_mix = backend::axpy(&dh_core_mix, &dh_from_z, 1.0);
        }

        // 2. Stick-breaking ACT + Ponder loss backward -> dh_loop_ext[r] & halting params (`0` host sync when `r_active == 1`!)
        let dh_loop_ext: Vec<Buf> = if r_active == 1 {
            vec![dh_core_mix]
        } else {
            let dh_core_v = dh_core_mix.to_vec();
            let mut dp = vec![vec![0.0f64; nm]; r_active];
            let mut dh_ext: Vec<Buf> = Vec::with_capacity(r_active);
            let pond_scale = (lambda_pond as f64) / (nm.max(1) as f64);

            for r in 0..r_active {
                let hr_v = tp.loop_unpad_states[r].to_vec();
                let pr = &tp.halt_step_probs[r];
                let mut dhr = vec![0.0f32; nm * d3];
                for m in 0..nm {
                    let pm = pr[m];
                    let mut dot = 0.0f64;
                    for d in 0..d3 {
                        let g = dh_core_v[m * d3 + d];
                        dhr[m * d3 + d] = pm * g;
                        dot += (g as f64) * (hr_v[m * d3 + d] as f64);
                    }
                    dp[r][m] = dot + pond_scale * ((r + 1) as f64);
                }
                dh_ext.push(Buf::from_slice(&dhr));
            }

            let mut ds = dp[r_active - 1].clone();
            let mut db_halt_acc = self.b_halt.g.to_vec();
            for r in (0..(r_active - 1)).rev() {
                let mut dlogit = vec![0.0f32; nm];
                let mut db_r = 0.0f64;
                for m in 0..nm {
                    let lam_m = tp.halt_lambdas[r][m] as f64;
                    let surv_m = tp.halt_survivals[r][m] as f64;
                    let dlam = surv_m * (dp[r][m] - ds[m]);
                    let dl = dlam * lam_m * (1.0 - lam_m);
                    dlogit[m] = dl as f32;
                    db_r += dl;
                    ds[m] = lam_m * dp[r][m] + (1.0 - lam_m) * ds[m];
                }
                db_halt_acc[r] += db_r as f32;
                let dlogit_buf = Buf::from_slice(&dlogit);
                let dh_hn = backend::linear_backward(
                    &dlogit_buf,
                    &tp.loop_halt_normed[r],
                    &self.w_halt.w,
                    &mut self.w_halt.g,
                    nm,
                    d3,
                    1,
                );
                let dhr_halt = backend::rmsnorm_backward(
                    &tp.loop_unpad_states[r],
                    &self.norm_halt.w,
                    &dh_hn,
                    &mut self.norm_halt.g,
                    nm,
                    d3,
                    1e-6,
                );
                dh_ext[r] = backend::axpy(&dh_ext[r], &dhr_halt, 1.0);
            }
            self.b_halt.g = Buf::from_slice(&db_halt_acc);
            dh_ext
        };

        // 3. Reverse across all `r_active * n_core` Shared-Bank Looped Core steps
        let mut dh_pad = Buf::zeros(tb.batch_size * tp.m_max * d3);
        let mut dbank_carry: Option<Buf> = None;
        let n_core = self.core_blocks.len();

        for r in (0..r_active).rev() {
            let (dh_ext_pad, _) = pad_ragged_sequences(&dh_loop_ext[r], &tb.seq_macro_offs, d3);
            dh_pad = backend::axpy(&dh_pad, &dh_ext_pad, 1.0);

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
        }

        // 4. Prelude backward
        for (blk, blk_tp) in self
            .prelude
            .iter_mut()
            .rev()
            .zip(tp.prelude_tapes.iter().rev())
        {
            dh_pad = blk.backward(&dh_pad, blk_tp);
        }

        unpad_ragged_sequences(&dh_pad, &tb.seq_macro_offs, tp.m_max, d3)
    }

    /// Runs incremental/speculative Trunk step on `[1, seq_len, d3]` clause fibers, reading and
    /// writing `ReversibleSharedBank` at the final position `pos = seq_len - 1` with optional
    /// dynamic halting (`p^{halt}_{pos, r} > halt_threshold`).
    /// Returns `(z_prev_last [1, d3], h_trk_last [1, d3], p_halt_final, loops_used, ovw_cost_sum)`.
    pub fn forward_single_clause_revbank(
        &self,
        seq_fibers: &Buf, // [1, seq_len, d3]
        seq_len: usize,
        bank: &mut ReversibleSharedBank,
        max_loops: usize,
        halt_threshold: Option<f32>,
        record_undo: bool,
    ) -> (Buf, Buf, f32, usize, f32) {
        let d3 = self.d3;
        let last_off = (seq_len - 1) * d3;
        let r_cap = max_loops.clamp(1, MAX_LOOPS);

        let mut h_seq = clone_buf(seq_fibers);
        for blk in &self.prelude {
            let (nh, _) = blk.forward(&h_seq, 1, seq_len, false);
            h_seq = nh;
        }

        let le_all = self.loop_emb.w.to_vec();
        let bw_all = self.beta_write.w.to_vec();
        let b_halt_all = self.b_halt.w.to_vec();

        let mut ovw_total = 0.0f32;
        let mut p_halt_final = 1.0f32;
        let mut loops_used = 0usize;

        for r in 0..r_cap {
            loops_used = r + 1;
            let le_r = &le_all[r * d3..(r + 1) * d3];
            let bw_r = Buf::from_slice(&bw_all[r * 4..(r + 1) * 4]);

            for blk in &self.core_blocks {
                // 1. Causal Spin-VO-RoPE SWA across the local clause window `0..seq_len`
                let h1 = backend::rmsnorm(&h_seq, &blk.norm1.w, seq_len, d3, 1e-6);
                let qkv = backend::linear(&h1, &blk.w_qkv.w, seq_len, d3, 3 * d3);
                let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, seq_len, d3);
                let omega_raw = backend::linear(&h1, &blk.w_omega.w, seq_len, d3, blk.omega_dim);
                let (q_spin, k_spin, v_spin, spin_tape) = backend::spin_qkv_fwd_mode(
                    &q_raw,
                    &k_raw,
                    &v_raw,
                    &omega_raw,
                    None,
                    None,
                    1,
                    seq_len,
                    blk.n_heads,
                    blk.n_heads,
                    blk.head_dim,
                    blk.rope_base,
                    1,
                    0.25,
                    3,
                );
                let (o_sdpa, _) = backend::online_sdpa_fwd_lse_batched(
                    &q_spin,
                    &k_spin,
                    &v_spin,
                    1,
                    seq_len,
                    blk.n_heads,
                    blk.head_dim,
                    Some(blk.window),
                );
                let o_pull = backend::spin_o_pullback_fwd(
                    &o_sdpa,
                    &spin_tape,
                    1,
                    seq_len,
                    blk.n_heads,
                    blk.head_dim,
                );
                let swa_proj = backend::linear(&o_pull, &blk.w_o_swa.w, seq_len, d3, d3);

                // 2. Reversible Shared-Bank 4-Expert Read/Write on current clause `pos = seq_len - 1`
                let mut h1_last = Buf::uninit(d3);
                h1_last.copy_range_from(0, &h1, last_off, d3);
                let h_routed_last = backend::axpy(&h1_last, &Buf::from_slice(le_r), 1.0);

                let q_mem = backend::linear(&h_routed_last, &blk.w_q_mem.w, 1, d3, blk.d_mem);
                let k_mem = backend::linear(&h1_last, &blk.w_k_mem.w, 1, d3, blk.d_mem);
                let v_mem = backend::linear(&h1_last, &blk.w_v_mem.w, 1, d3, blk.d_mem);
                let router_logits = backend::linear(&h_routed_last, &blk.w_router.w, 1, d3, 4);
                let write_raw =
                    backend::linear(&h_routed_last, &blk.w_write_gate.w, 1, d3, blk.h_mem);

                let (y_mem_last, _p4, ovw_step) = bank.step_read_write(
                    &q_mem,
                    &k_mem,
                    &v_mem,
                    &blk.theta_qaks.w,
                    &router_logits,
                    &write_raw,
                    &bw_r,
                    record_undo,
                );
                ovw_total += ovw_step;
                let mem_proj_last = backend::linear(&y_mem_last, &blk.w_o_mem.w, 1, blk.d_mem, d3);

                // Merge SWA + last-position Shared-Bank readout
                let mut mem_padded = Buf::zeros(seq_len * d3);
                mem_padded.copy_range_from(last_off, &mem_proj_last, 0, d3);
                let x_after_swa = backend::axpy(&h_seq, &swa_proj, 1.0);
                let x_mid = backend::axpy(&x_after_swa, &mem_padded, 1.0);

                // 3. ReLU² FFN
                let h2 = backend::rmsnorm(&x_mid, &blk.norm2.w, seq_len, d3, 1e-6);
                let u_pre = backend::linear(&h2, &blk.w_up.w, seq_len, d3, blk.ffn_dim);
                let u_act = backend::relu2(&u_pre);
                let ffn_out = backend::linear(&u_act, &blk.w_down.w, seq_len, blk.ffn_dim, d3);
                h_seq = backend::axpy(&x_mid, &ffn_out, 1.0);
            }

            let mut h_last = Buf::uninit(d3);
            h_last.copy_range_from(0, &h_seq, last_off, d3);
            let h_hn = backend::rmsnorm(&h_last, &self.norm_halt.w, 1, d3, 1e-6);
            let raw_h = backend::linear(&h_hn, &self.w_halt.w, 1, d3, 1).to_vec()[0];
            let p_halt = 1.0 / (1.0 + (-(raw_h + b_halt_all[r])).exp());
            p_halt_final = p_halt;
            if let Some(th) = halt_threshold {
                if p_halt > th {
                    break;
                }
            }
        }

        let mut h_core_last = Buf::uninit(d3);
        h_core_last.copy_range_from(0, &h_seq, last_off, d3);
        let z_prev_last = ffi::sphere2_norm_fwd(&h_core_last, self.n_blocks);

        for blk in &self.coda {
            let (nh, _) = blk.forward(&h_seq, 1, seq_len, false);
            h_seq = nh;
        }
        let mut h_coda_last = Buf::uninit(d3);
        h_coda_last.copy_range_from(0, &h_seq, last_off, d3);
        let h_trk_last = backend::rmsnorm(&h_coda_last, &self.norm_out.w, 1, d3, 1e-6);

        (z_prev_last, h_trk_last, p_halt_final, loops_used, ovw_total)
    }
}

pub struct GopaModel {
    pub spec: Galois02Spec,
    pub hp: GopaHyperParams,
    pub tier1: Tier1Wing,
    pub tier2: Tier2Wing,
    pub tier3: GopaTier3Trunk,
}

impl GopaModel {
    pub fn new(spec: Galois02Spec, hp: GopaHyperParams, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let tier1 = Tier1Wing::new(&spec, &mut rng);
        let tier2 = Tier2Wing::new(&spec, &mut rng);
        let tier3 = GopaTier3Trunk::new(&spec, hp.k_hyp, &mut rng);
        Self {
            spec,
            hp,
            tier1,
            tier2,
            tier3,
        }
    }

    pub fn collect_params(&self) -> Vec<&G02Param> {
        let mut out = Vec::new();
        self.tier1.collect_params(&mut out);
        self.tier2.collect_params(&mut out);
        self.tier3.collect_params(&mut out);
        out
    }

    pub fn collect_params_mut(&mut self) -> Vec<&mut G02Param> {
        let mut out = Vec::new();
        self.tier1.collect_params_mut(&mut out);
        self.tier2.collect_params_mut(&mut out);
        self.tier3.collect_params_mut(&mut out);
        out
    }

    pub fn exact_unique_params(&self) -> usize {
        self.collect_params().iter().map(|p| p.w.len()).sum()
    }

    pub fn zero_grad(&mut self) {
        let mut params = self.collect_params_mut();
        let mut grads: Vec<&mut Buf> = params.iter_mut().map(|p| &mut p.g).collect();
        backend::multi_zero_grad(&mut grads);
    }

    /// Builds valid transition mask `[nm]` for rollout stage `s` (`1.0` for `m_local >= min_offset`).
    fn build_transition_mask(tb: &TreeBatch, min_offset: usize) -> Buf {
        let mut mask = vec![0.0f32; tb.total_macros];
        for b in 0..tb.batch_size {
            let s0 = tb.seq_macro_offs[b] as usize;
            let s1 = tb.seq_macro_offs[b + 1] as usize;
            let len = s1 - s0;
            if len == 0 {
                continue;
            }
            let eff_min = if len > min_offset {
                min_offset
            } else {
                len.saturating_sub(1)
            };
            for m in eff_min..len {
                mask[s0 + m] = 1.0;
            }
        }
        Buf::from_slice(&mask)
    }

    /// Tier-2 Right forward with optional local word-history dropout `p_drop` (`Section 3.4`),
    /// masking `w_prev` while leaving Delayed `U-MES-KV` (`m' <= M - 2`) 100% intact.
    #[allow(dead_code)]
    fn tier2_forward_right_gopa(
        &self,
        w_left: &Buf,
        z_macro_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        word_keep_mask: Option<&[f32]>,
        keep_tape: bool,
    ) -> (Buf, Option<Tier2RightTape>) {
        let Some(wmask) = word_keep_mask else {
            return self
                .tier2
                .forward_right(w_left, z_macro_d2, tb, tdev, keep_tape);
        };

        let d2 = self.tier2.d2;
        let nw = tb.total_words;
        let w_umes_n = backend::rmsnorm(w_left, &self.tier2.norm_umes_w.w, nw, d2, 1e-6);
        let k_write = backend::linear(&w_umes_n, &self.tier2.w_umes_k.w, nw, d2, UMES_TOTAL_DIM);
        let v_write = backend::linear(&w_umes_n, &self.tier2.w_umes_v.w, nw, d2, UMES_TOTAL_DIM);
        let beta_raw = backend::linear(&w_umes_n, &self.tier2.w_umes_beta.w, nw, d2, 4);

        let w_prev_raw = shift_right_per_seq(w_left, &self.tier2.w_bos.w, &tb.seq_word_offs, d2);
        let wmask_buf = Buf::from_slice(wmask);
        let w_prev = ffi::scale_rows(&w_prev_raw, &wmask_buf, nw, d2);
        let w_prev_proj = backend::linear(&w_prev, &self.tier2.w_prev_word.w, nw, d2, d2);
        let r_in_flat = g02_ffi::parent_bcast_add_fwd(
            z_macro_d2,
            &self.tier2.word_slot_emb.w,
            &w_prev_proj,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            MAX_W_PER_MACRO,
            d2,
        );

        let (mut r_pad, w_max) = pad_ragged_sequences(&r_in_flat, &tb.seq_word_offs, d2);
        let mut pre_tapes = if keep_tape {
            Vec::with_capacity(self.tier2.n_pre_right)
        } else {
            Vec::new()
        };
        for blk in &self.tier2.right_blocks[..self.tier2.n_pre_right] {
            let (next_r, tp) = blk.forward(&r_pad, tb.batch_size, w_max, keep_tape);
            r_pad = next_r;
            if let Some(t) = tp {
                pre_tapes.push(t);
            }
        }
        let r_mid = unpad_ragged_sequences(&r_pad, &tb.seq_word_offs, w_max, d2);

        let r_qn = backend::rmsnorm(&r_mid, &self.tier2.norm_umes_q.w, nw, d2, 1e-6);
        let q_read = backend::linear(&r_qn, &self.tier2.w_umes_q.w, nw, d2, UMES_TOTAL_DIM);
        let (y_copy, umes_tape_opt, _fk, _fv) = g02_ffi::delayed_umes_fwd(
            &q_read,
            &k_write,
            &v_write,
            &beta_raw,
            &self.tier2.umes_proto.w,
            &self.tier2.umes_init_k.w,
            &self.tier2.umes_init_v.w,
            false,
            tdev,
            tb.batch_size,
            nw,
            tb.total_macros,
            keep_tape,
        );
        let copy_proj = backend::linear(&y_copy, &self.tier2.w_umes_out.w, nw, UMES_TOTAL_DIM, d2);
        let r_fused = backend::axpy(&r_mid, &copy_proj, 1.0);

        let n_post = self.tier2.right_blocks.len() - self.tier2.n_pre_right;
        let mut post_tapes = if keep_tape {
            Vec::with_capacity(n_post)
        } else {
            Vec::new()
        };
        let r_out = if n_post > 0 {
            let (mut rp2, _) = pad_ragged_sequences(&r_fused, &tb.seq_word_offs, d2);
            for blk in &self.tier2.right_blocks[self.tier2.n_pre_right..] {
                let (next_r, tp) = blk.forward(&rp2, tb.batch_size, w_max, keep_tape);
                rp2 = next_r;
                if let Some(t) = tp {
                    post_tapes.push(t);
                }
            }
            unpad_ragged_sequences(&rp2, &tb.seq_word_offs, w_max, d2)
        } else {
            r_fused
        };

        let r_norm = backend::rmsnorm(&r_out, &self.tier2.norm_to_t1.w, nw, d2, 1e-6);
        let u_word_d1 = backend::linear(&r_norm, &self.tier2.w_to_t1.w, nw, d2, self.tier2.d1);

        let tape = umes_tape_opt.map(|umes_tape| Tier2RightTape {
            w_umes_n,
            k_write,
            v_write,
            beta_raw,
            w_prev,
            w_max,
            pre_tapes,
            r_mid,
            r_qn,
            q_read,
            umes_tape,
            y_copy,
            post_tapes,
            r_out,
            r_norm,
        });
        (u_word_d1, tape)
    }

    #[allow(dead_code)]
    fn tier2_backward_right_gopa(
        &mut self,
        du_word_d1: &Buf,
        w_left: &Buf,
        tp: &Tier2RightTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        word_keep_mask: Option<&[f32]>,
    ) -> (Buf, Buf) {
        let Some(wmask) = word_keep_mask else {
            return self.tier2.backward_right(du_word_d1, w_left, tp, tb, tdev);
        };
        let d2 = self.tier2.d2;
        let nw = tb.total_words;

        let dr_norm = backend::linear_backward(
            du_word_d1,
            &tp.r_norm,
            &self.tier2.w_to_t1.w,
            &mut self.tier2.w_to_t1.g,
            nw,
            d2,
            self.tier2.d1,
        );
        let dr_out = backend::rmsnorm_backward(
            &tp.r_out,
            &self.tier2.norm_to_t1.w,
            &dr_norm,
            &mut self.tier2.norm_to_t1.g,
            nw,
            d2,
            1e-6,
        );

        let dr_fused = if self.tier2.right_blocks.len() > self.tier2.n_pre_right {
            let (mut dr_pad, _) = pad_ragged_sequences(&dr_out, &tb.seq_word_offs, d2);
            for (blk, blk_tp) in self.tier2.right_blocks[self.tier2.n_pre_right..]
                .iter_mut()
                .rev()
                .zip(tp.post_tapes.iter().rev())
            {
                dr_pad = blk.backward(&dr_pad, blk_tp);
            }
            unpad_ragged_sequences(&dr_pad, &tb.seq_word_offs, tp.w_max, d2)
        } else {
            dr_out
        };

        let dy_copy = backend::linear_backward(
            &dr_fused,
            &tp.y_copy,
            &self.tier2.w_umes_out.w,
            &mut self.tier2.w_umes_out.g,
            nw,
            UMES_TOTAL_DIM,
            d2,
        );
        let (dq_read, dk_write, dv_write, dbeta_raw) = g02_ffi::delayed_umes_bwd(
            &tp.q_read,
            &tp.k_write,
            &tp.v_write,
            &tp.beta_raw,
            &self.tier2.umes_proto.w,
            &tp.umes_tape,
            &dy_copy,
            tdev,
            &mut self.tier2.umes_proto.g,
            &mut self.tier2.umes_init_k.g,
            &mut self.tier2.umes_init_v.g,
            tb.batch_size,
            nw,
        );
        let dr_qn = backend::linear_backward(
            &dq_read,
            &tp.r_qn,
            &self.tier2.w_umes_q.w,
            &mut self.tier2.w_umes_q.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dr_mid_q = backend::rmsnorm_backward(
            &tp.r_mid,
            &self.tier2.norm_umes_q.w,
            &dr_qn,
            &mut self.tier2.norm_umes_q.g,
            nw,
            d2,
            1e-6,
        );
        let dr_mid = backend::axpy(&dr_fused, &dr_mid_q, 1.0);

        let (mut dr_pad1, _) = pad_ragged_sequences(&dr_mid, &tb.seq_word_offs, d2);
        for (blk, blk_tp) in self.tier2.right_blocks[..self.tier2.n_pre_right]
            .iter_mut()
            .rev()
            .zip(tp.pre_tapes.iter().rev())
        {
            dr_pad1 = blk.backward(&dr_pad1, blk_tp);
        }
        let dr_in_flat = unpad_ragged_sequences(&dr_pad1, &tb.seq_word_offs, tp.w_max, d2);

        let (dz_macro_d2, dw_prev_proj) = g02_ffi::parent_bcast_add_bwd(
            &dr_in_flat,
            &tdev.word_to_macro,
            &tdev.word_slot,
            &mut self.tier2.word_slot_emb.g,
            nw,
            tb.total_macros,
            MAX_W_PER_MACRO,
            d2,
        );
        let dw_prev_masked = backend::linear_backward(
            &dw_prev_proj,
            &tp.w_prev,
            &self.tier2.w_prev_word.w,
            &mut self.tier2.w_prev_word.g,
            nw,
            d2,
            d2,
        );
        let wmask_buf = Buf::from_slice(wmask);
        let dw_prev = ffi::scale_rows(&dw_prev_masked, &wmask_buf, nw, d2);
        let dw_left_prev =
            shift_right_per_seq_bwd(&dw_prev, &mut self.tier2.w_bos.g, &tb.seq_word_offs, d2);

        let dw_uk = backend::linear_backward(
            &dk_write,
            &tp.w_umes_n,
            &self.tier2.w_umes_k.w,
            &mut self.tier2.w_umes_k.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dw_uv = backend::linear_backward(
            &dv_write,
            &tp.w_umes_n,
            &self.tier2.w_umes_v.w,
            &mut self.tier2.w_umes_v.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dw_ub = backend::linear_backward(
            &dbeta_raw,
            &tp.w_umes_n,
            &self.tier2.w_umes_beta.w,
            &mut self.tier2.w_umes_beta.g,
            nw,
            d2,
            4,
        );
        let mut dw_umes_n = backend::axpy(&dw_uk, &dw_uv, 1.0);
        dw_umes_n = backend::axpy(&dw_umes_n, &dw_ub, 1.0);
        let dw_left_umes = backend::rmsnorm_backward(
            w_left,
            &self.tier2.norm_umes_w.w,
            &dw_umes_n,
            &mut self.tier2.norm_umes_w.g,
            nw,
            d2,
            1e-6,
        );
        (
            dz_macro_d2,
            backend::axpy(&dw_left_prev, &dw_left_umes, 1.0),
        )
    }

    /// Runs unified GOPA forward (+ analytical backward when `compute_grad = true`) on `seqs`.
    pub fn run_batch(
        &mut self,
        seqs: &[&[u8]],
        step: usize,
        r_loops: usize,
        step_seed: u64,
        compute_grad: bool,
        enable_stochastic_drop: bool,
        collect_telem: bool,
    ) -> GopaStepStats {
        self.run_batch_ex(
            seqs,
            step,
            r_loops,
            step_seed,
            compute_grad,
            enable_stochastic_drop,
            collect_telem,
            None,
        )
    }

    /// Extended batch runner allowing finite-difference gradcheck to hold detached `\mathrm{sg}(e_M)`
    /// fixed at `frozen_target_sg` while perturbing upstream encoder weights.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_ex(
        &mut self,
        seqs: &[&[u8]],
        step: usize,
        r_loops: usize,
        step_seed: u64,
        compute_grad: bool,
        enable_stochastic_drop: bool,
        collect_telem: bool,
        frozen_target_sg: Option<&Buf>,
    ) -> GopaStepStats {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let nm = tb.total_macros;
        let d2 = self.spec.d2;
        let d3 = self.spec.d3;
        let k_hyp = self.hp.k_hyp;

        // 1. Tier-1 Left & Tier-2 Left -> Clause Fiber Encoder E_cl -> e_true in (S^3_2)^B
        let (c_left, t1_l_opt) = self.tier1.forward_left(&tb, &tdev, compute_grad);
        let (w_left, t2_l_opt) = self.tier2.forward_left(&c_left, &tb, &tdev, compute_grad);
        let (e_true, enc_tp_opt) = self
            .tier3
            .encoder
            .forward(&w_left, &tb, &tdev, compute_grad);
        let z_bos_sphere = ffi::sphere2_norm_fwd(&self.tier3.z_bos_raw.w, self.tier3.n_blocks);

        // `(C0)` Galois-02 Vanilla mode: bypasses Gauge-Operator / Rollout / SIGReg
        if self.hp.mode == GopaMode::C0Vanilla {
            let x_shifted = shift_right_per_seq(&e_true, &z_bos_sphere, &tb.seq_macro_offs, d3);
            let (_z_prev, h_trk, l_ponder, expert_util, trk_tp_opt) = self
                .tier3
                .forward_trunk_stage(&x_shifted, &tb, r_loops, compute_grad, collect_telem);
            let (z_macro_d2, z_word_slot_d2, z_word_t1_direct) =
                self.tier3.forward_readout_slotted(&h_trk, &tb, &tdev);
            let (u_word_from_t2, u_char_slot_d1, t2_r_opt) = self.tier2.forward_right_slotted(
                &w_left,
                &z_macro_d2,
                &z_word_slot_d2,
                &tb,
                &tdev,
                compute_grad,
            );
            let u_word_total = backend::axpy(&u_word_from_t2, &z_word_t1_direct, 1.0);
            let (bpb, t1_r_opt) = self.tier1.forward_right_loss_slotted(
                &c_left,
                &u_word_total,
                Some(&u_char_slot_d1),
                &tb,
                &tdev,
                compute_grad,
            );
            let ce_nats = bpb * std::f64::consts::LN_2;

            if compute_grad {
                let (du_word_total, du_char_slot_d1, dc_skip) =
                    self.tier1
                        .backward_right_slotted(&t1_r_opt.unwrap(), &tb, &tdev);
                let (dz_macro_d2, dz_word_slot_d2, dw_from_r) = self.tier2.backward_right_slotted(
                    &du_word_total,
                    &du_char_slot_d1,
                    &w_left,
                    &t2_r_opt.unwrap(),
                    &tb,
                    &tdev,
                );
                let dh_trk = self.tier3.backward_readout_slotted(
                    &h_trk,
                    &dz_macro_d2,
                    &dz_word_slot_d2,
                    &du_word_total,
                    &tb,
                    &tdev,
                );
                let dx_shifted =
                    self.tier3
                        .backward_trunk_stage(None, &dh_trk, 0.0, &trk_tp_opt.unwrap(), &tb);
                let mut dz_bos_sph = Buf::zeros(d3);
                let de_true =
                    shift_right_per_seq_bwd(&dx_shifted, &mut dz_bos_sph, &tb.seq_macro_offs, d3);
                let dz_bos_raw = ffi::sphere2_norm_bwd(
                    &self.tier3.z_bos_raw.w,
                    &dz_bos_sph,
                    self.tier3.n_blocks,
                );
                self.tier3.z_bos_raw.g = backend::axpy(&self.tier3.z_bos_raw.g, &dz_bos_raw, 1.0);

                let dw_from_t3 = self.tier3.encoder.backward(
                    &de_true,
                    &w_left,
                    &enc_tp_opt.unwrap(),
                    &tb,
                    &tdev,
                );
                let dw_tot = backend::axpy(&dw_from_r, &dw_from_t3, 1.0);
                let dc_from_t2 = self
                    .tier2
                    .backward_left(&dw_tot, &t2_l_opt.unwrap(), &tb, &tdev);
                let dc_tot = backend::axpy(&dc_skip, &dc_from_t2, 1.0);
                self.tier1
                    .backward_left(&dc_tot, &t1_l_opt.unwrap(), &tb, &tdev);
            }

            let (c0_bpb, c0_ce) = if compute_grad {
                let total_nll = g02_ffi::read_last_nll();
                let ce = total_nll / (tb.total_bytes.max(1) as f64);
                (ce / std::f64::consts::LN_2, ce)
            } else {
                (bpb, ce_nats)
            };

            return GopaStepStats {
                total_loss: c0_ce,
                byte_ce_nats: c0_ce,
                bpb: c0_bpb,
                avg_ponder_loops: l_ponder,
                mode_usage: vec![1.0],
                expert_util,
                avg_b_per_macro: tb.avg_bytes_per_macro(),
                rep_health: if collect_telem {
                    Some(audit_representation_health(&e_true, nm, d3))
                } else {
                    None
                },
                ..Default::default()
            };
        }

        // 2. GOPA v0.2 Trunk-Decoupled Multi-Stage Self-Rollout (`s = 0` Full Trunk ONCE + `s = 1..=S_ro` Lightweight Latent Rollout),
        //    Discrete Straight-Through 1-Hot Mode Commitment, and Contrastive Transition-Consistency Verifier (`W_ver`)!
        let s_ro = self.hp.rollout_steps;
        let lam_op = self.hp.lambda_op_at_step(step);
        let lam_ver = self.hp.lambda_ver_at_step(step);
        let lam_sig = self.hp.lambda_sig;
        let lam_pond = self.hp.lambda_pond;
        let use_st = self.hp.st_1hot_commitment && k_hyp > 1;
        let read_stats = !compute_grad || collect_telem;
        let p_pred = if enable_stochastic_drop {
            self.hp.p_pred_at_step(step)
        } else {
            0.0
        };
        let mut rng = Rng::new(step_seed);

        let e_target_sg_ref: &Buf = frozen_target_sg.unwrap_or(&e_true);
        let mut stages: Vec<RolloutStageRecord> = Vec::with_capacity(s_ro + 1);
        let mut z_prior_last: Option<Buf> = None;

        // --- Stage s = 0: Execute Heavy 3-Tier Trunk ONCE (`Prelude + LoopedCore + Coda`) ---
        let x_shifted_0 = shift_right_per_seq(&e_true, &z_bos_sphere, &tb.seq_macro_offs, d3);
        let (z_prev_0, h_trk_0, l_ponder_base, base_expert_util, trk_tp_opt) = self
            .tier3
            .forward_trunk_stage(&x_shifted_0, &tb, r_loops, compute_grad, collect_telem);
        let mask_0 = Self::build_transition_mask(&tb, 1);

        // Contrastive Transition-Consistency Verifier InfoNCE (`W_ver`: `q_M` vs `sg(e_M)`)
        let (l_verifier, dh_trk_ver_opt) = self.tier3.op_head.verifier_loss_fwd_bwd(
            &h_trk_0,
            e_target_sg_ref,
            Some(&mask_0),
            self.hp.tau_ver,
            lam_ver,
            compute_grad,
            read_stats,
            nm,
        );

        let (e_hat_0, mode_logits_0, op_tp_0) =
            self.tier3
                .op_head
                .forward_operators(&z_prev_0, &h_trk_0, nm, compute_grad);
        let (l_op_base, l_bal_base, pi_0, _resp_0, grads_0) = ffi::mixture_loss_fwd_bwd_ex(
            &e_hat_0,
            e_target_sg_ref,
            &mode_logits_0,
            Some(&mask_0),
            self.hp.tau_op,
            self.hp.lambda_bal,
            lam_op,
            compute_grad,
            read_stats,
            nm,
            k_hyp,
            d3,
        );
        let (z_pr_0, prior_sel_tp_0) = self.tier3.op_head.select_fiber_fwd_ex(
            &e_hat_0,
            &pi_0,
            nm,
            false,
            self.hp.tau_op,
            use_st,
            compute_grad,
        );
        let z_base = clone_buf(&z_pr_0);

        if compute_grad {
            let (de_hat_loss, dlogits_loss) =
                grads_0.unwrap_or_else(|| (Buf::zeros(nm * k_hyp * d3), Buf::zeros(nm * k_hyp)));
            stages.push(RolloutStageRecord {
                trunk_tape: trk_tp_opt,
                ro_tape: None,
                op_tape: op_tp_0.unwrap(),
                pi: pi_0,
                de_hat_loss,
                dlogits_loss,
                prior_sel_tape: prior_sel_tp_0,
            });
        } else if collect_telem {
            stages.push(RolloutStageRecord {
                trunk_tape: None,
                ro_tape: None,
                op_tape: OperatorStepTape {
                    n_rows: nm,
                    z_prev: Buf::zeros(1),
                    h_trk: Buf::zeros(1),
                    op_raw: Buf::zeros(1),
                    e_hat: Buf::zeros(1),
                    mode_logits: Buf::zeros(1),
                },
                pi: pi_0,
                de_hat_loss: Buf::zeros(1),
                dlogits_loss: Buf::zeros(1),
                prior_sel_tape: None,
            });
        }

        // --- Stages s = 1 ..= S_ro: Trunk-Decoupled Lightweight Open-Loop Latent Self-Rollout ---
        let mut cur_z_state = z_pr_0;
        let mut cur_h_state = h_trk_0;
        let h_bos_zero = if s_ro > 0 {
            Buf::zeros(d3)
        } else {
            Buf::zeros(1)
        };
        let mut l_op_ro_sum = 0.0f64;

        for s in 1..=s_ro {
            let z_in_s = shift_right_per_seq(&cur_z_state, &z_bos_sphere, &tb.seq_macro_offs, d3);
            let h_in_s = shift_right_per_seq(&cur_h_state, &h_bos_zero, &tb.seq_macro_offs, d3);
            let (h_next_s, ro_tp_s) =
                self.tier3
                    .ro_pred
                    .forward(&z_in_s, &h_in_s, nm, compute_grad);
            let (e_hat_s, mode_logits_s, op_tp_s) =
                self.tier3
                    .op_head
                    .forward_operators(&z_in_s, &h_next_s, nm, compute_grad);

            let mask_s = Self::build_transition_mask(&tb, s + 1);
            let stage_loss_scale = lam_op / (s_ro.max(1) as f32);
            let (lop_s, _lbal_s, pi_s, _resp_s, grads_s) = ffi::mixture_loss_fwd_bwd_ex(
                &e_hat_s,
                e_target_sg_ref,
                &mode_logits_s,
                Some(&mask_s),
                self.hp.tau_op,
                0.0,
                stage_loss_scale,
                compute_grad,
                read_stats,
                nm,
                k_hyp,
                d3,
            );
            l_op_ro_sum += lop_s / (s_ro.max(1) as f64);

            let need_next_fiber = s < s_ro || p_pred > 0.0;
            let prior_sel_tape = if need_next_fiber {
                let (z_pr_s, p_tp) = self.tier3.op_head.select_fiber_fwd_ex(
                    &e_hat_s,
                    &pi_s,
                    nm,
                    false,
                    self.hp.tau_op,
                    use_st,
                    compute_grad,
                );
                if s == s_ro && p_pred > 0.0 {
                    z_prior_last = Some(clone_buf(&z_pr_s));
                }
                cur_z_state = z_pr_s;
                p_tp
            } else {
                None
            };
            cur_h_state = h_next_s;

            if compute_grad {
                let (de_hat_loss, dlogits_loss) = grads_s
                    .unwrap_or_else(|| (Buf::zeros(nm * k_hyp * d3), Buf::zeros(nm * k_hyp)));
                stages.push(RolloutStageRecord {
                    trunk_tape: None,
                    ro_tape: ro_tp_s,
                    op_tape: op_tp_s.unwrap(),
                    pi: pi_s,
                    de_hat_loss,
                    dlogits_loss,
                    prior_sel_tape,
                });
            }
        }

        // 3. SIGReg Epps-Pulley 17-Point Quadrature on (e_true, z_base)
        let u_sig = sample_unit_directions(SIGREG_NUM_DIRS, d3, step_seed ^ 0x5162_E617);
        let mut de_true_sig = if compute_grad {
            Some(Buf::zeros(nm * d3))
        } else {
            None
        };
        let mut dz_base_sig = if compute_grad {
            Some(Buf::zeros(nm * d3))
        } else {
            None
        };
        let l_sigreg = compute_dual_sigreg_loss_ex(
            &e_true,
            &z_base,
            &u_sig,
            None,
            lam_sig,
            de_true_sig.as_mut(),
            dz_base_sig.as_mut(),
            read_stats,
            nm,
            d3,
            SIGREG_NUM_DIRS,
        );

        // 4. Scheduled Rollout Plan Blending `z_plan` -> Surface Decoder `Tier2Right -> Tier1Right` (`0` D2H syncs!)
        let mut ro_blend_flags = vec![0.0f32; nm];
        let mut ro_keep_flags = vec![1.0f32; nm];
        let ro_blend_buf_opt = if z_prior_last.is_some() {
            for b in 0..tb.batch_size {
                let s0 = tb.seq_macro_offs[b] as usize;
                let s1 = tb.seq_macro_offs[b + 1] as usize;
                for m in s0..s1 {
                    let use_ro = (m - s0) >= 1 && rng.uniform_f32() < p_pred;
                    ro_blend_flags[m] = if use_ro { 1.0 } else { 0.0 };
                    ro_keep_flags[m] = if use_ro { 0.0 } else { 1.0 };
                }
            }
            Some((
                Buf::from_slice(&ro_blend_flags),
                Buf::from_slice(&ro_keep_flags),
            ))
        } else {
            None
        };
        let z_plan = if let (Some(ref z_ro), Some((ref choose_ro, _))) =
            (&z_prior_last, &ro_blend_buf_opt)
        {
            ffi::blend_rows(&z_base, z_ro, choose_ro, nm, d3)
        } else {
            clone_buf(&z_base)
        };

        let (z_macro_d2, z_word_slot_d2, z_word_t1_direct) =
            self.tier3.forward_readout_slotted(&z_plan, &tb, &tdev);

        let word_keep_buf: Option<Buf> = if enable_stochastic_drop && self.hp.p_drop_word > 0.0 {
            let p_drop = self.hp.p_drop_word.clamp(0.0, 0.85);
            let scale_keep = 1.0 / (1.0 - p_drop);
            let mut wm = vec![1.0f32; tb.total_words];
            for v in wm.iter_mut() {
                *v = if rng.uniform_f32() < p_drop {
                    0.0
                } else {
                    scale_keep
                };
            }
            Some(Buf::from_slice(&wm))
        } else {
            None
        };
        let w_left_for_r = if let Some(ref wmask) = word_keep_buf {
            ffi::scale_rows(&w_left, wmask, tb.total_words, d2)
        } else {
            clone_buf(&w_left)
        };

        let (u_word_from_t2, u_char_slot_d1, t2_r_opt) = self.tier2.forward_right_slotted(
            &w_left_for_r,
            &z_macro_d2,
            &z_word_slot_d2,
            &tb,
            &tdev,
            compute_grad,
        );
        let u_word_total = backend::axpy(&u_word_from_t2, &z_word_t1_direct, 1.0);
        let (bpb, t1_r_opt) = self.tier1.forward_right_loss_slotted(
            &c_left,
            &u_word_total,
            Some(&u_char_slot_d1),
            &tb,
            &tdev,
            compute_grad,
        );
        let byte_ce_nats = bpb * std::f64::consts::LN_2;

        let mut mode_usage = vec![0.0f32; k_hyp];
        if collect_telem && !stages.is_empty() {
            let pv = stages[0].pi.to_vec();
            for n in 0..nm {
                for k in 0..k_hyp {
                    mode_usage[k] += pv[n * k_hyp + k] / (nm.max(1) as f32);
                }
            }
        } else {
            mode_usage.fill(1.0 / (k_hyp.max(1) as f32));
        }

        // 5. Reverse-Mode Analytical Backpropagation across all Tiers & Closed-Loop Rollout Stages (`0` D2H syncs!)
        if compute_grad {
            let (du_word_total, du_char_slot_d1, dc_skip) =
                self.tier1
                    .backward_right_slotted(&t1_r_opt.unwrap(), &tb, &tdev);
            let (dz_macro_d2, dz_word_slot_d2, dw_from_r_raw) = self.tier2.backward_right_slotted(
                &du_word_total,
                &du_char_slot_d1,
                &w_left_for_r,
                &t2_r_opt.unwrap(),
                &tb,
                &tdev,
            );
            let dw_from_r = if let Some(ref wmask) = word_keep_buf {
                ffi::scale_rows(&dw_from_r_raw, wmask, tb.total_words, d2)
            } else {
                dw_from_r_raw
            };
            let dz_plan = self.tier3.backward_readout_slotted(
                &z_plan,
                &dz_macro_d2,
                &dz_word_slot_d2,
                &du_word_total,
                &tb,
                &tdev,
            );

            // Split dz_plan into dz_base_tot and dz_last_ro purely on GPU
            let has_ro_blend = ro_blend_buf_opt.is_some();
            let (dz_base_tot, dz_last_ro) =
                if let Some((ref choose_ro, ref choose_base)) = ro_blend_buf_opt {
                    let dz_b_dec = ffi::scale_rows(&dz_plan, choose_base, nm, d3);
                    let dz_r_dec = ffi::scale_rows(&dz_plan, choose_ro, nm, d3);
                    (
                        backend::axpy(&dz_base_sig.unwrap(), &dz_b_dec, 1.0),
                        dz_r_dec,
                    )
                } else {
                    (
                        backend::axpy(&dz_base_sig.unwrap(), &dz_plan, 1.0),
                        Buf::zeros(1),
                    )
                };

            let mut dz_bos_sph_acc = Buf::zeros(d3);
            let mut dh_bos_dummy = Buf::zeros(d3);
            let mut dz_state_carry: Option<Buf> = None;
            let mut dh_state_carry: Option<Buf> = None;

            // Reverse across Trunk-decoupled rollout stages s = S_ro ..= 1
            for s in (1..=s_ro).rev() {
                let rec = &stages[s];
                let mut de_hat_buf = clone_buf(&rec.de_hat_loss);
                let mut dlogits_buf = clone_buf(&rec.dlogits_loss);

                let dz_pr_s_opt = match (dz_state_carry.take(), s == s_ro && has_ro_blend) {
                    (Some(dz_c), true) => Some(backend::axpy(&dz_c, &dz_last_ro, 1.0)),
                    (Some(dz_c), false) => Some(dz_c),
                    (None, true) => Some(clone_buf(&dz_last_ro)),
                    (None, false) => None,
                };
                if let (Some(ref dz_pr_s), Some(ref p_tp)) = (&dz_pr_s_opt, &rec.prior_sel_tape) {
                    self.tier3.op_head.select_fiber_bwd_gpu(
                        dz_pr_s,
                        &rec.op_tape.e_hat,
                        None,
                        p_tp,
                        &mut de_hat_buf,
                        &mut dlogits_buf,
                        nm,
                    );
                }

                let (dz_in_from_op, mut dh_next_tot) =
                    self.tier3
                        .op_head
                        .backward_operators(&de_hat_buf, &dlogits_buf, &rec.op_tape);
                if let Some(ref dh_c) = dh_state_carry.take() {
                    dh_next_tot = backend::axpy(&dh_next_tot, dh_c, 1.0);
                }

                let (dz_in_from_ro, dh_in_s) =
                    self.tier3
                        .ro_pred
                        .backward(&dh_next_tot, rec.ro_tape.as_ref().unwrap(), nm);
                let dz_in_s = backend::axpy(&dz_in_from_op, &dz_in_from_ro, 1.0);

                let dz_prev_state =
                    shift_right_per_seq_bwd(&dz_in_s, &mut dz_bos_sph_acc, &tb.seq_macro_offs, d3);
                let dh_prev_state =
                    shift_right_per_seq_bwd(&dh_in_s, &mut dh_bos_dummy, &tb.seq_macro_offs, d3);
                dz_state_carry = Some(dz_prev_state);
                dh_state_carry = Some(dh_prev_state);
            }

            // Stage s = 0 backward (Operator Head + Verifier + Heavy Trunk ONCE)
            let rec0 = &stages[0];
            let mut de_hat_0 = clone_buf(&rec0.de_hat_loss);
            let mut dlogits_0 = clone_buf(&rec0.dlogits_loss);
            let dz_pr_0_tot = if let Some(ref dz_c) = dz_state_carry {
                backend::axpy(&dz_base_tot, dz_c, 1.0)
            } else {
                dz_base_tot
            };
            if let Some(ref p_tp0) = rec0.prior_sel_tape {
                self.tier3.op_head.select_fiber_bwd_gpu(
                    &dz_pr_0_tot,
                    &rec0.op_tape.e_hat,
                    None,
                    p_tp0,
                    &mut de_hat_0,
                    &mut dlogits_0,
                    nm,
                );
            }
            let (dz_prev_0, mut dh_trk_0_tot) =
                self.tier3
                    .op_head
                    .backward_operators(&de_hat_0, &dlogits_0, &rec0.op_tape);
            if let Some(ref dh_c) = dh_state_carry {
                dh_trk_0_tot = backend::axpy(&dh_trk_0_tot, dh_c, 1.0);
            }
            if let Some(ref dh_ver) = dh_trk_ver_opt {
                dh_trk_0_tot = backend::axpy(&dh_trk_0_tot, dh_ver, 1.0);
            }
            let dx_shifted_0 = self.tier3.backward_trunk_stage(
                Some(&dz_prev_0),
                &dh_trk_0_tot,
                lam_pond,
                rec0.trunk_tape.as_ref().unwrap(),
                &tb,
            );
            let de_true_from_trunk =
                shift_right_per_seq_bwd(&dx_shifted_0, &mut dz_bos_sph_acc, &tb.seq_macro_offs, d3);

            let dz_bos_raw = ffi::sphere2_norm_bwd(
                &self.tier3.z_bos_raw.w,
                &dz_bos_sph_acc,
                self.tier3.n_blocks,
            );
            self.tier3.z_bos_raw.g = backend::axpy(&self.tier3.z_bos_raw.g, &dz_bos_raw, 1.0);

            let de_true_tot = backend::axpy(&de_true_from_trunk, &de_true_sig.unwrap(), 1.0);
            let dw_from_t3 = self.tier3.encoder.backward(
                &de_true_tot,
                &w_left,
                &enc_tp_opt.unwrap(),
                &tb,
                &tdev,
            );
            let dw_tot = backend::axpy(&dw_from_r, &dw_from_t3, 1.0);
            let dc_from_t2 = self
                .tier2
                .backward_left(&dw_tot, &t2_l_opt.unwrap(), &tb, &tdev);
            let dc_tot = backend::axpy(&dc_skip, &dc_from_t2, 1.0);
            self.tier1
                .backward_left(&dc_tot, &t1_l_opt.unwrap(), &tb, &tdev);
        }

        let (final_bpb, final_ce_nats) = if compute_grad {
            let total_nll = g02_ffi::read_last_nll();
            let ce = total_nll / (tb.total_bytes.max(1) as f64);
            (ce / std::f64::consts::LN_2, ce)
        } else {
            (bpb, byte_ce_nats)
        };
        let final_total_loss = final_ce_nats
            + (lam_op as f64)
                * (l_op_base + l_op_ro_sum + (self.hp.lambda_bal as f64) * l_bal_base)
            + (lam_ver as f64) * l_verifier
            + (lam_sig as f64) * l_sigreg
            + (lam_pond as f64) * l_ponder_base;

        GopaStepStats {
            total_loss: final_total_loss,
            byte_ce_nats: final_ce_nats,
            bpb: final_bpb,
            l_op_base,
            l_op_rollout: l_op_ro_sum,
            l_bal: l_bal_base,
            l_sigreg,
            l_verifier,
            l_ponder: l_ponder_base,
            avg_ponder_loops: l_ponder_base,
            mode_usage,
            expert_util: base_expert_util,
            avg_b_per_macro: tb.avg_bytes_per_macro(),
            rep_health: if collect_telem {
                Some(audit_representation_health(&e_true, nm, d3))
            } else {
                None
            },
        }
    }

    /// Evaluates 256-way conditional byte log-probabilities `[L, 256]` plus clause fibers `e_M`,
    /// operator predictions `\hat{e}_M^{(k)}`, and committed orbit `\hat{z}_M` (supports `Gate G0` & `Gate G4`).
    pub fn forward_audit_single(
        &self,
        seq: &[u8],
        r_loops: usize,
        intervention: OrbitIntervention,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let slices = [seq];
        let tb = TreeBatch::from_sequences(&slices);
        let tdev = TreeBatchDev::upload(&tb);
        let nm = tb.total_macros;
        let d3 = self.spec.d3;
        let d2 = self.spec.d2;

        let (c_left, _) = self.tier1.forward_left(&tb, &tdev, false);
        let (w_left, _) = self.tier2.forward_left(&c_left, &tb, &tdev, false);
        let (e_true, _) = self.tier3.encoder.forward(&w_left, &tb, &tdev, false);
        let z_bos_sphere = ffi::sphere2_norm_fwd(&self.tier3.z_bos_raw.w, self.tier3.n_blocks);
        let x_shifted = shift_right_per_seq(&e_true, &z_bos_sphere, &tb.seq_macro_offs, d3);

        let (z_prev, h_trk, _, _, _) = self
            .tier3
            .forward_trunk_stage(&x_shifted, &tb, r_loops, false, false);

        let (e_hat_vec, mut z_plan_buf) = if self.hp.mode == GopaMode::C0Vanilla {
            (h_trk.to_vec(), clone_buf(&h_trk))
        } else {
            let (e_hat, mode_logits, _) = self
                .tier3
                .op_head
                .forward_operators(&z_prev, &h_trk, nm, false);
            let pi_host = host_mode_probs(&mode_logits.to_vec(), self.hp.k_hyp);
            let pi_buf = Buf::from_slice(&pi_host);
            let use_st = self.hp.st_1hot_commitment && self.hp.k_hyp > 1;
            let (z_pr, _) = self.tier3.op_head.select_fiber_fwd_ex(
                &e_hat,
                &pi_buf,
                nm,
                false,
                self.hp.tau_op,
                use_st,
                false,
            );
            (e_hat.to_vec(), z_pr)
        };

        match intervention {
            OrbitIntervention::None => {}
            OrbitIntervention::ZeroOrbit => {
                z_plan_buf = Buf::zeros(nm * d3);
            }
            OrbitIntervention::ShuffleAcrossMacros(seed) => {
                let mut rng = Rng::new(seed);
                let orig = z_plan_buf.to_vec();
                let mut perm: Vec<usize> = (0..nm).collect();
                if nm >= 2 {
                    // Sattolo's algorithm produces a uniform random derangement (perm[i] != i for ALL i)
                    for i in (1..nm).rev() {
                        let j = (rng.next_u64() as usize) % i;
                        perm.swap(i, j);
                    }
                }
                let mut shuf = vec![0.0f32; nm * d3];
                for i in 0..nm {
                    let src = perm[i];
                    shuf[i * d3..(i + 1) * d3].copy_from_slice(&orig[src * d3..(src + 1) * d3]);
                }
                z_plan_buf = Buf::from_slice(&shuf);
            }
        }

        let _ = d2;
        let (z_macro_d2, z_word_slot_d2, z_word_t1_direct) =
            self.tier3.forward_readout_slotted(&z_plan_buf, &tb, &tdev);
        let (u_word_from_t2, u_char_slot_d1, _) = self.tier2.forward_right_slotted(
            &w_left,
            &z_macro_d2,
            &z_word_slot_d2,
            &tb,
            &tdev,
            false,
        );
        let u_word_total = backend::axpy(&u_word_from_t2, &z_word_t1_direct, 1.0);
        let logp = self
            .tier1
            .forward_right_logprobs256_slotted(
                &c_left,
                &u_word_total,
                Some(&u_char_slot_d1),
                &tb,
                &tdev,
            )
            .to_vec();

        (logp, e_true.to_vec(), e_hat_vec, z_plan_buf.to_vec())
    }

    /// Executes Algorithm 1 (`Reversible Shared-Bank Orbit Planning`) at the next clause boundary
    /// given committed prefix fibers `prefix_fibers` (`[z_bos, e_0, ..., e_{M-1}]`, `n_prefix * d3`).
    pub fn plan_next_clause_orbit(
        &self,
        prefix_fibers: &[f32],
        bank: &mut ReversibleSharedBank,
        cfg: &OrbitPlanConfig,
    ) -> OrbitPlanDecision {
        let d3 = self.spec.d3;
        let k_hyp = self.hp.k_hyp;
        let n_prefix = prefix_fibers.len() / d3;
        assert!(n_prefix >= 1 && prefix_fibers.len() == n_prefix * d3);

        // Evaluate root clause step M on `prefix_fibers` (`record_undo = true` so root can also rewind!)
        let root_snap = bank.snapshot();
        let prefix_buf = Buf::from_slice(prefix_fibers);
        let (z_prev_m, h_trk_m, p_halt_m, loops_m, ovw_m) =
            self.tier3.forward_single_clause_revbank(
                &prefix_buf,
                n_prefix,
                bank,
                cfg.max_loops,
                Some(cfg.halt_threshold),
                true,
            );
        let (e_hat_m_buf, logits_m_buf, _) = self
            .tier3
            .op_head
            .forward_operators(&z_prev_m, &h_trk_m, 1, false);
        let e_hat_m = e_hat_m_buf.to_vec();
        let pi_m = host_mode_probs(&logits_m_buf.to_vec(), k_hyp);
        let e_cons_m = self
            .tier3
            .op_head
            .verifier_branch_energies(&h_trk_m, &e_hat_m);

        // Rank root hypotheses by prior probability pi_M^{(k)} (`B_beam=1` takes greedy argmax_k pi_M^{(k)},
        // while `B_beam=4` searches all 4 branches using Contrastive Verifier `E_cons` + Reversible Undo Rewind!)
        let mut cands: Vec<(usize, f32)> = (0..k_hyp).map(|k| (k, pi_m[k])).collect();
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let eff_beam = cfg.b_beam.clamp(1, k_hyp);
        if cfg.h_plan <= 1 || k_hyp <= 1 {
            let mut best_k = cands[0].0;
            let mut best_e = f32::INFINITY;
            let mut br = Vec::with_capacity(eff_beam);
            for &(k0, p0) in &cands[..eff_beam] {
                let e0 = 2.0 * e_cons_m[k0]
                    + 0.03 * (-p0.max(1e-12).ln())
                    + cfg.alpha_halt * (1.0 - p_halt_m)
                    + cfg.alpha_ovw * ovw_m;
                br.push((k0, e0));
                if e0 < best_e {
                    best_e = e0;
                    best_k = k0;
                }
            }
            bank.commit_and_clear_undo();
            return OrbitPlanDecision {
                chosen_mode: best_k,
                chosen_fiber: e_hat_m[best_k * d3..(best_k + 1) * d3].to_vec(),
                min_energy: best_e,
                branch_energies: br,
                rewinds_executed: 0,
                avg_loops_used: loops_m as f32,
            };
        }

        // Snapshot right AFTER step M's Shared-Bank update (all root modes share step M's bank write!)
        let after_root_snap = bank.snapshot();
        let root_base_cost = cfg.alpha_halt * (1.0 - p_halt_m) + cfg.alpha_ovw * ovw_m;
        let inv_h = 1.0f32 / (cfg.h_plan.max(1) as f32);

        let mut branch_energies = Vec::with_capacity(eff_beam);
        let mut best_k = cands[0].0;
        let mut best_energy = f32::INFINITY;
        let mut rewinds_executed = 0usize;
        let mut total_loops_eval = loops_m;
        let mut total_steps_eval = 1usize;

        for &(k0, p0) in &cands[..eff_beam] {
            let mut energy = 2.0 * e_cons_m[k0] + 0.03 * (-p0.max(1e-12).ln()) + root_base_cost;
            let mut spec_seq = prefix_fibers.to_vec();
            spec_seq.extend_from_slice(&e_hat_m[k0 * d3..(k0 + 1) * d3]);

            // Speculative Tier-3 latent rollout for h = 1 .. h_plan (0 UTF-8 bytes decoded!)
            for _h in 1..cfg.h_plan {
                let cur_len = spec_seq.len() / d3;
                let spec_buf = Buf::from_slice(&spec_seq);
                let (zp_h, ht_h, ph_h, lp_h, ovw_h) = self.tier3.forward_single_clause_revbank(
                    &spec_buf,
                    cur_len,
                    bank,
                    cfg.max_loops,
                    Some(cfg.halt_threshold),
                    true,
                );
                total_loops_eval += lp_h;
                total_steps_eval += 1;

                let (eh_h_buf, lg_h_buf, _) =
                    self.tier3.op_head.forward_operators(&zp_h, &ht_h, 1, false);
                let eh_h = eh_h_buf.to_vec();
                let pi_h = host_mode_probs(&lg_h_buf.to_vec(), k_hyp);
                let ec_h = self.tier3.op_head.verifier_branch_energies(&ht_h, &eh_h);
                let mut kh_best = 0usize;
                let mut kh_best_e = f32::INFINITY;
                for k in 0..k_hyp {
                    let cand_e = 2.0 * ec_h[k] + 0.03 * (-pi_h[k].max(1e-12).ln());
                    if cand_e < kh_best_e {
                        kh_best_e = cand_e;
                        kh_best = k;
                    }
                }
                energy += kh_best_e + cfg.alpha_halt * (1.0 - ph_h) + cfg.alpha_ovw * ovw_h;
                spec_seq.extend_from_slice(&eh_h[kh_best * d3..(kh_best + 1) * d3]);
            }

            // Step 3: Sync-Free Undo Rewind of all speculative horizon writes (< 20 us, bit-exact)
            bank.rewind_to(after_root_snap);
            if eff_beam > 1 {
                rewinds_executed += 1;
            }
            let mean_step_energy = energy * inv_h;
            branch_energies.push((k0, mean_step_energy));
            if mean_step_energy < best_energy {
                best_energy = mean_step_energy;
                best_k = k0;
            }
        }

        let _ = root_snap;
        bank.commit_and_clear_undo();

        OrbitPlanDecision {
            chosen_mode: best_k,
            chosen_fiber: e_hat_m[best_k * d3..(best_k + 1) * d3].to_vec(),
            min_energy: best_energy,
            branch_energies,
            rewinds_executed,
            avg_loops_used: (total_loops_eval as f32) / (total_steps_eval.max(1) as f32),
        }
    }

    /// Generates `max_new_bytes` valid RFC-3629 UTF-8 bytes using Reversible Shared-Bank Orbit Planning
    /// (`Algorithm 1`: Clause-boundary speculative rollout + Undo Rewind + Surface Burst Render + Self-Sync Re-Lock).
    pub fn generate_utf8_orbit(
        &self,
        prompt: &[u8],
        max_new_bytes: usize,
        plan_cfg: &OrbitPlanConfig,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> (Vec<u8>, usize, f32) {
        let mut rng = Rng::new(seed);
        let mut buf: Vec<u8> = if prompt.is_empty() {
            vec![b' ']
        } else {
            prompt.to_vec()
        };
        let d2 = self.spec.d2;
        let d3 = self.spec.d3;
        let max_ctx_bytes = 512usize;

        let mut bank = ReversibleSharedBank::new(self.spec.h3_mem, 512);
        let mut total_rewinds = 0usize;
        let mut energy_sum = 0.0f32;
        let mut plan_cnt = 0usize;
        let mut added = 0usize;

        while added < max_new_bytes {
            // 1. Align context window to UTF-8 lead byte & encode completed prefix clauses -> true fibers e_{0..M-1}
            let mut start = buf.len().saturating_sub(max_ctx_bytes);
            while start < buf.len() && (buf[start] & 0xC0) == 0x80 {
                start += 1;
            }
            let ctx_slice = &buf[start..];
            let tb_ctx = TreeBatch::from_sequences(&[ctx_slice]);
            let tdev_ctx = TreeBatchDev::upload(&tb_ctx);
            let (c_ctx, _) = self.tier1.forward_left(&tb_ctx, &tdev_ctx, false);
            let (w_ctx, _) = self.tier2.forward_left(&c_ctx, &tb_ctx, &tdev_ctx, false);
            let (e_ctx, _) = self
                .tier3
                .encoder
                .forward(&w_ctx, &tb_ctx, &tdev_ctx, false);
            let z_bos_sph =
                ffi::sphere2_norm_fwd(&self.tier3.z_bos_raw.w, self.tier3.n_blocks).to_vec();

            // Determine whether the tail of `ctx_slice` already closed a macro-clause
            let mut st_scan = StreamCutterState::new();
            let mut last_closed = false;
            for &b in ctx_slice {
                last_closed = st_scan.push_byte(b).macro_completed;
            }
            let n_completed = if last_closed {
                tb_ctx.total_macros
            } else {
                tb_ctx.total_macros.saturating_sub(1)
            };

            // Build `[z_bos, e_0, ..., e_{n_completed - 1}]` and sync `ReversibleSharedBank` over prefix
            let e_ctx_v = e_ctx.to_vec();
            let mut prefix_fibers = Vec::with_capacity((n_completed + 1) * d3);
            prefix_fibers.extend_from_slice(&z_bos_sph);
            if n_completed > 0 {
                prefix_fibers.extend_from_slice(&e_ctx_v[..n_completed * d3]);
            }

            bank.reset();
            for p_idx in 1..=n_completed {
                let sub = Buf::from_slice(&prefix_fibers[..p_idx * d3]);
                let _ = self.tier3.forward_single_clause_revbank(
                    &sub,
                    p_idx,
                    &mut bank,
                    plan_cfg.max_loops,
                    Some(plan_cfg.halt_threshold),
                    false,
                );
            }

            // 2. Plan optimal next clause orbit \hat{z}_M^* via Reversible Shared-Bank Speculation
            let decision = self.plan_next_clause_orbit(&prefix_fibers, &mut bank, plan_cfg);
            total_rewinds += decision.rewinds_executed;
            energy_sum += decision.min_energy;
            plan_cnt += 1;

            // 3. Burst-render 1 clause of valid UTF-8 bytes conditioned on committed \hat{z}_M^*
            while added < max_new_bytes {
                let mut query = Vec::with_capacity(buf.len() - start + 1);
                query.extend_from_slice(&buf[start..]);
                query.push(0u8);

                let slices = [query.as_slice()];
                let tb_q = TreeBatch::from_sequences(&slices);
                let tdev_q = TreeBatchDev::upload(&tb_q);
                let nm_q = tb_q.total_macros;

                let (cq, _) = self.tier1.forward_left(&tb_q, &tdev_q, false);
                let (wq, _) = self.tier2.forward_left(&cq, &tb_q, &tdev_q, false);
                let (eq, _) = self.tier3.encoder.forward(&wq, &tb_q, &tdev_q, false);
                let zb_b = ffi::sphere2_norm_fwd(&self.tier3.z_bos_raw.w, self.tier3.n_blocks);
                let x_sh = shift_right_per_seq(&eq, &zb_b, &tb_q.seq_macro_offs, d3);
                let (zp_q, ht_q, _, _, _) =
                    self.tier3
                        .forward_trunk_stage(&x_sh, &tb_q, plan_cfg.max_loops, false, false);

                let mut z_plan_q = if self.hp.mode == GopaMode::C0Vanilla {
                    ht_q.to_vec()
                } else {
                    let (eh_q, lg_q, _) = self
                        .tier3
                        .op_head
                        .forward_operators(&zp_q, &ht_q, nm_q, false);
                    let pi_q = Buf::from_slice(&host_mode_probs(&lg_q.to_vec(), self.hp.k_hyp));
                    let use_st = self.hp.st_1hot_commitment && self.hp.k_hyp > 1;
                    let (z_pr, _) = self.tier3.op_head.select_fiber_fwd_ex(
                        &eh_q,
                        &pi_q,
                        nm_q,
                        false,
                        self.hp.tau_op,
                        use_st,
                        false,
                    );
                    let mut zv = z_pr.to_vec();
                    // Inject committed minimum-energy plan \hat{z}_M^* at the active tail clause!
                    zv[(nm_q - 1) * d3..nm_q * d3].copy_from_slice(&decision.chosen_fiber);
                    zv
                };
                let _ = &mut z_plan_q;
                let _ = d2;
                let z_plan_buf = Buf::from_slice(&z_plan_q);
                let (z_d2, z_wslot_d2, z_wt1_dir) =
                    self.tier3
                        .forward_readout_slotted(&z_plan_buf, &tb_q, &tdev_q);
                let (uw_t2, uc_slot_d1, _) = self.tier2.forward_right_slotted(
                    &wq,
                    &z_d2,
                    &z_wslot_d2,
                    &tb_q,
                    &tdev_q,
                    false,
                );
                let uw_tot = backend::axpy(&uw_t2, &z_wt1_dir, 1.0);
                let lp_all = self
                    .tier1
                    .forward_right_logprobs256_slotted(
                        &cq,
                        &uw_tot,
                        Some(&uc_slot_d1),
                        &tb_q,
                        &tdev_q,
                    )
                    .to_vec();
                let lp = &lp_all[(query.len() - 1) * 256..query.len() * 256];

                let next_b =
                    sample_valid_utf8_byte(lp, st_scan.dfa_state, temperature, top_p, &mut rng);
                let bnd = st_scan.push_byte(next_b);
                buf.push(next_b);
                added += 1;

                // Self-sync clause boundary reached -> break to re-lock true e_M = E_cl(bytes_M)!
                if bnd.macro_completed {
                    break;
                }
            }
        }

        // Complete any open multi-byte UTF-8 codepoint cleanly
        for _ in 0..3 {
            let mut dfa_st = 0u8;
            for &b in &buf {
                dfa_st = UTF8_DFA.step(dfa_st, b);
            }
            if dfa_st == 0 {
                break;
            }
            let mut start = buf.len().saturating_sub(max_ctx_bytes);
            while start < buf.len() && (buf[start] & 0xC0) == 0x80 {
                start += 1;
            }
            let mut q = buf[start..].to_vec();
            q.push(0u8);
            let (lp_all, _, _, _) =
                self.forward_audit_single(&q, plan_cfg.max_loops, OrbitIntervention::None);
            let lp = &lp_all[(q.len() - 1) * 256..q.len() * 256];
            let next_b = sample_valid_utf8_byte(lp, dfa_st, temperature, top_p, &mut rng);
            buf.push(next_b);
        }

        let avg_e = if plan_cnt > 0 {
            energy_sum / (plan_cnt as f32)
        } else {
            0.0
        };
        (buf, total_rewinds, avg_e)
    }

    pub fn save_checkpoint(
        &self,
        path: &Path,
        step: usize,
        active_loops: usize,
    ) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("gopa.tmp");
        {
            let f = File::create(&tmp)?;
            let mut w = BufWriter::new(f);
            w.write_all(GOPA_CKPT_MAGIC)?;
            w.write_all(&GOPA_CKPT_VERSION.to_le_bytes())?;
            let pname = self.spec.name.as_bytes();
            w.write_all(&(pname.len() as u32).to_le_bytes())?;
            w.write_all(pname)?;
            w.write_all(&(self.hp.k_hyp as u32).to_le_bytes())?;
            w.write_all(&(step as u64).to_le_bytes())?;
            w.write_all(&(active_loops as u64).to_le_bytes())?;

            let params = self.collect_params();
            w.write_all(&(params.len() as u64).to_le_bytes())?;
            for p in params {
                write_f32s(&mut w, &p.w.to_vec())?;
                write_f32s(&mut w, &p.m.to_vec())?;
                write_f32s(&mut w, &p.v.to_vec())?;
            }
            w.flush()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_checkpoint(path: &Path) -> std::io::Result<(Self, usize, usize)> {
        let f = File::open(path)?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != GOPA_CKPT_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid GOPA checkpoint magic",
            ));
        }
        let ver = read_u32(&mut r)?;
        if ver != GOPA_CKPT_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Unsupported GOPA checkpoint version",
            ));
        }
        let nlen = read_u32(&mut r)? as usize;
        let mut nbuf = vec![0u8; nlen];
        r.read_exact(&mut nbuf)?;
        let preset_name = String::from_utf8_lossy(&nbuf).into_owned();
        let k_hyp = read_u32(&mut r)? as usize;
        let step = read_u64(&mut r)? as usize;
        let active_loops = read_u64(&mut r)? as usize;

        let spec = resolve_preset(&preset_name);
        let mut hp = GopaHyperParams::default();
        hp.k_hyp = k_hyp;
        if k_hyp == 1 {
            hp.mode = GopaMode::C1UnimodalJepa;
        }
        let mut model = Self::new(spec, hp, 42);
        let n_tensors = read_u64(&mut r)? as usize;
        let mut params = model.collect_params_mut();
        if n_tensors != params.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "GOPA tensor count mismatch",
            ));
        }
        for p in &mut params {
            p.w = Buf::from_slice(&read_f32s(&mut r)?);
            p.m = Buf::from_slice(&read_f32s(&mut r)?);
            p.v = Buf::from_slice(&read_f32s(&mut r)?);
        }
        Ok((model, step, active_loops))
    }
}

/// Fused `RC-Muon + AdamW` clipped optimizer step across all `GopaModel` parameters (`0 B` extra 2D VRAM).
pub fn step_gopa_rc_muon_adamw(
    model: &mut GopaModel,
    step: usize,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
) -> f32 {
    #[cfg(feature = "cuda")]
    {
        let gamma_ptr = model.tier3.op_head.gamma.w.as_ptr();
        let w_pi_ptr = model.tier3.op_head.w_pi.w.as_ptr();
        let muon_lr = (lr * 6.0).min(0.025);

        let mut params = model.collect_params_mut();
        let main_ptrs: Vec<*const f32> = params.iter().map(|p| p.g.as_ptr()).collect();
        let main_lens: Vec<i32> = params.iter().map(|p| p.g.len() as i32).collect();
        let norm_sq_dev = backend::multi_grad_norm2_ptrs(&main_ptrs, &main_lens, &[], &[]);
        let (grad_norm, _) = backend::read_grad_norm2(1.0);

        let mut muon_groups: BTreeMap<
            (usize, usize),
            (Vec<*mut f32>, Vec<*const f32>, Vec<*mut f32>, Vec<*mut f32>),
        > = BTreeMap::new();
        let mut adam_descs: Vec<backend::CudaAdamWDesc> = Vec::new();

        for p in params.iter_mut() {
            if p.use_rc_muon {
                let entry = muon_groups
                    .entry((p.rows, p.cols))
                    .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
                entry.0.push(p.w.as_mut_ptr());
                entry.1.push(p.g.as_ptr());
                entry.2.push(p.m.as_mut_ptr());
                entry.3.push(p.v.as_mut_ptr());
            } else {
                let p_ptr = p.w.as_ptr();
                let p_lr = if p_ptr == gamma_ptr || p_ptr == w_pi_ptr {
                    muon_lr
                } else {
                    lr
                };
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut p.w,
                    &p.g,
                    &mut p.m,
                    &mut p.v,
                    p_lr,
                    wd * p.wd_mult,
                    0,
                ));
            }
        }

        for ((rows, cols), (p_ptrs, g_ptrs, m_ptrs, v_ptrs)) in &muon_groups {
            backend::rc_muon_step_batched_clipped_ex(
                p_ptrs,
                g_ptrs,
                m_ptrs,
                v_ptrs,
                *rows,
                *cols,
                muon_lr,
                muon_lr,
                wd,
                1.0,
                norm_sq_dev,
                1.0,
                max_grad_norm,
                false,
                false,
            );
        }

        if !adam_descs.is_empty() {
            backend::multi_adamw_clipped(
                &adam_descs,
                norm_sq_dev,
                0.90,
                0.95,
                1e-8,
                step,
                1.0,
                max_grad_norm,
                0.0,
                1.0,
            );
        }
        grad_norm
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (model, step, lr, wd, max_grad_norm);
        0.0
    }
}

pub fn sample_valid_utf8_byte(
    logp256: &[f32],
    dfa_state: u8,
    temperature: f32,
    top_p: f32,
    rng: &mut Rng,
) -> u8 {
    let mut cands: Vec<(u8, f32)> = (0u16..256)
        .filter_map(|b| {
            let bu = b as u8;
            if UTF8_DFA.is_valid(dfa_state, bu) {
                Some((bu, logp256[b as usize]))
            } else {
                None
            }
        })
        .collect();
    if cands.is_empty() {
        return b' ';
    }
    if temperature <= 1e-4 {
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        return cands[0].0;
    }
    let inv_t = 1.0 / temperature;
    let mx = cands
        .iter()
        .map(|c| c.1 * inv_t)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for c in &mut cands {
        c.1 = (c.1 * inv_t - mx).exp();
        sum += c.1;
    }
    for c in &mut cands {
        c.1 /= sum.max(1e-12);
    }
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let cutoff = top_p.clamp(0.05, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for c in &cands {
        cum += c.1;
        keep += 1;
        if cum >= cutoff {
            break;
        }
    }
    let kept = &cands[..keep.max(1)];
    let u = rng.uniform_f32() * cum.max(1e-12);
    let mut acc = 0.0f32;
    for &(b, p) in kept {
        acc += p;
        if u <= acc {
            return b;
        }
    }
    kept[0].0
}

fn write_f32s<W: Write>(w: &mut W, data: &[f32]) -> std::io::Result<()> {
    w.write_all(&(data.len() as u64).to_le_bytes())?;
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    w.write_all(bytes)
}

fn read_f32s<R: Read>(r: &mut R) -> std::io::Result<Vec<f32>> {
    let len = read_u64(r)? as usize;
    let mut out = vec![0.0f32; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 4) };
    r.read_exact(bytes)?;
    Ok(out)
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
