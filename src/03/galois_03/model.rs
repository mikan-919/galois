//! Unified `Galois-03` End-to-End 3rd-Generation Engine (`src/next/galois_03/model.rs`).
//!
//! Synchronized with `Bi-UICE Turbo v0.4` & `Galois-02 v5` BF16-Turbo:
//!   1. **Mode A (`Causal Stream + GOPA + ZBT`)**:
//!      - `ByteWing` (`1.00 B/step`, `Engram4` + `win=6` SWA + `25%` word-sync dropout + Delayed 128-slot `U-MES-KV`
//!        + Full-Rank `16x16` Nibble DFA head) x `Galois03WordTrunk` (`~4.18 B/word`, `K_hyp = 4` `Spin(4)`
//!        `GaugeOperatorHead`, Zero-Sync GPU Straight-Through Hard 1-Hot Mode Commitment, `SIGReg`, and `< 20 us`
//!        bit-exact `ReversibleSharedBank` Undo Rewind orbit planning).
//!   2. **Mode B (`Semi-Causal O(1) Past Bank x Bi-UICE Turbo v0.4 Word-Block Revision + Parallel UTF-8 Diffusion`)**:
//!      - Shares `ByteWing.forward_left` and `Galois03WordTrunk.{prelude, core_blocks, coda, op_head}`!
//!      - Zero-Sync GPU training routing (`pack_canvas_and_finit_gpu`, `tile_mu_canvas_gpu`, `gather_z_surf_fwd_gpu`,
//!        `scatter_dz_surf_bwd_gpu`, `unpack_canvas_add_gpu`, `reduce_dmu_blocks_gpu`),
//!      - Spin-Shortcut 2-half-step `= 1`-full-step geodesic self-distillation (`L_shortcut`),
//!      - Discrete Posterior 1-Hot Mode Commitment (`turbo_mode_one_hot_gpu(&resp_buf)`),
//!      - Active-Byte Compacted (`n_act_pad = (total_bytes + 7) & !7`) 100%-Byte Complementary Dual-Masking
//!        + 3-Phase UTF-8 Codepoint Cascade (`Lead -> Cont1 -> Cont2`) & MDLM SUBS Carry-Over.
//!   3. **Mode C (`100% Zero-Backprop M=0, V=0 3-Clock Nullspace-NS5 Continuum Plasticity`)**:
//!      - Live online adaptation from a **single forward pass** driven by GOPA's spherical operator
//!        prediction error `(z_pred - e_true)` and word-context error `(z_word_d2 - w_true_d2)` in
//!        `null(P^T)` (`||Delta W^fast P||_F < 1e-6`), with `pi_prov in {0, 1}` provenance freeze and
//!        Clock-2 spherical geodesic Sleep consolidation (`||W^base||_F == ||W_0||_F`).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::super::arl::ffi as arl_ffi;
use super::super::bi_uice::ffi::{self as bi_ffi, BiRawDev};
use super::super::bi_uice::mask_sched::{CorruptionPattern, BI_MAX_W_BLK};
use super::super::bi_uice::turbo::ClauseDiffLayerTape;
use super::super::galois_02::blocks::{clone_buf, shift_right_per_seq, shift_right_per_seq_bwd};
use super::super::galois_02::byte_wing::ByteWing;
use super::super::galois_02::cutter::{StreamCutterState, TreeBatch, UTF8_DFA};
use super::super::galois_02::ffi::{self as g02_ffi, G02RawDev, TreeBatchDev};
use super::super::galois_02::spec::{G02Param, MAX_LOOPS};
use super::super::gopa::ffi as gopa_ffi;
use super::super::gopa::model::sample_valid_utf8_byte;
use super::super::gopa::rewind_plan::{OrbitPlanConfig, ReversibleSharedBank};
use super::super::gopa::sigreg::{
    audit_representation_health, compute_dual_sigreg_loss_ex, sample_unit_directions,
    RepresentationHealth, SIGREG_NUM_DIRS,
};
use super::super::zbt::provenance::{ProvenanceMask, ProvenanceMode, VerifierHook};
use super::parallel_surface::{
    ParallelWordSurfaceDiffuser, WordByteCanvasBatch, G03_MAX_WORD_BYTES, G03_WORD_TILE_SLOTS,
};
use super::spec::{Galois03Config, G03_CKPT_MAGIC, G03_CKPT_VERSION, G03_SUBSLOTS};
use super::trunk::{
    sample_word_geodesic_corruption, ArlExecPolicy, ArlTelemetry, Galois03WordTrunk,
    WordBlockLayout,
};
use super::zbt_cms::{eval_byte_wing_s_byte_forward, Galois03ZbtContinuum, ZbtStepReport};

#[derive(Clone, Debug, Default)]
pub struct Galois03CausalStats {
    pub total_loss: f64,
    pub bpb: f64,
    pub probe_bpb: Option<f64>,
    pub route_loss: f64,
    pub l_op: f64,
    pub l_bal: f64,
    pub l_sigreg: f64,
    pub avg_b_per_word: f64,
    pub mode_usage: Vec<f32>,
    pub expert_util: [f32; 4],
    pub arl_telem: ArlTelemetry,
    pub rep_health: Option<RepresentationHealth>,
}

#[derive(Clone, Debug, Default)]
pub struct Galois03BiBlockStats {
    pub total_loss: f64,
    pub byte_diff_nll_per_tok: f64,
    pub len_ce_nll: f64,
    pub approx_bpb: f64,
    pub l_op_rev: f64,
    pub l_bal_rev: f64,
    pub l_shortcut: f64,
    pub l_conf: f64,
    pub l_sigreg: f64,
    pub used_shortcut: bool,
    pub used_self_cond: bool,
    pub avg_b_per_word: f64,
}

#[derive(Clone, Debug)]
pub struct G03CheckpointMeta {
    pub preset_name: String,
    pub step: usize,
    pub active_loops: usize,
    pub dataset_cursor: u64,
    pub rng_state: u64,
    pub best_val_bpb: f64,
    pub best_biblock_bpb: f64,
    pub wsd_phase: String,
    pub decay_start_step: usize,
    pub total_steps: usize,
    pub base_lr: f32,
    pub total_bytes_seen: u64,
    pub train_mode: String,
}

#[derive(Clone, Debug)]
pub struct BiBlockGenOutput {
    pub full_bytes: Vec<u8>,
    pub free_words: Vec<String>,
    pub free_byte_lens: Vec<usize>,
    pub anchor_text: String,
    pub n_anchor_words: usize,
    pub elapsed_ms: f64,
}

pub struct Galois03Model {
    pub cfg: Galois03Config,
    pub byte_wing: ByteWing,
    pub trunk: Galois03WordTrunk,
    pub parallel_surface: ParallelWordSurfaceDiffuser,
    pub zbt: Galois03ZbtContinuum,
    pub sigreg_dirs_d3: Buf,
}

impl Galois03Model {
    pub fn new(cfg: Galois03Config, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let byte_wing = ByteWing::new(&cfg.base, &mut rng);
        let trunk = Galois03WordTrunk::new(&cfg.base, cfg.k_hyp, &mut rng);
        let parallel_surface = ParallelWordSurfaceDiffuser::new(&cfg.base, &mut rng);
        let zbt = Galois03ZbtContinuum::new(&cfg, &trunk.w_to_byte_ctx.w, seed ^ 0xA5A5_5A5A);
        let sigreg_dirs_d3 =
            sample_unit_directions(SIGREG_NUM_DIRS, cfg.base.d3, seed ^ 0x0303_609A);

        Self {
            cfg,
            byte_wing,
            trunk,
            parallel_surface,
            zbt,
            sigreg_dirs_d3,
        }
    }

    pub fn collect_params(&self) -> Vec<&G02Param> {
        let mut out = Vec::with_capacity(256);
        self.byte_wing.collect_params(&mut out);
        self.trunk.collect_params(&mut out);
        self.parallel_surface.collect_params(&mut out);
        out
    }

    pub fn collect_params_mut(&mut self) -> Vec<&mut G02Param> {
        let mut out = Vec::with_capacity(256);
        self.byte_wing.collect_params_mut(&mut out);
        self.trunk.collect_params_mut(&mut out);
        self.parallel_surface.collect_params_mut(&mut out);
        out
    }

    pub fn collect_causal_task_params_mut(&mut self) -> Vec<&mut G02Param> {
        let mut out = Vec::with_capacity(224);
        self.byte_wing.collect_params_mut(&mut out);
        self.trunk.collect_task_params_mut(&mut out);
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

    pub fn alloc_grad_accum_buffers(&self) -> Vec<Buf> {
        self.collect_params()
            .into_iter()
            .map(|p| Buf::zeros(p.g.len()))
            .collect()
    }

    pub fn accumulate_scaled_grads_into(&self, acc: &mut [Buf], weight: f32, is_first: bool) {
        #[cfg(feature = "cuda")]
        extern "C" {
            fn galois_cuda_memset_zero(ptr: *mut std::ffi::c_void, bytes: usize);
            fn galois_cuda_axpy_f32(
                a: *const f32,
                b: *const f32,
                out: *mut f32,
                alpha: f32,
                n: usize,
            );
        }

        let params = self.collect_params();
        assert_eq!(params.len(), acc.len(), "grad accum buffer count mismatch");
        for (p, dst) in params.into_iter().zip(acc.iter_mut()) {
            let n = p.g.len();
            assert_eq!(n, dst.len(), "grad accum tensor len mismatch");
            #[cfg(feature = "cuda")]
            unsafe {
                if is_first {
                    galois_cuda_memset_zero(
                        dst.as_mut_ptr() as *mut std::ffi::c_void,
                        n * std::mem::size_of::<f32>(),
                    );
                }
                galois_cuda_axpy_f32(dst.as_ptr(), p.g.as_ptr(), dst.as_mut_ptr(), weight, n);
            }
            #[cfg(not(feature = "cuda"))]
            {
                if is_first {
                    for i in 0..n {
                        dst.data[i] = weight * p.g.data[i];
                    }
                } else {
                    for i in 0..n {
                        dst.data[i] += weight * p.g.data[i];
                    }
                }
            }
        }
    }

    pub fn swap_in_accumulated_grads(&mut self, acc: &mut [Buf]) {
        let mut params = self.collect_params_mut();
        assert_eq!(params.len(), acc.len(), "grad swap buffer count mismatch");
        for (p, buf) in params.iter_mut().zip(acc.iter_mut()) {
            std::mem::swap(&mut p.g, buf);
        }
    }

    // -------------------------------------------------------------------------
    // 1. Mode A: Causal 2-Tier + ARL Write-on-Ready + GOPA Multi-Mode Spin(4)
    // -------------------------------------------------------------------------

    /// Full ARL + GOPA causal execution supporting:
    ///   - Single-horizon (`probe_opt = None`): fast `DualAdaptiveBudget`, `DualThresholdInfer`, or `DualUnthrottled`
    ///   - Multi-horizon anytime + uncensored counterfactual `\Delta^\star_{r,w} = max(0, \ell_{r-1} - min_{k>=r}\ell_k)`
    ///     router oracle supervision (`probe_opt = Some(probe_r)`, `beta_route > 0.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_causal_gopa_arl(
        &mut self,
        seqs: &[&[u8]],
        policy: &ArlExecPolicy,
        probe_opt: Option<usize>,
        lam_any: f32,
        beta_route: f32,
        precomputed_oracle: Option<&[Vec<f32>]>,
        step_seed: u64,
        p_local_drop: f32,
        compute_grad: bool,
        collect_telem: bool,
    ) -> Galois03CausalStats {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, bw_l_opt) = self.byte_wing.forward_left(&tb, &tdev, compute_grad);
        let (stats, left_grads_opt) = self.run_causal_from_preencoded_left(
            &tb,
            &tdev,
            &x_byte_left,
            &w_left,
            policy,
            probe_opt,
            lam_any,
            beta_route,
            precomputed_oracle,
            step_seed,
            p_local_drop,
            1.0,
            compute_grad,
            true,
            collect_telem,
            compute_grad,
        );
        if let (Some((dw_l_tot, dx_skip_tot)), Some(bw_l)) = (left_grads_opt, bw_l_opt) {
            self.byte_wing
                .backward_left(&dw_l_tot, &dx_skip_tot, &bw_l, &tb, &tdev);
        }
        stats
    }

    /// Zero-VRAM In-Place Scaled Causal ARL + GOPA execution on a pre-encoded `ByteWing.left` batch.
    /// Accumulates pre-scaled gradients (`grad_scale`) directly into `p.g` without auxiliary accum buffers
    /// or post-hoc `scale_causal_task_grads` sweeps, returning `(stats, Option<(dw_left_tot, dx_skip_tot)>)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_causal_from_preencoded_left(
        &mut self,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        x_byte_left: &Buf,
        w_left: &Buf,
        policy: &ArlExecPolicy,
        probe_opt: Option<usize>,
        lam_any: f32,
        beta_route: f32,
        precomputed_oracle: Option<&[Vec<f32>]>,
        step_seed: u64,
        p_local_drop: f32,
        grad_scale: f32,
        compute_grad: bool,
        read_aux_stats: bool,
        collect_telem: bool,
        read_expert_util: bool,
    ) -> (Galois03CausalStats, Option<(Buf, Buf)>) {
        let nw = tb.total_words;
        let nb = tb.total_bytes.max(1) as f64;
        let d3 = self.cfg.base.d3;
        let drop_p = if compute_grad { p_local_drop } else { 0.0 };
        let use_zbt = !compute_grad && self.zbt.enabled;
        let need_router_tape = beta_route > 0.0;

        let (e_true, z_prev, y_hist, w_max, arl_tp_opt, mut arl_telem) =
            self.trunk.forward_arl_trajectory(
                w_left,
                tb,
                tdev,
                policy,
                compute_grad,
                need_router_tape,
                collect_telem,
            );
        let r_hist = y_hist.len();
        assert!(r_hist >= 1);

        let horizon_loss_fn =
            |bpb_h: f64, l_op_h: f64, l_bal_h: f64, l_sig_h: f64, cfg: &Galois03Config| -> f64 {
                bpb_h * std::f64::consts::LN_2
                    + (cfg.lambda_op as f64) * (l_op_h + (cfg.lambda_bal as f64) * l_bal_h)
                    + (cfg.lambda_sig as f64) * l_sig_h
            };

        // Run Counterfactual Multi-Horizon Reducible-Loss (`\Delta^\star_r`) Router Oracle Supervision
        // BEFORE consuming `arl_tp_opt` in `backward_arl_loops_owned`!
        let route_loss = if need_router_tape && r_hist >= 2 {
            let arl_tp = arl_tp_opt.as_ref().expect("arl_tp present for router loss");
            if let Some(pre_tbl) = precomputed_oracle {
                self.trunk.backward_router_oracle(
                    pre_tbl,
                    beta_route * grad_scale,
                    arl_tp,
                    tb,
                    compute_grad,
                )
            } else {
                let mut wbpb_devs = Vec::with_capacity(r_hist);
                for yp in &y_hist {
                    let (cg_h, _) = self.trunk.project_gopa_readout_scaled(
                        yp,
                        &e_true,
                        &z_prev,
                        w_max,
                        tb,
                        tdev,
                        self.cfg.tau_op,
                        self.cfg.hard_1hot_mode,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        &self.sigreg_dirs_d3,
                        SIGREG_NUM_DIRS,
                        None,
                        false,
                        false,
                        false,
                        false,
                        &arl_telem,
                    );
                    let lp = self.byte_wing.forward_right_logprobs256(
                        x_byte_left,
                        w_left,
                        &cg_h.z_word_d2,
                        &cg_h.z_byte_slot_d2,
                        tb,
                        tdev,
                    );
                    wbpb_devs.push(arl_ffi::per_word_bpb_from_lp256(
                        &lp,
                        tdev,
                        tb.total_bytes,
                        tb.total_words,
                    ));
                }
                self.trunk.backward_router_oracle_gpu(
                    &wbpb_devs,
                    beta_route * grad_scale,
                    arl_tp,
                    tb,
                    compute_grad,
                    read_aux_stats || !compute_grad,
                )
            }
        } else {
            0.0
        };

        let effective_probe = probe_opt.filter(|_| r_hist >= 2 && lam_any > 0.0);

        let (bpb_final, probe_bpb_out, task_loss, cg_final, left_grads_out) = if let Some(pr_raw) =
            effective_probe
        {
            let pr = pr_raw.min(r_hist - 2);
            let fin = r_hist - 1;
            let w_m = 1.0 / (1.0 + (lam_any as f64));
            let w_p = (lam_any as f64) * w_m;
            let scale_p = grad_scale * (w_p as f32);
            let scale_m = grad_scale * (w_m as f32);

            // Horizon 1: Intermediate Probe `y_hist[pr]` (pre-scaled by `scale_p = grad_scale * w_p`)
            let (cg_p, ro_tp_p_opt) = self.trunk.project_gopa_readout_scaled(
                &y_hist[pr],
                &e_true,
                &z_prev,
                w_max,
                tb,
                tdev,
                self.cfg.tau_op,
                self.cfg.hard_1hot_mode,
                self.cfg.lambda_op,
                self.cfg.lambda_bal,
                self.cfg.lambda_sig,
                scale_p,
                &self.sigreg_dirs_d3,
                SIGREG_NUM_DIRS,
                if use_zbt { Some(&self.zbt) } else { None },
                false,
                compute_grad,
                read_aux_stats || !compute_grad,
                false,
                &arl_telem,
            );
            let (eval_bpb_p, bw_r_p_opt) =
                if !compute_grad && self.zbt.enabled && self.zbt.nib_active {
                    (
                        self.zbt.eval_right_bpb_with_head(
                            &self.byte_wing,
                            x_byte_left,
                            w_left,
                            &cg_p.z_word_d2,
                            &cg_p.z_byte_slot_d2,
                            tb,
                            tdev,
                        ),
                        None,
                    )
                } else {
                    self.byte_wing.forward_right_loss_scaled(
                        x_byte_left,
                        w_left,
                        &cg_p.z_word_d2,
                        &cg_p.z_byte_slot_d2,
                        tb,
                        tdev,
                        step_seed,
                        drop_p,
                        true,
                        scale_p,
                        compute_grad,
                    )
                };

            let mut probe_grads: Option<(Buf, Buf, Buf, Buf, Buf)> = None;
            if compute_grad {
                let bw_r_p = bw_r_p_opt.expect("bw_r_p tape");
                let ro_tp_p = ro_tp_p_opt.expect("ro_tp_p tape");
                let (dzw_p, dzs_p, dw_l_r_p, dx_skip_p) =
                    self.byte_wing.backward_right(w_left, &bw_r_p, tb, tdev);
                let (dy_p, dz_prev_p, de_sig_p) = self
                    .trunk
                    .backward_gopa_readout(&dzw_p, &dzs_p, &ro_tp_p, tb, tdev);
                probe_grads = Some((dy_p, dz_prev_p, de_sig_p, dw_l_r_p, dx_skip_p));
            }
            let bpb_p = if compute_grad {
                if read_aux_stats {
                    g02_ffi::read_last_nll() / (nb * std::f64::consts::LN_2)
                } else {
                    0.0
                }
            } else {
                eval_bpb_p
            };

            // Horizon 2: Final Readout `y_hist[fin]` (pre-scaled by `scale_m = grad_scale * w_m`)
            let (mut cg_m, ro_tp_m_opt) = self.trunk.project_gopa_readout_scaled(
                &y_hist[fin],
                &e_true,
                &z_prev,
                w_max,
                tb,
                tdev,
                self.cfg.tau_op,
                self.cfg.hard_1hot_mode,
                self.cfg.lambda_op,
                self.cfg.lambda_bal,
                self.cfg.lambda_sig,
                scale_m,
                &self.sigreg_dirs_d3,
                SIGREG_NUM_DIRS,
                if use_zbt { Some(&self.zbt) } else { None },
                false,
                compute_grad,
                read_aux_stats || collect_telem || !compute_grad,
                collect_telem,
                &arl_telem,
            );
            drop(y_hist);
            let (eval_bpb_m, bw_r_m_opt) =
                if !compute_grad && self.zbt.enabled && self.zbt.nib_active {
                    (
                        self.zbt.eval_right_bpb_with_head(
                            &self.byte_wing,
                            x_byte_left,
                            w_left,
                            &cg_m.z_word_d2,
                            &cg_m.z_byte_slot_d2,
                            tb,
                            tdev,
                        ),
                        None,
                    )
                } else {
                    self.byte_wing.forward_right_loss_scaled(
                        x_byte_left,
                        w_left,
                        &cg_m.z_word_d2,
                        &cg_m.z_byte_slot_d2,
                        tb,
                        tdev,
                        step_seed,
                        drop_p,
                        true,
                        scale_m,
                        compute_grad,
                    )
                };

            let (bpb_m, left_g) = if compute_grad {
                let bw_r_m = bw_r_m_opt.expect("bw_r_m tape");
                let ro_tp_m = ro_tp_m_opt.expect("ro_tp_m tape");
                let arl_tp = arl_tp_opt.expect("arl_tp tape");
                let (dy_p, dz_prev_p, de_sig_p, dw_l_r_p, dx_skip_p) = probe_grads.unwrap();

                let (dzw_m, dzs_m, dw_l_r_m, dx_skip_m) =
                    self.byte_wing.backward_right(w_left, &bw_r_m, tb, tdev);
                let (dy_m, dz_prev_m, de_sig_m) = self
                    .trunk
                    .backward_gopa_readout(&dzw_m, &dzs_m, &ro_tp_m, tb, tdev);

                let mut dy_at_loops: Vec<Option<Buf>> = (0..r_hist).map(|_| None).collect();
                dy_at_loops[pr] = Some(dy_p);
                dy_at_loops[fin] = Some(dy_m);

                let dz_prev_tot = backend::axpy(&dz_prev_p, &dz_prev_m, 1.0);
                let de_sig_tot = backend::axpy(&de_sig_p, &de_sig_m, 1.0);
                let dw_l_r_tot = backend::axpy(&dw_l_r_p, &dw_l_r_m, 1.0);
                let dx_skip_tot = backend::axpy(&dx_skip_p, &dx_skip_m, 1.0);

                let dw_l_trk = self.trunk.backward_arl_loops_owned(
                    &dy_at_loops,
                    &dz_prev_tot,
                    &de_sig_tot,
                    w_left,
                    arl_tp,
                    tb,
                );
                let dw_l_tot = backend::axpy(&dw_l_r_tot, &dw_l_trk, 1.0);

                let bpb_val = if read_aux_stats {
                    g02_ffi::read_last_nll() / (nb * std::f64::consts::LN_2)
                } else {
                    0.0
                };
                if read_expert_util || collect_telem {
                    let (mean_util, per_blk_util) =
                        g02_ffi::read_expert_util_blocks(self.trunk.core_blocks.len());
                    arl_telem.expert_util = mean_util;
                    arl_telem.per_blk_expert_util = per_blk_util.clone();
                    cg_m.trunk_telem.expert_util = mean_util;
                    cg_m.trunk_telem.per_blk_expert_util = per_blk_util;
                }
                (bpb_val, Some((dw_l_tot, dx_skip_tot)))
            } else {
                (eval_bpb_m, None)
            };

            let loss_p = horizon_loss_fn(bpb_p, cg_p.l_op, cg_p.l_bal, cg_p.l_sigreg, &self.cfg);
            let loss_m = horizon_loss_fn(bpb_m, cg_m.l_op, cg_m.l_bal, cg_m.l_sigreg, &self.cfg);
            (
                bpb_m,
                Some(bpb_p),
                w_p * loss_p + w_m * loss_m,
                cg_m,
                left_g,
            )
        } else {
            // Fast Single-Horizon Execution (`y_hist[r_hist - 1]`, pre-scaled by `grad_scale`)
            let fin = r_hist - 1;
            let (mut cg_m, ro_tp_opt) = self.trunk.project_gopa_readout_scaled(
                &y_hist[fin],
                &e_true,
                &z_prev,
                w_max,
                tb,
                tdev,
                self.cfg.tau_op,
                self.cfg.hard_1hot_mode,
                self.cfg.lambda_op,
                self.cfg.lambda_bal,
                self.cfg.lambda_sig,
                grad_scale,
                &self.sigreg_dirs_d3,
                SIGREG_NUM_DIRS,
                if use_zbt { Some(&self.zbt) } else { None },
                false,
                compute_grad,
                read_aux_stats || collect_telem || !compute_grad,
                collect_telem,
                &arl_telem,
            );
            drop(y_hist);
            let (eval_bpb_m, bw_r_opt) = if !compute_grad && self.zbt.enabled && self.zbt.nib_active
            {
                (
                    self.zbt.eval_right_bpb_with_head(
                        &self.byte_wing,
                        x_byte_left,
                        w_left,
                        &cg_m.z_word_d2,
                        &cg_m.z_byte_slot_d2,
                        tb,
                        tdev,
                    ),
                    None,
                )
            } else {
                self.byte_wing.forward_right_loss_scaled(
                    x_byte_left,
                    w_left,
                    &cg_m.z_word_d2,
                    &cg_m.z_byte_slot_d2,
                    tb,
                    tdev,
                    step_seed,
                    drop_p,
                    true,
                    grad_scale,
                    compute_grad,
                )
            };

            let (bpb_m, left_g) = if compute_grad {
                let bw_r = bw_r_opt.expect("bw_r tape");
                let ro_tp = ro_tp_opt.expect("ro_tp tape");
                let arl_tp = arl_tp_opt.expect("arl_tp tape");

                let (dzw, dzs, dw_l_r, dx_skip) =
                    self.byte_wing.backward_right(w_left, &bw_r, tb, tdev);
                let (dy_m, dz_prev_op, de_sig) = self
                    .trunk
                    .backward_gopa_readout(&dzw, &dzs, &ro_tp, tb, tdev);
                let mut dy_at_loops: Vec<Option<Buf>> = (0..r_hist).map(|_| None).collect();
                dy_at_loops[fin] = Some(dy_m);

                let dw_l_trk = self.trunk.backward_arl_loops_owned(
                    &dy_at_loops,
                    &dz_prev_op,
                    &de_sig,
                    w_left,
                    arl_tp,
                    tb,
                );
                let dw_l_tot = backend::axpy(&dw_l_r, &dw_l_trk, 1.0);

                let bpb_val = if read_aux_stats {
                    g02_ffi::read_last_nll() / (nb * std::f64::consts::LN_2)
                } else {
                    0.0
                };
                if read_expert_util || collect_telem {
                    let (mean_util, per_blk_util) =
                        g02_ffi::read_expert_util_blocks(self.trunk.core_blocks.len());
                    arl_telem.expert_util = mean_util;
                    arl_telem.per_blk_expert_util = per_blk_util.clone();
                    cg_m.trunk_telem.expert_util = mean_util;
                    cg_m.trunk_telem.per_blk_expert_util = per_blk_util;
                }
                (bpb_val, Some((dw_l_tot, dx_skip)))
            } else {
                (eval_bpb_m, None)
            };

            let loss_m = horizon_loss_fn(bpb_m, cg_m.l_op, cg_m.l_bal, cg_m.l_sigreg, &self.cfg);
            (bpb_m, None, loss_m, cg_m, left_g)
        };

        (
            Galois03CausalStats {
                total_loss: task_loss + route_loss,
                bpb: bpb_final,
                probe_bpb: probe_bpb_out,
                route_loss,
                l_op: cg_final.l_op,
                l_bal: cg_final.l_bal,
                l_sigreg: cg_final.l_sigreg,
                avg_b_per_word: tb.avg_bytes_per_word(),
                mode_usage: cg_final.mode_usage,
                expert_util: arl_telem.expert_util,
                arl_telem,
                rep_health: if collect_telem {
                    Some(audit_representation_health(&cg_final.e_true, nw, d3))
                } else {
                    None
                },
            },
            left_grads_out,
        )
    }

    pub fn adaptive_arl_policy_for_step(
        &self,
        r_loops: usize,
        step: usize,
    ) -> (ArlExecPolicy, Option<usize>, f32, f32, bool) {
        let r_max = r_loops.clamp(1, MAX_LOOPS);
        if r_max <= 1 {
            return (
                ArlExecPolicy::DualUnthrottled {
                    r_loops: 1,
                    use_compaction: false,
                },
                None,
                0.0,
                0.0,
                false,
            );
        }
        let period = self.cfg.arl_oracle_period.max(2);
        let is_oracle_step = (step % period) == 0;
        if is_oracle_step {
            let probe_r = (step / period) % (r_max - 1);
            (
                ArlExecPolicy::DualUnthrottled {
                    r_loops: r_max,
                    use_compaction: false,
                },
                Some(probe_r),
                self.cfg.lambda_arl_any,
                self.cfg.beta_arl_route,
                false,
            )
        } else if (1..r_max).all(|r| {
            r < self.trunk.target_occupancy.len() && self.trunk.target_occupancy[r] >= 0.9999
        }) {
            (
                ArlExecPolicy::DualUnthrottled {
                    r_loops: r_max,
                    use_compaction: false,
                },
                None,
                0.0,
                0.0,
                false,
            )
        } else {
            (
                ArlExecPolicy::DualAdaptiveBudget {
                    r_max,
                    tau_target: self.cfg.arl_tau_target,
                },
                None,
                0.0,
                0.0,
                true,
            )
        }
    }

    pub fn apply_post_step_arl_updates(
        &mut self,
        stats: &Galois03CausalStats,
        is_adaptive_budget: bool,
    ) {
        if is_adaptive_budget && !stats.arl_telem.depth_occupancy.is_empty() {
            self.trunk
                .update_depth_budget_bias(&stats.arl_telem.depth_occupancy, 0.02);
        }
        if !stats.arl_telem.per_blk_expert_util.is_empty() {
            self.trunk
                .update_router_balance_blocks(&stats.arl_telem.per_blk_expert_util, 0.002);
        }
    }

    /// Adaptive ARL Training Step Schedule:
    ///   - Every `arl_oracle_period` steps (`25%`): Uncensored multi-horizon trajectory + `\Delta^\star_r` router supervision
    ///   - Remaining `75%` of steps: Fast compacted `DualAdaptiveBudget` + auxiliary-loss-free `update_depth_budget_bias`
    pub fn run_batch_causal_gopa_adaptive_step(
        &mut self,
        seqs: &[&[u8]],
        r_loops: usize,
        step: usize,
        step_seed: u64,
        p_local_drop: f32,
        collect_telem: bool,
    ) -> Galois03CausalStats {
        let (st, is_adapt) = self.run_batch_causal_gopa_adaptive_step_scaled(
            seqs,
            r_loops,
            step,
            step_seed,
            p_local_drop,
            1.0,
            true,
            collect_telem,
            true,
        );
        self.apply_post_step_arl_updates(&st, is_adapt);
        st
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_causal_gopa_adaptive_step_scaled(
        &mut self,
        seqs: &[&[u8]],
        r_loops: usize,
        step: usize,
        step_seed: u64,
        p_local_drop: f32,
        grad_scale: f32,
        read_aux_stats: bool,
        collect_telem: bool,
        read_expert_util: bool,
    ) -> (Galois03CausalStats, bool) {
        let (pol, probe_opt, lam_any, beta_route, is_adapt) =
            self.adaptive_arl_policy_for_step(r_loops, step);
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, bw_l_opt) = self.byte_wing.forward_left(&tb, &tdev, true);
        let (st, left_g) = self.run_causal_from_preencoded_left(
            &tb,
            &tdev,
            &x_byte_left,
            &w_left,
            &pol,
            probe_opt,
            lam_any,
            beta_route,
            None,
            step_seed,
            p_local_drop,
            grad_scale,
            true,
            read_aux_stats,
            collect_telem,
            read_expert_util,
        );
        if let (Some((dw_l, dx_skip)), Some(bw_l)) = (left_g, bw_l_opt) {
            self.byte_wing
                .backward_left(&dw_l, &dx_skip, &bw_l, &tb, &tdev);
        }
        (st, is_adapt)
    }

    pub fn run_batch_causal_gopa(
        &mut self,
        seqs: &[&[u8]],
        r_loops: usize,
        step_seed: u64,
        p_local_drop: f32,
        compute_grad: bool,
        collect_telem: bool,
    ) -> Galois03CausalStats {
        let pol = ArlExecPolicy::DualUnthrottled {
            r_loops: r_loops.clamp(1, MAX_LOOPS),
            use_compaction: false,
        };
        self.run_batch_causal_gopa_arl(
            seqs,
            &pol,
            None,
            0.0,
            0.0,
            None,
            step_seed,
            p_local_drop,
            compute_grad,
            collect_telem,
        )
    }

    pub fn eval_causal_bpb(&mut self, seqs: &[&[u8]], r_loops: usize) -> f64 {
        self.run_batch_causal_gopa(seqs, r_loops, 0, 0.0, false, false)
            .bpb
    }

    /// Evaluates committed Write-on-Ready BPB across all loop depths `R = 1..=r_max` in **one** trunk trajectory pass!
    pub fn eval_causal_bpb_by_loop(&mut self, seqs: &[&[u8]], r_max: usize) -> Vec<f64> {
        let r_cap = r_max.clamp(1, MAX_LOOPS);
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let zbt_ref = if self.zbt.enabled {
            Some(&self.zbt)
        } else {
            None
        };
        let pol = ArlExecPolicy::DualUnthrottled {
            r_loops: r_cap,
            use_compaction: false,
        };
        let (e_true, z_prev, y_hist, w_max, _, arl_telem) = self
            .trunk
            .forward_arl_trajectory(&w_left, &tb, &tdev, &pol, false, false, false);

        let mut out = Vec::with_capacity(y_hist.len());
        for yp in &y_hist {
            let (cg_h, _) = self.trunk.project_gopa_readout(
                yp,
                &e_true,
                &z_prev,
                w_max,
                &tb,
                &tdev,
                self.cfg.tau_op,
                self.cfg.hard_1hot_mode,
                0.0,
                0.0,
                0.0,
                &self.sigreg_dirs_d3,
                SIGREG_NUM_DIRS,
                zbt_ref,
                false,
                false,
                false,
                &arl_telem,
            );
            let bpb_h = if self.zbt.enabled && self.zbt.nib_active {
                self.zbt.eval_right_bpb_with_head(
                    &self.byte_wing,
                    &x_byte_left,
                    &w_left,
                    &cg_h.z_word_d2,
                    &cg_h.z_byte_slot_d2,
                    &tb,
                    &tdev,
                )
            } else {
                self.byte_wing
                    .forward_right_loss_ex(
                        &x_byte_left,
                        &w_left,
                        &cg_h.z_word_d2,
                        &cg_h.z_byte_slot_d2,
                        &tb,
                        &tdev,
                        0,
                        0.0,
                        true,
                        false,
                    )
                    .0
            };
            out.push(bpb_h);
        }
        out
    }

    /// Evaluates calibrated test-time adaptive loop halting (`\hat{\Delta}_r > tau_bpb`) with physical GPU compaction.
    pub fn eval_causal_bpb_adaptive(
        &mut self,
        seqs: &[&[u8]],
        r_max: usize,
        tau_bpb: f32,
    ) -> (f64, ArlTelemetry) {
        let pol = ArlExecPolicy::DualThresholdInfer {
            r_max: r_max.clamp(1, MAX_LOOPS),
            tau_bpb,
        };
        let st =
            self.run_batch_causal_gopa_arl(seqs, &pol, None, 0.0, 0.0, None, 0, 0.0, false, true);
        (st.bpb, st.arl_telem)
    }

    /// Computes exact per-word BPB `[r_max][nw]` across committed horizons `R = 1..=r_max`.
    pub fn compute_word_bpb_trajectory(
        &self,
        seqs: &[&[u8]],
        r_max: usize,
    ) -> (Vec<Vec<f32>>, TreeBatch) {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let pol = ArlExecPolicy::DualUnthrottled {
            r_loops: r_max.clamp(1, MAX_LOOPS),
            use_compaction: false,
        };
        let (e_true, z_prev, y_hist, w_max, _, arl_telem) = self
            .trunk
            .forward_arl_trajectory(&w_left, &tb, &tdev, &pol, false, false, false);
        let mut out = Vec::with_capacity(y_hist.len());
        for yp in &y_hist {
            let (cg_h, _) = self.trunk.project_gopa_readout(
                yp,
                &e_true,
                &z_prev,
                w_max,
                &tb,
                &tdev,
                self.cfg.tau_op,
                self.cfg.hard_1hot_mode,
                0.0,
                0.0,
                0.0,
                &self.sigreg_dirs_d3,
                SIGREG_NUM_DIRS,
                None,
                false,
                false,
                false,
                &arl_telem,
            );
            let lp = self.byte_wing.forward_right_logprobs256(
                &x_byte_left,
                &w_left,
                &cg_h.z_word_d2,
                &cg_h.z_byte_slot_d2,
                &tb,
                &tdev,
            );
            out.push(
                arl_ffi::per_word_bpb_from_lp256(&lp, &tdev, tb.total_bytes, tb.total_words)
                    .to_vec(),
            );
        }
        (out, tb)
    }

    pub fn forward_causal_logprobs256_policy(
        &self,
        seq: &[u8],
        policy: &ArlExecPolicy,
    ) -> (Vec<f32>, ArlTelemetry) {
        let slices = [seq];
        let tb = TreeBatch::from_sequences(&slices);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let zbt_ref = if self.zbt.enabled {
            Some(&self.zbt)
        } else {
            None
        };
        let (e_true, z_prev, y_hist, w_max, _, arl_telem) = self
            .trunk
            .forward_arl_trajectory(&w_left, &tb, &tdev, policy, false, false, true);
        let (cg, _) = self.trunk.project_gopa_readout(
            y_hist.last().unwrap(),
            &e_true,
            &z_prev,
            w_max,
            &tb,
            &tdev,
            self.cfg.tau_op,
            self.cfg.hard_1hot_mode,
            0.0,
            0.0,
            0.0,
            &self.sigreg_dirs_d3,
            SIGREG_NUM_DIRS,
            zbt_ref,
            false,
            false,
            false,
            &arl_telem,
        );
        let lp_buf = if self.zbt.enabled && self.zbt.nib_active {
            self.zbt.eval_right_logprobs256_with_head(
                &self.byte_wing,
                &x_byte_left,
                &w_left,
                &cg.z_word_d2,
                &cg.z_byte_slot_d2,
                &tb,
                &tdev,
            )
        } else {
            self.byte_wing.forward_right_logprobs256(
                &x_byte_left,
                &w_left,
                &cg.z_word_d2,
                &cg.z_byte_slot_d2,
                &tb,
                &tdev,
            )
        };
        (lp_buf.to_vec(), arl_telem)
    }

    /// Evaluates 256-way conditional byte log-probabilities `[total_bytes, 256]` on a single sequence
    /// (used for `Gate G3-0` strict zero-future-leak verification & causal generation).
    pub fn forward_causal_logprobs256_single(&self, seq: &[u8], r_loops: usize) -> Vec<f32> {
        let pol = ArlExecPolicy::DualUnthrottled {
            r_loops: r_loops.clamp(1, MAX_LOOPS),
            use_compaction: false,
        };
        self.forward_causal_logprobs256_policy(seq, &pol).0
    }
    // -------------------------------------------------------------------------
    // 2. Mode B: Semi-Causal O(1) Bank x Bi-UICE Turbo v0.4 Word-Block + Parallel Surface
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_biblock(
        &mut self,
        seqs: &[&[u8]],
        step_seed: u64,
        compute_grad: bool,
        enable_stochastic_drop: bool,
        force_self_cond: Option<bool>,
        force_shortcut: Option<bool>,
        force_pattern: Option<CorruptionPattern>,
        fixed_surf_mask_rate: Option<f32>,
        frozen_target_sg: Option<&Buf>,
    ) -> Galois03BiBlockStats {
        self.run_batch_biblock_scaled(
            seqs,
            step_seed,
            1.0,
            compute_grad,
            true,
            true,
            enable_stochastic_drop,
            force_self_cond,
            force_shortcut,
            force_pattern,
            fixed_surf_mask_rate,
            frozen_target_sg,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_biblock_scaled(
        &mut self,
        seqs: &[&[u8]],
        step_seed: u64,
        grad_scale: f32,
        compute_grad: bool,
        read_primary_stats: bool,
        read_aux_stats: bool,
        enable_stochastic_drop: bool,
        force_self_cond: Option<bool>,
        force_shortcut: Option<bool>,
        force_pattern: Option<CorruptionPattern>,
        fixed_surf_mask_rate: Option<f32>,
        frozen_target_sg: Option<&Buf>,
    ) -> Galois03BiBlockStats {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (_x_byte_left, w_left, bw_l_opt) =
            self.byte_wing.forward_left(&tb, &tdev, compute_grad);
        let (stats, dw_left_opt) = self.run_biblock_from_preencoded_left(
            &tb,
            &tdev,
            &w_left,
            step_seed,
            grad_scale,
            compute_grad,
            read_primary_stats,
            read_aux_stats,
            enable_stochastic_drop,
            force_self_cond,
            force_shortcut,
            force_pattern,
            fixed_surf_mask_rate,
            frozen_target_sg,
        );
        if let (Some(dw_left), Some(bw_l)) = (dw_left_opt, bw_l_opt) {
            let zero_skip = Buf::zeros(tb.total_bytes * self.cfg.base.d2);
            self.byte_wing
                .backward_left(&dw_left, &zero_skip, &bw_l, &tb, &tdev);
        }
        stats
    }

    /// Zero-VRAM In-Place Scaled Bi-UICE Turbo v0.4 execution on pre-encoded `w_left`,
    /// returning `(Galois03BiBlockStats, Option<dw_left>)` so `ByteWing.left` can be shared with Mode A!
    #[allow(clippy::too_many_arguments)]
    pub fn run_biblock_from_preencoded_left(
        &mut self,
        tb: &TreeBatch,
        _tdev: &TreeBatchDev,
        w_left: &Buf,
        step_seed: u64,
        grad_scale: f32,
        compute_grad: bool,
        read_primary_stats: bool,
        read_aux_stats: bool,
        enable_stochastic_drop: bool,
        force_self_cond: Option<bool>,
        force_shortcut: Option<bool>,
        force_pattern: Option<CorruptionPattern>,
        fixed_surf_mask_rate: Option<f32>,
        frozen_target_sg: Option<&Buf>,
    ) -> (Galois03BiBlockStats, Option<Buf>) {
        let mut rng = Rng::new(step_seed ^ 0xB101_CE03);
        let nw = tb.total_words;
        let d3 = self.cfg.base.d3;
        let b_q = d3 / 4;
        let k_hyp = self.cfg.k_hyp;
        let w_blk = self.cfg.w_blk.clamp(1, BI_MAX_W_BLK);
        let fast_bf16 = backend::is_fast_gemm();

        // 1. Shared Bottom-Up Word Fiber Encode (`w_left -> trunk.encode_word_fibers`)
        let (e_true, u_word_raw) = self.trunk.encode_word_fibers(w_left, nw);
        let z_bos_sph = self.trunk.z_bos_spherical();

        let layout = WordBlockLayout::from_tree_batch(tb, w_blk);
        let n_rows_canvas = layout.n_blks_tot * w_blk;

        // Zero-Sync GPU Canvas Packing + Block-0/Boundary `f_init_buf` (`0` host D2H syncs!)
        let e_target_src = frozen_target_sg.unwrap_or(&e_true);
        let (e_target_canvas_sg, f_init_buf) = bi_ffi::pack_canvas_and_finit_gpu(
            e_target_src,
            &z_bos_sph,
            &layout.flat_to_slot_dev,
            &layout.blk_valid_dev,
            nw,
            tb.batch_size,
            layout.blks_per_seq,
            w_blk,
            d3,
        );

        // 2. Strictly Read-Only Past O(1) Shared-Bank Snapshots (`w < W_g`, Invariant II, `0` host syncs!)
        let (past_bank_snaps, _) =
            self.trunk
                .build_readonly_past_word_banks(&e_target_canvas_sg, &layout, None, false);

        // 3. Exact `(S^3_2)^B` Geodesic SLERP Word-Block Corruption + Spin-Shortcut `(t, d, d/2)`
        let mu_sph_buf = self.trunk.mask_anchors.mu_spherical();
        let p_sc_use = if enable_stochastic_drop {
            self.cfg.p_shortcut
        } else {
            0.0
        };
        let corr = sample_word_geodesic_corruption(
            &e_target_canvas_sg,
            &mu_sph_buf,
            &layout,
            d3,
            step_seed ^ 0x7711_2233,
            p_sc_use,
            force_pattern,
            force_shortcut,
        );

        let used_self_cond = match force_self_cond {
            Some(v) => v,
            None => {
                !corr.is_shortcut_step
                    && enable_stochastic_drop
                    && rng.uniform_f32() < self.cfg.p_self_cond
            }
        };

        // Optional Spin-Shortcut 2-Half-Step Teacher (`2 * (d/2) == d`) or 1-step `sg` Self-Conditioning
        let mut shortcut_target_opt: Option<Buf> = None;
        let mut z_sc_opt: Option<Buf> = None;

        if corr.is_shortcut_step {
            let (_zd1, eh1, lg1, _cl1, _) = self.trunk.forward_biblock_sweep_gpu(
                &corr.z_corrupt,
                &corr.c_init,
                &corr.t_buf,
                &corr.d_half_buf,
                None,
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                layout.n_blks_tot,
                w_blk,
                0,
                fast_bf16,
                false,
            );
            let pi1 = bi_ffi::turbo_mode_softmax_gpu(&lg1, n_rows_canvas, k_hyp);
            let (e0_h1, _) = self.trunk.op_head.select_fiber_fwd(
                &eh1,
                &pi1,
                n_rows_canvas,
                true,
                self.cfg.tau_op,
                false,
            );

            let mut gamma1 = vec![0.0f32; n_rows_canvas];
            let mut t_mid = vec![0.0f32; n_rows_canvas];
            let mut c_mid = vec![1.0f32; n_rows_canvas];
            for r in 0..n_rows_canvas {
                let tr = corr.t_vec[r];
                let dh = corr.d_half_vec[r];
                if tr > 1e-6 {
                    let g1 = (dh / tr).clamp(0.0, 1.0);
                    gamma1[r] = g1;
                    t_mid[r] = tr * (1.0 - g1);
                    c_mid[r] = (1.0 - t_mid[r]).clamp(0.0, 1.0);
                }
            }
            let z_mid = bi_ffi::slerp2_fwd(
                &corr.z_corrupt,
                &e0_h1,
                &Buf::from_slice(&gamma1),
                n_rows_canvas,
                b_q,
            );

            let t_mid_buf = Buf::from_slice(&t_mid);
            let (_zd2, eh2, lg2, _cl2, _) = self.trunk.forward_biblock_sweep_gpu(
                &z_mid,
                &Buf::from_slice(&c_mid),
                &t_mid_buf,
                &corr.d_half_buf,
                Some(&e0_h1),
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                layout.n_blks_tot,
                w_blk,
                1,
                fast_bf16,
                false,
            );
            let pi2 = bi_ffi::turbo_mode_softmax_gpu(&lg2, n_rows_canvas, k_hyp);
            let (e0_h2, _) = self.trunk.op_head.select_fiber_fwd(
                &eh2,
                &pi2,
                n_rows_canvas,
                true,
                self.cfg.tau_op,
                false,
            );
            let mut gamma2 = vec![0.0f32; n_rows_canvas];
            for r in 0..n_rows_canvas {
                let tm = t_mid[r];
                let dh = corr.d_half_vec[r];
                if tm > 1e-6 {
                    gamma2[r] = (dh / tm).clamp(0.0, 1.0);
                }
            }
            let z_two_half = bi_ffi::slerp2_fwd(
                &z_mid,
                &e0_h2,
                &Buf::from_slice(&gamma2),
                n_rows_canvas,
                b_q,
            );
            shortcut_target_opt = Some(z_two_half);
        } else if used_self_cond {
            let (_zd0, eh0, lg0, _cf0, _) = self.trunk.forward_biblock_sweep_gpu(
                &corr.z_corrupt,
                &corr.c_init,
                &corr.t_buf,
                &corr.d_buf,
                None,
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                layout.n_blks_tot,
                w_blk,
                0,
                fast_bf16,
                false,
            );
            let pi0 = bi_ffi::turbo_mode_softmax_gpu(&lg0, n_rows_canvas, k_hyp);
            let (z_sc, _) = self.trunk.op_head.select_fiber_fwd(
                &eh0,
                &pi0,
                n_rows_canvas,
                false,
                self.cfg.tau_op,
                false,
            );
            z_sc_opt = Some(z_sc);
        }

        // 4. Differentiable Bi-Block Revision Sweep (`Prelude -> Bi-Core -> Coda -> Damped Spin(4) -> GOPA K_hyp=4`)
        let sweep_idx = usize::from(z_sc_opt.is_some());
        let (_z_damped, e_hat_khyp, mode_logits, conf_logits, bi_tp_opt) =
            self.trunk.forward_biblock_sweep_gpu(
                &corr.z_corrupt,
                &corr.c_init,
                &corr.t_buf,
                &corr.d_buf,
                z_sc_opt.as_ref(),
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                layout.n_blks_tot,
                w_blk,
                sweep_idx,
                fast_bf16,
                compute_grad,
            );

        let (l_op_rev, l_bal_rev, pi_canvas, resp_canvas, rev_grads_opt) =
            gopa_ffi::mixture_loss_fwd_bwd_ex(
                &e_hat_khyp,
                &e_target_canvas_sg,
                &mode_logits,
                Some(&corr.loss_weight_mask),
                self.cfg.tau_op,
                self.cfg.lambda_bal,
                self.cfg.lambda_rev * grad_scale,
                compute_grad,
                read_aux_stats || !compute_grad,
                n_rows_canvas,
                k_hyp,
                d3,
            );

        // Discrete Posterior 1-Hot Mode Commitment (`v0.3/v0.4`):
        // Commits winning mode `k* = argmax_k resp[r, k]` so `L_op` and `parallel_surface` pull the exact
        // same Spin(4) hypothesis with zero centroid averaging, while staying smooth `pi_canvas` in FD checks!
        let mode_select_weights = if enable_stochastic_drop && self.cfg.hard_1hot_mode && k_hyp > 1
        {
            bi_ffi::turbo_mode_one_hot_gpu(&resp_canvas, 0.0, 0, n_rows_canvas, k_hyp)
        } else {
            clone_buf(&pi_canvas)
        };
        let (z_sel_canvas, sel_tp_opt) = self.trunk.op_head.select_fiber_fwd(
            &e_hat_khyp,
            &mode_select_weights,
            n_rows_canvas,
            false,
            self.cfg.tau_op,
            compute_grad,
        );

        // Spin-Shortcut Geodesic Consistency Loss `L_shortcut`
        let mut dz_sel_from_sc: Option<Buf> = None;
        let mut dz_corrupt_from_sc: Option<Buf> = None;
        let l_shortcut = if let Some(ref z_tgt_sc) = shortcut_target_opt {
            let mut gf = vec![0.0f32; n_rows_canvas];
            for r in 0..n_rows_canvas {
                if corr.t_vec[r] > 1e-6 {
                    gf[r] = (corr.d_vec[r] / corr.t_vec[r]).clamp(0.0, 1.0);
                }
            }
            let gf_buf = Buf::from_slice(&gf);
            let z_one_big =
                bi_ffi::slerp2_fwd(&corr.z_corrupt, &z_sel_canvas, &gf_buf, n_rows_canvas, b_q);
            let (l_sc, dz_big_opt) = bi_ffi::shortcut_loss_fwd_bwd_ex(
                &z_one_big,
                z_tgt_sc,
                Some(&corr.loss_weight_mask),
                self.cfg.lambda_shortcut * grad_scale,
                compute_grad,
                read_aux_stats || !compute_grad,
                n_rows_canvas,
                d3,
            );
            if let Some(dz_big) = dz_big_opt {
                let (dza, dzb) = bi_ffi::slerp2_bwd(
                    &corr.z_corrupt,
                    &z_sel_canvas,
                    &gf_buf,
                    &dz_big,
                    true,
                    true,
                    n_rows_canvas,
                    b_q,
                );
                dz_corrupt_from_sc = dza;
                dz_sel_from_sc = dzb;
            }
            l_sc
        } else {
            0.0
        };

        let (l_conf, _conf_prob, dconf_opt) = bi_ffi::conf_bce_fwd_bwd_ex(
            &z_sel_canvas,
            &e_target_canvas_sg,
            &conf_logits,
            Some(&corr.valid_slot_mask),
            self.cfg.delta_ok,
            self.cfg.lambda_conf * grad_scale,
            compute_grad,
            read_aux_stats || !compute_grad,
            n_rows_canvas,
            d3,
        );

        // 5. Gather Revised Fibers on Corrupted Words + Clean `e_true` on Anchor Words -> `z_surf_buf [nw, d3]` (`0` host syncs!)
        let z_surf_buf = bi_ffi::gather_z_surf_fwd_gpu(
            &z_sel_canvas,
            &e_true,
            &corr.loss_weight_mask,
            &layout.flat_to_slot_dev,
            nw,
            d3,
        );
        let z_prev_surf = shift_right_per_seq(&z_surf_buf, &z_bos_sph, &tb.seq_word_offs, d3);

        // Active-Byte Compacted (`n_act_pad`) Parallel Intra-Word (`1..=10 B`) Discrete UTF-8 Diffusion
        // with 100%-Byte Complementary Dual-Masking + 3-Phase UTF-8 Cascade!
        let seam_p = if enable_stochastic_drop {
            self.cfg.p_mask_seam_prefix3
        } else {
            0.0
        };
        let (wbatch, comp_wb_opt) = if enable_stochastic_drop && fixed_surf_mask_rate.is_none() {
            let (wba, wbb) =
                WordByteCanvasBatch::build_complementary_pair(tb, step_seed ^ 0x9988_7766, seam_p);
            (wba, Some(wbb))
        } else {
            (
                WordByteCanvasBatch::build(
                    tb,
                    step_seed ^ 0x9988_7766,
                    seam_p,
                    fixed_surf_mask_rate,
                ),
                None,
            )
        };

        let (len_logits32, logits256_compact, surf_tp_opt) =
            self.parallel_surface.forward_train_compact(
                &z_prev_surf,
                &z_surf_buf,
                &wbatch,
                tb.batch_size,
                layout.blks_per_seq,
                w_blk,
                compute_grad,
            );

        let want_pstats = read_primary_stats || !compute_grad;
        let (len_ce_nll, sum_len_nll, dlen_opt) = bi_ffi::len32_ce_fwd_bwd_ex(
            &len_logits32,
            &wbatch.word_lens_dev,
            None,
            self.cfg.lambda_len * grad_scale,
            compute_grad,
            want_pstats,
            nw,
        );
        let byte_loss_scale = if comp_wb_opt.is_some() {
            0.5 * self.cfg.lambda_byte_diff
        } else {
            self.cfg.lambda_byte_diff
        };
        let (byte_stats, dbyte_opt) = bi_ffi::masked_byte_ce_fwd_bwd_ex(
            &logits256_compact,
            &wbatch.compact_targets_u8_dev,
            &wbatch.compact_weights_buf,
            byte_loss_scale * grad_scale,
            None,
            compute_grad,
            want_pstats,
            wbatch.n_act_pad,
        );

        let mut comp_bwd_pack: Option<(
            WordByteCanvasBatch,
            Buf,
            (Vec<ClauseDiffLayerTape>, Buf, Buf),
        )> = None;
        let (byte_diff_loss, raw_byte_nll_per_tok) = if let Some(wbb) = comp_wb_opt {
            let (z_sub_ref, z_glob_ref) = if let Some(ref stp) = surf_tp_opt {
                (clone_buf(&stp.z_subslots), clone_buf(&stp.z_global))
            } else {
                let ds = self.parallel_surface.d_surf;
                let zs = backend::linear(
                    &z_surf_buf,
                    &self.parallel_surface.w_cur_subslots.w,
                    nw,
                    d3,
                    G03_SUBSLOTS * ds,
                );
                let zg =
                    backend::linear(&z_surf_buf, &self.parallel_surface.w_cur_glob.w, nw, d3, ds);
                (zs, zg)
            };
            let (lg_b, aux_b_opt) = self.parallel_surface.forward_canvas_compact(
                &wbb,
                &z_sub_ref,
                &z_glob_ref,
                compute_grad,
            );
            let (bst_b, dbyte_b_opt) = bi_ffi::masked_byte_ce_fwd_bwd_ex(
                &lg_b,
                &wbb.compact_targets_u8_dev,
                &wbb.compact_weights_buf,
                byte_loss_scale * grad_scale,
                None,
                compute_grad,
                want_pstats,
                wbb.n_act_pad,
            );
            if let (Some(dbb), Some(aux_b)) = (dbyte_b_opt, aux_b_opt) {
                comp_bwd_pack = Some((wbb, dbb, aux_b));
            }
            let loss_ab =
                0.5 * (byte_stats[0] / byte_stats[1].max(1.0) + bst_b[0] / bst_b[1].max(1.0));
            let nll_ab = (byte_stats[2] + bst_b[2]) / (byte_stats[3] + bst_b[3]).max(1.0);
            (loss_ab, nll_ab)
        } else {
            (
                byte_stats[0] / byte_stats[1].max(1.0),
                byte_stats[2] / byte_stats[3].max(1.0),
            )
        };
        let approx_bpb = if want_pstats {
            ((raw_byte_nll_per_tok * (wbatch.total_bytes_covered as f64) + sum_len_nll)
                / ((tb.total_bytes.max(1) as f64) * std::f64::consts::LN_2))
                .max(0.0)
        } else {
            0.0
        };

        // 6. SIGReg Epps-Pulley Quadrature on `(e_true, z_surf_buf)`
        let mut de_sig_opt = if compute_grad {
            Some(Buf::zeros(nw * d3))
        } else {
            None
        };
        let mut dz_sig_opt = if compute_grad {
            Some(Buf::zeros(nw * d3))
        } else {
            None
        };
        let l_sigreg = if self.cfg.lambda_sig > 0.0 && (compute_grad || read_aux_stats) {
            compute_dual_sigreg_loss_ex(
                &e_true,
                &z_surf_buf,
                &self.sigreg_dirs_d3,
                None,
                self.cfg.lambda_sig * grad_scale,
                de_sig_opt.as_mut(),
                dz_sig_opt.as_mut(),
                read_aux_stats || !compute_grad,
                nw,
                d3,
                SIGREG_NUM_DIRS,
            )
        } else {
            0.0
        };

        // 7. Full Analytical Zero-Sync CUDA Backpropagation
        let dw_left_out = if compute_grad {
            let surf_tp = surf_tp_opt.as_ref().unwrap();
            let comp_ref = comp_bwd_pack
                .as_ref()
                .map(|(wb_b, db_b, aux_b)| (wb_b, db_b, aux_b));
            let (dz_prev_surf, mut dz_cur_surf) = self.parallel_surface.backward_train_compact(
                dlen_opt.as_ref().unwrap(),
                dbyte_opt.as_ref().unwrap(),
                &wbatch,
                comp_ref,
                tb.batch_size,
                surf_tp,
            );
            if let Some(ref dz_sig) = dz_sig_opt {
                dz_cur_surf = backend::axpy(&dz_cur_surf, dz_sig, 1.0);
            }

            let mut dz_bos_sph = Buf::zeros(d3);
            let de_from_prev =
                shift_right_per_seq_bwd(&dz_prev_surf, &mut dz_bos_sph, &tb.seq_word_offs, d3);
            let dz_bos_raw = gopa_ffi::sphere2_norm_bwd(
                &self.trunk.z_bos_raw.w,
                &dz_bos_sph,
                self.trunk.n_blocks_q,
            );
            self.trunk.z_bos_raw.g = backend::axpy(&self.trunk.z_bos_raw.g, &dz_bos_raw, 1.0);

            let dz_surf_tot = backend::axpy(&dz_cur_surf, &de_from_prev, 1.0);
            let (mut dz_sel_canvas, mut de_true_tot) = bi_ffi::scatter_dz_surf_bwd_gpu(
                &dz_surf_tot,
                &corr.loss_weight_mask,
                &layout.flat_to_slot_dev,
                nw,
                n_rows_canvas,
                d3,
            );
            if let Some(ref dz_sc_b) = dz_sel_from_sc {
                dz_sel_canvas = backend::axpy(&dz_sel_canvas, dz_sc_b, 1.0);
            }
            if let Some(ref de_sig) = de_sig_opt {
                de_true_tot = backend::axpy(&de_true_tot, de_sig, 1.0);
            }

            let (mut de_hat_rev, mut dlogits_rev) = rev_grads_opt.unwrap();
            self.trunk.op_head.select_fiber_bwd_gpu(
                &dz_sel_canvas,
                &e_hat_khyp,
                None,
                sel_tp_opt.as_ref().unwrap(),
                &mut de_hat_rev,
                &mut dlogits_rev,
                n_rows_canvas,
            );

            let mut dz_corrupt = self.trunk.backward_biblock_sweep(
                None,
                &de_hat_rev,
                &dlogits_rev,
                dconf_opt.as_ref().unwrap(),
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                sweep_idx,
                bi_tp_opt.as_ref().unwrap(),
            );
            if let Some(ref dz_sc_a) = dz_corrupt_from_sc {
                dz_corrupt = backend::axpy(&dz_corrupt, dz_sc_a, 1.0);
            }

            // Backprop `dz_corrupt` through `slerp2(e_target_sg, mu_canvas, t)` into `mu_raw` (and `e_true` if unfrozen) (`0` host syncs!)
            let want_da = frozen_target_sg.is_none();
            let (da_canvas_opt, dmu_canvas_opt) = bi_ffi::slerp2_bwd(
                &e_target_canvas_sg,
                &corr.mu_canvas,
                &corr.t_buf,
                &dz_corrupt,
                want_da,
                true,
                n_rows_canvas,
                b_q,
            );
            if let Some(da_canvas) = da_canvas_opt {
                bi_ffi::unpack_canvas_add_gpu(
                    &da_canvas,
                    &layout.flat_to_slot_dev,
                    &mut de_true_tot,
                    nw,
                    d3,
                );
            }
            if let Some(dmu_canvas) = dmu_canvas_opt {
                let dmu_sph = bi_ffi::reduce_dmu_blocks_gpu(
                    &dmu_canvas,
                    layout.n_blks_tot,
                    w_blk,
                    BI_MAX_W_BLK,
                    d3,
                );
                let dmu_raw = gopa_ffi::sphere2_norm_bwd(
                    &self.trunk.mask_anchors.mu_raw.w,
                    &dmu_sph,
                    BI_MAX_W_BLK * b_q,
                );
                self.trunk.mask_anchors.mu_raw.g =
                    backend::axpy(&self.trunk.mask_anchors.mu_raw.g, &dmu_raw, 1.0);
            }

            // Backprop `de_true_tot` into `w_word_in`, returning `dw_left` for unified `ByteWing.left` bwd!
            let du_word = gopa_ffi::sphere2_norm_bwd(&u_word_raw, &de_true_tot, nw * b_q);
            let dw_left = backend::linear_backward(
                &du_word,
                w_left,
                &self.trunk.w_word_in.w,
                &mut self.trunk.w_word_in.g,
                nw,
                self.cfg.base.d2,
                d3,
            );
            Some(dw_left)
        } else {
            None
        };

        let total_loss = (self.cfg.lambda_byte_diff as f64) * byte_diff_loss
            + (self.cfg.lambda_len as f64) * len_ce_nll
            + (self.cfg.lambda_rev as f64) * (l_op_rev + (self.cfg.lambda_bal as f64) * l_bal_rev)
            + (self.cfg.lambda_shortcut as f64) * l_shortcut
            + (self.cfg.lambda_conf as f64) * l_conf
            + (self.cfg.lambda_sig as f64) * l_sigreg;

        (
            Galois03BiBlockStats {
                total_loss,
                byte_diff_nll_per_tok: raw_byte_nll_per_tok,
                len_ce_nll,
                approx_bpb,
                l_op_rev,
                l_bal_rev,
                l_shortcut,
                l_conf,
                l_sigreg,
                used_shortcut: corr.is_shortcut_step,
                used_self_cond,
                avg_b_per_word: tb.avg_bytes_per_word(),
            },
            dw_left_out,
        )
    }

    /// Fused Joint Micro-Batch Execution (`Causal Mode A + Bi-Block Mode B`) sharing a single
    /// `TreeBatch` + `ByteWing.forward_left` + `ByteWing.backward_left` and accumulating `grad_scale`-weighted
    /// parameter gradients directly in-place onto `p.g` (`0 MiB` extra accumulation VRAM!).
    #[allow(clippy::too_many_arguments)]
    pub fn run_microbatch_joint_scaled(
        &mut self,
        seqs: &[&[u8]],
        r_loops: usize,
        step: usize,
        step_seed: u64,
        p_local_drop: f32,
        grad_scale: f32,
        read_stats: bool,
        collect_telem: bool,
        read_expert_util: bool,
    ) -> (Galois03CausalStats, Galois03BiBlockStats, bool) {
        let (pol, probe_opt, lam_any, beta_route, is_adapt) =
            self.adaptive_arl_policy_for_step(r_loops, step);
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, bw_l_opt) = self.byte_wing.forward_left(&tb, &tdev, true);

        let (c_stats, c_left_opt) = self.run_causal_from_preencoded_left(
            &tb,
            &tdev,
            &x_byte_left,
            &w_left,
            &pol,
            probe_opt,
            lam_any,
            beta_route,
            None,
            step_seed,
            p_local_drop,
            grad_scale,
            true,
            read_stats,
            collect_telem,
            read_expert_util,
        );
        drop(x_byte_left);

        let (b_stats, b_dw_left_opt) = self.run_biblock_from_preencoded_left(
            &tb,
            &tdev,
            &w_left,
            step_seed ^ 0x55AA_CC33,
            grad_scale,
            true,
            read_stats,
            read_stats,
            true,
            None,
            None,
            None,
            None,
            None,
        );

        let bw_l = bw_l_opt.expect("bw_l tape");
        let (dw_l_c, dx_skip_c) = c_left_opt.expect("causal left grads");
        let dw_l_b = b_dw_left_opt.expect("biblock left grads");
        let dw_l_tot = backend::axpy(&dw_l_c, &dw_l_b, 1.0);
        self.byte_wing
            .backward_left(&dw_l_tot, &dx_skip_c, &bw_l, &tb, &tdev);

        (c_stats, b_stats, is_adapt)
    }

    /// Joint 4-Axis Dual-Mode Training Step (`zero_grad -> Shared ByteWing.left -> Causal + BiBlock -> RC-Muon + AdamW`).
    pub fn train_joint_step(
        &mut self,
        seqs: &[&[u8]],
        r_loops: usize,
        step: usize,
        lr: f32,
        wd: f32,
        grad_clip: f32,
        step_seed: u64,
    ) -> (Galois03CausalStats, Galois03BiBlockStats, f32) {
        self.zero_grad();
        let (c_stats, b_stats, is_adapt) = self.run_microbatch_joint_scaled(
            seqs,
            r_loops,
            step,
            step_seed,
            self.cfg.p_local_drop,
            1.0,
            true,
            step % 25 == 0,
            true,
        );
        self.apply_post_step_arl_updates(&c_stats, is_adapt);
        let gnorm = self.step_rc_muon_adamw(step, lr, wd, grad_clip);
        (c_stats, b_stats, gnorm)
    }
    // -------------------------------------------------------------------------
    // 3. Fused `RC-Muon + muP AdamW` Optimizer Step
    // -------------------------------------------------------------------------

    pub fn step_rc_muon_adamw(&mut self, step: usize, lr: f32, wd: f32, max_grad_norm: f32) -> f32 {
        #[cfg(feature = "cuda")]
        {
            let gamma_ptr = self.trunk.op_head.gamma.w.as_ptr();
            let w_pi_ptr = self.trunk.op_head.w_pi.w.as_ptr();
            let eta_ptr = self.trunk.eta_step.w.as_ptr();
            let muon_lr = (lr * 6.0).min(0.025);

            let mut params = self.collect_params_mut();
            let main_ptrs: Vec<*const f32> = params.iter().map(|p| p.g.as_ptr()).collect();
            let main_lens: Vec<i32> = params.iter().map(|p| p.g.len() as i32).collect();
            let norm_sq_dev = backend::multi_grad_norm2_ptrs(&main_ptrs, &main_lens, &[], &[]);
            let (grad_norm, _) = backend::read_grad_norm2(1.0);

            let mut muon_groups: BTreeMap<
                (usize, usize),
                (Vec<*mut f32>, Vec<*const f32>, Vec<*mut f32>, Vec<*mut f32>),
            > = BTreeMap::new();
            let mut adam_descs: Vec<backend::CudaAdamWDesc> = Vec::new();
            let mut any_chunked_moe = false;

            for p in params.iter_mut() {
                if p.use_rc_muon {
                    let chunks = p.muon_chunks.max(1);
                    if chunks > 1 {
                        any_chunked_moe = true;
                    }
                    let sub_rows = p.rows / chunks;
                    let sub_elems = sub_rows * p.cols;
                    let sub_v_stride = sub_rows + 2;
                    let entry = muon_groups
                        .entry((sub_rows, p.cols))
                        .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
                    for c in 0..chunks {
                        unsafe {
                            entry.0.push(p.w.as_mut_ptr().add(c * sub_elems));
                            entry.1.push(p.g.as_ptr().add(c * sub_elems));
                            entry.2.push(p.m.as_mut_ptr().add(c * sub_elems));
                            entry.3.push(p.v.as_mut_ptr().add(c * sub_v_stride));
                        }
                    }
                } else {
                    let p_ptr = p.w.as_ptr();
                    let p_lr = if p_ptr == gamma_ptr || p_ptr == w_pi_ptr || p_ptr == eta_ptr {
                        muon_lr
                    } else if p.rows >= 10 {
                        if p.wd_mult >= 0.25 {
                            lr * 2.5 * (128.0 / (p.cols.max(1) as f32)).min(1.0)
                        } else {
                            lr * 3.0
                        }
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
            if any_chunked_moe {
                g02_ffi::moe_invalidate_wcache();
            }

            if !adam_descs.is_empty() {
                backend::multi_adamw_clipped(
                    &adam_descs,
                    norm_sq_dev,
                    0.90,
                    0.95,
                    1e-8,
                    step.max(1),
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
            let _ = (step, lr, wd, max_grad_norm);
            0.0
        }
    }

    // -------------------------------------------------------------------------
    // 4. Mode C: 100% Zero-BP (`M=0, V=0`) 3-Clock Nullspace-NS5 Live Adaptation
    // -------------------------------------------------------------------------

    /// Calibrates the ZBT protected general-language bases `P_d3 [d3, r_prot]` and `P_d2 [d_byte, r_prot_d2]`
    /// from real reference text (zero backward pass, zero optimizer allocation).
    pub fn calibrate_zbt_protected_basis(&mut self, ref_seqs: &[&[u8]], r_loops: usize, seed: u64) {
        let tb = TreeBatch::from_sequences(ref_seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (xl, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let (cg, _) = self.trunk.forward_causal_gopa(
            &w_left,
            &tb,
            &tdev,
            r_loops,
            self.cfg.tau_op,
            self.cfg.hard_1hot_mode,
            0.0,
            0.0,
            0.0,
            &self.sigreg_dirs_d3,
            SIGREG_NUM_DIRS,
            None,
            false,
            false,
            false,
        );
        let s_byte = eval_byte_wing_s_byte_forward(
            &self.byte_wing,
            &xl,
            &w_left,
            &cg.z_word_d2,
            &cg.z_byte_slot_d2,
            &tb,
            &tdev,
        );
        self.zbt
            .calibrate_from_activations_dual(&[cg.h_norm], &[s_byte], seed);
        self.zbt.rebind_sleep_base(&self.trunk.w_to_byte_ctx.w);
    }

    /// Executes 100% Zero-Backprop (`M=0, V=0`) online adaptation on an incoming stream chunk:
    ///   - Runs **1 forward pass** (`ByteWing.left -> Galois03WordTrunk -> ByteWing.s_byte`).
    ///   - Updates Clock-1 fast deltas in `null(P_d3^T)` and `null(P_d2^T)` using GOPA's spherical
    ///     operator residual `(z_pred_eff - e_true)`, residual-stream feedback alignment `e_ctx`,
    ///     and local Nibble-DFA softmax residual gated by `mode` (`pi_prov`).
    ///   - Strict `0x00000000` weight freeze when `mode == ProvenanceMode::GenerateUnverified`!
    pub fn observe_stream_zero_bp(
        &mut self,
        seqs: &[&[u8]],
        r_loops: usize,
        mode: ProvenanceMode,
        allow_sleep_merge: bool,
    ) -> ZbtStepReport {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let nw = tb.total_words;
        let word_prov = ProvenanceMask::uniform(nw, mode);
        if !word_prov.any_plastic() {
            return ZbtStepReport::default();
        }

        let (xl, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let (cg, _) = self.trunk.forward_causal_gopa(
            &w_left,
            &tb,
            &tdev,
            r_loops,
            self.cfg.tau_op,
            self.cfg.hard_1hot_mode,
            0.0,
            0.0,
            0.0,
            &self.sigreg_dirs_d3,
            SIGREG_NUM_DIRS,
            Some(&self.zbt),
            true,
            false,
            false,
        );

        self.zbt.step_zero_bp_from_gopa(
            &self.byte_wing,
            &xl,
            &w_left,
            &tb,
            &tdev,
            &cg.h_norm,
            &cg.h_plan,
            &cg.z_pred,
            &cg.e_true,
            &cg.z_word_d2,
            &cg.z_byte_slot_d2,
            &cg.s_word_surprise,
            &word_prov,
            &mut self.trunk.w_to_byte_ctx.w,
            allow_sleep_merge,
        )
    }

    /// Retroactive Verifier-Gated Zero-BP Self-Commit (`Mini-RSI` hook):
    /// updates Clock-1 weights ONLY if `verifier.verify(candidate)` succeeds (`pi_prov = 1`).
    pub fn verify_and_commit_candidate_zero_bp<V: VerifierHook>(
        &mut self,
        candidate: &[u8],
        r_loops: usize,
        verifier: &V,
    ) -> (bool, ZbtStepReport) {
        let slices = [candidate];
        let tb = TreeBatch::from_sequences(&slices);
        let mask = self
            .zbt
            .verify_candidate_words(candidate, tb.total_words, verifier);
        if !mask.any_plastic() {
            return (false, ZbtStepReport::default());
        }
        let rep =
            self.observe_stream_zero_bp(&slices, r_loops, ProvenanceMode::CommitVerified, false);
        (true, rep)
    }

    // -------------------------------------------------------------------------
    // 5. Inference Modes:
    //    (a) Causal Undo-Planned UTF-8 Stream (`GOPA` Reversible Orbit Planning + `ARL` Halting)
    //    (b) Zero-Sync Discrete Geodesic Parallel Block Diffusion (`Bi-UICE Turbo v0.4`)
    // -------------------------------------------------------------------------

    pub fn generate_causal_orbit_utf8(
        &self,
        prompt: &[u8],
        max_new_bytes: usize,
        plan_cfg: &OrbitPlanConfig,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> (Vec<u8>, usize, f32) {
        let (buf, rewinds, mean_e, _avg_loops) = self.generate_causal_orbit_utf8_arl(
            prompt,
            max_new_bytes,
            plan_cfg,
            0.0,
            temperature,
            top_p,
            seed,
        );
        (buf, rewinds, mean_e)
    }

    /// Generates `max_new_bytes` valid RFC-3629 UTF-8 bytes using Word-Boundary `ReversibleSharedBank`
    /// Speculative Orbit Planning + ARL Write-on-Ready adaptive loop halting (`tau_arl`, `0` plastic contamination).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_causal_orbit_utf8_arl(
        &self,
        prompt: &[u8],
        max_new_bytes: usize,
        plan_cfg: &OrbitPlanConfig,
        tau_arl: f32,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> (Vec<u8>, usize, f32, f32) {
        let mut rng = Rng::new(seed);
        let mut buf: Vec<u8> = if prompt.is_empty() {
            vec![b' ']
        } else {
            prompt.to_vec()
        };
        let d3 = self.cfg.base.d3;
        let max_ctx_bytes = 512usize;

        let mut bank = ReversibleSharedBank::new(self.cfg.base.h3_mem, 512);
        let mut total_rewinds = 0usize;
        let mut energy_sum = 0.0f32;
        let mut loops_sum = 0.0f32;
        let mut plan_cnt = 0usize;
        let mut added = 0usize;

        while added < max_new_bytes {
            let mut start = buf.len().saturating_sub(max_ctx_bytes);
            while start < buf.len() && (buf[start] & 0xC0) == 0x80 {
                start += 1;
            }
            let ctx_slice = &buf[start..];
            let tb_ctx = TreeBatch::from_sequences(&[ctx_slice]);
            let tdev_ctx = TreeBatchDev::upload(&tb_ctx);
            let (_xl_ctx, w_ctx, _) = self.byte_wing.forward_left(&tb_ctx, &tdev_ctx, false);
            let (e_ctx, _) = self.trunk.encode_word_fibers(&w_ctx, tb_ctx.total_words);
            let z_bos_v = self.trunk.z_bos_spherical().to_vec();

            let mut st_scan = StreamCutterState::new();
            let mut last_word_closed = false;
            for &b in ctx_slice {
                let s = st_scan.push_byte(b);
                last_word_closed = s.char_completed && s.word_completed;
            }
            let n_completed = if last_word_closed {
                tb_ctx.total_words
            } else {
                tb_ctx.total_words.saturating_sub(1)
            };

            let e_ctx_v = e_ctx.to_vec();
            let mut prefix_fibers = Vec::with_capacity((n_completed + 1) * d3);
            prefix_fibers.extend_from_slice(&z_bos_v);
            if n_completed > 0 {
                prefix_fibers.extend_from_slice(&e_ctx_v[..n_completed * d3]);
            }

            bank.reset();
            for p_idx in 1..=n_completed {
                let sub = Buf::from_slice(&prefix_fibers[..p_idx * d3]);
                let _ = self.trunk.forward_single_word_revbank_arl(
                    &sub,
                    p_idx,
                    &mut bank,
                    plan_cfg.max_loops,
                    tau_arl,
                    false,
                );
            }

            let decision =
                self.trunk
                    .plan_next_word_orbit_arl(&prefix_fibers, &mut bank, plan_cfg, tau_arl);
            total_rewinds += decision.rewinds_executed;
            energy_sum += decision.min_energy;
            loops_sum += decision.avg_loops_used;
            plan_cnt += 1;

            let q_policy = if tau_arl > 0.0 {
                ArlExecPolicy::DualThresholdInfer {
                    r_max: plan_cfg.max_loops,
                    tau_bpb: tau_arl,
                }
            } else {
                ArlExecPolicy::DualUnthrottled {
                    r_loops: plan_cfg.max_loops,
                    use_compaction: false,
                }
            };

            // Burst-render 1 self-synchronizing word conditioned on committed `\hat{z}_w^*`
            while added < max_new_bytes {
                let mut query = Vec::with_capacity(buf.len() - start + 1);
                query.extend_from_slice(&buf[start..]);
                query.push(0u8);

                let slices = [query.as_slice()];
                let tb_q = TreeBatch::from_sequences(&slices);
                let tdev_q = TreeBatchDev::upload(&tb_q);
                let nw_q = tb_q.total_words;
                let (xl_q, w_q, _) = self.byte_wing.forward_left(&tb_q, &tdev_q, false);
                let zbt_ref = if self.zbt.enabled {
                    Some(&self.zbt)
                } else {
                    None
                };
                let (e_true_q, z_prev_q, y_hist_q, w_max_q, _, arl_telem_q) = self
                    .trunk
                    .forward_arl_trajectory(&w_q, &tb_q, &tdev_q, &q_policy, false, false, false);
                let (mut cg_q, _) = self.trunk.project_gopa_readout(
                    y_hist_q.last().unwrap(),
                    &e_true_q,
                    &z_prev_q,
                    w_max_q,
                    &tb_q,
                    &tdev_q,
                    self.cfg.tau_op,
                    self.cfg.hard_1hot_mode,
                    0.0,
                    0.0,
                    0.0,
                    &self.sigreg_dirs_d3,
                    SIGREG_NUM_DIRS,
                    zbt_ref,
                    false,
                    false,
                    false,
                    &arl_telem_q,
                );

                // Inject minimum-energy planned Spin(4) fiber `\hat{z}_w^*` at active tail word!
                let mut zp_v = cg_q.z_pred.to_vec();
                zp_v[(nw_q - 1) * d3..nw_q * d3].copy_from_slice(&decision.chosen_fiber);
                let zp_raw_buf = Buf::from_slice(&zp_v);
                let zp_buf = if let Some(zbt) = zbt_ref {
                    zbt.apply_latent_delta_to_zpred(&zp_raw_buf, &cg_q.h_norm, nw_q)
                } else {
                    zp_raw_buf
                };
                let h_plan =
                    g02_ffi::gated_lerp_fwd(&cg_q.h_norm, &zp_buf, &self.trunk.g_op_mix.w, 0);
                cg_q.z_word_d2 = if let Some(zbt) = zbt_ref {
                    zbt.forward_effective_word_ctx(&h_plan, &self.trunk.w_to_byte_ctx.w, nw_q)
                } else {
                    backend::linear(
                        &h_plan,
                        &self.trunk.w_to_byte_ctx.w,
                        nw_q,
                        d3,
                        self.cfg.base.d2,
                    )
                };
                let slots_packed = backend::linear(
                    &h_plan,
                    &self.trunk.w_word_to_byte_slots.w,
                    nw_q,
                    d3,
                    super::super::galois_02::spec::MAX_B_PER_WORD * self.cfg.base.d2,
                );
                cg_q.z_byte_slot_d2 = g02_ffi::slot_pack_bwd(
                    &slots_packed,
                    &tdev_q.byte_to_word,
                    &tdev_q.byte_word_slot,
                    tb_q.total_bytes,
                    super::super::galois_02::spec::MAX_B_PER_WORD,
                    self.cfg.base.d2,
                );

                let lp_buf = if self.zbt.enabled && self.zbt.nib_active {
                    self.zbt.eval_right_logprobs256_with_head(
                        &self.byte_wing,
                        &xl_q,
                        &w_q,
                        &cg_q.z_word_d2,
                        &cg_q.z_byte_slot_d2,
                        &tb_q,
                        &tdev_q,
                    )
                } else {
                    self.byte_wing.forward_right_logprobs256(
                        &xl_q,
                        &w_q,
                        &cg_q.z_word_d2,
                        &cg_q.z_byte_slot_d2,
                        &tb_q,
                        &tdev_q,
                    )
                };
                let lp_all = lp_buf.to_vec();
                let last_row = &lp_all[(tb_q.total_bytes - 1) * 256..tb_q.total_bytes * 256];

                let mut dfa = 0u8;
                for &b in &buf[start..] {
                    dfa = UTF8_DFA.step(dfa, b);
                }
                let next_b = sample_valid_utf8_byte(last_row, dfa, temperature, top_p, &mut rng);
                buf.push(next_b);
                added += 1;

                let mut st_chk = StreamCutterState::new();
                let mut closed_now = false;
                for &b in &buf[start..] {
                    let s = st_chk.push_byte(b);
                    closed_now = s.char_completed && s.word_completed;
                }
                if closed_now {
                    break;
                }
            }
        }

        let mut dfa = 0u8;
        let mut valid_end = buf.len();
        for (i, &b) in buf.iter().enumerate() {
            dfa = UTF8_DFA.step(dfa, b);
            if dfa == 0 {
                valid_end = i + 1;
            }
        }
        buf.truncate(valid_end);

        let mean_e = if plan_cnt > 0 {
            energy_sum / (plan_cnt as f32)
        } else {
            0.0
        };
        let avg_loops = if plan_cnt > 0 {
            loops_sum / (plan_cnt as f32)
        } else {
            plan_cfg.max_loops as f32
        };
        (buf, total_rewinds, mean_e, avg_loops)
    }

    /// Zero-Sync GPU Discrete 1-Hot Mode-Committed Geodesic Word-Block Revision (`Bi-UICE Turbo v0.3/v0.4`):
    ///   - Keeps `z0_canvas` fixed as the `Spin(4)` base gauge frame (`\mu_j` on free slots, `e_anchor` on pinned)
    ///     matching `run_batch_biblock` self-conditioning 1-to-1 (`0` rotational overshoot across `S_rev`),
    ///   - Uses Sweep-Consistent Gumbel-Max Coupling (`coupled_seed` fixed across sweeps) with `min_p` nucleus
    ///     mode filtering (`turbo_mode_one_hot_gpu`), committing the exact discrete 1-hot mode fiber on the final sweep!
    #[allow(clippy::too_many_arguments)]
    pub fn revise_words_geodesic_discrete(
        &self,
        z0_canvas: &Buf,
        pinned_flags: &[bool],
        past_bank_snaps: &[Buf],
        f_init_buf: &Buf,
        blk_valid_dev: Option<&G02RawDev>,
        n_blks: usize,
        w_blk: usize,
        s_rev: usize,
        temperature: f32,
        seed: u64,
        allow_bf16_flash64: bool,
    ) -> Buf {
        let rows = n_blks * w_blk;
        let d3 = self.cfg.base.d3;
        let b_q = d3 / 4;
        let sweeps = s_rev.max(1);
        let d_step = 1.0f32 / (sweeps as f32);
        let mode_temp = (temperature * 0.85).clamp(0.0, 0.90);
        let coupled_seed = seed ^ 0xD15C_1F07_2026_0303;

        let mut t_host = vec![1.0f32; rows];
        let mut d_host = vec![d_step; rows];
        let mut c_host = vec![0.0f32; rows];
        let mut pin_alpha_host = vec![0.0f32; rows];
        for r in 0..rows {
            if pinned_flags[r] {
                t_host[r] = 0.0;
                d_host[r] = 0.0;
                c_host[r] = 1.0;
                pin_alpha_host[r] = 1.0;
            }
        }
        let t_buf = Buf::from_slice(&t_host);
        let d_buf = Buf::from_slice(&d_host);
        let c_buf = Buf::from_slice(&c_host);
        let pin_alpha_buf = Buf::from_slice(&pin_alpha_host);

        let mut z_sc: Option<Buf> = None;
        let mut z_final: Option<Buf> = None;
        let sc_blend = Buf::from_slice(&vec![0.70f32; rows]);

        for sw in 0..sweeps {
            let s_idx = usize::from(z_sc.is_some());
            let (_zd, eh, lg, _conf_lg, _) = self.trunk.forward_biblock_sweep_gpu(
                z0_canvas,
                &c_buf,
                &t_buf,
                &d_buf,
                z_sc.as_ref(),
                past_bank_snaps,
                Some(f_init_buf),
                None,
                blk_valid_dev,
                n_blks,
                w_blk,
                s_idx,
                allow_bf16_flash64,
                false,
            );
            let one_hot =
                bi_ffi::turbo_mode_one_hot_gpu(&lg, mode_temp, coupled_seed, rows, self.cfg.k_hyp);
            let (e0_pred, _) = self.trunk.op_head.select_fiber_fwd(
                &eh,
                &one_hot,
                rows,
                false,
                self.cfg.tau_op,
                false,
            );
            let e0_anchored = bi_ffi::slerp2_fwd(&e0_pred, z0_canvas, &pin_alpha_buf, rows, b_q);

            if sw + 1 == sweeps {
                z_final = Some(e0_anchored);
            } else {
                z_sc = Some(if let Some(ref prev_sc) = z_sc {
                    bi_ffi::slerp2_fwd(prev_sc, &e0_anchored, &sc_blend, rows, b_q)
                } else {
                    e0_anchored
                });
            }
        }

        z_final.unwrap_or_else(|| z_sc.unwrap_or_else(|| clone_buf(z0_canvas)))
    }

    /// Generates an entire `W_blk`-word block in parallel via `S_rev` Discrete Geodesic Bidirectional sweeps
    /// + `S_surf` 3-Phase UTF-8 Cascade & MDLM SUBS Carry-Over Parallel Intra-Word (`1..=10 B`) Diffusion sweeps
    /// (`0` byte-by-byte AR!), supporting optional pinned trailing-suffix anchors (`Gate G3-2`, `G3-4`, & Reversal Arena).
    pub fn generate_biblock_parallel_utf8(
        &self,
        past_prefix: &[u8],
        trailing_anchor: Option<&[u8]>,
        n_free_words: usize,
        s_rev_override: Option<usize>,
        s_surf_override: Option<usize>,
        temperature: f32,
        seed: u64,
    ) -> BiBlockGenOutput {
        let t0 = Instant::now();
        let d3 = self.cfg.base.d3;
        let fast_bf16 = backend::is_fast_gemm();

        // 1. Encode optional trailing suffix anchor words into true fibers & exact pinned byte lengths
        let (anchor_fibers, anchor_lens, anchor_bytes32, anchor_str, n_anchor) =
            if let Some(anc) = trailing_anchor.filter(|s| !s.is_empty()) {
                let tb_a = TreeBatch::from_sequences(&[anc]);
                let tdev_a = TreeBatchDev::upload(&tb_a);
                let (_xla, wa, _) = self.byte_wing.forward_left(&tb_a, &tdev_a, false);
                let (ea, _) = self.trunk.encode_word_fibers(&wa, tb_a.total_words);
                let wb_a = WordByteCanvasBatch::build(&tb_a, seed, 0.0, Some(1.0));
                let raw_t = wb_a
                    .targets_u8_dev
                    .to_u8_vec(tb_a.total_words * G03_WORD_TILE_SLOTS);
                (
                    ea.to_vec(),
                    wb_a.word_lens_host,
                    raw_t,
                    String::from_utf8_lossy(anc).into_owned(),
                    tb_a.total_words,
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new(), String::new(), 0usize)
            };

        let w_tot = (n_free_words.max(1) + n_anchor).min(BI_MAX_W_BLK);
        let n_free = w_tot.saturating_sub(n_anchor);

        // 2. Commit past prefix words into Read-Only O(1) Shared-Bank snapshots + stateful U-MES-KV!
        let (mut umes_k, mut umes_v) = self.parallel_surface.init_umes_states(1);
        let z_bos_sph = self.trunk.z_bos_spherical();
        let (past_snaps, f_init_buf) = if !past_prefix.is_empty() {
            let tb_p = TreeBatch::from_sequences(&[past_prefix]);
            let tdev_p = TreeBatchDev::upload(&tb_p);
            let (_xlp, wp, _) = self.byte_wing.forward_left(&tb_p, &tdev_p, false);
            let (ep, _) = self.trunk.encode_word_fibers(&wp, tb_p.total_words);
            let lay_p = WordBlockLayout::from_tree_batch(&tb_p, w_tot);
            let (ep_canvas, _fi_p) = bi_ffi::pack_canvas_and_finit_gpu(
                &ep,
                &z_bos_sph,
                &lay_p.flat_to_slot_dev,
                &lay_p.blk_valid_dev,
                tb_p.total_words,
                1,
                lay_p.blks_per_seq,
                w_tot,
                d3,
            );
            let (_snaps, final_banks) = self
                .trunk
                .build_readonly_past_word_banks(&ep_canvas, &lay_p, None, true);

            for g in 0..lay_p.blks_per_seq {
                let vlen = lay_p.blk_valid_len[g];
                let vdev = G02RawDev::from_i32(&[vlen]);
                let mut blk_sub = Buf::zeros(w_tot * d3);
                blk_sub.copy_range_from(0, &ep_canvas, g * w_tot * d3, w_tot * d3);
                self.parallel_surface.commit_umes_block_state(
                    &blk_sub,
                    Some(&vdev),
                    &mut umes_k,
                    &mut umes_v,
                    1,
                    w_tot,
                );
            }

            let mut tail_buf = Buf::uninit(d3);
            tail_buf.copy_range_from(0, &ep, (tb_p.total_words - 1) * d3, d3);
            (final_banks, tail_buf)
        } else {
            let zero_banks: Vec<Buf> = self
                .trunk
                .core_blocks
                .iter()
                .map(|blk| Buf::zeros(blk.h_mem * 4 * 256))
                .collect();
            (zero_banks, z_bos_sph)
        };

        // 3. Initialize Active `w_tot`-Word Canvas (`[mu_0..mu_{n_free-1}, e_anchor_0..e_anchor_{n_anc-1}]`)
        let mu_sph = self.trunk.mask_anchors.mu_spherical().to_vec();
        let mut z0_v = vec![0.0f32; w_tot * d3];
        let mut pinned_flags = vec![false; w_tot];
        let mut is_pinned_u8 = vec![0u8; w_tot];
        let mut pinned_lens_i32 = vec![0i32; w_tot];
        let mut pinned_bytes_u8 = vec![0u8; w_tot * G03_WORD_TILE_SLOTS];

        for j in 0..n_free {
            z0_v[j * d3..(j + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
        }
        for a in 0..n_anchor {
            let j = n_free + a;
            z0_v[j * d3..(j + 1) * d3].copy_from_slice(&anchor_fibers[a * d3..(a + 1) * d3]);
            pinned_flags[j] = true;
            is_pinned_u8[j] = 1;
            pinned_lens_i32[j] = anchor_lens[a].clamp(1, G03_MAX_WORD_BYTES as i32);
            pinned_bytes_u8[j * G03_WORD_TILE_SLOTS..(j + 1) * G03_WORD_TILE_SLOTS]
                .copy_from_slice(
                    &anchor_bytes32[a * G03_WORD_TILE_SLOTS..(a + 1) * G03_WORD_TILE_SLOTS],
                );
        }

        let s_rev = s_rev_override.unwrap_or(self.cfg.s_rev_infer).max(1);
        let vlen_dev = G02RawDev::from_i32(&[w_tot as i32]);
        let z0_buf = Buf::from_slice(&z0_v);

        // 4. `S_rev` Sweep-Consistent Discrete 1-Hot Geodesic Word-Block Revision (`0` host syncs!)
        let z_cur_buf = self.revise_words_geodesic_discrete(
            &z0_buf,
            &pinned_flags,
            &past_snaps,
            &f_init_buf,
            Some(&vlen_dev),
            1,
            w_tot,
            s_rev,
            temperature,
            seed ^ 0xBEEF_0303,
            fast_bf16,
        );

        // 5. Build `z_prev_buf` on GPU (`shift_block_prev_gpu`) and Parallel 3-Phase UTF-8 Cascade Decode!
        let z_prev_buf = bi_ffi::shift_block_prev_gpu(&z_cur_buf, &f_init_buf, 1, w_tot, d3);

        let mut init_seam = vec![256u16; w_tot * 3];
        if !past_prefix.is_empty() {
            let plen = past_prefix.len();
            init_seam[0] = past_prefix[plen - 1] as u16;
            if plen >= 2 {
                init_seam[1] = past_prefix[plen - 2] as u16;
            }
            if plen >= 3 {
                init_seam[2] = past_prefix[plen - 3] as u16;
            }
        }

        let pl_dev = BiRawDev::from_i32(&pinned_lens_i32);
        let pb_dev = BiRawDev::from_u8(&pinned_bytes_u8);
        let ip_dev = BiRawDev::from_u8(&is_pinned_u8);
        let s_surf = s_surf_override.unwrap_or(self.cfg.s_surf_infer).max(1);

        let (bytes32_dev, eff_lens_dev) = self.parallel_surface.decode_words_parallel_gpu(
            &z_prev_buf,
            &z_cur_buf,
            &umes_k,
            &umes_v,
            Some(&init_seam),
            if n_anchor > 0 { Some(&pl_dev) } else { None },
            if n_anchor > 0 { Some(&pb_dev) } else { None },
            if n_anchor > 0 { Some(&ip_dev) } else { None },
            1,
            w_tot,
            s_surf,
            self.cfg.remask_ratio,
            temperature,
            seed ^ 0xCAFE_0303,
        );

        let raw_b32 = bytes32_dev.to_u8_vec(w_tot * G03_WORD_TILE_SLOTS);
        let eff_lens = eff_lens_dev.to_i32_vec(w_tot);

        let mut full_bytes = past_prefix.to_vec();
        let mut free_words = Vec::with_capacity(n_free);
        let mut free_byte_lens = Vec::with_capacity(n_free);
        for j in 0..w_tot {
            let l = (eff_lens[j] as usize).clamp(1, G03_WORD_TILE_SLOTS);
            let slice = &raw_b32[j * G03_WORD_TILE_SLOTS..j * G03_WORD_TILE_SLOTS + l];
            full_bytes.extend_from_slice(slice);
            if j < n_free {
                free_words.push(String::from_utf8_lossy(slice).into_owned());
                free_byte_lens.push(l);
            }
        }

        BiBlockGenOutput {
            full_bytes,
            free_words,
            free_byte_lens,
            anchor_text: anchor_str,
            n_anchor_words: n_anchor,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    // -------------------------------------------------------------------------
    // 6. Atomic Binary Checkpoint Save / Load (`.g03.ckpt` v1 & v2 Full Optimizer/WSD State)
    // -------------------------------------------------------------------------

    /// Pure-CPU header peek (`0 MB` GPU VRAM) used by `Galois-03 Studio` Supervisor before spawning GPU worker.
    pub fn peek_checkpoint_header(path: &Path) -> Option<(String, usize)> {
        let mut r = BufReader::new(File::open(path).ok()?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).ok()?;
        if &magic != G03_CKPT_MAGIC {
            return None;
        }
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b4).ok()?;
        let ver = u32::from_le_bytes(b4);
        if !(1..=3).contains(&ver) {
            return None;
        }
        r.read_exact(&mut b4).ok()?;
        let nlen = u32::from_le_bytes(b4) as usize;
        if nlen == 0 || nlen > 128 {
            return None;
        }
        let mut nbuf = vec![0u8; nlen];
        r.read_exact(&mut nbuf).ok()?;
        let preset_name = String::from_utf8(nbuf).ok()?;
        r.read_exact(&mut b8).ok()?;
        let step = u64::from_le_bytes(b8) as usize;
        Some((preset_name, step))
    }

    pub fn save_checkpoint_meta(
        &self,
        path: &Path,
        meta: &G03CheckpointMeta,
    ) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp = path.with_extension("g03.tmp");
        {
            let mut w = BufWriter::new(File::create(&tmp)?);
            let ver: u32 = G03_CKPT_VERSION;
            w.write_all(G03_CKPT_MAGIC)?;
            w.write_all(&ver.to_le_bytes())?;

            let pname = self.cfg.base.name.as_bytes();
            w.write_all(&(pname.len() as u32).to_le_bytes())?;
            w.write_all(pname)?;
            w.write_all(&(meta.step as u64).to_le_bytes())?;
            w.write_all(&meta.best_val_bpb.to_le_bytes())?;
            w.write_all(&meta.best_biblock_bpb.to_le_bytes())?;
            w.write_all(&(meta.active_loops as u32).to_le_bytes())?;
            w.write_all(&meta.dataset_cursor.to_le_bytes())?;
            w.write_all(&meta.rng_state.to_le_bytes())?;

            let ph = meta.wsd_phase.as_bytes();
            w.write_all(&(ph.len() as u32).to_le_bytes())?;
            w.write_all(ph)?;
            w.write_all(&(meta.decay_start_step as u64).to_le_bytes())?;
            w.write_all(&(meta.total_steps as u64).to_le_bytes())?;
            w.write_all(&meta.base_lr.to_le_bytes())?;
            w.write_all(&meta.total_bytes_seen.to_le_bytes())?;

            let tm = meta.train_mode.as_bytes();
            w.write_all(&(tm.len() as u32).to_le_bytes())?;
            w.write_all(tm)?;

            let write_buf = |wr: &mut BufWriter<File>, xs: &[f32]| -> std::io::Result<()> {
                wr.write_all(&(xs.len() as u32).to_le_bytes())?;
                for &x in xs {
                    wr.write_all(&x.to_le_bytes())?;
                }
                Ok(())
            };

            let params = self.collect_params();
            w.write_all(&(params.len() as u32).to_le_bytes())?;
            for p in &params {
                write_buf(&mut w, &p.w.to_vec())?;
                write_buf(&mut w, &p.m.to_vec())?;
                write_buf(&mut w, &p.v.to_vec())?;
            }
            for &bb in &self.trunk.budget_bias {
                w.write_all(&bb.to_le_bytes())?;
            }
            w.flush()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_checkpoint_meta(path: &Path) -> std::io::Result<(Self, G03CheckpointMeta)> {
        let (preset_name, _) = Self::peek_checkpoint_header(path).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid Galois-03 checkpoint header",
            )
        })?;
        let cfg = Galois03Config::from_preset(&preset_name);
        let mut model = Self::new(cfg, 42);
        let meta = model.load_checkpoint_into(path)?;
        Ok((model, meta))
    }

    pub fn load_checkpoint_into(&mut self, path: &Path) -> std::io::Result<G03CheckpointMeta> {
        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != G03_CKPT_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid Galois-03 checkpoint magic",
            ));
        }
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b4)?;
        let ver = u32::from_le_bytes(b4);
        if !(1..=3).contains(&ver) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported Galois-03 checkpoint version {}", ver),
            ));
        }

        let read_str = |rd: &mut BufReader<File>| -> std::io::Result<String> {
            let mut l4 = [0u8; 4];
            rd.read_exact(&mut l4)?;
            let n = u32::from_le_bytes(l4) as usize;
            let mut sbuf = vec![0u8; n];
            rd.read_exact(&mut sbuf)?;
            Ok(String::from_utf8_lossy(&sbuf).into_owned())
        };

        let preset_name = read_str(&mut r)?;
        r.read_exact(&mut b8)?;
        let step = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b8)?;
        let best_val_bpb = f64::from_le_bytes(b8);

        let meta = if ver >= 2 {
            r.read_exact(&mut b8)?;
            let best_biblock_bpb = f64::from_le_bytes(b8);
            r.read_exact(&mut b4)?;
            let active_loops = u32::from_le_bytes(b4) as usize;
            r.read_exact(&mut b8)?;
            let dataset_cursor = u64::from_le_bytes(b8);
            r.read_exact(&mut b8)?;
            let rng_state = u64::from_le_bytes(b8);
            let wsd_phase = read_str(&mut r)?;
            r.read_exact(&mut b8)?;
            let decay_start_step = u64::from_le_bytes(b8) as usize;
            r.read_exact(&mut b8)?;
            let total_steps = u64::from_le_bytes(b8) as usize;
            r.read_exact(&mut b4)?;
            let base_lr = f32::from_le_bytes(b4);
            r.read_exact(&mut b8)?;
            let total_bytes_seen = u64::from_le_bytes(b8);
            let train_mode = read_str(&mut r)?;
            G03CheckpointMeta {
                preset_name,
                step,
                active_loops,
                dataset_cursor,
                rng_state,
                best_val_bpb,
                best_biblock_bpb,
                wsd_phase,
                decay_start_step,
                total_steps,
                base_lr,
                total_bytes_seen,
                train_mode,
            }
        } else {
            G03CheckpointMeta {
                preset_name,
                step,
                active_loops: self.cfg.base.default_loops,
                dataset_cursor: 0,
                rng_state: 20260303,
                best_val_bpb,
                best_biblock_bpb: 99.0,
                wsd_phase: "stable".to_string(),
                decay_start_step: 0,
                total_steps: step.max(1000),
                base_lr: 1.5e-3,
                total_bytes_seen: 0,
                train_mode: "joint".to_string(),
            }
        };

        r.read_exact(&mut b4)?;
        let n_params = u32::from_le_bytes(b4) as usize;
        let mut params = self.collect_params_mut();
        if n_params != params.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "Parameter tensor count mismatch (ckpt {} vs model {})",
                    n_params,
                    params.len()
                ),
            ));
        }
        let read_vec = |rd: &mut BufReader<File>, expected: usize| -> std::io::Result<Buf> {
            let mut l4 = [0u8; 4];
            rd.read_exact(&mut l4)?;
            let n = u32::from_le_bytes(l4) as usize;
            if n != expected {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "Parameter tensor shape mismatch (ckpt {} vs model {})",
                        n, expected
                    ),
                ));
            }
            let mut tmp = vec![0.0f32; n];
            let mut f4 = [0u8; 4];
            for v in tmp.iter_mut() {
                rd.read_exact(&mut f4)?;
                *v = f32::from_le_bytes(f4);
            }
            Ok(Buf::from_slice(&tmp))
        };

        for p in params.iter_mut() {
            p.w = read_vec(&mut r, p.w.len())?;
            if ver >= 2 {
                p.m = read_vec(&mut r, p.m.len())?;
                p.v = read_vec(&mut r, p.v.len())?;
            }
        }
        if ver >= 3 {
            for bb in self.trunk.budget_bias.iter_mut() {
                r.read_exact(&mut b4)?;
                *bb = f32::from_le_bytes(b4);
            }
        }
        Ok(meta)
    }
    pub fn save_checkpoint(
        &self,
        path: &Path,
        step: usize,
        best_val_bpb: f64,
    ) -> std::io::Result<()> {
        let meta = G03CheckpointMeta {
            preset_name: self.cfg.base.name.to_string(),
            step,
            active_loops: self.cfg.base.default_loops,
            dataset_cursor: 0,
            rng_state: 20260303,
            best_val_bpb,
            best_biblock_bpb: 99.0,
            wsd_phase: "stable".to_string(),
            decay_start_step: 0,
            total_steps: step.max(1),
            base_lr: 1.5e-3,
            total_bytes_seen: 0,
            train_mode: "joint".to_string(),
        };
        self.save_checkpoint_meta(path, &meta)
    }

    pub fn load_checkpoint(&mut self, path: &Path) -> std::io::Result<(usize, f64)> {
        let meta = self.load_checkpoint_into(path)?;
        Ok((meta.step, meta.best_val_bpb))
    }
}
