//! Unified `ARL` (`Adaptive Reasoning Loop`) 2-Tier Plan-A Model (`ByteWing` + `ArlWordTrunk`):
//!   - Supports `C0` (`FixedSingle`), `C1` (`UniformGreedySingle`), and `C2` (`AdaptiveArl`)
//!     on an identical parameter seed and `RC-Muon + muP AdamW` optimizer.
//!   - Exact multi-horizon Write-on-Ready backpropagation + uncensored 4-horizon Reducible-Loss
//!     (`\Delta^\star_r = max(0, \ell_r - min_{k>r} \ell_k)`) router supervision.

use std::collections::BTreeMap;
use std::path::Path;

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::super::galois_02::byte_wing::ByteWing;
use super::super::galois_02::cutter::TreeBatch;
use super::super::galois_02::ffi::{self as g02_ffi, TreeBatchDev};
use super::super::galois_02::model::{CheckpointMeta, Galois02Model};
use super::super::galois_02::spec::{G02Param, Galois02Spec};
use super::ffi as arl_ffi;
use super::trunk::{ArlExecPolicy, ArlTelemetry, ArlWordTrunk};

#[derive(Clone, Debug)]
pub enum ArlTrainRegime {
    /// `(C0)` Standard single-register fixed loop depth (`Galois-02 v5` control).
    FixedSingle { r_loops: usize },
    /// `(C1)` Greedy uniform intermediate + final supervision on single register `z^(r)` (penalizes detours).
    UniformGreedySingle {
        r_max: usize,
        probe_r: usize,
        lam_probe: f32,
    },
    /// `(C2)` ARL Dual-Register Write-on-Ready (`z^(r)` scratchpad + `y^(r)` commit)
    /// + Reducible-Loss (`\Delta^\star_r`) router + physical active-row GPU compaction.
    AdaptiveArl {
        r_max: usize,
        /// `None` => fast compacted adaptive step (75% of training);
        /// `Some(probe_r)` => uncensored counterfactual 4-horizon trajectory + anytime shield step (25%).
        probe_opt: Option<usize>,
        lam_any: f32,
        beta_route: f32,
        tau_target: f32,
        /// Optional explicit survival mask + precomputed oracle BPB table (used for exact FD gradcheck).
        gradcheck_override: Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>,
    },
}

#[derive(Clone, Debug)]
pub struct ArlStepStats {
    pub bpb: f64,
    pub probe_bpb: Option<f64>,
    pub task_nats_per_byte: f64,
    pub route_loss: f64,
    pub total_objective: f64,
    pub telem: ArlTelemetry,
}

pub struct ArlModel {
    pub spec: Galois02Spec,
    pub byte_wing: ByteWing,
    pub trunk: ArlWordTrunk,
}

impl ArlModel {
    pub fn new(spec: Galois02Spec, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let byte_wing = ByteWing::new(&spec, &mut rng);
        let trunk = ArlWordTrunk::new(&spec, &mut rng);
        Self {
            spec,
            byte_wing,
            trunk,
        }
    }

    /// Loads a trained `Galois-02 v5` checkpoint (read-only!) into `ArlModel`, preserving 100% of
    /// `ByteWing` and `WordTrunk` weights while attaching zero-initialized Write-on-Ready `Bridge`,
    /// `Commit Gate`, and `Reducible-Loss Router` heads (`+0.26%` params).
    pub fn from_galois02_checkpoint(
        path: &Path,
        seed: u64,
    ) -> Result<(Self, CheckpointMeta), String> {
        let (g02, meta) = Galois02Model::load_checkpoint(path).map_err(|e| e.to_string())?;
        let mut arl = Self::new(g02.spec, seed);
        arl.byte_wing = g02.byte_wing;
        let t3 = g02.tier3;
        arl.trunk.w_word_in = t3.w_word_in;
        arl.trunk.norm_word_in = t3.norm_word_in;
        arl.trunk.z_bos = t3.z_bos;
        arl.trunk.prelude = t3.prelude;
        arl.trunk.core_blocks = t3.core_blocks;

        // Warm-initialize untrained deeper loop conditioning (`r = 3..5`) from trained `r = 2`
        // instead of Step-0 random Gaussian noise!
        let d3 = arl.trunk.d3;
        let mut le = t3.loop_emb.w.to_vec();
        if le.len() >= 6 * d3 {
            let r2_slice = le[2 * d3..3 * d3].to_vec();
            for r in 3..6 {
                le[r * d3..(r + 1) * d3].copy_from_slice(&r2_slice);
            }
        }
        arl.trunk.loop_emb = t3.loop_emb;
        arl.trunk.loop_emb.w = Buf::from_slice(&le);

        let mut bw = t3.beta_write.w.to_vec();
        if bw.len() >= 24 {
            let bw2 = [bw[8], bw[9], bw[10], bw[11]];
            for r in 3..6 {
                bw[r * 4..r * 4 + 4].copy_from_slice(&bw2);
            }
        }
        arl.trunk.beta_write = t3.beta_write;
        arl.trunk.beta_write.w = Buf::from_slice(&bw);

        let mut ll = t3.lambda_loop.w.to_vec();
        if ll.len() >= 6 {
            let l2 = ll[2];
            for r in 3..6 {
                ll[r] = l2;
            }
        }
        arl.trunk.lambda_loop = t3.lambda_loop;
        arl.trunk.lambda_loop.w = Buf::from_slice(&ll);

        // Gentle working step size on deeper loops `r = 3..5`
        let mut al = t3.alpha_loop.w.to_vec();
        if al.len() >= 6 {
            al[3] = -0.80;
            al[4] = -1.20;
            al[5] = -1.60;
        }
        arl.trunk.alpha_loop = t3.alpha_loop;
        arl.trunk.alpha_loop.w = Buf::from_slice(&al);
        arl.trunk.router_bal_bias = t3.router_bal_bias;
        arl.trunk.coda = t3.coda;
        arl.trunk.norm_out = t3.norm_out;
        arl.trunk.w_word_to_byte_slots = t3.w_word_to_byte_slots;
        arl.trunk.w_to_byte_ctx = t3.w_to_byte_ctx;

        // Start Bridge U_2 at exact 0 and Loops 0..2 commit wide open so R1..R3 is 100% lossless at step 0,
        // while Loops 3..5 start at moderate selective commit (`c_3 ≈ 0.35`) over warm-copied r=2 conditioning!
        arl.trunk.w_bridge_up.w = Buf::zeros(arl.trunk.w_bridge_up.w.len());
        arl.trunk.b_commit.w = Buf::from_slice(&[4.20, 3.80, 3.40, -0.60, -1.40, -2.20]);
        Ok((arl, meta))
    }

    pub fn collect_arl_and_loop_meta_mut(&mut self) -> Vec<&mut G02Param> {
        vec![
            &mut self.trunk.loop_emb,
            &mut self.trunk.beta_write,
            &mut self.trunk.lambda_loop,
            &mut self.trunk.alpha_loop,
            &mut self.trunk.w_bridge_down,
            &mut self.trunk.w_bridge_up,
            &mut self.trunk.w_commit_p,
            &mut self.trunk.w_commit_delta,
            &mut self.trunk.b_commit,
            &mut self.trunk.w_route_z,
            &mut self.trunk.w_route_gap,
            &mut self.trunk.scale_route_gap,
            &mut self.trunk.bias_route,
        ]
    }

    pub fn collect_arl_heads_mut(&mut self) -> Vec<&mut G02Param> {
        vec![
            &mut self.trunk.w_bridge_down,
            &mut self.trunk.w_bridge_up,
            &mut self.trunk.w_commit_p,
            &mut self.trunk.w_commit_delta,
            &mut self.trunk.b_commit,
            &mut self.trunk.w_route_z,
            &mut self.trunk.w_route_gap,
            &mut self.trunk.scale_route_gap,
            &mut self.trunk.bias_route,
        ]
    }

    pub fn collect_params(&self) -> Vec<&G02Param> {
        let mut out = Vec::new();
        self.byte_wing.collect_params(&mut out);
        self.trunk.collect_params(&mut out);
        out
    }

    pub fn collect_params_mut(&mut self) -> Vec<&mut G02Param> {
        let mut out = Vec::new();
        self.byte_wing.collect_params_mut(&mut out);
        self.trunk.collect_params_mut(&mut out);
        out
    }

    pub fn collect_task_params_mut(&mut self) -> Vec<&mut G02Param> {
        let mut out = Vec::new();
        self.byte_wing.collect_params_mut(&mut out);
        self.trunk.collect_task_params_mut(&mut out);
        out
    }

    pub fn exact_unique_params(&self) -> usize {
        self.collect_params().iter().map(|p| p.w.len()).sum()
    }

    pub fn backbone_unique_params(&self) -> usize {
        let mut bw = Vec::new();
        self.byte_wing.collect_params(&mut bw);
        let mut tr = Vec::new();
        self.trunk.collect_backbone_params(&mut tr);
        bw.iter().chain(tr.iter()).map(|p| p.w.len()).sum()
    }

    pub fn zero_grad(&mut self) {
        let mut params = self.collect_params_mut();
        let mut grads: Vec<&mut Buf> = params.iter_mut().map(|p| &mut p.g).collect();
        backend::multi_zero_grad(&mut grads);
    }

    fn scale_all_task_grads(&mut self, scale: f32) {
        let mut params = self.collect_task_params_mut();
        for p in params.iter_mut() {
            arl_ffi::scale_inplace(&mut p.g, scale);
        }
    }

    /// Evaluates full 256-way byte log-probabilities `[nb, 256]` for causality & invariance gates.
    pub fn forward_logprobs256(
        &self,
        seq: &[u8],
        policy: &ArlExecPolicy,
    ) -> (Vec<f32>, ArlTelemetry) {
        let tb = TreeBatch::from_sequences(&[seq]);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let (y_hist, w_max, _, telem) = self
            .trunk
            .forward_trajectory(&w_left, &tb, &tdev, policy, false, true);
        let y_final = y_hist.last().expect("at least 1 loop output");
        let (z_word_d2, z_byte_slot_d2, _) = self
            .trunk
            .project_readout(y_final, w_max, &tb, &tdev, false);
        let lp = self.byte_wing.forward_right_logprobs256(
            &x_byte_left,
            &w_left,
            &z_word_d2,
            &z_byte_slot_d2,
            &tb,
            &tdev,
        );
        (lp.to_vec(), telem)
    }

    /// Evaluates exact validation BPB (`drop = 0.0`) and loop/router telemetry under `policy`.
    pub fn eval_batch(
        &mut self,
        seqs: &[&[u8]],
        policy: &ArlExecPolicy,
        collect_telemetry: bool,
    ) -> (f64, ArlTelemetry) {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let (y_hist, w_max, _, telem) =
            self.trunk
                .forward_trajectory(&w_left, &tb, &tdev, policy, false, collect_telemetry);
        let y_final = y_hist.last().expect("at least 1 loop output");
        let (z_word_d2, z_byte_slot_d2, _) = self
            .trunk
            .project_readout(y_final, w_max, &tb, &tdev, false);
        let _ = self.byte_wing.forward_right_loss_ex(
            &x_byte_left,
            &w_left,
            &z_word_d2,
            &z_byte_slot_d2,
            &tb,
            &tdev,
            0,
            0.0,
            true,
            false,
        );
        let total_nll = g02_ffi::read_last_nll();
        let bpb = total_nll / ((tb.total_bytes.max(1) as f64) * std::f64::consts::LN_2);
        (bpb, telem)
    }

    /// Computes exact per-word BPB `[r_loops][nw]` across all committed horizons `R = 1..=r_loops`.
    pub fn compute_word_bpb_trajectory(
        &self,
        seqs: &[&[u8]],
        r_loops: usize,
        dual: bool,
    ) -> (Vec<Vec<f32>>, TreeBatch) {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let policy = if dual {
            ArlExecPolicy::DualUnthrottled {
                r_loops,
                use_compaction: false,
            }
        } else {
            ArlExecPolicy::SingleRegister { r_loops }
        };
        let (y_hist, w_max, _, _) = self
            .trunk
            .forward_trajectory(&w_left, &tb, &tdev, &policy, false, false);
        let mut out = Vec::with_capacity(y_hist.len());
        for y_pad in &y_hist {
            let (zw, zs, _) = self.trunk.project_readout(y_pad, w_max, &tb, &tdev, false);
            let lp256 = self.byte_wing.forward_right_logprobs256(
                &x_byte_left,
                &w_left,
                &zw,
                &zs,
                &tb,
                &tdev,
            );
            let wbpb =
                arl_ffi::per_word_bpb_from_lp256(&lp256, &tdev, tb.total_bytes, tb.total_words);
            out.push(wbpb.to_vec());
        }
        (out, tb)
    }

    /// Forward-only evaluation of the exact scalar training objective (`task_nats_per_byte + route_loss`)
    /// used by `Gate A1` central finite-difference gradient verification.
    pub fn eval_exact_objective(
        &mut self,
        seqs: &[&[u8]],
        regime: &ArlTrainRegime,
        drop_seed: u64,
        p_local_drop: f32,
    ) -> f64 {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let nb = tb.total_bytes.max(1) as f64;

        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        match regime {
            ArlTrainRegime::FixedSingle { r_loops } => {
                let pol = ArlExecPolicy::SingleRegister { r_loops: *r_loops };
                let (y_hist, w_max, _, _) = self
                    .trunk
                    .forward_trajectory(&w_left, &tb, &tdev, &pol, false, false);
                let (zw, zs, _) =
                    self.trunk
                        .project_readout(y_hist.last().unwrap(), w_max, &tb, &tdev, false);
                let _ = self.byte_wing.forward_right_loss_ex(
                    &x_byte_left,
                    &w_left,
                    &zw,
                    &zs,
                    &tb,
                    &tdev,
                    drop_seed,
                    p_local_drop,
                    true,
                    false,
                );
                g02_ffi::read_last_nll() / nb
            }
            ArlTrainRegime::UniformGreedySingle {
                r_max,
                probe_r,
                lam_probe,
            } => {
                let pol = ArlExecPolicy::SingleRegister { r_loops: *r_max };
                let (y_hist, w_max, _, _) = self
                    .trunk
                    .forward_trajectory(&w_left, &tb, &tdev, &pol, false, false);
                let pr = (*probe_r).min(y_hist.len().saturating_sub(1));
                let (zw_p, zs_p, _) =
                    self.trunk
                        .project_readout(&y_hist[pr], w_max, &tb, &tdev, false);
                let _ = self.byte_wing.forward_right_loss_ex(
                    &x_byte_left,
                    &w_left,
                    &zw_p,
                    &zs_p,
                    &tb,
                    &tdev,
                    drop_seed,
                    p_local_drop,
                    true,
                    false,
                );
                let nll_p = g02_ffi::read_last_nll() / nb;

                let (zw_m, zs_m, _) =
                    self.trunk
                        .project_readout(y_hist.last().unwrap(), w_max, &tb, &tdev, false);
                let _ = self.byte_wing.forward_right_loss_ex(
                    &x_byte_left,
                    &w_left,
                    &zw_m,
                    &zs_m,
                    &tb,
                    &tdev,
                    drop_seed,
                    p_local_drop,
                    true,
                    false,
                );
                let nll_m = g02_ffi::read_last_nll() / nb;
                ((*lam_probe as f64) * nll_p + nll_m) / (1.0 + (*lam_probe as f64))
            }
            ArlTrainRegime::AdaptiveArl {
                r_max,
                probe_opt,
                lam_any,
                beta_route,
                tau_target,
                gradcheck_override,
            } => {
                let pol = if let Some((ref surv, _)) = gradcheck_override {
                    ArlExecPolicy::DualFixedSurvival {
                        r_max: *r_max,
                        surv_per_loop: surv.clone(),
                        use_compaction: true,
                    }
                } else if probe_opt.is_some() {
                    ArlExecPolicy::DualUnthrottled {
                        r_loops: *r_max,
                        use_compaction: true,
                    }
                } else {
                    ArlExecPolicy::DualAdaptiveBudget {
                        r_max: *r_max,
                        tau_target: *tau_target,
                    }
                };
                // Keep tape only when router loss is needed (`router_q` / `router_delta_hat` live on tape)
                let need_route = probe_opt.is_some() && *beta_route > 0.0;
                let (y_hist, w_max, tp_opt, _) = self
                    .trunk
                    .forward_trajectory(&w_left, &tb, &tdev, &pol, need_route, false);

                let (zw_m, zs_m, _) =
                    self.trunk
                        .project_readout(y_hist.last().unwrap(), w_max, &tb, &tdev, false);
                let _ = self.byte_wing.forward_right_loss_ex(
                    &x_byte_left,
                    &w_left,
                    &zw_m,
                    &zs_m,
                    &tb,
                    &tdev,
                    drop_seed,
                    p_local_drop,
                    true,
                    false,
                );
                let nll_m = g02_ffi::read_last_nll() / nb;

                let task_nll = if let Some(pr_raw) = *probe_opt {
                    let pr = pr_raw.min(y_hist.len().saturating_sub(2));
                    let (zw_p, zs_p, _) =
                        self.trunk
                            .project_readout(&y_hist[pr], w_max, &tb, &tdev, false);
                    let _ = self.byte_wing.forward_right_loss_ex(
                        &x_byte_left,
                        &w_left,
                        &zw_p,
                        &zs_p,
                        &tb,
                        &tdev,
                        drop_seed,
                        p_local_drop,
                        true,
                        false,
                    );
                    let nll_p = g02_ffi::read_last_nll() / nb;
                    ((*lam_any as f64) * nll_p + nll_m) / (1.0 + (*lam_any as f64))
                } else {
                    nll_m
                };

                let route_loss = if need_route {
                    let wbpb_table = if let Some((_, ref pre_wbpb)) = gradcheck_override {
                        pre_wbpb.clone()
                    } else {
                        let mut tbl = Vec::with_capacity(y_hist.len());
                        for yp in &y_hist {
                            let (zw, zs, _) =
                                self.trunk.project_readout(yp, w_max, &tb, &tdev, false);
                            let lp = self.byte_wing.forward_right_logprobs256(
                                &x_byte_left,
                                &w_left,
                                &zw,
                                &zs,
                                &tb,
                                &tdev,
                            );
                            tbl.push(
                                arl_ffi::per_word_bpb_from_lp256(
                                    &lp,
                                    &tdev,
                                    tb.total_bytes,
                                    tb.total_words,
                                )
                                .to_vec(),
                            );
                        }
                        tbl
                    };
                    self.trunk.backward_router_oracle(
                        &wbpb_table,
                        *beta_route,
                        tp_opt.as_ref().unwrap(),
                        &tb,
                        false,
                    )
                } else {
                    0.0
                };
                task_nll + route_loss
            }
        }
    }

    /// Runs a complete forward + analytical backward step under `regime` (`C0`, `C1`, or `C2`).
    pub fn forward_backward_step(
        &mut self,
        seqs: &[&[u8]],
        regime: &ArlTrainRegime,
        collect_telemetry: bool,
        drop_seed: u64,
        p_local_drop: f32,
        update_controllers: bool,
    ) -> ArlStepStats {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let nb_f64 = tb.total_bytes.max(1) as f64;
        let ln2 = std::f64::consts::LN_2;

        let (x_byte_left, w_left, bw_l_opt) = self.byte_wing.forward_left(&tb, &tdev, true);
        let bw_l_tape = bw_l_opt.expect("bw_l_tape");

        let pol = match regime {
            ArlTrainRegime::FixedSingle { r_loops } => {
                ArlExecPolicy::SingleRegister { r_loops: *r_loops }
            }
            ArlTrainRegime::UniformGreedySingle { r_max, .. } => {
                ArlExecPolicy::SingleRegister { r_loops: *r_max }
            }
            ArlTrainRegime::AdaptiveArl {
                r_max,
                probe_opt,
                tau_target,
                gradcheck_override,
                ..
            } => {
                if let Some((ref surv, _)) = gradcheck_override {
                    ArlExecPolicy::DualFixedSurvival {
                        r_max: *r_max,
                        surv_per_loop: surv.clone(),
                        use_compaction: true,
                    }
                } else if probe_opt.is_some() {
                    ArlExecPolicy::DualUnthrottled {
                        r_loops: *r_max,
                        use_compaction: true,
                    }
                } else {
                    ArlExecPolicy::DualAdaptiveBudget {
                        r_max: *r_max,
                        tau_target: *tau_target,
                    }
                }
            }
        };

        let (y_hist, w_max, trunk_tp_opt, mut telem) =
            self.trunk
                .forward_trajectory(&w_left, &tb, &tdev, &pol, true, collect_telemetry);
        let trunk_tape = trunk_tp_opt.expect("trunk_tape");
        let r_exec = y_hist.len();
        let mut dy_at_loops: Vec<Option<Buf>> = (0..r_exec).map(|_| None).collect();

        // Determine optional intermediate supervision `(probe_idx, lam_weight)`
        let inter_opt: Option<(usize, f32)> = match regime {
            ArlTrainRegime::FixedSingle { .. } => None,
            ArlTrainRegime::UniformGreedySingle {
                probe_r, lam_probe, ..
            } => {
                if r_exec >= 2 && *lam_probe > 0.0 {
                    Some(((*probe_r).min(r_exec - 2), *lam_probe))
                } else {
                    None
                }
            }
            ArlTrainRegime::AdaptiveArl {
                probe_opt, lam_any, ..
            } => {
                if let Some(pr) = *probe_opt {
                    if r_exec >= 2 && *lam_any > 0.0 {
                        Some((pr.min(r_exec - 2), *lam_any))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };

        // Precompute uncensored 4-horizon per-word BPB table BEFORE mutating grads if router supervision is active
        let wbpb_oracle_opt: Option<(Vec<Vec<f32>>, f32)> = match regime {
            ArlTrainRegime::AdaptiveArl {
                probe_opt: Some(_),
                beta_route,
                gradcheck_override,
                ..
            } if *beta_route > 0.0 && r_exec >= 2 => {
                if let Some((_, ref pre_tbl)) = gradcheck_override {
                    Some((pre_tbl.clone(), *beta_route))
                } else {
                    let mut tbl = Vec::with_capacity(r_exec);
                    for yp in &y_hist {
                        let (zw, zs, _) = self.trunk.project_readout(yp, w_max, &tb, &tdev, false);
                        let lp = self.byte_wing.forward_right_logprobs256(
                            &x_byte_left,
                            &w_left,
                            &zw,
                            &zs,
                            &tb,
                            &tdev,
                        );
                        tbl.push(
                            arl_ffi::per_word_bpb_from_lp256(
                                &lp,
                                &tdev,
                                tb.total_bytes,
                                tb.total_words,
                            )
                            .to_vec(),
                        );
                    }
                    Some((tbl, *beta_route))
                }
            }
            _ => None,
        };

        let mut probe_bpb: Option<f64> = None;
        let mut probe_nll_per_b = 0.0f64;
        let mut dw_left_acc: Option<Buf> = None;
        let mut dx_skip_acc: Option<Buf> = None;

        // 1. Optional intermediate anytime readout pass (`probe_idx`), scaled in-place by `lam`
        if let Some((pr_idx, lam)) = inter_opt {
            let (zw_p, zs_p, ro_p_opt) =
                self.trunk
                    .project_readout(&y_hist[pr_idx], w_max, &tb, &tdev, true);
            let (_, bw_r_p_opt) = self.byte_wing.forward_right_loss_ex(
                &x_byte_left,
                &w_left,
                &zw_p,
                &zs_p,
                &tb,
                &tdev,
                drop_seed,
                p_local_drop,
                true,
                true,
            );
            let nll_p = g02_ffi::read_last_nll();
            probe_nll_per_b = nll_p / nb_f64;
            probe_bpb = Some(probe_nll_per_b / ln2);

            let (dz_w_p, dz_s_p, mut dw_l_p, mut dx_sk_p) = self.byte_wing.backward_right(
                &bw_l_tape.w_left,
                &bw_r_p_opt.expect("bw_r_p"),
                &tb,
                &tdev,
            );
            let mut dy_pad_p =
                self.trunk
                    .backward_readout(&dz_w_p, &dz_s_p, &ro_p_opt.expect("ro_p"), &tb, &tdev);

            // Scale all currently accumulated ByteWing + Readout parameter grads and upstream tensors by `lam`!
            self.scale_all_task_grads(lam);
            arl_ffi::scale_inplace(&mut dy_pad_p, lam);
            arl_ffi::scale_inplace(&mut dw_l_p, lam);
            arl_ffi::scale_inplace(&mut dx_sk_p, lam);

            dy_at_loops[pr_idx] = Some(dy_pad_p);
            dw_left_acc = Some(dw_l_p);
            dx_skip_acc = Some(dx_sk_p);
        }

        // 2. Final committed readout pass (`r_exec - 1`) with unit weight `1.0`
        let (zw_m, zs_m, ro_m_opt) =
            self.trunk
                .project_readout(&y_hist[r_exec - 1], w_max, &tb, &tdev, true);
        let (_, bw_r_m_opt) = self.byte_wing.forward_right_loss_ex(
            &x_byte_left,
            &w_left,
            &zw_m,
            &zs_m,
            &tb,
            &tdev,
            drop_seed,
            p_local_drop,
            true,
            true,
        );
        let nll_m = g02_ffi::read_last_nll();
        let main_nll_per_b = nll_m / nb_f64;
        let main_bpb = main_nll_per_b / ln2;

        let (dz_w_m, dz_s_m, dw_l_m, dx_sk_m) = self.byte_wing.backward_right(
            &bw_l_tape.w_left,
            &bw_r_m_opt.expect("bw_r_m"),
            &tb,
            &tdev,
        );
        let dy_pad_m =
            self.trunk
                .backward_readout(&dz_w_m, &dz_s_m, &ro_m_opt.expect("ro_m"), &tb, &tdev);
        dy_at_loops[r_exec - 1] = match dy_at_loops[r_exec - 1].take() {
            Some(prev) => Some(backend::axpy(&prev, &dy_pad_m, 1.0)),
            None => Some(dy_pad_m),
        };

        // 3. Single shared backward pass through ArlWordTrunk loops + Prelude + ByteWing Left
        let dw_left_trunk =
            self.trunk
                .backward_loops(&dy_at_loops, &bw_l_tape.w_left, &trunk_tape, &tb);
        let mut dw_left_tot = backend::axpy(&dw_l_m, &dw_left_trunk, 1.0);
        if let Some(ref dw_p) = dw_left_acc {
            dw_left_tot = backend::axpy(&dw_left_tot, dw_p, 1.0);
        }
        let dx_skip_tot = match dx_skip_acc {
            Some(ref dx_p) => backend::axpy(&dx_sk_m, dx_p, 1.0),
            None => dx_sk_m,
        };
        self.byte_wing
            .backward_left(&dw_left_tot, &dx_skip_tot, &bw_l_tape, &tb, &tdev);

        // Normalize task gradients by `1 / (1 + lam)` when multi-horizon supervision ran
        let task_nats_per_byte = if let Some((_, lam)) = inter_opt {
            let inv_w = 1.0f32 / (1.0f32 + lam);
            self.scale_all_task_grads(inv_w);
            ((lam as f64) * probe_nll_per_b + main_nll_per_b) / (1.0 + (lam as f64))
        } else {
            main_nll_per_b
        };

        // 4. Exact Smooth-L1 Reducible-Loss Router backward (`stop_grad` from trunk)
        let route_loss = if let Some((ref tbl, beta_r)) = wbpb_oracle_opt {
            self.trunk
                .backward_router_oracle(tbl, beta_r, &trunk_tape, &tb, true)
        } else {
            0.0
        };

        // 5. Post-backward expert & depth budget bias controllers (zero task-loss tug-of-war!)
        let (mean_util, per_blk_util) =
            g02_ffi::read_expert_util_blocks(self.trunk.core_blocks.len());
        telem.expert_util = mean_util;
        telem.per_blk_expert_util = per_blk_util;
        if update_controllers {
            self.trunk
                .update_router_balance_blocks(&telem.per_blk_expert_util, 0.02);
            if matches!(
                regime,
                ArlTrainRegime::AdaptiveArl {
                    probe_opt: None,
                    ..
                }
            ) {
                self.trunk
                    .update_depth_budget_bias(&telem.depth_occupancy, 0.10);
            }
        }

        ArlStepStats {
            bpb: main_bpb,
            probe_bpb,
            task_nats_per_byte,
            route_loss,
            total_objective: task_nats_per_byte + route_loss,
            telem,
        }
    }
}

/// Executes 1 fused `RC-Muon + muP AdamW` clipped optimizer step across all `ArlModel` parameters.
pub fn step_arl_rc_muon_adamw(
    model: &mut ArlModel,
    step: usize,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
) -> f32 {
    #[cfg(feature = "cuda")]
    {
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
                let p_lr = if p.rows >= 10 {
                    if p.wd_mult >= 0.25 {
                        lr * 2.5 * (128.0 / (p.cols.max(1) as f32)).min(1.0)
                    } else {
                        lr * 3.0
                    }
                } else {
                    lr * 1.5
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

        let muon_lr = (lr * 6.0).min(0.025);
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

/// Fast zero-forgetting step updating ARL heads + per-loop conditioning (`loop_emb`, `beta_write`, `lambda_loop`, `alpha_loop`).
pub fn step_arl_loop_cond_adamw(
    model: &mut ArlModel,
    step: usize,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
) -> f32 {
    #[cfg(feature = "cuda")]
    {
        let mut heads = model.collect_arl_and_loop_meta_mut();
        let ptrs: Vec<*const f32> = heads.iter().map(|p| p.g.as_ptr()).collect();
        let lens: Vec<i32> = heads.iter().map(|p| p.g.len() as i32).collect();
        let norm_sq_dev = backend::multi_grad_norm2_ptrs(&ptrs, &lens, &[], &[]);
        let (grad_norm, _) = backend::read_grad_norm2(1.0);

        let mut muon_groups: BTreeMap<
            (usize, usize),
            (Vec<*mut f32>, Vec<*const f32>, Vec<*mut f32>, Vec<*mut f32>),
        > = BTreeMap::new();
        let mut descs: Vec<backend::CudaAdamWDesc> = Vec::with_capacity(heads.len());
        for (idx, p) in heads.iter_mut().enumerate() {
            let p_lr = if idx < 4 { lr * 0.35 } else { lr };
            if p.use_rc_muon {
                let entry = muon_groups
                    .entry((p.rows, p.cols))
                    .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
                entry.0.push(p.w.as_mut_ptr());
                entry.1.push(p.g.as_ptr());
                entry.2.push(p.m.as_mut_ptr());
                entry.3.push(p.v.as_mut_ptr());
            } else {
                descs.push(backend::CudaAdamWDesc::new(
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
        let muon_lr = (lr * 2.5).min(0.012);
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
        if !descs.is_empty() {
            backend::multi_adamw_clipped(
                &descs,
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
pub fn step_arl_heads_only_adamw(
    model: &mut ArlModel,
    step: usize,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
) -> f32 {
    #[cfg(feature = "cuda")]
    {
        let mut heads = model.collect_arl_heads_mut();
        let ptrs: Vec<*const f32> = heads.iter().map(|p| p.g.as_ptr()).collect();
        let lens: Vec<i32> = heads.iter().map(|p| p.g.len() as i32).collect();
        let norm_sq_dev = backend::multi_grad_norm2_ptrs(&ptrs, &lens, &[], &[]);
        let (grad_norm, _) = backend::read_grad_norm2(1.0);

        let mut muon_groups: BTreeMap<
            (usize, usize),
            (Vec<*mut f32>, Vec<*const f32>, Vec<*mut f32>, Vec<*mut f32>),
        > = BTreeMap::new();
        let mut descs: Vec<backend::CudaAdamWDesc> = Vec::with_capacity(heads.len());
        for p in heads.iter_mut() {
            if p.use_rc_muon {
                let entry = muon_groups
                    .entry((p.rows, p.cols))
                    .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
                entry.0.push(p.w.as_mut_ptr());
                entry.1.push(p.g.as_ptr());
                entry.2.push(p.m.as_mut_ptr());
                entry.3.push(p.v.as_mut_ptr());
            } else {
                descs.push(backend::CudaAdamWDesc::new(
                    &mut p.w,
                    &p.g,
                    &mut p.m,
                    &mut p.v,
                    lr,
                    wd * p.wd_mult,
                    0,
                ));
            }
        }
        let muon_lr = (lr * 3.0).min(0.015);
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
        if !descs.is_empty() {
            backend::multi_adamw_clipped(
                &descs,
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
