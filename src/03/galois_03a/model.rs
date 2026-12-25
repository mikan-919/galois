//! Differentiated causal IME model (`Galois03aModel`).
//!
//! Specializes `Galois-03` by omitting Axis 2 (`Bi-UICE` bidirectional block diffusion
//! and `ParallelWordSurfaceDiffuser`) while preserving:
//! - `ByteWing` (`super::super::galois_02::byte_wing::ByteWing`)
//! - Causal `WordTrunk` (`Galois03WordTrunk`'s causal ARL/GOPA trajectory & task parameters)
//! - `Galois03ZbtContinuum` (zero-backprop Clock-1 / Clock-2 session adaptation)

#[cfg(feature = "cuda")]
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[cfg(not(feature = "cuda"))]
use super::hcpt_export::build_synthetic_canonical_tensors;
use super::hcpt_export::{
    decode_hcpt_tensors, encode_hcpt, verify_hcpt_bytes, write_hcpt_file, HcptDtype, HcptTensor,
};
use super::spec::Galois03aSpec;
#[cfg(feature = "cuda")]
use super::spec::{
    engram_hd_for_dbyte, ENGRAM_SLOTS, MAX_B_PER_WORD, MAX_LOOPS, UMES_BANK_LEN, UMES_TOTAL_DIM,
};
#[cfg(feature = "cuda")]
use super::train_ime::{build_ime_span_loss_mask, Utf8Dfa, BYTE_COMMIT, BYTE_IN, BYTE_OUT};

#[cfg(feature = "cuda")]
use super::super::galois_02::byte_wing::ByteWing;
#[cfg(feature = "cuda")]
use super::super::galois_02::cutter::TreeBatch;
#[cfg(feature = "cuda")]
use super::super::galois_02::ffi::TreeBatchDev;
#[cfg(feature = "cuda")]
use super::super::galois_02::spec::G02Param;
#[cfg(feature = "cuda")]
use super::super::galois_03::model::Galois03Model;
#[cfg(feature = "cuda")]
use super::super::galois_03::spec::Galois03Config;
#[cfg(feature = "cuda")]
use super::super::galois_03::trunk::{ArlExecPolicy, Galois03WordTrunk};
#[cfg(feature = "cuda")]
use super::super::galois_03::zbt_cms::{
    eval_byte_wing_s_byte_forward, Galois03ZbtContinuum, ZbtStepReport,
};
#[cfg(feature = "cuda")]
use super::super::gopa::sigreg::{sample_unit_directions, SIGREG_NUM_DIRS};
#[cfg(feature = "cuda")]
use super::super::zbt::provenance::{ProvenanceMask, ProvenanceMode};
#[cfg(feature = "cuda")]
use crate::backend::{self, Buf};
#[cfg(feature = "cuda")]
use crate::model::Rng;

/// Magic header for native `Galois-03a` checkpoints (`*.g03a.ckpt`).
pub const G03A_CKPT_MAGIC: &[u8; 8] = b"G03ACKPT";

/// Saves a native `Galois-03a` checkpoint file wrapping the `HCPT03A1` causal tensor payload.
pub fn save_g03a_ckpt(
    path: impl AsRef<Path>,
    spec: &Galois03aSpec,
    step: u64,
    val_bpb: f64,
    tensors: &[HcptTensor],
) -> Result<u64, String> {
    let payload = encode_hcpt(spec, step, val_bpb, HcptDtype::F32, tensors)?;
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(G03A_CKPT_MAGIC);
    out.extend_from_slice(&payload);
    let p = path.as_ref();
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {}", e))?;
        }
    }
    fs::write(p, &out).map_err(|e| format!("write '{}' failed: {}", p.display(), e))?;
    Ok(payload.len() as u64)
}

/// Loads a `Galois-03a` checkpoint payload (also accepts raw `HCPT03A1` files directly).
pub fn load_hcpt_payload_from_ckpt(path: impl AsRef<Path>) -> Result<Vec<u8>, String> {
    let p = path.as_ref();
    let raw = fs::read(p).map_err(|e| format!("read '{}' failed: {}", p.display(), e))?;
    if raw.starts_with(G03A_CKPT_MAGIC) {
        let payload = raw[8..].to_vec();
        let _ = verify_hcpt_bytes(&payload)?;
        Ok(payload)
    } else if raw.starts_with(b"HCPT03A1") {
        let _ = verify_hcpt_bytes(&raw)?;
        Ok(raw)
    } else {
        Err(format!(
            "unrecognized checkpoint magic in '{}'; expected G03ACKPT or HCPT03A1",
            p.display()
        ))
    }
}

#[cfg(feature = "cuda")]
trait IntoOptG03Cfg {
    fn into_opt_g03_cfg(self) -> Option<Galois03Config>;
}

#[cfg(feature = "cuda")]
impl IntoOptG03Cfg for Galois03Config {
    fn into_opt_g03_cfg(self) -> Option<Galois03Config> {
        Some(self)
    }
}

#[cfg(feature = "cuda")]
impl IntoOptG03Cfg for Option<Galois03Config> {
    fn into_opt_g03_cfg(self) -> Option<Galois03Config> {
        self
    }
}

#[cfg(feature = "cuda")]
impl<E> IntoOptG03Cfg for Result<Galois03Config, E> {
    fn into_opt_g03_cfg(self) -> Option<Galois03Config> {
        self.ok()
    }
}

/// Differentiated causal IME model (`Galois-03a`) — omits `ParallelWordSurfaceDiffuser`
/// and never executes or exports `Bi-UICE` bidirectional sweeps.
#[cfg(feature = "cuda")]
pub struct Galois03aModel {
    pub spec: Galois03aSpec,
    pub cfg: Galois03Config,
    pub byte_wing: ByteWing,
    pub trunk: Galois03WordTrunk,
    pub zbt: Galois03ZbtContinuum,
    pub sigreg_dirs_d3: Buf,
    pub step: u64,
    pub last_val_bpb: f64,
}

#[cfg(feature = "cuda")]
impl Galois03aModel {
    /// Initializes a fresh causal `Galois03aModel` from `spec`.
    pub fn new(spec: Galois03aSpec, seed: u64) -> Result<Self, String> {
        let cfg = Galois03Config::from_preset(&spec.preset)
            .into_opt_g03_cfg()
            .or_else(|| Galois03Config::from_preset("micro-gradcheck").into_opt_g03_cfg())
            .ok_or_else(|| format!("unsupported Galois03Config preset '{}'", spec.preset))?;
        let mut rng = Rng::new(seed);
        let byte_wing = ByteWing::new(&cfg.base, &mut rng);
        let trunk = Galois03WordTrunk::new(&cfg.base, cfg.k_hyp, &mut rng);
        let zbt = Galois03ZbtContinuum::new(&cfg, &trunk.w_to_byte_ctx.w, seed ^ 0xA5A5_5A5A);
        let sigreg_dirs_d3 =
            sample_unit_directions(SIGREG_NUM_DIRS, cfg.base.d3, seed ^ 0x0303_609A);

        Ok(Self {
            spec,
            cfg,
            byte_wing,
            trunk,
            zbt,
            sigreg_dirs_d3,
            step: 0,
            last_val_bpb: f64::NAN,
        })
    }

    /// Collects strictly causal task parameters (`ByteWing` + causal `WordTrunk`, excluding Axis-2 `Bi-UICE`).
    pub fn collect_causal_task_params_mut(&mut self) -> Vec<&mut G02Param> {
        let mut out = Vec::with_capacity(224);
        self.byte_wing.collect_params_mut(&mut out);
        self.trunk.collect_task_params_mut(&mut out);
        out
    }

    pub fn zero_causal_grad(&mut self) {
        let mut params = self.collect_causal_task_params_mut();
        let mut grads: Vec<&mut Buf> = params.iter_mut().map(|p| &mut p.g).collect();
        backend::multi_zero_grad(&mut grads);
    }

    /// Loads causal weights from a `*.g03a.ckpt`, `.hcpt` (`HCPT03A1`), or `*.g03.ckpt` file.
    pub fn load_any_checkpoint(&mut self, path: &Path) -> Result<(), String> {
        if !path.exists() {
            return Err(format!("checkpoint not found: {}", path.display()));
        }
        if let Ok(payload) = load_hcpt_payload_from_ckpt(path) {
            let (summary, tensors) = decode_hcpt_tensors(&payload)?;
            if summary.preset != self.spec.preset {
                return Err(format!(
                    "preset mismatch: checkpoint '{}' has '{}', model expects '{}'",
                    path.display(),
                    summary.preset,
                    self.spec.preset
                ));
            }
            let mut map = std::collections::HashMap::with_capacity(tensors.len());
            for t in tensors {
                map.insert(t.name, t.data);
            }
            let set_p = |name: &str, p: &mut G02Param| -> Result<(), String> {
                let data = map
                    .get(name)
                    .ok_or_else(|| format!("missing tensor '{}' in checkpoint", name))?;
                if data.len() != p.w.len() {
                    return Err(format!(
                        "tensor '{}' len mismatch: ckpt={} model={}",
                        name,
                        data.len(),
                        p.w.len()
                    ));
                }
                p.w = Buf::from_slice(data);
                Ok(())
            };

            let bw = &mut self.byte_wing;
            set_p("bw.byte_emb", &mut bw.byte_emb)?;
            for (i, blk) in bw.left_blocks.iter_mut().enumerate() {
                set_p(&format!("bw.left.{i}.norm1"), &mut blk.norm1)?;
                set_p(&format!("bw.left.{i}.w_qkv"), &mut blk.w_qkv)?;
                set_p(&format!("bw.left.{i}.w_o"), &mut blk.w_o)?;
                set_p(&format!("bw.left.{i}.norm2"), &mut blk.norm2)?;
                set_p(&format!("bw.left.{i}.w_up"), &mut blk.w_up)?;
                set_p(&format!("bw.left.{i}.w_down"), &mut blk.w_down)?;
            }
            set_p("bw.w_word_pack", &mut bw.w_word_pack)?;
            set_p("bw.norm_word_left", &mut bw.norm_word_left)?;
            set_p("bw.norm_umes_w", &mut bw.norm_umes_w)?;
            set_p("bw.w_umes_k", &mut bw.w_umes_k)?;
            set_p("bw.w_umes_v", &mut bw.w_umes_v)?;
            set_p("bw.w_umes_beta", &mut bw.w_umes_beta)?;
            set_p("bw.umes_proto", &mut bw.umes_proto)?;
            set_p("bw.umes_init_k", &mut bw.umes_init_k)?;
            set_p("bw.umes_init_v", &mut bw.umes_init_v)?;
            set_p("bw.w_bos", &mut bw.w_bos)?;
            set_p("bw.norm_prev_word", &mut bw.norm_prev_word)?;
            set_p("bw.w_prev_word", &mut bw.w_prev_word)?;
            set_p("bw.norm_umes_q", &mut bw.norm_umes_q)?;
            set_p("bw.w_umes_q", &mut bw.w_umes_q)?;
            set_p("bw.w_umes_out", &mut bw.w_umes_out)?;
            set_p("bw.byte_bos", &mut bw.byte_bos)?;
            set_p("bw.prefix_emb0", &mut bw.prefix_emb0)?;
            set_p("bw.prefix_emb1", &mut bw.prefix_emb1)?;
            set_p("bw.prefix_emb2", &mut bw.prefix_emb2)?;
            set_p("bw.engram0", &mut bw.engram0)?;
            set_p("bw.engram1", &mut bw.engram1)?;
            set_p("bw.engram2", &mut bw.engram2)?;
            set_p("bw.engram3", &mut bw.engram3)?;
            set_p("bw.w_engram_proj", &mut bw.w_engram_proj)?;
            set_p("bw.byte_word_slot_emb", &mut bw.byte_word_slot_emb)?;
            for (i, blk) in bw.right_blocks.iter_mut().enumerate() {
                set_p(&format!("bw.right.{i}.norm1"), &mut blk.norm1)?;
                set_p(&format!("bw.right.{i}.w_qkv"), &mut blk.w_qkv)?;
                set_p(&format!("bw.right.{i}.w_o"), &mut blk.w_o)?;
                set_p(&format!("bw.right.{i}.norm2"), &mut blk.norm2)?;
                set_p(&format!("bw.right.{i}.w_up"), &mut blk.w_up)?;
                set_p(&format!("bw.right.{i}.w_down"), &mut blk.w_down)?;
            }
            set_p("bw.norm_head", &mut bw.norm_head)?;
            set_p("bw.w_hi", &mut bw.w_hi)?;
            set_p("bw.w_lo", &mut bw.w_lo)?;

            let tr = &mut self.trunk;
            set_p("tr.w_word_in", &mut tr.w_word_in)?;
            set_p("tr.z_bos_raw", &mut tr.z_bos_raw)?;
            for (i, blk) in tr.prelude.iter_mut().enumerate() {
                set_p(&format!("tr.prelude.{i}.norm1"), &mut blk.norm1)?;
                set_p(&format!("tr.prelude.{i}.w_qkv"), &mut blk.w_qkv)?;
                set_p(&format!("tr.prelude.{i}.w_omega"), &mut blk.w_omega)?;
                set_p(&format!("tr.prelude.{i}.w_o"), &mut blk.w_o)?;
                set_p(&format!("tr.prelude.{i}.norm2"), &mut blk.norm2)?;
                set_p(&format!("tr.prelude.{i}.w_up"), &mut blk.w_up)?;
                set_p(&format!("tr.prelude.{i}.w_down"), &mut blk.w_down)?;
            }
            for (i, blk) in tr.core_blocks.iter_mut().enumerate() {
                set_p(&format!("tr.core.{i}.norm1"), &mut blk.norm1)?;
                set_p(&format!("tr.core.{i}.w_qkv"), &mut blk.w_qkv)?;
                set_p(&format!("tr.core.{i}.w_omega"), &mut blk.w_omega)?;
                set_p(&format!("tr.core.{i}.w_o_swa"), &mut blk.w_o_swa)?;
                set_p(&format!("tr.core.{i}.w_q_mem"), &mut blk.w_q_mem)?;
                set_p(&format!("tr.core.{i}.w_k_mem"), &mut blk.w_k_mem)?;
                set_p(&format!("tr.core.{i}.w_v_mem"), &mut blk.w_v_mem)?;
                set_p(&format!("tr.core.{i}.theta_qaks"), &mut blk.theta_qaks)?;
                set_p(&format!("tr.core.{i}.w_router"), &mut blk.w_router)?;
                set_p(&format!("tr.core.{i}.w_write_gate"), &mut blk.w_write_gate)?;
                set_p(&format!("tr.core.{i}.w_o_mem"), &mut blk.w_o_mem)?;
                set_p(&format!("tr.core.{i}.norm2"), &mut blk.norm2)?;
                set_p(&format!("tr.core.{i}.w_up"), &mut blk.w_up)?;
                set_p(&format!("tr.core.{i}.w_down"), &mut blk.w_down)?;
            }
            set_p("tr.loop_emb", &mut tr.loop_emb)?;
            set_p("tr.beta_write", &mut tr.beta_write)?;
            set_p("tr.lambda_loop", &mut tr.lambda_loop)?;
            set_p("tr.alpha_loop", &mut tr.alpha_loop)?;
            set_p("tr.router_bal_bias", &mut tr.router_bal_bias)?;
            for (i, blk) in tr.coda.iter_mut().enumerate() {
                set_p(&format!("tr.coda.{i}.norm1"), &mut blk.norm1)?;
                set_p(&format!("tr.coda.{i}.w_qkv"), &mut blk.w_qkv)?;
                set_p(&format!("tr.coda.{i}.w_omega"), &mut blk.w_omega)?;
                set_p(&format!("tr.coda.{i}.w_o"), &mut blk.w_o)?;
                set_p(&format!("tr.coda.{i}.norm2"), &mut blk.norm2)?;
                set_p(&format!("tr.coda.{i}.w_up"), &mut blk.w_up)?;
                set_p(&format!("tr.coda.{i}.w_down"), &mut blk.w_down)?;
            }
            set_p("tr.norm_out", &mut tr.norm_out)?;
            set_p("tr.op_head.w_op", &mut tr.op_head.w_op)?;
            set_p("tr.op_head.gamma", &mut tr.op_head.gamma)?;
            set_p("tr.op_head.w_pi", &mut tr.op_head.w_pi)?;
            set_p("tr.op_head.w_ver", &mut tr.op_head.w_ver)?;
            set_p("tr.g_op_mix", &mut tr.g_op_mix)?;
            set_p("tr.w_word_to_byte_slots", &mut tr.w_word_to_byte_slots)?;
            set_p("tr.w_to_byte_ctx", &mut tr.w_to_byte_ctx)?;
            set_p("tr.arl.w_bridge_down", &mut tr.w_bridge_down)?;
            set_p("tr.arl.w_bridge_up", &mut tr.w_bridge_up)?;
            set_p("tr.arl.w_commit_p", &mut tr.w_commit_p)?;
            set_p("tr.arl.w_commit_delta", &mut tr.w_commit_delta)?;
            set_p("tr.arl.b_commit", &mut tr.b_commit)?;
            set_p("tr.arl.w_route_z", &mut tr.w_route_z)?;
            set_p("tr.arl.w_route_gap", &mut tr.w_route_gap)?;
            set_p("tr.arl.scale_route_gap", &mut tr.scale_route_gap)?;
            set_p("tr.arl.bias_route", &mut tr.bias_route)?;

            self.zbt.rebind_sleep_base(&self.trunk.w_to_byte_ctx.w);
            self.step = summary.step;
            self.last_val_bpb = summary.val_bpb;
            return Ok(());
        }
        self.warm_start_from_g03(path)
    }

    /// Warm-starts causal parameters from an existing `Galois-03` checkpoint (`*.g03.ckpt`),
    /// discarding `ParallelWordSurfaceDiffuser`.
    pub fn warm_start_from_g03(&mut self, path: &Path) -> Result<(), String> {
        if !path.exists() {
            return Err(format!(
                "Galois-03 warm-start checkpoint not found: {}",
                path.display()
            ));
        }
        let mut g03 = Galois03Model::new(self.cfg.clone(), 20260303);
        let (step, best_val_bpb) = g03.load_checkpoint(path).map_err(|e| {
            format!(
                "failed to load Galois-03 checkpoint '{}': {}",
                path.display(),
                e
            )
        })?;
        self.byte_wing = g03.byte_wing;
        self.trunk = g03.trunk;
        self.zbt = g03.zbt;
        self.zbt.rebind_sleep_base(&self.trunk.w_to_byte_ctx.w);
        self.step = step as u64;
        self.last_val_bpb = best_val_bpb;
        Ok(())
    }

    /// Executes one full batch of `<OUT>..=<COMMIT>` span-masked causal IME training:
    /// 1. `ByteWing::forward_left` -> `Galois03WordTrunk::forward_arl_trajectory` -> `project_gopa_readout`
    /// 2. `ByteWing::forward_right_custom_loss` weighting strictly `<OUT>..=<COMMIT>` target bytes
    /// 3. Analytical backward (`backward_right` -> `backward_gopa_readout` -> `backward_arl_loops` -> `backward_left`)
    /// 4. Fused `RC-Muon + AdamW` update strictly over causal task parameters (`0` Bi-UICE updates).
    pub fn train_batch_ime_masked(
        &mut self,
        seqs: &[&[u8]],
        lr: f32,
        wd: f32,
        max_grad_norm: f32,
        step_idx: usize,
    ) -> Result<(f32, f32, f32), String> {
        if seqs.is_empty() {
            return Ok((0.0, 0.0, 0.0));
        }
        let mut raw_masks: Vec<Vec<f32>> = Vec::with_capacity(seqs.len());
        let mut active_bytes = 0.0f32;
        for s in seqs {
            let mut m = build_ime_span_loss_mask(s);
            let sum: f32 = m.iter().copied().sum();
            if sum <= 0.0 {
                m.fill(1.0);
            }
            active_bytes += m.iter().copied().sum::<f32>();
            raw_masks.push(m);
        }
        if active_bytes <= 0.0 {
            return Ok((0.0, 0.0, 0.0));
        }
        let inv_active = 1.0 / active_bytes;
        let mut flat_weights = Vec::new();
        for m in &raw_masks {
            for &w in m {
                flat_weights.push(w * inv_active);
            }
        }

        self.zero_causal_grad();
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        if flat_weights.len() != tb.total_bytes {
            flat_weights.resize(tb.total_bytes, inv_active);
        }

        let step_seed = (step_idx as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0x603A_2026);
        let drop_p = self.cfg.p_local_drop;

        let (x_byte_left, w_left, bw_l_opt) = self.byte_wing.forward_left(&tb, &tdev, true);
        let pol = ArlExecPolicy::DualUnthrottled {
            r_loops: self.cfg.base.default_loops.clamp(1, MAX_LOOPS),
            use_compaction: false,
        };
        let (e_true, z_prev, y_hist, w_max, arl_tp_opt, arl_telem) = self
            .trunk
            .forward_arl_trajectory(&w_left, &tb, &tdev, &pol, true, false, false);
        let fin = y_hist.len() - 1;
        let (cg, ro_tp_opt) = self.trunk.project_gopa_readout(
            &y_hist[fin],
            &e_true,
            &z_prev,
            w_max,
            &tb,
            &tdev,
            self.cfg.tau_op,
            self.cfg.hard_1hot_mode,
            self.cfg.lambda_op,
            self.cfg.lambda_bal,
            self.cfg.lambda_sig,
            &self.sigreg_dirs_d3,
            SIGREG_NUM_DIRS,
            None,
            false,
            true,
            false,
            &arl_telem,
        );

        let weights_for_cb = flat_weights.clone();
        let (nll_per_byte, bw_r_opt) = self.byte_wing.forward_right_custom_loss(
            &x_byte_left,
            &w_left,
            &cg.z_word_d2,
            &cg.z_byte_slot_d2,
            &tb,
            &tdev,
            step_seed,
            drop_p,
            true,
            move |_nll| weights_for_cb,
        );

        let mut masked_nll = 0.0f64;
        for (nll, &w) in nll_per_byte.iter().zip(flat_weights.iter()) {
            masked_nll += (*nll) * (w as f64);
        }

        let bw_l = bw_l_opt.expect("bw_l tape");
        let bw_r = bw_r_opt.expect("bw_r tape");
        let ro_tp = ro_tp_opt.expect("ro_tp tape");
        let arl_tp = arl_tp_opt.as_ref().expect("arl_tp tape");

        let (dzw, dzs, dw_l_r, dx_skip) =
            self.byte_wing
                .backward_right(&bw_l.w_left, &bw_r, &tb, &tdev);
        let (dy_m, dz_prev_op, de_sig) = self
            .trunk
            .backward_gopa_readout(&dzw, &dzs, &ro_tp, &tb, &tdev);
        let mut dy_at_loops: Vec<Option<Buf>> = (0..y_hist.len()).map(|_| None).collect();
        dy_at_loops[fin] = Some(dy_m);
        let dw_l_trk = self.trunk.backward_arl_loops(
            &dy_at_loops,
            &dz_prev_op,
            &de_sig,
            &bw_l.w_left,
            arl_tp,
            &tb,
        );
        let dw_l_tot = backend::axpy(&dw_l_r, &dw_l_trk, 1.0);
        self.byte_wing
            .backward_left(&dw_l_tot, &dx_skip, &bw_l, &tb, &tdev);

        let gnorm = self.step_causal_rc_muon_adamw(step_idx + 1, lr, wd, max_grad_norm);
        self.step += 1;
        let loss = masked_nll as f32;
        let bpb = (masked_nll / std::f64::consts::LN_2) as f32;
        self.last_val_bpb = bpb as f64;
        Ok((loss, bpb, gnorm))
    }

    /// Fused `RC-Muon + muP AdamW` optimizer step strictly over causal `Galois-03a` parameters.
    pub fn step_causal_rc_muon_adamw(
        &mut self,
        step: usize,
        lr: f32,
        wd: f32,
        max_grad_norm: f32,
    ) -> f32 {
        #[cfg(feature = "cuda")]
        {
            let gamma_ptr = self.trunk.op_head.gamma.w.as_ptr();
            let w_pi_ptr = self.trunk.op_head.w_pi.w.as_ptr();
            let muon_lr = (lr * 6.0).min(0.025);

            let mut params = self.collect_causal_task_params_mut();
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

    /// Evaluates causal BPB (respecting active `ZBT` fast adapters when enabled).
    pub fn eval_causal_bpb(&mut self, seqs: &[&[u8]]) -> f64 {
        let r_loops = self.cfg.base.default_loops.clamp(1, MAX_LOOPS);
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let zbt_ref = if self.zbt.enabled {
            Some(&self.zbt)
        } else {
            None
        };
        let pol = ArlExecPolicy::DualUnthrottled {
            r_loops,
            use_compaction: false,
        };
        let (e_true, z_prev, y_hist, w_max, _, arl_telem) = self
            .trunk
            .forward_arl_trajectory(&w_left, &tb, &tdev, &pol, false, false, false);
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
        if self.zbt.enabled && self.zbt.nib_active {
            self.zbt.eval_right_bpb_with_head(
                &self.byte_wing,
                &x_byte_left,
                &w_left,
                &cg.z_word_d2,
                &cg.z_byte_slot_d2,
                &tb,
                &tdev,
            )
        } else {
            self.byte_wing
                .forward_right_loss_ex(
                    &x_byte_left,
                    &w_left,
                    &cg.z_word_d2,
                    &cg.z_byte_slot_d2,
                    &tb,
                    &tdev,
                    0,
                    0.0,
                    true,
                    false,
                )
                .0
        }
    }

    /// Calibrates ZBT protected general-language bases `P_d3` and `P_d2` from reference sequences.
    pub fn calibrate_zbt(&mut self, ref_seqs: &[&[u8]], seed: u64) {
        let r_loops = self.cfg.base.default_loops.clamp(1, MAX_LOOPS);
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

    /// Executes 100% Zero-Backprop `<COMMIT>` adaptation (`ProvenanceMode::CommitVerified`).
    pub fn commit_adapt_zero_bp(&mut self, seqs: &[&[u8]]) -> ZbtStepReport {
        let r_loops = self.cfg.base.default_loops.clamp(1, MAX_LOOPS);
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let word_prov = ProvenanceMask::uniform(tb.total_words, ProvenanceMode::CommitVerified);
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
            false,
        )
    }

    /// Collects the exact live GPU buffers from `self.byte_wing` and `self.trunk`
    /// onto canonical `HCPT03A1` tensor names (`0` Axis-2 tensors!).
    pub fn collect_causal_hcpt_tensors(&self) -> Result<Vec<HcptTensor>, String> {
        let d2 = self.cfg.base.d2 as u64;
        let f2l = self.cfg.base.ffn2_left as u64;
        let f2r = self.cfg.base.ffn2_right as u64;
        let hd_eng = engram_hd_for_dbyte(self.cfg.base.d2) as u64;
        let d3 = self.cfg.base.d3 as u64;
        let hm = (self.cfg.base.h3_mem.max(1)) as u64;
        let d_mem = hm * 16;
        let f3o = self.cfg.base.ffn3_outer as u64;
        let f3c = self.cfg.base.ffn3_core as u64;
        let k_hyp = self.cfg.k_hyp as u64;
        let b_q = (d3 / 4).max(1);
        let rb = self.trunk.r_bridge as u64;
        let ml = MAX_LOOPS as u64;

        let mut out = Vec::with_capacity(192);
        let mut push = |name: String, dims: Vec<u64>, p: &G02Param| -> Result<(), String> {
            out.push(HcptTensor::new(name, dims, p.w.to_vec())?);
            Ok(())
        };

        // 1. ByteWing (`bw.*`)
        let bw = &self.byte_wing;
        push("bw.byte_emb".into(), vec![256, d2], &bw.byte_emb)?;
        for (i, blk) in bw.left_blocks.iter().enumerate() {
            push(format!("bw.left.{i}.norm1"), vec![d2], &blk.norm1)?;
            push(format!("bw.left.{i}.w_qkv"), vec![3 * d2, d2], &blk.w_qkv)?;
            push(format!("bw.left.{i}.w_o"), vec![d2, d2], &blk.w_o)?;
            push(format!("bw.left.{i}.norm2"), vec![d2], &blk.norm2)?;
            push(format!("bw.left.{i}.w_up"), vec![f2l, d2], &blk.w_up)?;
            push(format!("bw.left.{i}.w_down"), vec![d2, f2l], &blk.w_down)?;
        }
        push(
            "bw.w_word_pack".into(),
            vec![d2, (MAX_B_PER_WORD as u64) * d2],
            &bw.w_word_pack,
        )?;
        push("bw.norm_word_left".into(), vec![d2], &bw.norm_word_left)?;
        push("bw.norm_umes_w".into(), vec![d2], &bw.norm_umes_w)?;
        push(
            "bw.w_umes_k".into(),
            vec![UMES_TOTAL_DIM as u64, d2],
            &bw.w_umes_k,
        )?;
        push(
            "bw.w_umes_v".into(),
            vec![UMES_TOTAL_DIM as u64, d2],
            &bw.w_umes_v,
        )?;
        push("bw.w_umes_beta".into(), vec![4, d2], &bw.w_umes_beta)?;
        push(
            "bw.umes_proto".into(),
            vec![UMES_BANK_LEN as u64],
            &bw.umes_proto,
        )?;
        push(
            "bw.umes_init_k".into(),
            vec![UMES_BANK_LEN as u64],
            &bw.umes_init_k,
        )?;
        push(
            "bw.umes_init_v".into(),
            vec![UMES_BANK_LEN as u64],
            &bw.umes_init_v,
        )?;
        push("bw.w_bos".into(), vec![d2], &bw.w_bos)?;
        push("bw.norm_prev_word".into(), vec![d2], &bw.norm_prev_word)?;
        push("bw.w_prev_word".into(), vec![d2, d2], &bw.w_prev_word)?;
        push("bw.norm_umes_q".into(), vec![d2], &bw.norm_umes_q)?;
        push(
            "bw.w_umes_q".into(),
            vec![UMES_TOTAL_DIM as u64, d2],
            &bw.w_umes_q,
        )?;
        push(
            "bw.w_umes_out".into(),
            vec![d2, UMES_TOTAL_DIM as u64],
            &bw.w_umes_out,
        )?;
        push("bw.byte_bos".into(), vec![d2], &bw.byte_bos)?;
        push("bw.prefix_emb0".into(), vec![257, d2], &bw.prefix_emb0)?;
        push("bw.prefix_emb1".into(), vec![257, d2], &bw.prefix_emb1)?;
        push("bw.prefix_emb2".into(), vec![257, d2], &bw.prefix_emb2)?;
        push(
            "bw.engram0".into(),
            vec![ENGRAM_SLOTS as u64, hd_eng],
            &bw.engram0,
        )?;
        push(
            "bw.engram1".into(),
            vec![ENGRAM_SLOTS as u64, hd_eng],
            &bw.engram1,
        )?;
        push(
            "bw.engram2".into(),
            vec![ENGRAM_SLOTS as u64, hd_eng],
            &bw.engram2,
        )?;
        push(
            "bw.engram3".into(),
            vec![ENGRAM_SLOTS as u64, hd_eng],
            &bw.engram3,
        )?;
        push(
            "bw.w_engram_proj".into(),
            vec![d2, 4 * hd_eng],
            &bw.w_engram_proj,
        )?;
        push(
            "bw.byte_word_slot_emb".into(),
            vec![MAX_B_PER_WORD as u64, d2],
            &bw.byte_word_slot_emb,
        )?;
        for (i, blk) in bw.right_blocks.iter().enumerate() {
            push(format!("bw.right.{i}.norm1"), vec![d2], &blk.norm1)?;
            push(format!("bw.right.{i}.w_qkv"), vec![3 * d2, d2], &blk.w_qkv)?;
            push(format!("bw.right.{i}.w_o"), vec![d2, d2], &blk.w_o)?;
            push(format!("bw.right.{i}.norm2"), vec![d2], &blk.norm2)?;
            push(format!("bw.right.{i}.w_up"), vec![f2r, d2], &blk.w_up)?;
            push(format!("bw.right.{i}.w_down"), vec![d2, f2r], &blk.w_down)?;
        }
        push("bw.norm_head".into(), vec![d2], &bw.norm_head)?;
        push("bw.w_hi".into(), vec![16, d2], &bw.w_hi)?;
        push("bw.w_lo".into(), vec![256, d2], &bw.w_lo)?;

        // 2. Causal WordTrunk (`tr.*`)
        let tr = &self.trunk;
        push("tr.w_word_in".into(), vec![d3, d2], &tr.w_word_in)?;
        push("tr.z_bos_raw".into(), vec![d3], &tr.z_bos_raw)?;
        for (i, blk) in tr.prelude.iter().enumerate() {
            push(format!("tr.prelude.{i}.norm1"), vec![d3], &blk.norm1)?;
            push(
                format!("tr.prelude.{i}.w_qkv"),
                vec![3 * d3, d3],
                &blk.w_qkv,
            )?;
            push(
                format!("tr.prelude.{i}.w_omega"),
                vec![2 * d3, d3],
                &blk.w_omega,
            )?;
            push(format!("tr.prelude.{i}.w_o"), vec![d3, d3], &blk.w_o)?;
            push(format!("tr.prelude.{i}.norm2"), vec![d3], &blk.norm2)?;
            push(format!("tr.prelude.{i}.w_up"), vec![f3o, d3], &blk.w_up)?;
            push(format!("tr.prelude.{i}.w_down"), vec![d3, f3o], &blk.w_down)?;
        }
        for (i, blk) in tr.core_blocks.iter().enumerate() {
            push(format!("tr.core.{i}.norm1"), vec![d3], &blk.norm1)?;
            push(format!("tr.core.{i}.w_qkv"), vec![3 * d3, d3], &blk.w_qkv)?;
            push(
                format!("tr.core.{i}.w_omega"),
                vec![2 * d3, d3],
                &blk.w_omega,
            )?;
            push(format!("tr.core.{i}.w_o_swa"), vec![d3, d3], &blk.w_o_swa)?;
            push(
                format!("tr.core.{i}.w_q_mem"),
                vec![d_mem, d3],
                &blk.w_q_mem,
            )?;
            push(
                format!("tr.core.{i}.w_k_mem"),
                vec![d_mem, d3],
                &blk.w_k_mem,
            )?;
            push(
                format!("tr.core.{i}.w_v_mem"),
                vec![d_mem, d3],
                &blk.w_v_mem,
            )?;
            push(format!("tr.core.{i}.theta_qaks"), vec![hm], &blk.theta_qaks)?;
            push(format!("tr.core.{i}.w_router"), vec![4, d3], &blk.w_router)?;
            push(
                format!("tr.core.{i}.w_write_gate"),
                vec![hm, d3],
                &blk.w_write_gate,
            )?;
            push(
                format!("tr.core.{i}.w_o_mem"),
                vec![d3, d_mem],
                &blk.w_o_mem,
            )?;
            push(format!("tr.core.{i}.norm2"), vec![d3], &blk.norm2)?;
            push(format!("tr.core.{i}.w_up"), vec![f3c, d3], &blk.w_up)?;
            push(format!("tr.core.{i}.w_down"), vec![d3, f3c], &blk.w_down)?;
        }
        push("tr.loop_emb".into(), vec![ml, d3], &tr.loop_emb)?;
        push("tr.beta_write".into(), vec![ml, 4], &tr.beta_write)?;
        push("tr.lambda_loop".into(), vec![ml], &tr.lambda_loop)?;
        push("tr.alpha_loop".into(), vec![ml], &tr.alpha_loop)?;
        push(
            "tr.router_bal_bias".into(),
            vec![tr.core_blocks.len() as u64, 4],
            &tr.router_bal_bias,
        )?;
        for (i, blk) in tr.coda.iter().enumerate() {
            push(format!("tr.coda.{i}.norm1"), vec![d3], &blk.norm1)?;
            push(format!("tr.coda.{i}.w_qkv"), vec![3 * d3, d3], &blk.w_qkv)?;
            push(
                format!("tr.coda.{i}.w_omega"),
                vec![2 * d3, d3],
                &blk.w_omega,
            )?;
            push(format!("tr.coda.{i}.w_o"), vec![d3, d3], &blk.w_o)?;
            push(format!("tr.coda.{i}.norm2"), vec![d3], &blk.norm2)?;
            push(format!("tr.coda.{i}.w_up"), vec![f3o, d3], &blk.w_up)?;
            push(format!("tr.coda.{i}.w_down"), vec![d3, f3o], &blk.w_down)?;
        }
        push("tr.norm_out".into(), vec![d3], &tr.norm_out)?;
        push(
            "tr.op_head.w_op".into(),
            vec![k_hyp * 10 * b_q, d3],
            &tr.op_head.w_op,
        )?;
        push(
            "tr.op_head.gamma".into(),
            vec![k_hyp * b_q],
            &tr.op_head.gamma,
        )?;
        push("tr.op_head.w_pi".into(), vec![k_hyp, d3], &tr.op_head.w_pi)?;
        push("tr.op_head.w_ver".into(), vec![d3, d3], &tr.op_head.w_ver)?;
        push("tr.g_op_mix".into(), vec![1], &tr.g_op_mix)?;
        push(
            "tr.w_word_to_byte_slots".into(),
            vec![(MAX_B_PER_WORD as u64) * d2, d3],
            &tr.w_word_to_byte_slots,
        )?;
        push("tr.w_to_byte_ctx".into(), vec![d2, d3], &tr.w_to_byte_ctx)?;
        push(
            "tr.arl.w_bridge_down".into(),
            vec![rb, d3],
            &tr.w_bridge_down,
        )?;
        push("tr.arl.w_bridge_up".into(), vec![d3, rb], &tr.w_bridge_up)?;
        push("tr.arl.w_commit_p".into(), vec![ml, d3], &tr.w_commit_p)?;
        push(
            "tr.arl.w_commit_delta".into(),
            vec![ml, d3],
            &tr.w_commit_delta,
        )?;
        push("tr.arl.b_commit".into(), vec![ml], &tr.b_commit)?;
        push("tr.arl.w_route_z".into(), vec![ml, d3], &tr.w_route_z)?;
        push("tr.arl.w_route_gap".into(), vec![ml, d3], &tr.w_route_gap)?;
        push(
            "tr.arl.scale_route_gap".into(),
            vec![ml],
            &tr.scale_route_gap,
        )?;
        push("tr.arl.bias_route".into(), vec![ml], &tr.bias_route)?;

        Ok(out)
    }

    /// Exports strictly causal `Galois-03a` GPU weights to `.hcpt` (`HCPT03A1`).
    pub fn export_hcpt(&self, path: impl AsRef<Path>, dtype: HcptDtype) -> Result<u64, String> {
        let tensors = self.collect_causal_hcpt_tensors()?;
        write_hcpt_file(
            path,
            &self.spec,
            self.step,
            if self.last_val_bpb.is_finite() {
                self.last_val_bpb
            } else {
                0.0
            },
            dtype,
            &tensors,
        )
    }

    /// Decodes `<IN>{keys}<OUT>` greedily on GPU under RFC-3629 `Utf8Dfa` until `<COMMIT>` (`0x1E`).
    pub fn convert_ime(&self, keys: &str, max_bytes: usize) -> Result<String, String> {
        let mut ctx = Vec::with_capacity(keys.len() + max_bytes + 3);
        ctx.push(BYTE_IN);
        ctx.extend_from_slice(keys.as_bytes());
        ctx.push(BYTE_OUT);

        let pol = ArlExecPolicy::DualUnthrottled {
            r_loops: self.cfg.base.default_loops.clamp(1, MAX_LOOPS),
            use_compaction: false,
        };
        let mut dfa = Utf8Dfa::default();
        let mut out_bytes = Vec::new();

        for _ in 0..max_bytes {
            let mut probe = ctx.clone();
            probe.push(0x20); // causal 1-byte lookahead slot
            let slices = [probe.as_slice()];
            let tb = TreeBatch::from_sequences(&slices);
            let tdev = TreeBatchDev::upload(&tb);
            let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
            let (e_true, z_prev, y_hist, w_max, _, arl_telem) = self
                .trunk
                .forward_arl_trajectory(&w_left, &tb, &tdev, &pol, false, false, false);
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
                None,
                false,
                false,
                false,
                &arl_telem,
            );
            let lp = self
                .byte_wing
                .forward_right_logprobs256(
                    &x_byte_left,
                    &w_left,
                    &cg.z_word_d2,
                    &cg.z_byte_slot_d2,
                    &tb,
                    &tdev,
                )
                .to_vec();
            let pos = ctx.len();
            let row = &lp[pos * 256..(pos + 1) * 256];

            let mut best_b = BYTE_COMMIT;
            let mut best_s = f32::NEG_INFINITY;
            for b in 0u8..=255u8 {
                if dfa.allows(b) {
                    let s = row[b as usize];
                    if s > best_s {
                        best_s = s;
                        best_b = b;
                    }
                }
            }
            if best_b == BYTE_COMMIT {
                if dfa.is_boundary() {
                    break;
                }
                continue;
            }
            dfa.step(best_b)?;
            out_bytes.push(best_b);
            ctx.push(best_b);
        }
        while !out_bytes.is_empty() && std::str::from_utf8(&out_bytes).is_err() {
            out_bytes.pop();
        }
        String::from_utf8(out_bytes).map_err(|e| format!("decoded bytes invalid UTF-8: {}", e))
    }
}

/// CPU-only fallback model container used when compiled without `--features cuda`.
#[cfg(not(feature = "cuda"))]
pub struct Galois03aCpuHandle {
    pub spec: Galois03aSpec,
    pub step: u64,
    pub last_val_bpb: f64,
    pub tensors: Vec<HcptTensor>,
}

#[cfg(not(feature = "cuda"))]
impl Galois03aCpuHandle {
    pub fn new(spec: Galois03aSpec) -> Self {
        let tensors = build_synthetic_canonical_tensors(&spec);
        Self {
            spec,
            step: 0,
            last_val_bpb: 0.0,
            tensors,
        }
    }

    pub fn export_hcpt(&self, path: impl AsRef<Path>, dtype: HcptDtype) -> Result<u64, String> {
        write_hcpt_file(
            path,
            &self.spec,
            self.step,
            self.last_val_bpb,
            dtype,
            &self.tensors,
        )
    }
}
