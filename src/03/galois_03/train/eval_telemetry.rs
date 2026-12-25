//! Periodic strided validation, dual-mode live UTF-8 previews, rolling checkpoint retention, and Studio/HUD telemetry.

use std::io;

use crate::v03::galois_03::artifacts::{
    self, prune_rolling_step_checkpoints, write_ckpt_lineage_sidecar,
};
use crate::v03::galois_03::studio::ipc::{self, G03TelemetryPoint, G03WorkerStatus};
use crate::v03::gopa::rewind_plan::OrbitPlanConfig;
use crate::v03::zbt::ffi as zbt_ffi;

use super::schedule::TrainLoopState;
use super::step_exec::StepMetrics;

fn generate_live_previews(
    st: &mut TrainLoopState,
    eff_mode_for_micro: &str,
    next_step: usize,
) -> (Option<String>, Option<String>) {
    let mut causal_sample_opt = None;
    let mut biblock_sample_opt = None;
    if st.meta.train_mode != "biblock" {
        let plan_cfg = OrbitPlanConfig {
            b_beam: 2,
            h_plan: 2,
            max_loops: st.model.cfg.base.default_loops,
            ..OrbitPlanConfig::default()
        };
        let (c_out, rewinds, mean_e) = st.model.generate_causal_orbit_utf8(
            st.hot_prompt.as_bytes(),
            72,
            &plan_cfg,
            0.78,
            0.92,
            2026 + next_step as u64,
        );
        causal_sample_opt = Some(format!(
            "[rewinds={}, E={:.3}]\n{}",
            rewinds,
            mean_e,
            String::from_utf8_lossy(&c_out)
        ));
    }
    if eff_mode_for_micro != "causal" {
        let anc_opt = if st.hot_anchor.trim().is_empty() {
            None
        } else {
            Some(st.hot_anchor.as_bytes())
        };
        let b_out = st.model.generate_biblock_parallel_utf8(
            st.hot_prompt.as_bytes(),
            anc_opt,
            12,
            Some(3),
            Some(3),
            0.7,
            2026 + next_step as u64,
        );
        biblock_sample_opt = Some(format!(
            "[{:.1} ms, free_words={}, anchor_words={}]\n{}",
            b_out.elapsed_ms,
            b_out.free_words.len(),
            b_out.n_anchor_words,
            String::from_utf8_lossy(&b_out.full_bytes)
        ));
    }
    (causal_sample_opt, biblock_sample_opt)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_eval_ckpt_and_telemetry(
    st: &mut TrainLoopState,
    val_eval_slices: &[&[u8]],
    next_step: usize,
    r_loops: usize,
    lr: f32,
    phase_str: &str,
    force_sample_now: bool,
    metrics: StepMetrics,
) -> io::Result<()> {
    let StepMetrics {
        c_stats,
        b_stats,
        eff_mode_for_micro,
        cur_micro_bsz,
        is_eval,
        record_pt,
        gnorm,
        kb_per_sec,
        tflops,
    } = metrics;

    let mut val_bpb_opt: Option<f64> = None;
    let mut val_by_loop_opt: Option<[f64; 4]> = None;
    let mut causal_sample_opt: Option<String> = None;
    let mut biblock_sample_opt: Option<String> = None;

    if is_eval {
        if st.meta.train_mode != "biblock" {
            let mut r_bpbs = [0.0f64; 4];
            let n_val = val_eval_slices.len().max(1) as f64;
            for sl in val_eval_slices {
                let bpbs4 = st.model.eval_causal_bpb_by_loop(&[*sl], 4);
                for k in 0..4 {
                    r_bpbs[k] += bpbs4[k] / n_val;
                }
            }
            let def_idx = st.model.cfg.base.default_loops.clamp(1, 4) - 1;
            let cur_val = r_bpbs[def_idx].min(r_bpbs[3]);
            val_bpb_opt = Some(cur_val);
            val_by_loop_opt = Some(r_bpbs);

            if cur_val < st.meta.best_val_bpb {
                st.meta.best_val_bpb = cur_val;
                st.meta.rng_state = st.rng.state();
                let best_name = if phase_str == "decay" {
                    "cooldown_best.g03.ckpt"
                } else {
                    "best.g03.ckpt"
                };
                let best_p = st
                    .cfg
                    .single_ckpt_out
                    .clone()
                    .unwrap_or_else(|| st.cfg.ckpt_dir.join(best_name));
                let _ = st.model.save_checkpoint_meta(&best_p, &st.meta);
                let lin = st.build_lineage();
                let _ = write_ckpt_lineage_sidecar(&best_p, &lin);
                st.last_ckpt_str = best_p.display().to_string();
                if let Some(ref hud) = st.live_hud {
                    hud.mark_checkpoints_dirty();
                }
            }
        } else if b_stats.approx_bpb > 0.0 && b_stats.approx_bpb < st.meta.best_biblock_bpb {
            st.meta.best_biblock_bpb = b_stats.approx_bpb;
            st.meta.rng_state = st.rng.state();
            let best_p = st
                .cfg
                .single_ckpt_out
                .clone()
                .unwrap_or_else(|| st.cfg.ckpt_dir.join("best.g03.ckpt"));
            let _ = st.model.save_checkpoint_meta(&best_p, &st.meta);
            let lin = st.build_lineage();
            let _ = write_ckpt_lineage_sidecar(&best_p, &lin);
            st.last_ckpt_str = best_p.display().to_string();
            if let Some(ref hud) = st.live_hud {
                hud.mark_checkpoints_dirty();
            }
        }

        if b_stats.approx_bpb > 0.0 && b_stats.approx_bpb < st.meta.best_biblock_bpb {
            st.meta.best_biblock_bpb = b_stats.approx_bpb;
        }

        let (cs, bs) = generate_live_previews(st, &eff_mode_for_micro, next_step);
        causal_sample_opt = cs;
        biblock_sample_opt = bs;

        println!(
            "  step {: >5}/{} [{: <6}|{: <7}] | R={} lr={:.2e} | causal={:.4} val={:.4} | biblock={:.4} L_op={:.3} L_sc={:.3} | {:.1} KB/s | |g|={:.2}",
            next_step,
            st.meta.total_steps,
            phase_str,
            st.meta.train_mode,
            r_loops,
            lr,
            c_stats.bpb,
            val_bpb_opt.unwrap_or(0.0),
            b_stats.approx_bpb,
            c_stats.l_op,
            b_stats.l_shortcut,
            kb_per_sec,
            gnorm,
        );
    } else if force_sample_now {
        let (cs, bs) = generate_live_previews(st, &eff_mode_for_micro, next_step);
        causal_sample_opt = cs;
        biblock_sample_opt = bs;
    }

    if next_step % st.cfg.save_every == 0 || next_step == st.meta.total_steps {
        st.meta.rng_state = st.rng.state();
        let lin = st.build_lineage();
        let latest_p = st.cfg.ckpt_dir.join("latest.g03.ckpt");
        st.model.save_checkpoint_meta(&latest_p, &st.meta)?;
        write_ckpt_lineage_sidecar(&latest_p, &lin)?;

        let step_p = st
            .cfg
            .ckpt_dir
            .join(format!("step_{:06}.g03.ckpt", next_step));
        st.model.save_checkpoint_meta(&step_p, &st.meta)?;
        write_ckpt_lineage_sidecar(&step_p, &lin)?;
        let _ = prune_rolling_step_checkpoints(&st.cfg.ckpt_dir, st.cfg.keep_local_steps);
        let _ = artifacts::write_run_manifest(&st.cfg.ckpt_dir, &lin);
        st.last_ckpt_str = latest_p.display().to_string();
        if let Some(ref hud) = st.live_hud {
            hud.mark_checkpoints_dirty();
        }
    }

    if st.cfg.studio_dir.is_some() || st.live_hud.is_some() {
        let mut mode_u = [0.25f32; 4];
        for (k, &v) in c_stats.mode_usage.iter().take(4).enumerate() {
            mode_u[k] = v;
        }
        let b_word = if c_stats.avg_b_per_word > 0.0 {
            c_stats.avg_b_per_word
        } else {
            b_stats.avg_b_per_word
        };
        let vram_mb = (zbt_ffi::process_allocator_bytes() as f64 / (1024.0 * 1024.0)) as f32;
        let pt_opt = if record_pt {
            Some(G03TelemetryPoint {
                step: next_step,
                elapsed_s: st.t_run_start.elapsed().as_secs_f64(),
                train_bpb: c_stats.bpb,
                val_bpb: val_bpb_opt,
                val_bpb_by_loop: val_by_loop_opt,
                biblock_bpb: b_stats.approx_bpb,
                l_op: if c_stats.l_op > 0.0 {
                    c_stats.l_op
                } else {
                    b_stats.l_op_rev
                },
                l_shortcut: b_stats.l_shortcut,
                l_sigreg: if c_stats.l_sigreg > 0.0 {
                    c_stats.l_sigreg
                } else {
                    b_stats.l_sigreg
                },
                lr,
                grad_norm: gnorm,
                wsd_phase: st.meta.wsd_phase.clone(),
                train_mode: st.meta.train_mode.clone(),
                active_loops: r_loops,
                kb_per_sec,
                tflops,
                bytes_per_word: b_word,
                expert_util: c_stats.expert_util,
                mode_util: mode_u,
                vram_used_mb: vram_mb,
                causal_sample: causal_sample_opt,
                biblock_sample: biblock_sample_opt,
            })
        } else {
            None
        };

        let status_msg = format!(
            "Step {}/{} ({:.1} KB/s, Best Val={:.4} BPB)",
            st.meta.step,
            st.meta.total_steps,
            kb_per_sec,
            if st.meta.best_val_bpb < 90.0 {
                st.meta.best_val_bpb
            } else {
                0.0
            }
        );

        if let Some(ref sdir) = st.cfg.studio_dir {
            if let Some(ref pt) = pt_opt {
                let _ = ipc::append_telemetry(sdir, pt);
            }
            if is_eval || next_step % 4 == 0 {
                let _ = ipc::write_worker_status(
                    sdir,
                    &G03WorkerStatus {
                        state: "running".to_string(),
                        pid: std::process::id(),
                        preset: st.model.cfg.base.name.to_string(),
                        unique_params: st.unique_p,
                        effective_params: st.effective_params,
                        step: st.meta.step,
                        total_steps: st.meta.total_steps,
                        active_loops: st.meta.active_loops,
                        wsd_phase: st.meta.wsd_phase.clone(),
                        train_mode: st.meta.train_mode.clone(),
                        lr,
                        best_val_bpb: st.meta.best_val_bpb,
                        best_biblock_bpb: st.meta.best_biblock_bpb,
                        last_ckpt: st.last_ckpt_str.clone(),
                        message: status_msg.clone(),
                    },
                );
            }
        }

        if let Some(ref hud) = st.live_hud {
            let stg_c = st.active_stage.clone();
            let cp_c = st.active_corpus_path.display().to_string();
            let c_bytes = st.active_corpus_bytes;
            let cfp_c = st.active_corpus_fp.clone();
            let lck_c = st.last_ckpt_str.clone();
            let msg_c = status_msg;
            let hp_c = st.hot_prompt.clone();
            let ha_c = st.hot_anchor.clone();
            let seq_b = st.cfg.seq_bytes;
            let wd_v = st.cfg.weight_decay;
            let gc_v = st.cfg.grad_clip;
            let cd_sw = st.switched_to_cooldown_corpus;
            let meta_snap = st.meta.clone();
            hud.record_step(
                |m| {
                    m.stage = stg_c;
                    m.active_corpus_path = cp_c;
                    m.active_corpus_bytes = c_bytes;
                    m.active_corpus_fp = cfp_c;
                    m.dataset_cursor = meta_snap.dataset_cursor;
                    m.total_bytes_seen = meta_snap.total_bytes_seen;
                    m.cooldown_switched = cd_sw;
                    m.seq_bytes = seq_b;
                    m.micro_batch_size = cur_micro_bsz;
                    m.decay_start_step = meta_snap.decay_start_step;
                    m.step = meta_snap.step;
                    m.total_steps = meta_snap.total_steps;
                    m.active_loops = meta_snap.active_loops;
                    m.wsd_phase = meta_snap.wsd_phase;
                    m.train_mode = meta_snap.train_mode;
                    m.base_lr = meta_snap.base_lr;
                    m.current_lr = lr;
                    m.weight_decay = wd_v;
                    m.grad_clip = gc_v;
                    m.best_val_bpb = meta_snap.best_val_bpb;
                    m.best_biblock_bpb = meta_snap.best_biblock_bpb;
                    m.last_ckpt = lck_c;
                    m.message = msg_c;
                    m.sample_prompt = hp_c;
                    m.sample_anchor = ha_c;
                },
                pt_opt,
            );
        }
    }

    Ok(())
}
