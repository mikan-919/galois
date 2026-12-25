//! Main WSD training driver and micro-batch step execution (`joint` | `causal` | `biblock` | `graft`).

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use crate::backend;
use crate::model::Rng;
use crate::v02::galois_02::spec::resolve_preset;
use crate::v02::galois_02::train_wsd::StreamingUtf8Corpus;
use crate::v03::galois_03::artifacts::{
    compute_corpus_fingerprint, current_git_head_short, ensure_run_dir_compatible, now_unix_secs,
    reconcile_resume_lineage, resolve_isolated_run_dir, write_run_manifest,
};
use crate::v03::galois_03::model::{
    G03CheckpointMeta, Galois03BiBlockStats, Galois03CausalStats, Galois03Model,
};
use crate::v03::galois_03::spec::Galois03Config;
use crate::v03::galois_03::studio::ipc::{self, G03WorkerStatus};
use crate::v03::galois_03::studio::live_hud::{LiveHudMeta, LiveHudServer};

use super::cli_args::G03WsdTrainConfig;
use super::eval_telemetry::run_eval_ckpt_and_telemetry;
use super::schedule::{
    advance_wsd_and_cooldown, poll_and_apply_step_controls, resolve_safe_micro_batch_size,
    StepControlOutcome, TrainLoopState,
};

pub(super) struct StepMetrics {
    pub c_stats: Galois03CausalStats,
    pub b_stats: Galois03BiBlockStats,
    pub eff_mode_for_micro: String,
    pub cur_micro_bsz: usize,
    pub is_eval: bool,
    pub record_pt: bool,
    pub gnorm: f32,
    pub kb_per_sec: f64,
    pub tflops: f64,
}

fn execute_microbatch_step(
    st: &mut TrainLoopState,
    next_step: usize,
    r_loops: usize,
    lr: f32,
    phase_str: &str,
    force_sample_now: bool,
) -> StepMetrics {
    let t_step = Instant::now();
    let batch = st.train_data.sample_chinchilla_batch(
        &mut st.rng,
        &mut st.meta.dataset_cursor,
        st.cfg.batch_size,
        st.cfg.seq_bytes,
        st.cfg.seed,
    );
    let step_bytes: usize = batch.iter().map(|s| s.len()).sum();
    let step_seed = st.rng.next_u64();

    let is_eval =
        next_step == 1 || next_step % st.cfg.eval_every == 0 || next_step == st.meta.total_steps;
    let record_pt = is_eval || force_sample_now || next_step <= 10 || next_step % 4 == 0;
    let want_telem = next_step == 1 || next_step % 10 == 0 || is_eval;
    let graft_start_step = ((st.meta.total_steps as f64)
        * (st.cfg.graft_start_frac.clamp(0.0, 1.0) as f64))
        .round() as usize;
    let in_graft_joint =
        st.meta.train_mode == "graft" && (next_step > graft_start_step || phase_str == "decay");
    if in_graft_joint && !st.graft_switched_to_joint {
        st.graft_switched_to_joint = true;
        backend::clear_pool();
        println!(
            "[Galois-03 Graft Switch] Step {}/{} -> Activating Stage-2 Joint Dual-Mode (Causal + Bi-UICE Turbo v0.4) at R={}",
            next_step, st.meta.total_steps, r_loops
        );
    }
    let eff_mode_for_micro = if st.meta.train_mode == "graft" {
        if in_graft_joint {
            "joint".to_string()
        } else {
            "causal".to_string()
        }
    } else {
        st.meta.train_mode.clone()
    };
    let run_causal_step = eff_mode_for_micro != "biblock";
    let run_biblock_step = eff_mode_for_micro == "biblock"
        || (eff_mode_for_micro == "joint"
            && (st.cfg.biblock_every <= 1
                || next_step == 1
                || next_step % st.cfg.biblock_every == 0
                || is_eval));
    let is_oracle_step = (next_step % st.model.cfg.arl_oracle_period.max(2)) == 0;
    let r_arl_max = if st.cfg.fixed_loops.is_some() {
        r_loops.max(2)
    } else if is_oracle_step {
        r_loops.max(3).min(st.model.cfg.arl_r_max)
    } else {
        r_loops.max(2)
    };
    let cur_micro_bsz = resolve_safe_micro_batch_size(
        st.model.cfg.base.d3,
        st.cfg.seq_bytes,
        batch.len(),
        &eff_mode_for_micro,
        st.cfg.micro_batch_size,
    );
    let n_micro = batch.len().div_ceil(cur_micro_bsz).max(1);

    st.model.zero_grad();
    let mut agg_c = Galois03CausalStats::default();
    let mut agg_b = Galois03BiBlockStats::default();
    let mut last_is_adapt = false;

    for (m_idx, sub_batch) in batch.chunks(cur_micro_bsz).enumerate() {
        let sub_bytes: usize = sub_batch.iter().map(|s| s.len()).sum();
        let wf = (sub_bytes as f64) / (step_bytes.max(1) as f64);
        let wf32 = wf as f32;
        let sub_seed = step_seed.wrapping_add((m_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let is_last_micro = m_idx + 1 == n_micro;
        let telem_here = want_telem && is_last_micro;
        let read_stats_here = (record_pt || telem_here) && is_last_micro;

        if run_causal_step && run_biblock_step {
            let (cs, bs, is_adapt) = st.model.run_microbatch_joint_scaled(
                sub_batch,
                r_arl_max,
                next_step,
                sub_seed,
                st.model.cfg.p_local_drop,
                wf32,
                read_stats_here,
                telem_here,
                is_last_micro,
            );
            last_is_adapt = is_adapt;
            if is_last_micro {
                agg_c = cs;
                agg_b = bs;
            }
        } else if run_causal_step {
            let (cs, is_adapt) = st.model.run_batch_causal_gopa_adaptive_step_scaled(
                sub_batch,
                r_arl_max,
                next_step,
                sub_seed,
                st.model.cfg.p_local_drop,
                wf32,
                read_stats_here,
                telem_here,
                is_last_micro,
            );
            last_is_adapt = is_adapt;
            if is_last_micro {
                agg_c = cs;
            }
        } else {
            let bs = st.model.run_batch_biblock_scaled(
                sub_batch,
                sub_seed ^ 0x55AA_CC33,
                wf32,
                true,
                read_stats_here,
                read_stats_here,
                true,
                None,
                None,
                None,
                None,
                None,
            );
            if is_last_micro {
                agg_b = bs;
            }
        }
    }
    if run_causal_step {
        st.model.apply_post_step_arl_updates(&agg_c, last_is_adapt);
    }
    if run_biblock_step && record_pt {
        st.last_bi_stats = agg_b.clone();
    } else if !run_biblock_step && eff_mode_for_micro == "joint" {
        agg_b = st.last_bi_stats.clone();
    }
    let gnorm = st
        .model
        .step_rc_muon_adamw(next_step, lr, st.cfg.weight_decay, st.cfg.grad_clip);
    let dt_step = t_step.elapsed().as_secs_f64().max(1e-6);

    st.meta.step = next_step;
    st.meta.active_loops = r_loops;
    st.meta.wsd_phase = phase_str.to_string();
    st.meta.total_bytes_seen = st.meta.total_bytes_seen.wrapping_add(step_bytes as u64);

    let kb_per_sec = (step_bytes as f64 / 1024.0) / dt_step;
    let gf_per_b = if run_causal_step && run_biblock_step {
        st.causal_gflops_per_byte + st.biblock_gflops_per_byte
    } else if run_causal_step {
        st.causal_gflops_per_byte
    } else {
        st.biblock_gflops_per_byte
    };
    let tflops = (gf_per_b * (step_bytes as f64)) / (dt_step * 1000.0);

    StepMetrics {
        c_stats: agg_c,
        b_stats: agg_b,
        eff_mode_for_micro,
        cur_micro_bsz,
        is_eval,
        record_pt,
        gnorm,
        kb_per_sec,
        tflops,
    }
}

pub fn run_g03_wsd_training(mut cfg: G03WsdTrainConfig) -> std::io::Result<()> {
    backend::set_tf32(true);
    let resolved_spec = resolve_preset(&cfg.preset);
    if !cfg.explicit_batch_size && resolved_spec.d3 >= 512 {
        cfg.batch_size = 32;
    }
    if !cfg.explicit_ckpt_dir {
        cfg.ckpt_dir =
            resolve_isolated_run_dir(&cfg.ckpt_dir, resolved_spec.name, &cfg.stage, &cfg.run_id);
    }

    let tr_str = cfg.train_corpus.to_string_lossy().into_owned();
    if let Some(stem) = tr_str.strip_suffix("_train.bin") {
        let cand = PathBuf::from(format!("{}_val.bin", stem));
        if cand.exists() {
            cfg.val_corpus = cand;
        }
    } else if let Some(stem) = tr_str.strip_suffix("_train.utf8") {
        let cand = PathBuf::from(format!("{}_val.utf8", stem));
        if cand.exists() {
            cfg.val_corpus = cand;
        }
    }

    let train_data = StreamingUtf8Corpus::load(&cfg.train_corpus)?;
    let val_data = StreamingUtf8Corpus::load(&cfg.val_corpus)?;
    let (active_corpus_bytes, active_corpus_fp) = compute_corpus_fingerprint(&cfg.train_corpus)?;
    let (_, val_corpus_fp) = compute_corpus_fingerprint(&cfg.val_corpus)?;
    let active_corpus_path = cfg.train_corpus.clone();
    let active_stage = cfg.stage.clone();
    let git_head = current_git_head_short();

    if cfg.warmup_steps == 0 {
        cfg.warmup_steps = (cfg.total_steps / 40).clamp(20, 2000);
    }
    let auto_decay_steps = if cfg.decay_steps > 0 {
        cfg.decay_steps.min(cfg.total_steps)
    } else if cfg.total_steps <= 3000 {
        (cfg.total_steps * 3) / 10
    } else {
        (cfg.total_steps * 2) / 10
    };
    if cfg.eval_every == 0 {
        cfg.eval_every = if cfg.total_steps <= 500 {
            25
        } else if cfg.total_steps <= 3000 {
            50
        } else {
            (cfg.total_steps / 300).clamp(50, 400)
        };
    }
    if cfg.save_every == 0 {
        cfg.save_every = if cfg.total_steps <= 5000 { 100 } else { 400 };
    }

    let mut parent_ckpt_path: Option<String> = None;
    let mut parent_ckpt_step: Option<usize> = None;

    let (mut model, mut meta) = if let Some(ref ckpt_path) = cfg.resume_ckpt {
        println!(
            "[Galois-03] Resuming full checkpoint from {}",
            ckpt_path.display()
        );
        let (m_loaded, mut meta_loaded) = Galois03Model::load_checkpoint_meta(ckpt_path)?;
        ensure_run_dir_compatible(&cfg.ckpt_dir, m_loaded.cfg.base.name)?;
        fs::create_dir_all(&cfg.ckpt_dir)?;

        let decision = reconcile_resume_lineage(
            ckpt_path,
            meta_loaded.step,
            meta_loaded.dataset_cursor,
            &active_corpus_path,
            &active_corpus_fp,
        );
        println!("[Galois-03 Lineage] {}", decision.note);
        if decision.reset_cursor_to_zero {
            meta_loaded.dataset_cursor = 0;
        }
        parent_ckpt_path = Some(decision.parent_ckpt_path);
        parent_ckpt_step = Some(decision.parent_ckpt_step);

        if !cfg.train_mode.is_empty() {
            meta_loaded.train_mode = cfg.train_mode.clone();
        }
        (m_loaded, meta_loaded)
    } else {
        let spec = resolved_spec;
        ensure_run_dir_compatible(&cfg.ckpt_dir, spec.name)?;
        fs::create_dir_all(&cfg.ckpt_dir)?;

        let g03_cfg = Galois03Config::from_spec(spec);
        let m = Galois03Model::new(g03_cfg, cfg.seed);
        let decay_start = cfg.total_steps.saturating_sub(auto_decay_steps);
        let meta = G03CheckpointMeta {
            preset_name: spec.name.to_string(),
            step: 0,
            active_loops: cfg.fixed_loops.unwrap_or(spec.default_loops.max(2)),
            dataset_cursor: 0,
            rng_state: cfg.seed,
            best_val_bpb: 99.0,
            best_biblock_bpb: 99.0,
            wsd_phase: "warmup".to_string(),
            decay_start_step: decay_start,
            total_steps: cfg.total_steps,
            base_lr: cfg.base_lr,
            total_bytes_seen: 0,
            train_mode: cfg.train_mode.clone(),
        };
        (m, meta)
    };

    model.trunk.target_occupancy[0] = 1.0;
    if model.trunk.target_occupancy.len() > 1 {
        model.trunk.target_occupancy[1] = 1.0;
    }
    model.cfg.arl_oracle_period = cfg.oracle_period.max(2);

    let mut resume_rewarm_start = 0usize;
    if cfg.total_steps > meta.total_steps {
        let added = cfg.total_steps - meta.total_steps;
        resume_rewarm_start = meta.step;
        meta.total_steps = cfg.total_steps;
        let tail_decay = if cfg.decay_steps > 0 {
            cfg.decay_steps.min(added)
        } else {
            (added * 2) / 10
        };
        meta.decay_start_step = cfg.total_steps.saturating_sub(tail_decay);
    }

    let unique_p = model.exact_unique_params();
    let bd = model.cfg.breakdown();
    let init_eff_mode = if meta.train_mode == "graft" {
        "causal"
    } else {
        meta.train_mode.as_str()
    };
    let init_micro_bsz = resolve_safe_micro_batch_size(
        model.cfg.base.d3,
        cfg.seq_bytes,
        cfg.batch_size,
        init_eff_mode,
        cfg.micro_batch_size,
    );
    let hot_prompt = String::from("日本語の階層型モデルは、");
    let hot_anchor = String::from("を実現する。");
    let last_ckpt_str = cfg
        .resume_ckpt
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_default();

    let live_hud = if cfg.hud_enabled {
        let hud_meta = LiveHudMeta {
            pid: std::process::id(),
            started_unix: now_unix_secs(),
            git_head: git_head.clone(),
            preset: model.cfg.base.name.to_string(),
            unique_params: unique_p,
            effective_params: bd.effective_total_params,
            stage: active_stage.clone(),
            run_id: cfg.run_id.clone(),
            ckpt_dir: cfg.ckpt_dir.clone(),
            active_corpus_path: active_corpus_path.display().to_string(),
            active_corpus_bytes,
            active_corpus_fp: active_corpus_fp.clone(),
            dataset_cursor: meta.dataset_cursor,
            total_bytes_seen: meta.total_bytes_seen,
            cooldown_corpus_path: cfg
                .cooldown_corpus
                .as_ref()
                .map(|p| p.display().to_string()),
            cooldown_switched: false,
            val_corpus_path: cfg.val_corpus.display().to_string(),
            val_corpus_fp: val_corpus_fp.clone(),
            seq_bytes: cfg.seq_bytes,
            batch_size: cfg.batch_size,
            micro_batch_size: init_micro_bsz,
            warmup_steps: cfg.warmup_steps,
            decay_start_step: meta.decay_start_step,
            state: "running".to_string(),
            step: meta.step,
            total_steps: meta.total_steps,
            active_loops: meta.active_loops,
            wsd_phase: meta.wsd_phase.clone(),
            train_mode: meta.train_mode.clone(),
            base_lr: meta.base_lr,
            current_lr: meta.base_lr,
            weight_decay: cfg.weight_decay,
            grad_clip: cfg.grad_clip,
            best_val_bpb: meta.best_val_bpb,
            best_biblock_bpb: meta.best_biblock_bpb,
            last_ckpt: last_ckpt_str.clone(),
            message: "Galois-03 GPU Runner active (BF16 Tensor-Core Compacted)".to_string(),
            sample_prompt: hot_prompt.clone(),
            sample_anchor: hot_anchor.clone(),
        };
        match LiveHudServer::start(&cfg.hud_bind, cfg.hud_port, hud_meta) {
            Ok(srv) => Some(srv),
            Err(e) => {
                if cfg.hud_port.is_some() {
                    return Err(e);
                }
                eprintln!(
                    "[Galois-03 Live HUD] Warning: failed to bind HUD server ({}); continuing headless.",
                    e
                );
                None
            }
        }
    } else {
        None
    };

    let rng = Rng::from_state(meta.rng_state);
    let mut st = TrainLoopState {
        cfg,
        model,
        meta,
        train_data,
        active_corpus_path,
        active_corpus_bytes,
        active_corpus_fp,
        val_corpus_fp,
        active_stage,
        switched_to_cooldown_corpus: false,
        git_head,
        parent_ckpt_path,
        parent_ckpt_step,
        resume_rewarm_start,
        unique_p,
        effective_params: bd.effective_total_params,
        causal_gflops_per_byte: bd.causal_gflops_per_byte,
        biblock_gflops_per_byte: bd.biblock_gflops_per_byte,
        last_bi_stats: Galois03BiBlockStats::default(),
        hot_prompt,
        hot_anchor,
        rng,
        t_run_start: Instant::now(),
        last_ckpt_str,
        live_hud,
        graft_switched_to_joint: false,
    };

    let init_lin = st.build_lineage();
    write_run_manifest(&st.cfg.ckpt_dir, &init_lin)?;

    println!(
        "[Galois-03] Preset `{}` | Stage={} | RunDir={} | Unique={:.2}M | Eff(R={})={:.2}M | Mode={} | Batch={} (micro={}x{}) x {}B | Train={} ({:.1} MB, fp={}, {}) | WSD(warm={}, decay_at={}/{})",
        st.model.cfg.base.name,
        st.active_stage,
        st.cfg.ckpt_dir.display(),
        (st.unique_p as f64) / 1e6,
        st.model.cfg.base.default_loops,
        (st.effective_params as f64) / 1e6,
        st.meta.train_mode,
        st.cfg.batch_size,
        init_micro_bsz,
        st.cfg.batch_size.div_ceil(init_micro_bsz),
        st.cfg.seq_bytes,
        st.train_data.path().display(),
        (st.train_data.len() as f64) / (1024.0 * 1024.0),
        st.active_corpus_fp,
        if st.train_data.is_mmap() { "zero-copy mmap" } else { "RAM" },
        st.cfg.warmup_steps,
        st.meta.decay_start_step,
        st.meta.total_steps,
    );

    if let Some(ref sdir) = st.cfg.studio_dir {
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
                lr: st.meta.base_lr,
                best_val_bpb: st.meta.best_val_bpb,
                best_biblock_bpb: st.meta.best_biblock_bpb,
                last_ckpt: st.last_ckpt_str.clone(),
                message: "Galois-03 GPU Worker active (BF16 Tensor-Core Compacted)".to_string(),
            },
        );
    }

    let val_eval_slices = val_data.strided_val_batch(8, st.cfg.seq_bytes.min(1024).max(64));

    while st.meta.step < st.meta.total_steps {
        let (force_phase, force_sample_now) = match poll_and_apply_step_controls(&mut st)? {
            StepControlOutcome::Continue {
                force_phase,
                force_sample_now,
            } => (force_phase, force_sample_now),
            StepControlOutcome::PausedAndSaved => return Ok(()),
        };

        let next_step = st.meta.step + 1;
        let (r_loops, lr, phase_str) =
            advance_wsd_and_cooldown(&mut st, next_step, force_phase.as_deref())?;

        let metrics =
            execute_microbatch_step(&mut st, next_step, r_loops, lr, phase_str, force_sample_now);

        run_eval_ckpt_and_telemetry(
            &mut st,
            &val_eval_slices,
            next_step,
            r_loops,
            lr,
            phase_str,
            force_sample_now,
            metrics,
        )?;
    }

    let done_msg = format!(
        "Completed {} steps (Best Val={:.4} BPB); GPU VRAM released",
        st.meta.step, st.meta.best_val_bpb
    );
    if let Some(ref sdir) = st.cfg.studio_dir {
        let _ = ipc::write_worker_status(
            sdir,
            &G03WorkerStatus {
                state: "idle".to_string(),
                pid: 0,
                preset: st.model.cfg.base.name.to_string(),
                unique_params: st.unique_p,
                effective_params: st.effective_params,
                step: st.meta.step,
                total_steps: st.meta.total_steps,
                active_loops: st.meta.active_loops,
                wsd_phase: "completed".to_string(),
                train_mode: st.meta.train_mode.clone(),
                lr: 0.0,
                best_val_bpb: st.meta.best_val_bpb,
                best_biblock_bpb: st.meta.best_biblock_bpb,
                last_ckpt: st.last_ckpt_str,
                message: done_msg.clone(),
            },
        );
    }
    if let Some(ref mut hud) = st.live_hud {
        hud.finish_and_close("completed", &done_msg, "COMPLETED");
    }

    Ok(())
}
