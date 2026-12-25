//! WSD & Graft schedule, safe micro-batch sizing, live Studio/HUD step control polling, and Stage-1B cooldown switch.

use std::io;
use std::path::PathBuf;
use std::time::Instant;

use crate::backend;
use crate::model::Rng;
use crate::v02::galois_02::train_wsd::{wsd_lr_at_step, StreamingUtf8Corpus};
use crate::v03::galois_03::artifacts::{
    compute_corpus_fingerprint, write_ckpt_lineage_sidecar, write_run_manifest, G03CkptLineage,
};
use crate::v03::galois_03::model::{G03CheckpointMeta, Galois03BiBlockStats, Galois03Model};
use crate::v03::galois_03::studio::ipc::{self, G03HotKnobs, G03WorkerStatus, StudioCommand};
use crate::v03::galois_03::studio::live_hud::LiveHudServer;

use super::cli_args::G03WsdTrainConfig;

pub fn resolve_safe_micro_batch_size(
    d3: usize,
    seq_bytes: usize,
    batch_size: usize,
    train_mode: &str,
    explicit_micro_batch: Option<usize>,
) -> usize {
    let bsz = batch_size.max(1);
    if let Some(mb) = explicit_micro_batch {
        return mb.clamp(1, bsz);
    }
    let seq_b = seq_bytes.max(64);
    // Hardware-verified 16 GB RTX 5060 Ti (WSL2 WDDM <= 10.7 GiB physical VRAM, < 7.936 GiB CUDA slab pool)
    // per-microstep byte budgets after Core-Loop Checkpointing + Zero-VRAM In-Place Grad Accumulation
    // + 64-Word Canonical Padding + Pooled BiRawDev:
    //   - `base-145m` (`d3 = 1024`): `2048 B` in `joint`/`biblock` (`micro=2x4` at `1024B`, `1x8` at `2048B`)
    //     keeps both Japanese (`w_max=320`) and ASCII/code (`w_max=448`) slab buckets co-resident under
    //     `max_live_cap = 7,936 MiB`, and `4096 B` in `causal` (`micro=4x2` at `1024B`, `2x4` at `2048B`).
    let max_micro_bytes: usize = if d3 >= 768 {
        if train_mode == "causal" {
            4096
        } else {
            2048
        }
    } else if d3 >= 512 {
        if train_mode == "causal" {
            16384
        } else {
            8192
        }
    } else {
        usize::MAX
    };
    if max_micro_bytes == usize::MAX {
        bsz
    } else {
        (max_micro_bytes / seq_b).clamp(1, bsz)
    }
}

/// Non-collapsing progressive loop curriculum for `Galois-03` (`R = 2 -> R = 3`, strictly `0% R = 1`).
pub fn g03_progressive_loops_at_step(
    step: usize,
    total_steps: usize,
    decay_start_step: usize,
    target_loops: usize,
    progressive: bool,
    r2_until_frac: f32,
) -> usize {
    let tgt = target_loops.max(2);
    if !progressive || tgt <= 2 {
        return tgt;
    }
    if decay_start_step > 0 && step >= decay_start_step {
        return tgt;
    }
    let cut = ((total_steps as f64) * (r2_until_frac.clamp(0.0, 0.95) as f64)).round() as usize;
    if step <= cut.max(1) {
        (tgt - 1).max(2)
    } else {
        tgt
    }
}

pub(super) struct TrainLoopState {
    pub cfg: G03WsdTrainConfig,
    pub model: Galois03Model,
    pub meta: G03CheckpointMeta,
    pub train_data: StreamingUtf8Corpus,
    pub active_corpus_path: PathBuf,
    pub active_corpus_bytes: u64,
    pub active_corpus_fp: String,
    pub val_corpus_fp: String,
    pub active_stage: String,
    pub switched_to_cooldown_corpus: bool,
    pub git_head: String,
    pub parent_ckpt_path: Option<String>,
    pub parent_ckpt_step: Option<usize>,
    pub resume_rewarm_start: usize,
    pub unique_p: usize,
    pub effective_params: usize,
    pub causal_gflops_per_byte: f64,
    pub biblock_gflops_per_byte: f64,
    pub last_bi_stats: Galois03BiBlockStats,
    pub hot_prompt: String,
    pub hot_anchor: String,
    pub rng: Rng,
    pub t_run_start: Instant,
    pub last_ckpt_str: String,
    pub live_hud: Option<LiveHudServer>,
    pub graft_switched_to_joint: bool,
}

impl TrainLoopState {
    pub(super) fn build_lineage(&self) -> G03CkptLineage {
        G03CkptLineage {
            preset: self.meta.preset_name.clone(),
            unique_params: self.unique_p,
            effective_params: self.effective_params,
            stage: self.active_stage.clone(),
            run_id: self.cfg.run_id.clone(),
            step: self.meta.step,
            total_steps: self.meta.total_steps,
            active_loops: self.meta.active_loops,
            wsd_phase: self.meta.wsd_phase.clone(),
            train_mode: self.meta.train_mode.clone(),
            seq_bytes: self.cfg.seq_bytes,
            batch_size: self.cfg.batch_size,
            base_lr: self.meta.base_lr,
            best_val_bpb: self.meta.best_val_bpb,
            best_biblock_bpb: self.meta.best_biblock_bpb,
            total_bytes_seen: self.meta.total_bytes_seen,
            active_corpus_path: self.active_corpus_path.display().to_string(),
            active_corpus_bytes: self.active_corpus_bytes,
            active_corpus_fingerprint: self.active_corpus_fp.clone(),
            dataset_cursor: self.meta.dataset_cursor,
            val_corpus_path: self.cfg.val_corpus.display().to_string(),
            val_corpus_fingerprint: self.val_corpus_fp.clone(),
            cooldown_corpus_path: self
                .cfg
                .cooldown_corpus
                .as_ref()
                .map(|p| p.display().to_string()),
            parent_ckpt_path: self.parent_ckpt_path.clone(),
            parent_ckpt_step: self.parent_ckpt_step,
            git_head: self.git_head.clone(),
        }
    }
}

pub(super) enum StepControlOutcome {
    Continue {
        force_phase: Option<String>,
        force_sample_now: bool,
    },
    PausedAndSaved,
}

pub(super) fn poll_and_apply_step_controls(
    st: &mut TrainLoopState,
) -> io::Result<StepControlOutcome> {
    let mut force_phase: Option<String> = None;
    let mut force_sample_now = false;
    let mut incoming_knobs: Vec<G03HotKnobs> = Vec::new();
    let mut incoming_cmd: Option<StudioCommand> = None;

    if let Some(ref sdir) = st.cfg.studio_dir {
        if let Some(knobs) = ipc::read_hot_knobs(sdir) {
            incoming_knobs.push(knobs);
        }
        if let Some(cmd) = ipc::pop_worker_command(sdir) {
            incoming_cmd = Some(cmd);
        }
    }
    if let Some(ref hud) = st.live_hud {
        let ctrl = hud.poll_step_controls();
        if let Some(knobs) = ctrl.knobs {
            incoming_knobs.push(knobs);
        }
        if let Some(cmd) = ctrl.command {
            incoming_cmd = Some(cmd);
        }
        if ctrl.sample_now {
            force_sample_now = true;
        }
    }

    for knobs in incoming_knobs {
        if let Some(lr_ov) = knobs.base_lr {
            st.meta.base_lr = lr_ov.clamp(1e-6, 5e-2);
        }
        if let Some(wd_ov) = knobs.weight_decay {
            st.cfg.weight_decay = wd_ov.clamp(0.0, 0.5);
        }
        if let Some(gc_ov) = knobs.grad_clip {
            st.cfg.grad_clip = gc_ov.clamp(0.05, 10.0);
        }
        if let Some(r_ov) = knobs.active_loops {
            st.cfg.fixed_loops = if r_ov == 0 {
                None
            } else {
                Some(r_ov.clamp(2, 6))
            };
        }
        if let Some(ts_ov) = knobs.total_steps {
            if ts_ov > st.meta.step {
                st.meta.total_steps = ts_ov;
            }
        }
        if let Some(ref ph) = knobs.force_wsd_phase {
            if !ph.is_empty() && ph != "auto" {
                force_phase = Some(ph.clone());
            }
        }
        if let Some(ref tm) = knobs.train_mode {
            if matches!(tm.as_str(), "joint" | "causal" | "biblock" | "graft") {
                if *tm != st.meta.train_mode {
                    st.meta.train_mode = tm.clone();
                    backend::clear_pool();
                }
            }
        }
        if let Some(ref pr) = knobs.sample_prompt {
            if !pr.is_empty() {
                st.hot_prompt = pr.clone();
            }
        }
        if let Some(ref anc) = knobs.sample_anchor {
            st.hot_anchor = anc.clone();
        }
    }

    if let Some(cmd) = incoming_cmd {
        match cmd {
            StudioCommand::PauseAndSave => {
                let ckpt_path = st.cfg.ckpt_dir.join("latest.g03.ckpt");
                st.meta.rng_state = st.rng.state();
                st.model.save_checkpoint_meta(&ckpt_path, &st.meta)?;
                let lin = st.build_lineage();
                write_ckpt_lineage_sidecar(&ckpt_path, &lin)?;
                println!(
                    "[Galois-03] Graceful Pause & Save completed at step {} -> {} (exiting GPU worker to free 100% VRAM)",
                    st.meta.step,
                    ckpt_path.display()
                );
                if let Some(ref sdir) = st.cfg.studio_dir {
                    let _ = ipc::write_worker_status(
                        sdir,
                        &G03WorkerStatus {
                            state: "paused".to_string(),
                            pid: 0,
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
                            last_ckpt: ckpt_path.display().to_string(),
                            message: "Paused & saved; 100% GPU VRAM released".to_string(),
                        },
                    );
                }
                if let Some(ref mut hud) = st.live_hud {
                    hud.finish_and_close(
                        "paused",
                        "Paused & saved latest.g03.ckpt; 100% GPU VRAM released",
                        "PAUSED_AND_SAVED",
                    );
                }
                return Ok(StepControlOutcome::PausedAndSaved);
            }
            StudioCommand::ForkWsdDecay { decay_steps } => {
                let stable_snap = st
                    .cfg
                    .ckpt_dir
                    .join(format!("stable_trunk_step_{:06}.g03.ckpt", st.meta.step));
                st.meta.rng_state = st.rng.state();
                st.model.save_checkpoint_meta(&stable_snap, &st.meta)?;
                let lin = st.build_lineage();
                write_ckpt_lineage_sidecar(&stable_snap, &lin)?;
                st.parent_ckpt_path = Some(stable_snap.display().to_string());
                st.parent_ckpt_step = Some(st.meta.step);
                let d_steps = decay_steps.max(20);
                st.meta.decay_start_step = st.meta.step.max(1);
                st.meta.total_steps = st.meta.step + d_steps;
                st.meta.wsd_phase = "decay".to_string();
                st.last_ckpt_str = stable_snap.display().to_string();
                if let Some(ref hud) = st.live_hud {
                    hud.mark_checkpoints_dirty();
                }
                println!(
                    "[Galois-03] 1-Click WSD Decay Fork: Stable trunk preserved at {} | Decaying steps {} -> {}",
                    stable_snap.display(),
                    st.meta.step,
                    st.meta.total_steps
                );
            }
            StudioCommand::SaveSnapshot => {
                let snap = st
                    .cfg
                    .ckpt_dir
                    .join(format!("snapshot_step_{:06}.g03.ckpt", st.meta.step));
                st.meta.rng_state = st.rng.state();
                st.model.save_checkpoint_meta(&snap, &st.meta)?;
                let lin = st.build_lineage();
                write_ckpt_lineage_sidecar(&snap, &lin)?;
                st.last_ckpt_str = snap.display().to_string();
                if let Some(ref hud) = st.live_hud {
                    hud.mark_checkpoints_dirty();
                }
            }
        }
    }

    Ok(StepControlOutcome::Continue {
        force_phase,
        force_sample_now,
    })
}

pub(super) fn advance_wsd_and_cooldown(
    st: &mut TrainLoopState,
    next_step: usize,
    force_phase: Option<&str>,
) -> io::Result<(usize, f32, &'static str)> {
    let r_loops = if let Some(r_fix) = st.cfg.fixed_loops {
        r_fix.clamp(2, 6)
    } else {
        g03_progressive_loops_at_step(
            next_step,
            st.meta.total_steps,
            st.meta.decay_start_step,
            st.model.cfg.base.default_loops,
            st.cfg.progressive_loops,
            st.cfg.r2_until_frac,
        )
    };
    let (mut lr, phase_str) = wsd_lr_at_step(
        next_step,
        st.meta.total_steps,
        st.cfg.warmup_steps,
        st.meta.decay_start_step,
        st.meta.base_lr,
        force_phase,
    );
    if st.resume_rewarm_start > 0 && next_step <= st.resume_rewarm_start + 40 {
        let rw_frac = ((next_step - st.resume_rewarm_start) as f32 / 40.0).clamp(0.05, 1.0);
        lr *= rw_frac;
    }

    // Automatic Stage-1A -> Stage-1B Knowledge-Lock Cooldown Corpus Hot-Swap on WSD Decay entry
    if phase_str == "decay" && !st.switched_to_cooldown_corpus {
        st.switched_to_cooldown_corpus = true;
        let trunk_snap = st
            .cfg
            .ckpt_dir
            .join(format!("stable_trunk_step_{:06}.g03.ckpt", st.meta.step));
        if !trunk_snap.exists() && st.meta.step > 0 {
            st.meta.rng_state = st.rng.state();
            st.model.save_checkpoint_meta(&trunk_snap, &st.meta)?;
            let lin = st.build_lineage();
            write_ckpt_lineage_sidecar(&trunk_snap, &lin)?;
            st.parent_ckpt_path = Some(trunk_snap.display().to_string());
            st.parent_ckpt_step = Some(st.meta.step);
            if let Some(ref hud) = st.live_hud {
                hud.mark_checkpoints_dirty();
            }
        }
        if let Some(cd_path) = st.cfg.cooldown_corpus.clone() {
            if cd_path.exists() && cd_path != st.active_corpus_path {
                st.train_data = StreamingUtf8Corpus::load(&cd_path)?;
                let (cd_bytes, cd_fp) = compute_corpus_fingerprint(&cd_path)?;
                st.active_corpus_path = cd_path;
                st.active_corpus_bytes = cd_bytes;
                st.active_corpus_fp = cd_fp;
                st.active_stage = "s1b_cooldown".to_string();
                st.meta.dataset_cursor = 0;
                if let Some(cd_seq) = st.cfg.cooldown_seq_bytes {
                    let new_seq = cd_seq.max(256);
                    if new_seq != st.cfg.seq_bytes {
                        st.cfg.seq_bytes = new_seq;
                        backend::clear_pool();
                    }
                }
                let upd_lin = st.build_lineage();
                write_run_manifest(&st.cfg.ckpt_dir, &upd_lin)?;
                println!(
                    "[Galois-03 WSD Cooldown Switch] Step {} -> Stage `{}` | Corpus `{}` ({:.1} MiB, fp={}) | seq_bytes={} | cursor=0",
                    next_step,
                    st.active_stage,
                    st.active_corpus_path.display(),
                    (st.active_corpus_bytes as f64) / 1048576.0,
                    st.active_corpus_fp,
                    st.cfg.seq_bytes,
                );
            }
        }
    }

    Ok((r_loops, lr, phase_str))
}
