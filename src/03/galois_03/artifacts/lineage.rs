//! Checkpoint preset collision guards, `.g03.ckpt.meta.json` sidecar lineage, and rolling retention.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::v03::galois_03::model::Galois03Model;
use crate::v03::galois_03::studio::ipc::{extract_json_str, json_escape};

use super::layout::{atomic_write_json, now_unix_secs};

pub fn sidecar_path_for_ckpt(ckpt_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.meta.json", ckpt_path.display()))
}

/// Mechanically blocks saving or starting a `preset_name` run inside a directory that already holds
/// checkpoints or `run_manifest.json` belonging to a DIFFERENT preset.
pub fn ensure_run_dir_compatible(ckpt_dir: &Path, expected_preset: &str) -> io::Result<()> {
    if !ckpt_dir.exists() {
        return Ok(());
    }
    let manifest_p = ckpt_dir.join("run_manifest.json");
    if manifest_p.exists() {
        if let Ok(raw) = fs::read_to_string(&manifest_p) {
            if let Some(existing_preset) = extract_json_str(&raw, "preset") {
                if existing_preset != expected_preset {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "Checkpoint directory `{}` is locked to preset `{}` (via run_manifest.json); refusing to clobber with `{}`. Use a distinct `--run-id` or `--ckpt-dir`.",
                            ckpt_dir.display(),
                            existing_preset,
                            expected_preset
                        ),
                    ));
                }
            }
        }
    }
    for probe_name in ["latest.g03.ckpt", "best.g03.ckpt", "cooldown_best.g03.ckpt"] {
        let p = ckpt_dir.join(probe_name);
        if p.exists() {
            if let Some((found_preset, found_step)) = Galois03Model::peek_checkpoint_header(&p) {
                if found_preset != expected_preset {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "Checkpoint `{}` belongs to preset `{}` (step {}); refusing to overwrite with `{}`.",
                            p.display(),
                            found_preset,
                            found_step,
                            expected_preset
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct G03CkptLineage {
    pub preset: String,
    pub unique_params: usize,
    pub effective_params: usize,
    pub stage: String,
    pub run_id: String,
    pub step: usize,
    pub total_steps: usize,
    pub active_loops: usize,
    pub wsd_phase: String,
    pub train_mode: String,
    pub seq_bytes: usize,
    pub batch_size: usize,
    pub base_lr: f32,
    pub best_val_bpb: f64,
    pub best_biblock_bpb: f64,
    pub total_bytes_seen: u64,
    pub active_corpus_path: String,
    pub active_corpus_bytes: u64,
    pub active_corpus_fingerprint: String,
    pub dataset_cursor: u64,
    pub val_corpus_path: String,
    pub val_corpus_fingerprint: String,
    pub cooldown_corpus_path: Option<String>,
    pub parent_ckpt_path: Option<String>,
    pub parent_ckpt_step: Option<usize>,
    pub git_head: String,
}

pub fn write_run_manifest(ckpt_dir: &Path, lin: &G03CkptLineage) -> io::Result<()> {
    let cd_str = lin
        .cooldown_corpus_path
        .as_ref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());
    let par_str = lin
        .parent_ckpt_path
        .as_ref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());
    let json = format!(
        "{{\n  \"schema_version\": 1,\n  \"preset\": \"{}\",\n  \"unique_params\": {},\n  \"effective_params\": {},\n  \"stage\": \"{}\",\n  \"run_id\": \"{}\",\n  \"train_mode\": \"{}\",\n  \"seq_bytes\": {},\n  \"batch_size\": {},\n  \"train_corpus\": \"{}\",\n  \"train_corpus_bytes\": {},\n  \"train_corpus_fingerprint\": \"{}\",\n  \"val_corpus\": \"{}\",\n  \"val_corpus_fingerprint\": \"{}\",\n  \"cooldown_corpus\": {},\n  \"parent_ckpt\": {},\n  \"git_head\": \"{}\",\n  \"updated_at_unix\": {}\n}}\n",
        json_escape(&lin.preset),
        lin.unique_params,
        lin.effective_params,
        json_escape(&lin.stage),
        json_escape(&lin.run_id),
        json_escape(&lin.train_mode),
        lin.seq_bytes,
        lin.batch_size,
        json_escape(&lin.active_corpus_path),
        lin.active_corpus_bytes,
        json_escape(&lin.active_corpus_fingerprint),
        json_escape(&lin.val_corpus_path),
        json_escape(&lin.val_corpus_fingerprint),
        cd_str,
        par_str,
        json_escape(&lin.git_head),
        now_unix_secs(),
    );
    atomic_write_json(&ckpt_dir.join("run_manifest.json"), &json)
}

pub fn write_ckpt_lineage_sidecar(ckpt_path: &Path, lin: &G03CkptLineage) -> io::Result<()> {
    let best_v = if lin.best_val_bpb < 90.0 && lin.best_val_bpb.is_finite() {
        format!("{:.6}", lin.best_val_bpb)
    } else {
        "null".to_string()
    };
    let best_b = if lin.best_biblock_bpb < 90.0 && lin.best_biblock_bpb.is_finite() {
        format!("{:.6}", lin.best_biblock_bpb)
    } else {
        "null".to_string()
    };
    let cd_str = lin
        .cooldown_corpus_path
        .as_ref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());
    let par_p = lin
        .parent_ckpt_path
        .as_ref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());
    let par_s = lin
        .parent_ckpt_step
        .map(|n| n.to_string())
        .unwrap_or_else(|| "null".to_string());
    let ckpt_bytes = fs::metadata(ckpt_path).map(|m| m.len()).unwrap_or(0);

    let json = format!(
        "{{\n  \"schema_version\": 1,\n  \"ckpt_file\": \"{}\",\n  \"ckpt_bytes\": {},\n  \"preset\": \"{}\",\n  \"unique_params\": {},\n  \"effective_params\": {},\n  \"stage\": \"{}\",\n  \"run_id\": \"{}\",\n  \"step\": {},\n  \"total_steps\": {},\n  \"active_loops\": {},\n  \"wsd_phase\": \"{}\",\n  \"train_mode\": \"{}\",\n  \"seq_bytes\": {},\n  \"batch_size\": {},\n  \"base_lr\": {:.6e},\n  \"best_val_bpb\": {},\n  \"best_biblock_bpb\": {},\n  \"total_bytes_seen\": {},\n  \"active_corpus_path\": \"{}\",\n  \"active_corpus_bytes\": {},\n  \"active_corpus_fingerprint\": \"{}\",\n  \"dataset_cursor\": {},\n  \"val_corpus_path\": \"{}\",\n  \"val_corpus_fingerprint\": \"{}\",\n  \"cooldown_corpus_path\": {},\n  \"parent_ckpt_path\": {},\n  \"parent_ckpt_step\": {},\n  \"git_head\": \"{}\",\n  \"saved_at_unix\": {}\n}}\n",
        json_escape(&ckpt_path.display().to_string()),
        ckpt_bytes,
        json_escape(&lin.preset),
        lin.unique_params,
        lin.effective_params,
        json_escape(&lin.stage),
        json_escape(&lin.run_id),
        lin.step,
        lin.total_steps,
        lin.active_loops,
        json_escape(&lin.wsd_phase),
        json_escape(&lin.train_mode),
        lin.seq_bytes,
        lin.batch_size,
        lin.base_lr,
        best_v,
        best_b,
        lin.total_bytes_seen,
        json_escape(&lin.active_corpus_path),
        lin.active_corpus_bytes,
        json_escape(&lin.active_corpus_fingerprint),
        lin.dataset_cursor,
        json_escape(&lin.val_corpus_path),
        json_escape(&lin.val_corpus_fingerprint),
        cd_str,
        par_p,
        par_s,
        json_escape(&lin.git_head),
        now_unix_secs(),
    );
    atomic_write_json(&sidecar_path_for_ckpt(ckpt_path), &json)
}

#[derive(Clone, Debug)]
pub struct ResumeLineageDecision {
    pub reset_cursor_to_zero: bool,
    pub parent_ckpt_path: String,
    pub parent_ckpt_step: usize,
    pub note: String,
}

/// Verifies whether `resume_ckpt` was trained on `target_corpus_fingerprint`.
/// If the corpus changed (or had no verified lineage sidecar), resets `dataset_cursor` to `0`
/// so Feistel sampling never resumes at an invalid byte offset of a different file.
pub fn reconcile_resume_lineage(
    resume_ckpt: &Path,
    resume_step: usize,
    saved_cursor: u64,
    target_corpus_path: &Path,
    target_corpus_fingerprint: &str,
) -> ResumeLineageDecision {
    let par_path = resume_ckpt.display().to_string();
    let sc_path = sidecar_path_for_ckpt(resume_ckpt);
    if let Ok(raw) = fs::read_to_string(&sc_path) {
        if let Some(prev_fp) = extract_json_str(&raw, "active_corpus_fingerprint") {
            if prev_fp == target_corpus_fingerprint {
                return ResumeLineageDecision {
                    reset_cursor_to_zero: false,
                    parent_ckpt_path: par_path,
                    parent_ckpt_step: resume_step,
                    note: format!(
                        "Corpus fingerprint verified (`{}`); continuing Feistel cursor={}",
                        target_corpus_fingerprint, saved_cursor
                    ),
                };
            }
            let prev_corpus = extract_json_str(&raw, "active_corpus_path")
                .unwrap_or_else(|| "<unknown>".to_string());
            return ResumeLineageDecision {
                reset_cursor_to_zero: true,
                parent_ckpt_path: par_path,
                parent_ckpt_step: resume_step,
                note: format!(
                    "Corpus changed (`{}` [{}] -> `{}` [{}]); resetting dataset_cursor {} -> 0",
                    prev_corpus,
                    prev_fp,
                    target_corpus_path.display(),
                    target_corpus_fingerprint,
                    saved_cursor
                ),
            };
        }
    }
    ResumeLineageDecision {
        reset_cursor_to_zero: saved_cursor > 0,
        parent_ckpt_path: par_path,
        parent_ckpt_step: resume_step,
        note: format!(
            "Legacy checkpoint without `.meta.json` fingerprint; resetting cursor {} -> 0 for `{}`",
            saved_cursor,
            target_corpus_path.display()
        ),
    }
}

/// Retains only the newest `keep_newest` periodic `step_XXXXXX.g03.ckpt` checkpoints locally,
/// never deleting pinned milestones (`best`, `cooldown_best`, `latest`, `stable_trunk_*`, `snapshot_*`).
pub fn prune_rolling_step_checkpoints(ckpt_dir: &Path, keep_newest: usize) -> io::Result<usize> {
    if keep_newest == 0 || !ckpt_dir.exists() {
        return Ok(0);
    }
    let mut step_ckpts: Vec<(usize, PathBuf)> = Vec::new();
    for entry in fs::read_dir(ckpt_dir)?.flatten() {
        let p = entry.path();
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(rest) = fname.strip_prefix("step_") {
            if let Some(num_str) = rest.strip_suffix(".g03.ckpt") {
                if let Ok(st) = num_str.parse::<usize>() {
                    step_ckpts.push((st, p));
                }
            }
        }
    }
    step_ckpts.sort_by_key(|(st, _)| *st);
    if step_ckpts.len() <= keep_newest {
        return Ok(0);
    }
    let to_remove = step_ckpts.len() - keep_newest;
    let mut removed = 0usize;
    for (_, ckpt_p) in step_ckpts.into_iter().take(to_remove) {
        let sc = sidecar_path_for_ckpt(&ckpt_p);
        if fs::remove_file(&ckpt_p).is_ok() {
            let _ = fs::remove_file(&sc);
            removed += 1;
        }
    }
    Ok(removed)
}

pub fn inspect_checkpoint_cli(ckpt_path: &Path) -> io::Result<()> {
    let Some((preset, step)) = Galois03Model::peek_checkpoint_header(ckpt_path) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Not a valid Galois-03 checkpoint: {}", ckpt_path.display()),
        ));
    };
    let bytes = fs::metadata(ckpt_path)?.len();
    println!("=== Galois-03 Checkpoint Inspection ===");
    println!(
        "  File   : {} ({:.2} MiB)",
        ckpt_path.display(),
        (bytes as f64) / 1048576.0
    );
    println!("  Header : preset=`{}`, step={}", preset, step);
    let sc = sidecar_path_for_ckpt(ckpt_path);
    if sc.exists() {
        println!(
            "  Lineage (`{}`):\n{}",
            sc.display(),
            fs::read_to_string(&sc)?
        );
    } else {
        println!("  Lineage: (no `.meta.json` sidecar found)");
    }
    Ok(())
}
