//! Directory layout initialization, default corpus discovery, and status CLI for `Galois-03`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::shared::sha256::compute_file_sha256_hex;
use crate::v03::galois_03::model::Galois03Model;
use crate::v03::galois_03::studio::ipc::{extract_json_f64, extract_json_str, json_escape};

use super::lineage::{
    inspect_checkpoint_cli, sidecar_path_for_ckpt, write_ckpt_lineage_sidecar, G03CkptLineage,
};
use super::manifest::run_verify_all_manifests;

pub const G03_DATA_ROOT: &str = "data/galois_03";
pub const G03_CKPT_ROOT: &str = "checkpoints_galois_03";
pub const G03_RUNS_SUBDIR: &str = "checkpoints_galois_03/runs";

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn current_git_head_short() -> String {
    Command::new("git")
        .args(["rev-parse", "--short=10", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "local-untracked".to_string())
}

pub(super) fn atomic_write_json(path: &Path, content: &str) -> io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = PathBuf::from(format!("{}.tmp.{}", path.display(), std::process::id()));
    fs::write(&tmp, content.as_bytes())?;
    fs::rename(&tmp, path)
}

// =============================================================================
// 2. Run-Isolated Checkpoint Paths, Preset Collision Guard & Sidecar Lineage
// =============================================================================

pub fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "default".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn resolve_isolated_run_dir(
    root: &Path,
    preset_name: &str,
    stage: &str,
    run_id: &str,
) -> PathBuf {
    let p_slug = sanitize_slug(preset_name);
    let s_slug = sanitize_slug(stage);
    let r_slug = sanitize_slug(run_id);
    let leaf = if r_slug.starts_with(&s_slug) {
        r_slug
    } else {
        format!("{}__{}", s_slug, r_slug)
    };
    root.join("runs").join(p_slug).join(leaf)
}

pub fn default_corpus_for_stage(stage: &str) -> PathBuf {
    let stage_dir = match stage {
        "s1b" | "s1b_cooldown" | "cooldown" => Path::new(G03_DATA_ROOT).join("s1b_cooldown"),
        "s2" | "s2_sft" | "sft" => Path::new(G03_DATA_ROOT).join("s2_sft"),
        "s3" | "s3_dpo" | "dpo" => Path::new(G03_DATA_ROOT).join("s3_dpo_rlvr"),
        _ => Path::new(G03_DATA_ROOT).join("s1a_pretrain"),
    };
    if let Some(found) = first_corpus_in_dir(&stage_dir) {
        return found;
    }
    if Path::new("data/flagship/galois02_chinchilla_11g_train.utf8").exists() {
        PathBuf::from("data/flagship/galois02_chinchilla_11g_train.utf8")
    } else if Path::new("data/flagship/galois02_high_density_mix_train.utf8").exists() {
        PathBuf::from("data/flagship/galois02_high_density_mix_train.utf8")
    } else if Path::new("data/flagship/fineweb2_ja_chinchilla_train.utf8").exists() {
        PathBuf::from("data/flagship/fineweb2_ja_chinchilla_train.utf8")
    } else {
        PathBuf::from("data/flagship/fineweb2_ja_train.utf8")
    }
}

pub fn discover_default_cooldown_corpus() -> Option<PathBuf> {
    first_corpus_in_dir(&Path::new(G03_DATA_ROOT).join("s1b_cooldown"))
}

fn first_corpus_in_dir(dir: &Path) -> Option<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return None;
    };
    let mut cands: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            p.is_file()
                && (name.ends_with("_train.utf8") || name.ends_with("_train.jsonl"))
                && !name.contains("_val.")
        })
        .collect();
    cands.sort();
    cands.into_iter().next()
}

pub fn init_galois03_artifact_layout() -> io::Result<()> {
    let data_root = Path::new(G03_DATA_ROOT);
    for sub in [
        "manifests",
        "eval_locks",
        "s1a_pretrain",
        "s1b_cooldown",
        "s2_sft",
        "s3_dpo_rlvr",
        "zbt_episodes",
    ] {
        fs::create_dir_all(data_root.join(sub))?;
    }
    fs::create_dir_all(G03_RUNS_SUBDIR)?;

    // 1. Pin immutable decontamination & evaluation lock files out of scattered dirs / `/tmp`
    let eval_sources: &[(&str, &str)] = &[
        (
            "data/flagship/galois02_high_density_mix_val.utf8",
            "heldout_hd_mix_val.utf8",
        ),
        (
            "data/flagship/fineweb2_ja_val.utf8",
            "heldout_fineweb2_ja_val.utf8",
        ),
        (
            "data/engram_bench/eval_jcommonsense_qa.jsonl",
            "eval_jcommonsense_qa.jsonl",
        ),
        (
            "data/engram_bench/eval_arc_easy.jsonl",
            "eval_arc_easy.jsonl",
        ),
        (
            "data/engram_bench/eval_arc_challenge.jsonl",
            "eval_arc_challenge.jsonl",
        ),
        (
            "data/engram_bench/eval_commonsense_qa.jsonl",
            "eval_commonsense_qa.jsonl",
        ),
        ("data/engram_bench/eval_sciq.jsonl", "eval_sciq.jsonl"),
    ];

    let lock_dir = data_root.join("eval_locks");
    let mut lock_entries = Vec::new();
    for &(src_rel, dst_name) in eval_sources {
        let src = Path::new(src_rel);
        let dst = lock_dir.join(dst_name);
        if src.exists() && !dst.exists() {
            fs::copy(src, &dst)?;
        }
        if dst.exists() {
            let (bytes, sha256) = compute_file_sha256_hex(&dst)?;
            lock_entries.push(format!(
                "    {{\"file\": \"data/galois_03/eval_locks/{}\", \"bytes\": {}, \"sha256\": \"{}\"}}",
                json_escape(dst_name),
                bytes,
                sha256
            ));
        }
    }

    let lock_index_json = format!(
        "{{\n  \"schema_version\": 1,\n  \"updated_at_unix\": {},\n  \"note\": \"Immutable validation & benchmark locks for Galois-03 decontamination (0 /tmp dependencies)\",\n  \"locks\": [\n{}\n  ]\n}}\n",
        now_unix_secs(),
        lock_entries.join(",\n")
    );
    atomic_write_json(&lock_dir.join("LOCK_INDEX.json"), &lock_index_json)?;

    // 2. Write concise data & checkpoint lifecycle specification README
    let readme = "\
# Galois-03 Structured Dataset & Checkpoint Registry (`data/galois_03/`)

## Directory Contract
- `manifests/`    : Dataset build manifests (`*.manifest.json`, verified via `galois_03_runner artifacts verify`).
- `eval_locks/`   : Immutable SHA-256 locked validation & benchmark files (`LOCK_INDEX.json`). Never use `/tmp/` paths.
- `s1a_pretrain/` : Stage 1A (`seq_bytes = 1024`) high-density base pretraining UTF-8 corpora.
- `s1b_cooldown/` : Stage 1B (`seq_bytes = 2048..4096`) WSD Decay knowledge-lock & open-book reasoning corpora.
- `s2_sft/`       : Stage 2 multi-turn Japanese dialogue & variable-depth `<|think|>` (`ARL`) SFT datasets.
- `s3_dpo_rlvr/`  : Stage 3 zero-closed-LLM preference pairs (DPO) & verifiable reward (RLVR) datasets.
- `zbt_episodes/` : Axis 3 (`pi_prov in {0, 1}`) zero-backprop continual adaptation episodes.

## Checkpoint Isolation & Lineage Sidecars (`checkpoints_galois_03/runs/<preset>/<stage>__<run_id>/`)
- Every checkpoint `<name>.g03.ckpt` is paired with `<name>.g03.ckpt.meta.json` recording `preset`, `stage`, `step`,
  `active_corpus_fingerprint`, `dataset_cursor`, `parent_ckpt_path`, and `git_head`.
- Preset collisions are mechanically blocked (`mini-8m` cannot overwrite a `base-145m` run directory).
- On `--resume`, changing the training corpus automatically resets `dataset_cursor` to `0` and logs parent lineage.
- Rolling `step_XXXXXX.g03.ckpt` snapshots keep the newest `N` (default `3`) locally while preserving
  `best.g03.ckpt`, `cooldown_best.g03.ckpt`, `latest.g03.ckpt`, and `stable_trunk_step_*.g03.ckpt`.

## Cold-Storage Vault Lifecycle (`~/.local/bin/galois-vault`)
- Backup `next/` code: `~/.local/bin/galois-vault push-protect`
- Backup checkpoints : `~/.local/bin/galois-vault push-ckpts --dir checkpoints_galois_03`
- Backup corpora     : `~/.local/bin/galois-vault push-data --dir data/galois_03`
- Safe NVMe eviction : `~/.local/bin/galois-vault evict-old checkpoints_galois_03/runs/<preset>/<run> 2`
";
    fs::write(data_root.join("README.md"), readme.as_bytes())?;

    // 3. Backfill `.meta.json` sidecars for any pre-existing checkpoints in `checkpoints_galois_03/studio_run/`
    let legacy_studio = Path::new("checkpoints_galois_03/studio_run");
    if legacy_studio.exists() {
        for name in ["latest.g03.ckpt", "best.g03.ckpt"] {
            let p = legacy_studio.join(name);
            let sc = sidecar_path_for_ckpt(&p);
            if p.exists() && !sc.exists() {
                if let Ok((m, meta)) = Galois03Model::load_checkpoint_meta(&p) {
                    let bd = m.cfg.breakdown();
                    let lin = G03CkptLineage {
                        preset: meta.preset_name,
                        unique_params: m.exact_unique_params(),
                        effective_params: bd.effective_total_params,
                        stage: "legacy_studio".to_string(),
                        run_id: "studio_run".to_string(),
                        step: meta.step,
                        total_steps: meta.total_steps,
                        active_loops: meta.active_loops,
                        wsd_phase: meta.wsd_phase,
                        train_mode: meta.train_mode,
                        seq_bytes: 1024,
                        batch_size: 12,
                        base_lr: meta.base_lr,
                        best_val_bpb: meta.best_val_bpb,
                        best_biblock_bpb: meta.best_biblock_bpb,
                        total_bytes_seen: meta.total_bytes_seen,
                        active_corpus_path: "legacy_unrecorded".to_string(),
                        active_corpus_bytes: 0,
                        active_corpus_fingerprint: "legacy_unrecorded".to_string(),
                        dataset_cursor: meta.dataset_cursor,
                        val_corpus_path: "legacy_unrecorded".to_string(),
                        val_corpus_fingerprint: "legacy_unrecorded".to_string(),
                        cooldown_corpus_path: None,
                        parent_ckpt_path: None,
                        parent_ckpt_step: None,
                        git_head: current_git_head_short(),
                    };
                    let _ = write_ckpt_lineage_sidecar(&p, &lin);
                }
            }
        }
    }

    Ok(())
}

// =============================================================================
// 4. CLI Dashboard (`galois_03_runner artifacts status|init|verify|inspect`)
// =============================================================================

fn dir_bytes_recursive(path: &Path) -> u64 {
    let Ok(md) = fs::symlink_metadata(path) else {
        return 0;
    };
    if md.file_type().is_symlink() {
        return 0;
    }
    if md.is_file() {
        return md.len();
    }
    let Ok(rd) = fs::read_dir(path) else {
        return 0;
    };
    rd.flatten().map(|e| dir_bytes_recursive(&e.path())).sum()
}

fn collect_ckpt_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_ckpt_files(&p, out);
        } else if p
            .file_name()
            .and_then(|s| s.to_str())
            .map(|n| n.ends_with(".g03.ckpt"))
            .unwrap_or(false)
        {
            out.push(p);
        }
    }
}

pub fn print_artifacts_status() {
    println!(
        "========================================================================================="
    );
    println!("  Galois-03 Artifact, Dataset Provenance & Checkpoint Lineage Status");
    println!(
        "========================================================================================="
    );

    // 1. Structured Data Root
    let data_root = Path::new(G03_DATA_ROOT);
    if !data_root.exists() {
        println!(
            "  [Data] `{}` not initialized yet (run `galois_03_runner artifacts init`).",
            G03_DATA_ROOT
        );
    } else {
        println!("  [1] Structured Data Directory (`{}`):", G03_DATA_ROOT);
        for sub in [
            "eval_locks",
            "manifests",
            "s1a_pretrain",
            "s1b_cooldown",
            "s2_sft",
            "s3_dpo_rlvr",
            "zbt_episodes",
        ] {
            let p = data_root.join(sub);
            let n_files = fs::read_dir(&p)
                .map(|rd| rd.flatten().filter(|e| e.path().is_file()).count())
                .unwrap_or(0);
            let bytes = dir_bytes_recursive(&p);
            println!(
                "      {: <16} | {: >3} files | {: >8.2} MiB",
                sub,
                n_files,
                (bytes as f64) / (1024.0 * 1024.0)
            );
        }
    }

    // 2. Galois-03 Checkpoints & Lineage
    println!("\n  [2] Galois-03 Checkpoints (`{}`):", G03_CKPT_ROOT);
    let mut ckpts = Vec::new();
    collect_ckpt_files(Path::new(G03_CKPT_ROOT), &mut ckpts);
    ckpts.sort();
    if ckpts.is_empty() {
        println!("      (no .g03.ckpt checkpoints found)");
    } else {
        for cp in &ckpts {
            let sz_mib = fs::metadata(cp)
                .map(|m| (m.len() as f64) / (1024.0 * 1024.0))
                .unwrap_or(0.0);
            let hdr = Galois03Model::peek_checkpoint_header(cp)
                .map(|(pr, st)| format!("preset={}, step={}", pr, st))
                .unwrap_or_else(|| "invalid-header".to_string());
            let sc_p = sidecar_path_for_ckpt(cp);
            let sc_info = if let Ok(raw) = fs::read_to_string(&sc_p) {
                let stg = extract_json_str(&raw, "stage").unwrap_or_else(|| "?".to_string());
                let fp = extract_json_str(&raw, "active_corpus_fingerprint")
                    .unwrap_or_else(|| "?".to_string());
                let bpb = extract_json_f64(&raw, "best_val_bpb")
                    .map(|v| format!("{:.4}", v))
                    .unwrap_or_else(|| "-".to_string());
                format!("stage={}, best_val={}, fp={}", stg, bpb, fp)
            } else {
                "NO .meta.json SIDECAR".to_string()
            };
            println!(
                "      {} ({:.1} MiB) | {} | {}",
                cp.display(),
                sz_mib,
                hdr,
                sc_info
            );
        }
    }

    // 3. Workspace Hygiene & Provenance Warnings
    println!("\n  [3] Legacy Workspace Hygiene Audit (Read-Only):");
    let tainted_probe = Path::new("data/raw_01m/ultrachat_ja_test.parquet");
    if tainted_probe.exists() {
        println!(
            "      [WARN: TAINTED LEGACY FILE] `{}` exists in legacy `data/raw_01m/` (excluded from Galois-03).",
            tainted_probe.display()
        );
    }
    let g02_manifest = Path::new("data/flagship/galois02_chinchilla_11g_manifest.json");
    if let Ok(raw) = fs::read_to_string(g02_manifest) {
        if raw.contains("/tmp/") {
            println!(
                "      [WARN: EPHEMERAL LOCK] `{}` referenced `/tmp/`; Galois-03 uses `{}/eval_locks/`.",
                g02_manifest.display(),
                G03_DATA_ROOT
            );
        }
    }
    let g02_ckpt_bytes = dir_bytes_recursive(Path::new("checkpoints_galois_02"));
    if g02_ckpt_bytes > 5 * 1024 * 1024 * 1024 {
        println!(
            "      [INFO: NVMe FOOTPRINT] `checkpoints_galois_02/` occupies {:.2} GiB locally (use `~/.local/bin/galois-vault push-ckpts --dir checkpoints_galois_02` + `evict-old` to archive).",
            (g02_ckpt_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
        );
    }
}

pub fn run_artifacts_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("status");
    match sub {
        "init" => {
            init_galois03_artifact_layout()
                .expect("Failed to initialize Galois-03 artifact layout");
            println!(
                "[Galois-03 Artifacts] Initialized `{}/`, locked immutable eval benchmarks, and backfilled checkpoint sidecars.",
                G03_DATA_ROOT
            );
            print_artifacts_status();
        }
        "status" | "ls" => {
            print_artifacts_status();
        }
        "verify" | "check" => {
            if let Err(e) = run_verify_all_manifests() {
                eprintln!("[Galois-03 Artifacts] Verification error: {}", e);
                std::process::exit(1);
            }
        }
        "inspect" => {
            let Some(target) = args.get(1) else {
                eprintln!("Usage: galois_03_runner artifacts inspect <path/to/ckpt.g03.ckpt>");
                std::process::exit(1);
            };
            if let Err(e) = inspect_checkpoint_cli(Path::new(target)) {
                eprintln!("[Galois-03 Artifacts] Inspect error: {}", e);
                std::process::exit(1);
            }
        }
        _ => {
            println!("Usage: galois_03_runner artifacts <status|init|verify|inspect <ckpt>>");
        }
    }
}
