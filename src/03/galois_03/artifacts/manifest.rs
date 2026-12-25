//! Dataset manifest validation (`closed_llm_synthetic_data_pct == 0.0`, no `/tmp/` locks).

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::shared::json::extract_json_u64;
use crate::shared::sha256::compute_corpus_fingerprint;
use crate::v03::galois_03::studio::ipc::{extract_json_f64, extract_json_str};

use super::layout::G03_DATA_ROOT;

pub const TAINTED_DATASET_KEYWORDS: &[&str] = &[
    "ultrachat",
    "openhermes",
    "apollocorpus",
    "apollo_ja",
    "wildchat_gpt4",
    "wildchat-gpt4",
    "evol_codealpaca",
    "evol-codealpaca",
];

pub fn verify_manifest_json_str(manifest_raw: &str, base_dir: &Path) -> Result<String, String> {
    let name = extract_json_str(manifest_raw, "dataset_id")
        .or_else(|| extract_json_str(manifest_raw, "name"))
        .ok_or_else(|| "Missing `dataset_id` (or `name`) field".to_string())?;

    let closed_pct = extract_json_f64(manifest_raw, "closed_llm_synthetic_data_pct")
        .ok_or_else(|| "Missing mandatory `closed_llm_synthetic_data_pct` field".to_string())?;
    if closed_pct.abs() > 1e-9 {
        return Err(format!(
            "`closed_llm_synthetic_data_pct` is {} (must be strictly 0.0)",
            closed_pct
        ));
    }

    let low = manifest_raw.to_ascii_lowercase();
    if low.contains("\"/tmp/") || low.contains("'/tmp/") {
        return Err(
            "Manifest references ephemeral `/tmp/` path; pin validation locks under `data/galois_03/eval_locks/`"
                .to_string(),
        );
    }
    for &kw in TAINTED_DATASET_KEYWORDS {
        if low.contains(kw) {
            return Err(format!(
                "Manifest references closed-LLM tainted source keyword `{}`",
                kw
            ));
        }
    }

    let train_rel = extract_json_str(manifest_raw, "train_file")
        .ok_or_else(|| "Missing `train_file` field".to_string())?;
    let val_rel = extract_json_str(manifest_raw, "val_file")
        .ok_or_else(|| "Missing `val_file` field".to_string())?;

    let resolve = |p: &str| -> PathBuf {
        let pb = PathBuf::from(p);
        if pb.is_absolute() || pb.exists() {
            pb
        } else {
            base_dir.join(pb)
        }
    };

    let train_p = resolve(&train_rel);
    if !train_p.exists() {
        return Err(format!(
            "`train_file` does not exist: {}",
            train_p.display()
        ));
    }
    let val_p = resolve(&val_rel);
    if !val_p.exists() {
        return Err(format!("`val_file` does not exist: {}", val_p.display()));
    }

    let (actual_bytes, actual_fp) = compute_corpus_fingerprint(&train_p)
        .map_err(|e| format!("Failed reading `{}`: {}", train_p.display(), e))?;
    if let Some(exp_u64) = extract_json_u64(manifest_raw, "train_bytes") {
        if exp_u64 != actual_bytes {
            return Err(format!(
                "`train_bytes` mismatch for {}: manifest={} vs actual={}",
                train_p.display(),
                exp_u64,
                actual_bytes
            ));
        }
    }
    if let Some(exp_fp) = extract_json_str(manifest_raw, "train_fingerprint") {
        if exp_fp != actual_fp {
            return Err(format!(
                "`train_fingerprint` mismatch for {}: manifest={} vs actual={}",
                train_p.display(),
                exp_fp,
                actual_fp
            ));
        }
    }

    Ok(format!(
        "{} (train={:.2} MiB, fp={})",
        name,
        (actual_bytes as f64) / (1024.0 * 1024.0),
        actual_fp
    ))
}

pub fn run_verify_all_manifests() -> io::Result<()> {
    let m_dir = Path::new(G03_DATA_ROOT).join("manifests");
    if !m_dir.exists() {
        println!(
            "[Galois-03 Artifacts] `{}` does not exist yet (run `artifacts init`).",
            m_dir.display()
        );
        return Ok(());
    }
    let lock_idx = Path::new(G03_DATA_ROOT)
        .join("eval_locks")
        .join("LOCK_INDEX.json");
    if lock_idx.exists() {
        println!("  [PASS] Eval Lock Index present: {}", lock_idx.display());
    } else {
        println!("  [WARN] Missing `{}`", lock_idx.display());
    }

    let mut count = 0usize;
    let mut failed = 0usize;
    for entry in fs::read_dir(&m_dir)?.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        count += 1;
        let raw = fs::read_to_string(&p)?;
        match verify_manifest_json_str(&raw, Path::new(".")) {
            Ok(summary) => println!("  [PASS] {} -> {}", p.display(), summary),
            Err(err) => {
                eprintln!("  [FAIL] {} -> {}", p.display(), err);
                failed += 1;
            }
        }
    }
    println!(
        "[Galois-03 Artifacts] Verified {} manifest(s) ({} failed).",
        count, failed
    );
    if failed > 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "One or more dataset manifests failed verification",
        ));
    }
    Ok(())
}
