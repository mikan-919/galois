//! Deterministic Dataset & Checkpoint Lineage Registry for `Galois-03` (`src/03/galois_03/artifacts/`).
//!
//! Eliminates ad-hoc ("vibes-based") dataset and checkpoint handling via four mechanical guards:
//!   1. **Canonical Staged Data Hierarchy (`data/galois_03/`)**:
//!      - `manifests/`     : Strict JSON manifests (`closed_llm_synthetic_data_pct == 0.0`, zero `/tmp/` paths)
//!      - `eval_locks/`    : Immutable SHA-256 locked validation & benchmark files (no ephemeral `/tmp/` leaks)
//!      - `s1a_pretrain/`  : Stage 1A (`1024 B` high-density base pretraining UTF-8)
//!      - `s1b_cooldown/`  : Stage 1B (`2048..4096 B` knowledge-lock & open-book reasoning WSD cooldown UTF-8)
//!      - `s2_sft/`        : Stage 2 (`2048..4096 B` multi-turn dialogue & variable-depth `<|think|>` SFT)
//!      - `s3_dpo_rlvr/`   : Stage 3 (clean preference DPO & verifiable RLVR)
//!      - `zbt_episodes/`  : Axis 3 (`pi_prov in {0, 1}` zero-BP continual adaptation episodes)
//!   2. **Run-Isolated Checkpoint Directories (`checkpoints_galois_03/runs/<preset>/<stage>__<run_id>/`)**:
//!      - Mechanically blocks cross-preset clobbering (`mini-8m` can never overwrite `base-145m`).
//!   3. **Mandatory `.g03.ckpt.meta.json` Lineage Sidecar & `< 1 ms` Multi-Window SHA-256 Corpus Fingerprint**:
//!      - Binds `dataset_cursor` to `active_corpus_fingerprint`; automatically resets cursor to `0` on corpus change.
//!   4. **Rolling `step_XXXXXX.g03.ckpt` Retention + `galois-vault` Cold-Storage Lifecycle**:
//!      - Keeps newest `N` periodic `step_*` checkpoints locally while protecting `best`, `cooldown_best`,
//!        `latest`, `stable_trunk_*`, and `snapshot_*`.

pub mod layout;
pub mod lineage;
pub mod manifest;

pub use crate::shared::sha256::{
    compute_corpus_fingerprint, compute_file_sha256_hex, hex_encode, sha256_hex, Sha256Hasher,
};
pub use layout::{
    current_git_head_short, default_corpus_for_stage, discover_default_cooldown_corpus,
    init_galois03_artifact_layout, now_unix_secs, print_artifacts_status, resolve_isolated_run_dir,
    run_artifacts_cli, sanitize_slug, G03_CKPT_ROOT, G03_DATA_ROOT, G03_RUNS_SUBDIR,
};
pub use lineage::{
    ensure_run_dir_compatible, inspect_checkpoint_cli, prune_rolling_step_checkpoints,
    reconcile_resume_lineage, sidecar_path_for_ckpt, write_ckpt_lineage_sidecar,
    write_run_manifest, G03CkptLineage, ResumeLineageDecision,
};
pub use manifest::{run_verify_all_manifests, verify_manifest_json_str, TAINTED_DATASET_KEYWORDS};

#[cfg(test)]
use std::fs;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn manifest_validator_enforces_provenance_and_no_tmp() {
        let dir = std::env::temp_dir().join(format!("g03_art_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let tr = dir.join("clean_train.utf8");
        let va = dir.join("clean_val.utf8");
        fs::write(&tr, b"hello clean open corpus\n\nworld").unwrap();
        fs::write(&va, b"heldout val").unwrap();
        let (tr_len, tr_fp) = compute_corpus_fingerprint(&tr).unwrap();

        // 1. Reject closed-LLM > 0%
        let bad_closed = "{\"dataset_id\":\"x\",\"closed_llm_synthetic_data_pct\":0.5,\"train_file\":\"clean_train.utf8\",\"val_file\":\"clean_val.utf8\"}";
        assert!(verify_manifest_json_str(bad_closed, &dir).is_err());

        // 2. Reject /tmp/ decontamination leak
        let bad_tmp = "{\"dataset_id\":\"x\",\"closed_llm_synthetic_data_pct\":0.0,\"train_file\":\"clean_train.utf8\",\"val_file\":\"clean_val.utf8\",\"lock\":\"/tmp/code_val.utf8\"}";
        assert!(verify_manifest_json_str(bad_tmp, &dir).is_err());

        // 3. Reject tainted source keyword (`ultrachat`)
        let bad_taint = "{\"dataset_id\":\"x\",\"closed_llm_synthetic_data_pct\":0.0,\"train_file\":\"clean_train.utf8\",\"val_file\":\"clean_val.utf8\",\"notes\":\"seeded with ultrachat\"}";
        assert!(verify_manifest_json_str(bad_taint, &dir).is_err());

        // 4. Accept clean manifest with exact byte & fingerprint verification
        let good = format!(
            "{{\"dataset_id\":\"g03_s1a_v1\",\"closed_llm_synthetic_data_pct\":0.0,\"train_file\":\"clean_train.utf8\",\"train_bytes\":{},\"train_fingerprint\":\"{}\",\"val_file\":\"clean_val.utf8\"}}",
            tr_len, tr_fp
        );
        assert!(verify_manifest_json_str(&good, &dir).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn preset_guard_and_resume_cursor_reconciliation_work() {
        let dir = std::env::temp_dir().join(format!("g03_run_guard_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let c_a = dir.join("stage1a.utf8");
        let c_b = dir.join("stage1b_cooldown.utf8");
        fs::write(&c_a, b"corpus A bytes").unwrap();
        fs::write(&c_b, b"corpus B different bytes").unwrap();
        let (len_a, fp_a) = compute_corpus_fingerprint(&c_a).unwrap();
        let (_, fp_b) = compute_corpus_fingerprint(&c_b).unwrap();

        let lin = G03CkptLineage {
            preset: "base-145m".to_string(),
            unique_params: 150_000_000,
            effective_params: 327_000_000,
            stage: "s1a_pretrain".to_string(),
            run_id: "main".to_string(),
            step: 1200,
            total_steps: 10000,
            active_loops: 3,
            wsd_phase: "stable".to_string(),
            train_mode: "joint".to_string(),
            seq_bytes: 1024,
            batch_size: 8,
            base_lr: 1.2e-3,
            best_val_bpb: 1.18,
            best_biblock_bpb: 1.25,
            total_bytes_seen: 9_830_400,
            active_corpus_path: c_a.display().to_string(),
            active_corpus_bytes: len_a,
            active_corpus_fingerprint: fp_a.clone(),
            dataset_cursor: 777,
            val_corpus_path: "val.utf8".to_string(),
            val_corpus_fingerprint: "mw256:0:0".to_string(),
            cooldown_corpus_path: None,
            parent_ckpt_path: None,
            parent_ckpt_step: None,
            git_head: "test".to_string(),
        };
        write_run_manifest(&dir, &lin).unwrap();

        // Same preset allowed; different preset mechanically rejected!
        assert!(ensure_run_dir_compatible(&dir, "base-145m").is_ok());
        assert!(ensure_run_dir_compatible(&dir, "mini-8m").is_err());

        let ckpt_p = dir.join("latest.g03.ckpt");
        fs::write(&ckpt_p, b"dummy").unwrap();
        write_ckpt_lineage_sidecar(&ckpt_p, &lin).unwrap();

        // Resuming on same corpus keeps cursor; switching corpus resets cursor to 0!
        let same = reconcile_resume_lineage(&ckpt_p, 1200, 777, &c_a, &fp_a);
        assert!(!same.reset_cursor_to_zero);
        let switched = reconcile_resume_lineage(&ckpt_p, 1200, 777, &c_b, &fp_b);
        assert!(switched.reset_cursor_to_zero);

        // Rolling step pruning keeps newest 2 `step_*` and preserves `best`/`latest`/`stable_trunk_*`
        for name in [
            "best.g03.ckpt",
            "cooldown_best.g03.ckpt",
            "stable_trunk_step_001000.g03.ckpt",
            "step_000100.g03.ckpt",
            "step_000200.g03.ckpt",
            "step_000300.g03.ckpt",
            "step_000400.g03.ckpt",
        ] {
            let p = dir.join(name);
            fs::write(&p, b"x").unwrap();
            write_ckpt_lineage_sidecar(&p, &lin).unwrap();
        }
        let pruned = prune_rolling_step_checkpoints(&dir, 2).unwrap();
        assert_eq!(pruned, 2);
        assert!(!dir.join("step_000100.g03.ckpt").exists());
        assert!(!dir.join("step_000200.g03.ckpt").exists());
        assert!(dir.join("step_000300.g03.ckpt").exists());
        assert!(dir.join("step_000400.g03.ckpt").exists());
        assert!(dir.join("best.g03.ckpt").exists());
        assert!(dir.join("cooldown_best.g03.ckpt").exists());
        assert!(dir.join("stable_trunk_step_001000.g03.ckpt").exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
