//! Local-only Rust dataset builders for `Galois-03` (`s1a_pretrain`, `s1b_cooldown`, `s2_sft`, `s3_dpo`, `s3_rlvr`, `zbt_episodes`).
//!
//! Replaces `scripts/galois_03/{common_g03.py, build_s1a_s1b.py, build_s2_s3_zbt.py}`.

#[cfg(feature = "tools")]
pub mod common;
#[cfg(feature = "tools")]
pub mod stage1a;
#[cfg(feature = "tools")]
pub mod stage1b;
#[cfg(feature = "tools")]
pub mod stage1 {
    pub use super::stage1a::build_stage1a_pretrain;
    pub use super::stage1b::build_stage1b_cooldown;
}
#[cfg(feature = "tools")]
pub mod stage2_3;

#[cfg(feature = "tools")]
pub fn run_build_data_cli(args: &[String]) {
    if let Err(e) = run_build_data_inner(args) {
        eprintln!("[galois 03 build-data error] {}", e);
        std::process::exit(1);
    }
}

#[cfg(feature = "tools")]
fn run_build_data_inner(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match sub {
        "s1" | "stage1" => {
            let mut s1a_bytes: u64 = 17_179_869_184;
            let mut s1b_bytes: u64 = 3_758_096_384;
            let mut only = "all".to_string();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--s1a-bytes" if i + 1 < rest.len() => {
                        s1a_bytes = rest[i + 1].parse().unwrap_or(s1a_bytes);
                        i += 2;
                    }
                    "--s1b-bytes" if i + 1 < rest.len() => {
                        s1b_bytes = rest[i + 1].parse().unwrap_or(s1b_bytes);
                        i += 2;
                    }
                    "--only" if i + 1 < rest.len() => {
                        only = rest[i + 1].clone();
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let _ = std::fs::create_dir_all("/tmp/g03_shard_cache");
            let guard = common::DecontamGuard::load(common::LOCK_INDEX_PATH)?;
            if matches!(only.as_str(), "all" | "s1b") {
                stage1b::build_stage1b_cooldown(&guard, s1b_bytes)?;
            }
            if matches!(only.as_str(), "all" | "s1a") {
                stage1a::build_stage1a_pretrain(&guard, s1a_bytes)?;
            }
            Ok(())
        }
        "s2-s3" | "posttrain" | "zbt" => {
            let guard = common::DecontamGuard::load(common::LOCK_INDEX_PATH)?;
            stage2_3::build_stage2_3_zbt(&guard)
        }
        _ => {
            println!(
                r#"Usage: galois 03 build-data <SUBCOMMAND> [OPTIONS]

Subcommands (--features tools):
  s1     [--only all|s1a|s1b] [--s1a-bytes 17179869184] [--s1b-bytes 3758096384]
         Build Stage-1A (16 GiB) & Stage-1B (3.5 GiB) decontaminated corpora + manifests
  s2-s3  Build Stage-2 SFT, Stage-3 DPO & RLVR, and Axis-3 ZBT episode corpora + manifests"#
            );
            Ok(())
        }
    }
}

#[cfg(not(feature = "tools"))]
pub fn run_build_data_cli(_args: &[String]) {
    eprintln!(
        "`galois 03 build-data` requires the optional `tools` Cargo feature.\n\
         Rebuild with: cargo build --release --features tools  (or --features cuda,tools)"
    );
    std::process::exit(1);
}
