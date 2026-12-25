//! Rust-native dataset builders, Hugging Face `.safetensors` exporters, and HF Hub upload CLI.
//!
//! - `export` and `data dedup-code` require **zero external crates** (pure Rust `std`).
//! - `upload` and Hugging Face Parquet/HTTPS dataset builders require `--features tools`.

pub mod dedup_code;
pub mod export;
pub mod safetensors;
pub mod text;

#[cfg(feature = "tools")]
pub mod data_engram;
#[cfg(feature = "tools")]
pub mod data_flagship;
#[cfg(feature = "tools")]
pub mod data_g02_mix;
#[cfg(feature = "tools")]
pub mod data_g02_sft;
#[cfg(feature = "tools")]
pub mod hf_upload;
#[cfg(feature = "tools")]
pub mod net;

use std::path::PathBuf;

pub fn run_export_cli(args: &[String]) {
    export::run_export_cli(args);
}

#[cfg(feature = "tools")]
pub fn run_upload_cli(args: &[String]) {
    hf_upload::run_upload_cli(args);
}

#[cfg(not(feature = "tools"))]
pub fn run_upload_cli(_args: &[String]) {
    eprintln!(
        "`galois upload` requires the optional `tools` Cargo feature.\n\
         Rebuild with: cargo build --release --features tools  (or --features cuda,tools)"
    );
    std::process::exit(1);
}

pub fn run_data_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    let res: Result<(), String> = match sub {
        "dedup-code" | "code" => {
            let mut out_dir = PathBuf::from("/tmp/spin_rope_unified");
            let mut cargo_src: Option<PathBuf> = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--out-dir" if i + 1 < rest.len() => {
                        out_dir = PathBuf::from(&rest[i + 1]);
                        i += 2;
                    }
                    "--cargo-src" if i + 1 < rest.len() => {
                        cargo_src = Some(PathBuf::from(&rest[i + 1]));
                        i += 2;
                    }
                    other if !other.starts_with('-') && i == 0 => {
                        out_dir = PathBuf::from(other);
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            dedup_code::build_dedup_code_corpus(&out_dir, cargo_src.as_deref())
        }
        #[cfg(feature = "tools")]
        "flagship" => data_flagship::run_flagship_builder(rest),
        #[cfg(feature = "tools")]
        "g02-mix" | "mix" => data_g02_mix::run_g02_mix_cli(rest),
        #[cfg(feature = "tools")]
        "g02-sft-dpo" | "sft-dpo" => data_g02_sft::run_g02_sft_dpo_cli(rest),
        #[cfg(feature = "tools")]
        "engram-bench" | "engram" => data_engram::run_engram_bench_cli(rest),
        #[cfg(not(feature = "tools"))]
        "flagship" | "g02-mix" | "mix" | "g02-sft-dpo" | "sft-dpo" | "engram-bench" | "engram" => {
            Err(format!(
                "`galois data {}` requires the optional `tools` Cargo feature.\n\
                 Rebuild with: cargo build --release --features tools  (or --features cuda,tools)",
                sub
            ))
        }
        _ => {
            println!(
                r#"Usage: galois data <SUBCOMMAND> [OPTIONS]

Subcommands:
  dedup-code   [--out-dir /tmp/spin_rope_unified] [--cargo-src ~/.cargo/registry/src]
               Build crate-family-disjoint Rust/CUDA code corpus (zero external crates)
  flagship     [--out-dir data/flagship] [--curate-only] [--full-sft-only]          (--features tools)
               Build multilingual EN/JA/Rust/CUDA flagship pretrain & SFT corpora
  g02-mix      [--preset high-density|chinchilla-11g] [--out-dir data/flagship]     (--features tools)
               Build Galois-02 High-Density (1.56 GB) or Chinchilla-11G open UTF-8 mix
  g02-sft-dpo  [--mode magpie|chat] [--out-dir data/flagship]                       (--features tools)
               Build Galois-02 Stage-2 Japanese Chat SFT & Stage-3 DPO JSONL datasets
  engram-bench [--out-dir data/engram_bench] [--cache-dir /tmp/galois_engram_cache] (--features tools)
               Build decontaminated ARC / SciQ / CSQA / JCSQA / Wiki-JA Engram splits"#
            );
            Ok(())
        }
    };
    if let Err(e) = res {
        eprintln!("[data error] {}", e);
        std::process::exit(1);
    }
}
