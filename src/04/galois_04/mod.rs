//! Galois-04 (`src/04/galois_04/`, Frozen Generation):
//! 2-Stage Hierarchical ICENet (`ICE 1 -> ICE 2`)
//! × Recurrent 3-Stage Loop Trunk (`[GOPA + O(1) Gated-Delta S] -> [Single-Router MES-MoE] -> [ZBT + ARL]`)
//! × `De-ICE` Vector-Split Pyramid + L2-Resident `T = 2` Micro-Refine.

pub mod blueprint;
pub mod ckpt;
pub mod de_ice;
pub mod distill;
pub mod engine;
pub mod ice;
pub mod posttrain;
pub mod spec;
pub mod train;
pub mod trunk_stage1;
pub mod trunk_stage2;
pub mod trunk_stage3;
pub mod types;

use std::time::Instant;

use engine::{run_all_gates, Galois04Engine};
use spec::{Galois04Config, GATE_MANIFEST};
use types::load_open_utf8_sample;

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn galois_04_cuda_abi_version() -> i32;
}

pub fn cuda_abi_version() -> Option<i32> {
    #[cfg(feature = "cuda")]
    {
        Some(unsafe { galois_04_cuda_abi_version() })
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("spec");
    let rest = &args[1.min(args.len())..];
    match sub {
        "spec" | "config" => run_spec_cli(rest),
        "train" => train::run_train_cli(rest),
        "eval" => train::run_eval_cli(rest),
        "sft" => posttrain::run_sft_cli(rest),
        "distill" | "kd" => distill::run_distill_cli(rest),
        "dpo" => posttrain::run_dpo_cli(rest),
        "chat" => posttrain::run_chat_cli(rest),
        "gates" => print_gates(),
        "verify" | "test-gates" => {
            let preset = parse_flag(rest, "--preset").unwrap_or("base-200m");
            let ok = run_all_gates(preset);
            if !ok {
                std::process::exit(1);
            }
        }
        "train-bench" | "bench" => run_train_bench_cli(rest),
        "help" | "--help" | "-h" => print_help(),
        other => {
            eprintln!("[galois-04] unknown subcommand '{other}'");
            print_help();
        }
    }
}

fn parse_flag<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == key {
            return Some(args[i + 1].as_str());
        }
        i += 1;
    }
    None
}

fn run_spec_cli(args: &[String]) {
    let preset = parse_flag(args, "--preset").unwrap_or("base-200m");
    let as_json = args.iter().any(|a| a == "--json");
    let Some(cfg) = Galois04Config::from_preset(preset) else {
        eprintln!(
            "[galois-04] unknown preset '{preset}' (expected: mini | base-200m | base-145m | gate | base-1b)"
        );
        return;
    };
    cfg.validate_invariants()
        .expect("Galois-04 hard architectural invariant violated");
    let est = cfg.estimate_params_and_vram();
    if as_json {
        println!("{}", cfg.to_summary_json(&est, cuda_abi_version()));
    } else {
        cfg.print_human_summary(&est, cuda_abi_version());
    }
}

fn run_train_bench_cli(args: &[String]) {
    let preset = parse_flag(args, "--preset").unwrap_or("base-200m");
    let steps: usize = parse_flag(args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(15);
    let seq_bytes: usize = parse_flag(args, "--bytes")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048);
    let Some(cfg) = Galois04Config::from_preset(preset) else {
        eprintln!(
            "[galois-04] unknown preset '{preset}' (expected: mini | base-200m | gate | base-1b)"
        );
        return;
    };
    let mut eng = Galois04Engine::new(cfg, 0x2026_0400);
    println!(
        "[galois-04] train-bench preset={} steps={} seq_bytes={} (No-FP8, ARL R>=2, V-Free RC-Muon 8B/p)",
        preset, steps, seq_bytes
    );
    let t0 = Instant::now();
    let mut total_b = 0usize;
    for s in 1..=steps {
        let chunk = load_open_utf8_sample(seq_bytes, (s - 1) * (seq_bytes / 2));
        let m = eng.train_step(&chunk, 8e-3, 1.5e-3, 0.45);
        total_b += m.n_bytes;
        if s == 1 || s % 5 == 0 || s == steps {
            crate::backend::sync();
            let kb_s = (total_b as f64 / 1024.0) / t0.elapsed().as_secs_f64().max(1e-6);
            println!(
                "  step {:>3}/{} | bpb={:.4} (loss={:.4}, sigreg={:.4}) | {}B->{}w->{}p | ARL_avg={:.2} | {:.1} KB/s",
                s,
                steps,
                m.val_bpb_equiv,
                m.total_loss,
                m.sigreg_loss,
                m.n_bytes,
                m.n_words,
                m.n_phrases,
                m.mean_loop_depth,
                kb_s
            );
        }
    }
}

fn print_gates() {
    println!("Galois-04 Verification Gates (G4-0..G4-6):");
    for (id, title, target) in GATE_MANIFEST {
        println!("  - {id:<4} | {title:<48} | {target}");
    }
}

fn print_help() {
    println!("Usage: galois 04 <subcommand> [options]");
    println!("Subcommands:");
    println!(
        "  spec [--preset base-200m|mini|gate|base-1b] [--json]  Print architecture & 8B/p VRAM budget"
    );
    println!(
        "  train [--preset base-200m] [--steps 2000] [--resume <ckpt>]  NVMe streaming WSD pretraining"
    );
    println!(
        "  eval --ckpt <path> [--preset base-200m]               Evaluate heldout val_bpb lock"
    );
    println!(
        "  sft  [--base-ckpt <path>] [--steps 600] [--batch 16]  Stage-2 response-masked Japanese SFT"
    );
    println!(
        "  distill [--base-ckpt <path>] [--train <kd.g04kd>]     Prefix-Trie Byte-Logit KD from Qwen4-35B-A3B"
    );
    println!(
        "  dpo  [--sft-ckpt <path>] [--steps 150] [--beta 0.12]  Stage-3 Step-0-ref length-norm DPO"
    );
    println!(
        "  chat [--ckpt <path>] [--turn \"...\"]                   Multi-turn UTF-8-DFA conversational chat"
    );
    println!(
        "  verify [--preset base-200m|mini|gate]                 Run G4-0..G4-6 GPU verification gates"
    );
    println!(
        "  train-bench [--preset base-200m] [--steps 15]         Run 1-pass open-corpus training benchmark"
    );
    println!("  gates                                                 List G4-0..G4-6 verification gates");
    println!("  help                                                  Show this help");
}
