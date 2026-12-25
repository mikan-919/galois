//! `ARL` (`src/next/arl`) — Adaptive Reasoning Loop (`Write-on-Ready Dual-State + Reducible-Loss Halting`):
//!   - **Working Thought `z^(r)` vs. Committed Readout `y^(r)` (`Write-on-Ready`)**:
//!     Permits non-monotonic latent detours (`z^(r)` free to leave output manifold across `Spin(4) VO-RoPE`
//!     + `2D-Lattice 4-Expert Shared-Bank MoE`) while self-shielding anytime outputs via `c^(r) in [0, 1]`.
//!   - **Uncensored Multi-Horizon Reducible-Loss Router (`\Delta^\star_r = max(0, \ell_r - min_{k>r} \ell_k)`)**:
//!     Routes loop compute to reducible reasoning/code/math hardness rather than irreducible aleatoric entropy,
//!     paired with an auxiliary-loss-free depth occupancy controller (`0%` collapse, `0.00e0` causal leak).
//!   - **Physical Active-Row GPU Compaction**:
//!     Gathers active words onto dense `[N_act, d3]` slabs for `ReLU^2 FFN` (`>61%` of core FLOPs) & `Bridge \psi`.

pub mod ffi;
pub mod model;
pub mod trunk;
pub mod verify;

use self::model::ArlModel;
use self::verify::{
    run_arl_checkpoint_graft_experiment, run_arl_real_corpus_arena, run_arl_verification_suite,
    ArlArenaConfig,
};
use super::galois_02::spec::{
    SPEC_BASE_145M, SPEC_GATE_48M, SPEC_MICRO, SPEC_MINI_8M, SPEC_PRO_385M,
};

pub fn print_help() {
    println!("ARL: Adaptive Reasoning Loop (Write-on-Ready Dual-State z/y + Reducible-Loss Halting + GPU Compaction)");
    println!("Usage:");
    println!("  galois arl verify                         Run mandatory mathematical & causal gates (A0..A2)");
    println!("  galois arl spec                           Print ARL parameter overhead across Galois-02 scale presets");
    println!("  galois arl arena [--preset mini-8m] [...] Run 3-way real-corpus showdown (C0 Fixed-R3 / C1 Uniform-EE / C2 ARL)");
}

pub fn print_arl_specs() {
    println!("=========================================================================================================");
    println!("  ARL: Adaptive Reasoning Loop — Scale Presets & Parameter Overhead vs. Galois-02 v5 Plan-A");
    println!("=========================================================================================================");
    println!(
        "  {: <16} | {: >11} | {: >11} | {: >9} | {: >10} | {: >9}",
        "Preset", "Backbone", "ARL Total", "Overhead", "Bridge r", "d2 / d3"
    );
    for sp in [
        SPEC_MICRO,
        SPEC_MINI_8M,
        SPEC_GATE_48M,
        SPEC_BASE_145M,
        SPEC_PRO_385M,
    ] {
        let m = ArlModel::new(sp, 20261219);
        let bb = m.backbone_unique_params();
        let tot = m.exact_unique_params();
        let ovh = m.trunk.arl_overhead_params();
        let pct = 100.0 * (ovh as f64) / (bb.max(1) as f64);
        println!(
            "  {: <16} | {: >9.3}M | {: >9.3}M | {: >+8.3}% | {: >10} | {:>3} / {:>4}",
            sp.name,
            (bb as f64) / 1e6,
            (tot as f64) / 1e6,
            pct,
            m.trunk.r_bridge,
            sp.d2,
            sp.d3,
        );
    }
    println!("=========================================================================================================");
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("verify");
    match sub {
        "help" | "--help" | "-h" => print_help(),
        "verify" | "--verify" | "test" => run_arl_verification_suite(),
        "spec" | "--spec" | "presets" => print_arl_specs(),
        "arena" | "--arena" | "showdown" => {
            let mut cfg = ArlArenaConfig::default();
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--preset" if i + 1 < args.len() => {
                        cfg.preset = args[i + 1].clone();
                        i += 2;
                    }
                    "--secs" | "--seconds" if i + 1 < args.len() => {
                        cfg.wall_clock_secs = args[i + 1].parse().unwrap_or(cfg.wall_clock_secs);
                        i += 2;
                    }
                    "--steps" if i + 1 < args.len() => {
                        cfg.max_steps = args[i + 1].parse().unwrap_or(cfg.max_steps);
                        i += 2;
                    }
                    "--batch" if i + 1 < args.len() => {
                        cfg.batch_size = args[i + 1].parse().unwrap_or(cfg.batch_size);
                        i += 2;
                    }
                    "--seq-bytes" if i + 1 < args.len() => {
                        cfg.seq_bytes = args[i + 1].parse().unwrap_or(cfg.seq_bytes);
                        i += 2;
                    }
                    "--lr" if i + 1 < args.len() => {
                        cfg.base_lr = args[i + 1].parse().unwrap_or(cfg.base_lr);
                        i += 2;
                    }
                    "--seed" if i + 1 < args.len() => {
                        cfg.seed = args[i + 1].parse().unwrap_or(cfg.seed);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            run_arl_real_corpus_arena(cfg);
        }
        "graft" | "--graft" => {
            let mut ckpt =
                std::path::PathBuf::from("checkpoints_galois_02/studio_run/latest.galois02.ckpt");
            let mut head_steps = 120usize;
            let mut joint_steps = 120usize;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--ckpt" if i + 1 < args.len() => {
                        ckpt = std::path::PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    "--head-steps" if i + 1 < args.len() => {
                        head_steps = args[i + 1].parse().unwrap_or(head_steps);
                        i += 2;
                    }
                    "--joint-steps" if i + 1 < args.len() => {
                        joint_steps = args[i + 1].parse().unwrap_or(joint_steps);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            run_arl_checkpoint_graft_experiment(&ckpt, head_steps, joint_steps);
        }
        "all" => {
            print_arl_specs();
            run_arl_verification_suite();
            run_arl_real_corpus_arena(ArlArenaConfig::default());
        }
        _ => print_help(),
    }
}
