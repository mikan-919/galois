//! `ZBT` (`src/03/zbt`) — Zero-Backprop Titans & Continuum Plasticity Architecture
//! Post-GOPA Continual Test-Time Weight Plasticity Track for Project Galois (`galois-rs`):
//!   - **100% Zero-Backprop Inner & Outer Loops (`M=0, V=0`)**: Single-forward Dual-Nibble local
//!     surprise gate `gamma_{l,i}` (`Eq. 1`) + 5-iteration FP32-diagonal `NS5(beta=3.4445)` (`Eq. 2`)
//!     + 12-Locus Spherical Evolutionary Meta-Tuning (`Eq. 5`, `0` outer-loop BPTT).
//!   - **3-Clock Continuum Memory System & Nullspace Forgetting Protection**:
//!     * `Clock-0 (tau_0 = 1)`: `256D-SRAM` / `MES-KV` activation slots (updated on all tokens),
//!     * `Clock-1 (tau_1 = C)`: L2-resident orthonormal low-rank fast residual `Delta W_l^fast = A_l B_l^T`
//!       with `B_l^T P_l = 0` (`0.0%` core-grammar drift in `span(P_l)`, millisecond `.zbtd` hot-swap),
//!     * `Clock-2 (tau_2 = K_cons)`: Norm-preserving spherical geodesic Sleep merge (`||W_l^base||_F == ||W_l^(0)||_F`).
//!   - **Provenance-Gated Plasticity (`pi_prov in {0, 1}`)**: Zero weight mutation on unverified self-generated
//!     decode bytes (`pi_prov = 0`), with retroactive commit hook for deterministic verifiers (`rustc`).

pub mod arena;
pub mod fast_delta;
pub mod ffi;
pub mod meta_es;
pub mod micro_model;
pub mod prot_subspace;
pub mod provenance;
pub mod sleep_merge;
pub mod stage2_g02;
pub mod verify;

use std::fs;
use std::path::PathBuf;

use self::arena::{run_zbt_pareto_arena, ZbtArenaConfig};
use self::micro_model::{ZbtMicroModel, ZBT_MICRO_R_FAST, ZBT_MICRO_R_PROT};
use self::provenance::{ProvenanceGate, ProvenanceMode, StructuralCodeVerifier};
use self::stage2_g02::compute_stage2_g02_budget;
use self::verify::run_zbt_verification_suite;
use super::galois_02::spec::{
    SPEC_BASE_145M, SPEC_GATE_48M, SPEC_MICRO, SPEC_MINI_8M, SPEC_PRO_385M,
};

pub fn print_help() {
    println!(
        "ZBT: Zero-Backprop Titans & Continuum Plasticity (3-Clock Nullspace-NS5 CMS, M=0, V=0)"
    );
    println!("Usage:");
    println!("  galois zbt verify                              Run all 5 mandatory numerical & causal gates (Z0..Z4)");
    println!("  galois zbt spec                                Print ZBT module & Stage-1 / Stage-2 VRAM budgets");
    println!("  galois zbt arena [--scale micro|100m] [...]    Run Section 6 4-way Pareto showdown (C0/C1/C2/C3)");
    println!("  galois zbt stream --file <path> [--save <p>]   Stream-adapt on external code/doc & hot-swap .zbtd");
}

pub fn print_zbt_spec_table() {
    let micro = ZbtMicroModel::new(20261218, ZBT_MICRO_R_PROT, ZBT_MICRO_R_FAST, 256);
    println!("========================================================================================================================");
    println!("  ZBT: Zero-Backprop Titans & Continuum Plasticity (`M=0, V=0`) — Module & Scale VRAM Budgets (RTX 5060 Ti 16GB)");
    println!("========================================================================================================================");
    println!(
        "  {: <24} | {: >12} | {: >14} | {: <58}",
        "Preset / Module", "Base Params", "Plastic State", "RTX 5060 Ti Budget & Role"
    );
    println!("------------------------------------------------------------------------------------------------------------------------");
    println!(
        "  {: <24} | {: >10.2}M | {: >10.1} KiB | < 1.0s Nullspace Invariance (U_perp P_l = 0) & Norm Lock Audit",
        "ZBT-Micro",
        (micro.base_param_count() as f64) / 1e6,
        (micro.clock1_core_bytes() as f64) / 1024.0
    );
    println!(
        "  {: <24} | {: >10.2}M | {: >10.1} MiB | iso_cfl_100m Stage-1; < 3.35 GiB @ (16, 2048) (1/4.5x vs BPTT)",
        "ZBT-100M (Stage-1)",
        99_837_184.0 / 1e6,
        19.4
    );
    for sp in [SPEC_MINI_8M, SPEC_GATE_48M, SPEC_BASE_145M, SPEC_PRO_385M] {
        let b = compute_stage2_g02_budget(&sp);
        println!(
            "  {: <24} | {: >10.2}M | {: >10.1} MiB | Galois-02 Tier-3 Stage-2 (Eff {:.1}M, r_prot={}, r_fast={})",
            format!("ZBT-G02-{}", sp.name),
            (b.unique_base_params as f64) / 1e6,
            b.total_plastic_mib,
            (b.effective_base_params as f64) / 1e6,
            b.r_prot,
            b.r_fast,
        );
    }
    let _ = SPEC_MICRO;
    println!("------------------------------------------------------------------------------------------------------------------------");
    println!("  zbt/prot_subspace.rs     |   +1.4 MiB   | P_l (r=32)     | Covariance Power-Method + kernels/03/zbt/nullspace_ns5.cuh");
    println!("  zbt/fast_delta.rs        |  +18.0 MiB   | A_l, B_l(r=64) | L2-Resident Clock-1 Orthonormal Delta & ms .zbtd Hot-Swap");
    println!("  zbt/sleep_merge.rs       |     +0 B     | In-Place       | Spherical Geodesic Clock-2 Merge (||W^base||_F == ||W^(0)||_F)");
    println!("  zbt/provenance.rs        |     +0 B     | 1-bit Mask     | pi_prov Gate (External / Self-Gen Freeze / Verifier Commit)");
    println!("========================================================================================================================");
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("verify");
    match sub {
        "help" | "--help" | "-h" => print_help(),
        "verify" | "--verify" | "test" => run_zbt_verification_suite(),
        "spec" | "--spec" | "presets" => print_zbt_spec_table(),
        "arena" | "--arena" | "showdown" => {
            let mut cfg = ZbtArenaConfig::default();
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--scale" if i + 1 < args.len() => {
                        cfg.scale = args[i + 1].clone();
                        i += 2;
                    }
                    "--100m" => {
                        cfg.scale = String::from("100m");
                        i += 1;
                    }
                    "--domain-kb" if i + 1 < args.len() => {
                        let kb: usize = args[i + 1].parse().unwrap_or(64);
                        cfg.domain_bytes = kb * 1024;
                        i += 2;
                    }
                    "--domain-mb" if i + 1 < args.len() => {
                        let mb: f64 = args[i + 1].parse().unwrap_or(2.0);
                        cfg.domain_bytes = (mb * 1024.0 * 1024.0) as usize;
                        i += 2;
                    }
                    "--pretrain-steps" if i + 1 < args.len() => {
                        cfg.pretrain_steps = args[i + 1].parse().unwrap_or(cfg.pretrain_steps);
                        i += 2;
                    }
                    "--ckpt" if i + 1 < args.len() => {
                        cfg.ckpt_100m = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--r-prot" if i + 1 < args.len() => {
                        cfg.r_prot = args[i + 1].parse().unwrap_or(cfg.r_prot);
                        i += 2;
                    }
                    "--meta-gens" if i + 1 < args.len() => {
                        cfg.meta_tune_gens = args[i + 1].parse().unwrap_or(cfg.meta_tune_gens);
                        i += 2;
                    }
                    "--seed" if i + 1 < args.len() => {
                        cfg.seed = args[i + 1].parse().unwrap_or(cfg.seed);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            run_zbt_pareto_arena(cfg);
        }
        "stream" | "adapt" => run_stream_subcmd(&args[1..]),
        _ => print_help(),
    }
}

fn run_stream_subcmd(args: &[String]) {
    let mut file_path = PathBuf::from("src/03/zbt/mod.rs");
    let mut save_snap: Option<PathBuf> = None;
    let mut load_snap: Option<PathBuf> = None;
    let mut verify_commit = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--file" if i + 1 < args.len() => {
                file_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--save" if i + 1 < args.len() => {
                save_snap = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--load" if i + 1 < args.len() => {
                load_snap = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--commit-verified" => {
                verify_commit = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let bytes = fs::read(&file_path).expect("failed to read target --file for ZBT streaming");
    let mut m = ZbtMicroModel::new(20261218, ZBT_MICRO_R_PROT, ZBT_MICRO_R_FAST, 256);
    if let Some(ref lp) = load_snap {
        m.clock1
            .load_snapshot(lp)
            .expect("failed to load .zbtd snapshot");
    }

    let mut pgate = ProvenanceGate::new();
    let mode = if verify_commit {
        if pgate
            .verify_for_commit(&bytes, &StructuralCodeVerifier)
            .is_some()
        {
            ProvenanceMode::CommitVerified
        } else {
            eprintln!("Verifier rejected input; falling back to pi_prov = 0 (read-only weights).");
            ProvenanceMode::GenerateUnverified
        }
    } else {
        ProvenanceMode::ObserveExternal
    };

    let mut pass1_bits = 0.0f64;
    let mut cnt = 0usize;
    for ch in bytes.chunks(128) {
        let mask = pgate.mask_for_chunk(ch.len(), mode);
        let b = m.stream_chunk(ch, Some(&mask), true, true, true);
        for &v in &b {
            pass1_bits += v as f64;
            cnt += 1;
        }
    }
    let pass2_bpb = m.eval_frozen_bpb(&bytes, 128, true);
    if let Some(ref sp) = save_snap {
        m.clock1
            .save_snapshot(sp)
            .expect("failed to save .zbtd snapshot");
    }
    println!(
        "  [ZBT Stream] {} ({} B, mode={:?}) | Online Pass-1 = {:.4} BPB -> Post-Adapt = {:.4} BPB",
        file_path.display(),
        bytes.len(),
        mode,
        pass1_bits / (cnt.max(1) as f64),
        pass2_bpb
    );
}
