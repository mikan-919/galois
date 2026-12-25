//! `Galois-03` Unified 3rd-Generation Engine (`src/03/galois_03/mod.rs`).
//!
//! Combines onto the `Galois-02 v5` Plan-A 2-Tier backbone (`1.00 B/step ByteWing` x `~4.18 B/word WordTrunk`):
//!   - **Axis 1 (`GOPA`)**: Multi-Mode `Spin(4)` Gauge Operators (`K_hyp = 4`), Zero-Sync GPU Straight-Through
//!     Hard 1-Hot Mode Commitment, `SIGReg` Epps-Pulley isotropy, and `< 20 us` bit-exact Shared-Bank Undo Rewind.
//!   - **Axis 2 (`Bi-UICE Turbo v0.4`)**: Semi-Causal `O(1)` Inter-Block Shared Bank x Intra-Block (`W_blk = 32` words)
//!     Bidirectional `Spin-VO-RoPE` + `sm_120` 1-Warp Dual Gated Scan + Spin-Shortcut Geodesic Distillation +
//!     Active-Byte Compacted (`n_act_pad`) 100%-Byte Complementary Dual-Masking + 3-Phase UTF-8 Cascade & SUBS Carry-Over.
//!   - **Axis 3 (`ZBT`)**: 100% Zero-Backprop (`M=0, V=0`) 3-Clock Nullspace-NS5 Continuum Weight Plasticity
//!     driven by GOPA's single-forward spherical operator residual & local Nibble-DFA residual in `null(P^T)`
//!     (`0.0%` core-grammar drift, norm-locked spherical geodesic Sleep consolidation, and `pi_prov in {0, 1}` provenance gate).
//!   - **Axis 4 (`ARL`)**: Additive Write-on-Ready Dual-State Bus (`z^(r)` working thought vs `y^(r)` committed readout)
//!     + Uncensored Multi-Horizon Reducible-Loss (`\Delta^\star_r`) Router + Physical Active-Row GPU FFN/Bridge Compaction.
//!   - **Process-Decoupled Web Studio GUI (`studio/`)**: `0 MB` Supervisor VRAM on `:8085`, 1-click `[Pause & Free VRAM]`
//!     atomically saving full `(w, m, v)` + Feistel cursor + WSD + ARL budget state and freeing 100% of GPU VRAM.

pub mod arena;
pub mod artifacts;
pub mod data_builder;
pub mod model;
pub mod parallel_surface;
pub mod profile;
pub mod spec;
pub mod studio;
pub mod train;
pub use train as train_wsd;
pub mod trunk;
pub mod verify;
pub mod zbt_cms;

use std::fs;
use std::path::{Path, PathBuf};

use super::gopa::rewind_plan::OrbitPlanConfig;
use super::zbt::provenance::ProvenanceMode;
use model::Galois03Model;
use spec::{print_galois03_spec_table, Galois03Config};
use studio::supervisor::run_studio_server;
use train::{parse_g03_train_args, run_g03_wsd_training};

fn parse_flag<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == key && i + 1 < args.len() {
            return Some(args[i + 1].as_str());
        }
        if let Some(rest) = args[i].strip_prefix(&format!("{}=", key)) {
            return Some(rest);
        }
        i += 1;
    }
    None
}

pub fn print_help() {
    println!("Galois-03 Unified 4-Axis Engine (`2-Tier Plan-A` x `GOPA` x `Bi-UICE Turbo v0.4` x `ZBT` x `ARL`)");
    println!("Usage:");
    println!("  galois 03 spec");
    println!("  galois 03 verify");
    println!("  galois 03 artifacts [status|init|verify|inspect <ckpt>]");
    println!("  galois 03 build-data <s1|s2-s3> [flags]                 (--features tools)");
    println!("  galois 03 studio [--host 127.0.0.1] [--port 8085] [--studio-dir checkpoints_galois_03/studio_ipc] [--ckpt-dir checkpoints_galois_03]");
    println!("  galois 03 speed [--preset mini-8m|micro|gate-48m]");
    println!("  galois 03 profile [--preset base-145m] [--seq-bytes 1024]");
    println!("  galois 03 arena [--preset micro|mini-8m|gate-48m] [--budget 30]");
    println!("  galois 03 train [--preset base-145m] [--stage s1a_pretrain] [--run-id main] [--steps 2000] [--batch 8] [--micro-batch auto] [--biblock-every 1] [--seq-bytes 1024] [--cooldown-corpus ...] [--cooldown-seq-bytes 2048] [--keep-steps 3] [--hud-port 8086|--no-hud]");
    println!("  galois 03 generate [--preset mini-8m] [--ckpt ...] [--mode causal|biblock] [--tau-arl 0.035] [--prompt \"...\"] [--anchor \"...\"] [--bytes 128]");
    println!("  galois 03 adapt [--preset mini-8m] [--ckpt ...] --file <domain_utf8> [--delta-out /tmp/session.g03zbt]");
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };

    match sub {
        "spec" | "table" => {
            print_galois03_spec_table();
        }
        "verify" | "gates" | "test" => {
            verify::run_all_gates();
        }
        "artifacts" | "ckpts" => {
            artifacts::run_artifacts_cli(rest);
        }
        "build-data" | "build-corpus" => {
            data_builder::run_build_data_cli(rest);
        }
        "data" => {
            if matches!(
                rest.first().map(|s| s.as_str()),
                Some("s1" | "stage1" | "s2-s3" | "posttrain" | "zbt")
            ) {
                data_builder::run_build_data_cli(rest);
            } else {
                artifacts::run_artifacts_cli(rest);
            }
        }
        "studio" | "--studio" | "gui" => {
            let host = parse_flag(rest, "--host").unwrap_or("127.0.0.1");
            let port: u16 = parse_flag(rest, "--port")
                .and_then(|s| s.parse().ok())
                .unwrap_or(8085);
            let studio_dir = parse_flag(rest, "--studio-dir")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("checkpoints_galois_03/studio_ipc"));
            let ckpt_dir = parse_flag(rest, "--ckpt-dir")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("checkpoints_galois_03/studio_run"));
            run_studio_server(host, port, studio_dir, ckpt_dir);
        }
        "speed" | "turbo-speed" => {
            let preset = parse_flag(rest, "--preset").unwrap_or("mini-8m");
            arena::run_turbo_speed_bench(preset);
        }
        "profile" | "prof" => {
            let preset = parse_flag(rest, "--preset").unwrap_or("base-145m");
            let seq_b: usize = parse_flag(rest, "--seq-bytes")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1024);
            profile::run_g03_profile(preset, seq_b);
        }
        "arena" | "bench" => {
            let preset = parse_flag(rest, "--preset").unwrap_or("micro");
            let budget: u64 = parse_flag(rest, "--budget")
                .and_then(|s| s.parse().ok())
                .unwrap_or(24);
            arena::run_four_axis_arena(preset, budget);
        }
        "train" | "worker" => {
            let mut cfg = parse_g03_train_args(rest);
            if sub == "worker" && !cfg.hud_explicit {
                cfg.hud_enabled = false;
            }
            if let Err(e) = run_g03_wsd_training(cfg) {
                eprintln!("[Galois-03] Training error: {}", e);
                std::process::exit(1);
            }
        }
        "generate" | "gen" => {
            let preset = parse_flag(rest, "--preset").unwrap_or("mini-8m");
            let mode = parse_flag(rest, "--mode").unwrap_or("causal");
            let prompt = parse_flag(rest, "--prompt").unwrap_or("日本語の階層型モデルは");
            let anchor = parse_flag(rest, "--anchor");
            let n_bytes: usize = parse_flag(rest, "--bytes")
                .and_then(|s| s.parse().ok())
                .unwrap_or(128);
            let mut model = if let Some(cp) = parse_flag(rest, "--ckpt") {
                let (m, meta) = Galois03Model::load_checkpoint_meta(Path::new(cp))
                    .expect("Failed to load Galois-03 checkpoint");
                println!(
                    "  Loaded checkpoint {} (preset={}, step={}, best_val={:.4} BPB)",
                    cp, meta.preset_name, meta.step, meta.best_val_bpb
                );
                m
            } else {
                Galois03Model::new(Galois03Config::from_preset(preset), 20260303)
            };
            if let Some(dp) = parse_flag(rest, "--delta") {
                model
                    .zbt
                    .load_delta_snapshot(Path::new(dp))
                    .expect("Failed to load .g03zbt delta");
            }

            if mode == "biblock" || anchor.is_some() {
                let n_words = (n_bytes / 4).clamp(4, 32);
                let out = model.generate_biblock_parallel_utf8(
                    prompt.as_bytes(),
                    anchor.map(|a| a.as_bytes()),
                    n_words,
                    None,
                    None,
                    0.7,
                    2026,
                );
                println!(
                    "[Bi-Block Parallel UTF-8 ({:.2} ms, free_words={}, anchor_words={})]:\n{}",
                    out.elapsed_ms,
                    out.free_words.len(),
                    out.n_anchor_words,
                    String::from_utf8_lossy(&out.full_bytes)
                );
            } else {
                let tau_arl: f32 = parse_flag(rest, "--tau-arl")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(model.cfg.arl_tau_infer);
                let plan_cfg = OrbitPlanConfig::default();
                let (out, rewinds, mean_e, avg_loops) = model.generate_causal_orbit_utf8_arl(
                    prompt.as_bytes(),
                    n_bytes,
                    &plan_cfg,
                    tau_arl,
                    0.8,
                    0.92,
                    2026,
                );
                println!(
                    "[Causal Undo-Planned + ARL UTF-8 (rewinds={}, mean_E={:.3}, avg_loops={:.2}, tau={:.3})]:\n{}",
                    rewinds,
                    mean_e,
                    avg_loops,
                    tau_arl,
                    String::from_utf8_lossy(&out)
                );
            }
        }
        "adapt" => {
            let preset = parse_flag(rest, "--preset").unwrap_or("mini-8m");
            let file_path = parse_flag(rest, "--file").expect("--file <utf8_path> required");
            let raw = fs::read(file_path).expect("Failed to read domain file");
            let mut model = if let Some(cp) = parse_flag(rest, "--ckpt") {
                Galois03Model::load_checkpoint_meta(Path::new(cp))
                    .expect("Failed to load Galois-03 checkpoint")
                    .0
            } else {
                Galois03Model::new(Galois03Config::from_preset(preset), 20260303)
            };
            let loops = model.cfg.base.default_loops;
            let slice = &raw[..raw.len().min(4096)];
            let bpb_pre = model.eval_causal_bpb(&[slice], loops);
            let rep = model.observe_stream_zero_bp(
                &[slice],
                loops,
                ProvenanceMode::ObserveExternal,
                true,
            );
            let bpb_post = model.eval_causal_bpb(&[slice], loops);
            println!(
                "  [Zero-BP Live Adaptation] {} -> {:.4} -> {:.4} BPB (Δ={:+.4}, plastic_words={}, ||ΔW·P||={:.2e})",
                file_path,
                bpb_pre,
                bpb_post,
                bpb_post - bpb_pre,
                rep.plastic_words,
                model.zbt.max_protected_leak_frob()
            );
            if let Some(dout) = parse_flag(rest, "--delta-out") {
                model
                    .zbt
                    .save_delta_snapshot(Path::new(dout))
                    .expect("Failed to save .g03zbt snapshot");
                println!("  Saved Clock-1 delta snapshot to {}", dout);
            }
        }
        _ => print_help(),
    }
}
