//! `Bi-UICE` (`src/next/bi_uice`) — Bidirectional Macro-Latent Block Revision Architecture
//! Post-GOPA Research Track extending `Galois-02` (`UICE-Net`) & `GOPA`:
//!   - **Semi-Causal `O(1)` Inter-Block Memory `x` Bidirectional Intra-Block Canvas** (`W_blk = 32` macros `~ 487 B`)
//!   - **`Bi-Sweep Spin-Gauge Refiner`**: Read-Only Past Shared-Bank (`M_{<M_g}`) + Unmasked `Spin-VO-RoPE`
//!     FlashAttention-2 + Dual Forward-Backward `sm_120` Warp-Shuffle Gated Scans (`__shfl_up/down_sync`)
//!   - **Confidence-Damped `Spin(4)` Geodesic Revision & Confidence-Guided Slot Locking**
//!   - **Zero-BPTT Self-Conditioned Clipped Spherical Diffusion** (`(P1)` Subset `50%`, `(P2)` Trailing-Anchor
//!     Backward Force `25%`, `(P3)` Full-Block Scratch `25%`) + Elastic Variable-Length UTF-8 Rendering.

pub mod arena;
pub mod bi_sweep;
pub mod block_sdpa;
pub mod bpe_diff;
pub mod ffi;
pub mod mask_sched;
pub mod model;
pub mod turbo;
pub mod verify;

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use crate::backend;

use self::arena::{
    generate_suffix_type_example, run_bi_uice_4way_arena, run_bi_uice_turbo_arena, BiArenaConfig,
    TYPE_FAMILIES,
};
use self::mask_sched::CorruptionPattern;
use self::model::{step_biuice_rc_muon_adamw, BiUiceHyperParams, BiUiceModel};
use self::turbo::{step_biuice_turbo_rc_muon_adamw, BiUiceTurboHyperParams, BiUiceTurboModel};
use self::verify::{
    exact_biuice_turbo_unique_params_for_spec, exact_biuice_unique_params_for_spec,
    run_bi_uice_verification_suite,
};
use super::galois_02::spec::{
    resolve_preset, SPEC_BASE_145M, SPEC_GATE_48M, SPEC_MICRO, SPEC_MINI_8M, SPEC_PRO_385M,
};
use super::galois_02::train_wsd::{wsd_lr_at_step, RealUtf8Corpus};
use crate::model::Rng;

pub fn print_help() {
    println!("Bi-UICE: Bidirectional Macro-Latent Block Revision & Elastic UTF-8 Architecture");
    println!("Usage:");
    println!("  galois bi_uice verify                         Run all 9 mandatory numerical & causal gates (B0..B4 + T0..T3)");
    println!("  galois bi_uice spec                           Print Bi-UICE & Bi-UICE Turbo scale presets & parameter deltas");
    println!("  galois bi_uice arena [--preset mini-8m]       Run Section 6 4-way falsifiable showdown (C0/C1/C2/C3)");
    println!("  galois bi_uice turbo-arena [--preset mini-8m] Run Bi-UICE Turbo (v0.2) equal-time & free-running throughput showdown");
    println!("  galois bi_uice turbo-demo [--ja-secs 40]      Train & showcase live Bi-UICE Turbo backward code + Japanese diffusion");
    println!("  galois bi_uice turbo-speed [--secs 6]         Benchmark Bi-UICE Turbo v0.4 FP32/BF16 training throughput");
    println!("  galois bi_uice turbo-vs-bpe [--ja-secs 45]    Run Iso-Param & Iso-Time Bi-UICE Turbo v0.4 vs BD3-BPE showdown");
    println!("  galois bi_uice turbo-train [--steps 1200]     Train & save Bi-UICE Turbo checkpoint on real UTF-8 corpus");
    println!("  galois bi_uice turbo-gen [--prompt <s>] [...] Zero-AR parallel elastic UTF-8 generation & sweep trace");
    println!("  galois bi_uice train [options]                Train Bi-UICE v0.1 with Zero-BPTT Self-Conditioned Diffusion + RC-Muon");
    println!("  galois bi_uice generate [--suffix <s>] [...]  Bi-UICE v0.1 block revision & surface AR generation");
}

pub fn print_bi_uice_presets() {
    println!("========================================================================================================================");
    println!("  Bi-UICE: Bidirectional Macro-Latent Block Revision (`W_blk = 32, S_rev = 4, K_hyp = 4`) — Scale Presets");
    println!("========================================================================================================================");
    println!(
        "  {: <16} | {: >10} | {: >11} | {: >9} | {: >12} | {: >9}",
        "Preset", "Galois-02", "Bi-UICE", "Delta", "Eff (S_rev=4)", "d1/d2/d3"
    );
    for sp in [
        SPEC_MICRO,
        SPEC_MINI_8M,
        SPEC_GATE_48M,
        SPEC_BASE_145M,
        SPEC_PRO_385M,
    ] {
        let b = sp.breakdown(sp.default_loops);
        let (g02_u, bi_u, pct) = exact_biuice_unique_params_for_spec(&sp, 4);
        let (_, tb_u, tb_pct) = exact_biuice_turbo_unique_params_for_spec(&sp, 4);
        let bisweep_core =
            sp.n_core * (b.tier3_core_unique / sp.n_core.max(1) + 4 * sp.d3 * sp.d3 + 2 * sp.d3);
        let eff_s4 = bi_u + 3 * bisweep_core;
        println!(
            "  {: <16} | {: >8.2}M | {: >9.2}M ({:>+6.2}%) | Turbo {: >6.2}M ({:>+6.2}%) | {: >10.2}M | {:>3}/{:>3}/{:>4}",
            sp.name,
            (g02_u as f64) / 1e6,
            (bi_u as f64) / 1e6,
            pct,
            (tb_u as f64) / 1e6,
            tb_pct,
            (eff_s4 as f64) / 1e6,
            sp.d1,
            sp.d2,
            sp.d3
        );
    }
    println!("========================================================================================================================");
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("verify");
    match sub {
        "help" | "--help" | "-h" => print_help(),
        "verify" | "--verify" | "test" => run_bi_uice_verification_suite(),
        "spec" | "--spec" | "presets" => print_bi_uice_presets(),
        "arena" | "--arena" | "showdown" | "turbo-arena" | "turbo" => {
            let is_turbo = matches!(sub, "turbo-arena" | "turbo");
            let mut cfg = BiArenaConfig::default();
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
            if is_turbo {
                run_bi_uice_turbo_arena(cfg);
            } else {
                run_bi_uice_4way_arena(cfg);
            }
        }
        "train" => run_biuice_train_subcmd(&args[1..]),
        "generate" | "gen" | "revise" => run_biuice_generate_subcmd(&args[1..]),
        "turbo-train" => run_biuice_turbo_train_subcmd(&args[1..]),
        "turbo-gen" | "turbo-generate" => run_biuice_turbo_gen_subcmd(&args[1..]),
        "turbo-demo" | "demo" => run_biuice_turbo_demo_subcmd(&args[1..]),
        "turbo-speed" | "speed" => run_biuice_turbo_speed_subcmd(&args[1..]),
        "turbo-vs-bpe" | "bpe-arena" | "vs-bpe" => bpe_diff::run_turbo_vs_bpe_showdown(&args[1..]),
        _ => print_help(),
    }
}

fn run_biuice_train_subcmd(args: &[String]) {
    let mut preset = String::from("mini-8m");
    let mut train_corpus = PathBuf::from("data/flagship/fineweb2_ja_train.utf8");
    let mut val_corpus = PathBuf::from("data/flagship/fineweb2_ja_val.utf8");
    let mut ckpt_dir = PathBuf::from("checkpoints_bi_uice/default");
    let mut batch_size = 4usize;
    let mut seq_bytes = 512usize;
    let mut total_steps = 1000usize;
    let mut warmup_steps = 40usize;
    let decay_steps = 200usize;
    let mut base_lr = 1.5e-3f32;
    let wd = 0.05f32;
    let clip = 1.0f32;
    let mut w_blk = 32usize;
    let mut eval_every = 25usize;
    let mut seed = 20261218u64;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--train-corpus" if i + 1 < args.len() => {
                train_corpus = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--val-corpus" if i + 1 < args.len() => {
                val_corpus = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--ckpt-dir" if i + 1 < args.len() => {
                ckpt_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().unwrap_or(batch_size);
                i += 2;
            }
            "--seq-bytes" if i + 1 < args.len() => {
                seq_bytes = args[i + 1].parse().unwrap_or(seq_bytes);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                total_steps = args[i + 1].parse().unwrap_or(total_steps);
                i += 2;
            }
            "--w-blk" if i + 1 < args.len() => {
                w_blk = args[i + 1].parse().unwrap_or(w_blk).clamp(4, 64);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                base_lr = args[i + 1].parse().unwrap_or(base_lr);
                i += 2;
            }
            "--eval-every" if i + 1 < args.len() => {
                eval_every = args[i + 1].parse().unwrap_or(eval_every);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(seed);
                i += 2;
            }
            _ => i += 1,
        }
    }

    backend::set_tf32(true);
    let _ = fs::create_dir_all(&ckpt_dir);
    let train_data = RealUtf8Corpus::load(&train_corpus, None)
        .expect("Failed to load real UTF-8 training corpus");
    let val_data = RealUtf8Corpus::load(&val_corpus, Some(2 * 1024 * 1024))
        .expect("Failed to load real UTF-8 validation corpus");

    let spec = resolve_preset(&preset);
    let mut hp = BiUiceHyperParams::default();
    hp.w_blk = w_blk;
    let mut model = BiUiceModel::new(spec, hp, seed);

    println!(
        "[Bi-UICE] Preset `{}` | Unique={:.2}M | W_blk={} | K_hyp={} | Train={} ({:.1} MB)",
        spec.name,
        (model.exact_unique_params() as f64) / 1e6,
        hp.w_blk,
        hp.k_hyp,
        train_data.path.display(),
        (train_data.bytes.len() as f64) / (1024.0 * 1024.0),
    );

    let decay_start = total_steps.saturating_sub(decay_steps);
    warmup_steps = warmup_steps.min(total_steps / 4).max(1);
    let mut cursor = 0u64;

    for step in 1..=total_steps {
        let (lr, phase) =
            wsd_lr_at_step(step, total_steps, warmup_steps, decay_start, base_lr, None);
        let t0 = Instant::now();
        let batch = train_data.next_batch(&mut cursor, batch_size, seq_bytes);

        model.zero_grad();
        let collect = step == 1 || step % eval_every.max(1) == 0 || step == total_steps;
        let st = model.run_batch(&batch, seed.wrapping_add(step as u64), true, true, collect);
        let _gn = step_biuice_rc_muon_adamw(&mut model, step, lr, wd, clip);
        backend::sync();
        let kb_s =
            ((batch_size * seq_bytes) as f64 / 1024.0) / t0.elapsed().as_secs_f64().max(1e-6);

        if collect {
            let mut vc = 0u64;
            let vbatch = val_data.next_batch(&mut vc, batch_size.min(4), seq_bytes);
            let vst = model.run_batch(&vbatch, 42, false, false, true);
            let rh = vst.rep_health.unwrap_or_default();
            println!(
                "  [step {:>5}/{}] {:<6} lr={:.2e} | bpb={:.4} val_bpb={:.4} | L_op={:.3} L_conf={:.3} SIG={:.4} | conf(c/a)={:.2}/{:.2} | EffRank={:.1} | {:.1} KB/s",
                step,
                total_steps,
                phase,
                lr,
                st.bpb,
                vst.bpb,
                st.l_op_rev,
                st.l_conf,
                st.l_sigreg,
                st.mean_conf_corrupt,
                st.mean_conf_anchor,
                rh.effective_rank,
                kb_s,
            );
        }
    }

    let ckpt_path = ckpt_dir.join("latest.biuice.ckpt");
    model
        .save_checkpoint(&ckpt_path, total_steps)
        .expect("Failed to save Bi-UICE checkpoint");
    println!("[Bi-UICE] Saved checkpoint -> {}", ckpt_path.display());
}

fn run_biuice_generate_subcmd(args: &[String]) {
    let mut ckpt_opt: Option<PathBuf> = None;
    let mut preset = String::from("mini-8m");
    let mut prompt = String::from("fn compute() {\n");
    let mut suffix_opt: Option<String> = None;
    let mut n_clauses = 6usize;
    let mut s_rev = 4usize;
    let mut temp = 0.7f32;
    let mut top_p = 0.92f32;
    let mut seed = 20261218u64;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" if i + 1 < args.len() => {
                ckpt_opt = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--prompt" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--suffix" | "--anchor" if i + 1 < args.len() => {
                suffix_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--clauses" if i + 1 < args.len() => {
                n_clauses = args[i + 1].parse().unwrap_or(n_clauses).clamp(1, 32);
                i += 2;
            }
            "--sweeps" | "--s-rev" if i + 1 < args.len() => {
                s_rev = args[i + 1].parse().unwrap_or(s_rev).clamp(1, 12);
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(temp);
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                top_p = args[i + 1].parse().unwrap_or(top_p);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(seed);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let auto_ckpt = PathBuf::from("checkpoints_bi_uice/arena_c3.biuice.ckpt");
    let chosen_ckpt = ckpt_opt.or_else(|| {
        if auto_ckpt.exists() {
            Some(auto_ckpt)
        } else {
            None
        }
    });

    let (model, ckpt_label) = if let Some(ref cp) = chosen_ckpt {
        let (m, st) = BiUiceModel::load_checkpoint(cp).expect("Failed to load Bi-UICE checkpoint");
        (m, format!("{} (step {})", cp.display(), st))
    } else {
        let sp = resolve_preset(&preset);
        (
            BiUiceModel::new(sp, BiUiceHyperParams::default(), seed),
            format!("untrained-init `{}`", preset),
        )
    };

    let anchors: Vec<&[u8]> = if let Some(ref s) = suffix_opt {
        vec![s.as_bytes()]
    } else {
        Vec::new()
    };
    let (out, clause_lens, sweeps_used) = model.generate_block_bidirectional_utf8(
        prompt.as_bytes(),
        &anchors,
        n_clauses,
        s_rev,
        temp,
        top_p,
        seed,
    );
    println!(
        "[Bi-UICE Bidirectional Block Gen: Sweeps={}/{} | ClauseByteLens={:?} | Source={}]",
        sweeps_used, s_rev, clause_lens, ckpt_label
    );
    let raw_str = String::from_utf8_lossy(&out);
    let mut safe_str = String::with_capacity(raw_str.len());
    for ch in raw_str.chars() {
        if ch == '\n' || ch == '\t' || !ch.is_control() {
            safe_str.push(ch);
        } else {
            use std::fmt::Write as _;
            let _ = write!(&mut safe_str, "\\x{:02x}", ch as u32);
        }
    }
    println!("{}", safe_str);
}

fn sanitize_utf8_display(bytes: &[u8]) -> String {
    let raw = String::from_utf8_lossy(bytes);
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch == '\n' || ch == '\t' || !ch.is_control() {
            out.push(ch);
        } else {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "\\x{:02x}", ch as u32);
        }
    }
    out
}

fn format_clause_ribbon(clauses: &[String], lens: &[usize]) -> String {
    let mut out = String::new();
    for (c, &l) in clauses.iter().zip(lens.iter()) {
        let vis = c.replace('\n', "\\n").replace('\t', "\\t");
        let clean = sanitize_utf8_display(vis.as_bytes());
        out.push_str(&format!("⟦{} ({}B)⟧ ", clean, l));
    }
    out
}

fn run_biuice_turbo_train_subcmd(args: &[String]) {
    let mut preset = String::from("mini-8m");
    let mut train_corpus = PathBuf::from("data/flagship/fineweb2_ja_train.utf8");
    let mut val_corpus = PathBuf::from("data/flagship/fineweb2_ja_val.utf8");
    let mut ckpt_path = PathBuf::from("checkpoints_bi_uice/turbo_latest.biuicet.ckpt");
    let mut batch_size = 6usize;
    let mut seq_bytes = 480usize;
    let mut total_steps = 1200usize;
    let mut base_lr = 2.0e-3f32;
    let mut eval_every = 100usize;
    let mut seed = 20261219u64;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--train-corpus" if i + 1 < args.len() => {
                train_corpus = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--val-corpus" if i + 1 < args.len() => {
                val_corpus = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--ckpt" if i + 1 < args.len() => {
                ckpt_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().unwrap_or(batch_size);
                i += 2;
            }
            "--seq-bytes" if i + 1 < args.len() => {
                seq_bytes = args[i + 1].parse().unwrap_or(seq_bytes);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                total_steps = args[i + 1].parse().unwrap_or(total_steps);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                base_lr = args[i + 1].parse().unwrap_or(base_lr);
                i += 2;
            }
            "--eval-every" if i + 1 < args.len() => {
                eval_every = args[i + 1].parse().unwrap_or(eval_every);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(seed);
                i += 2;
            }
            _ => i += 1,
        }
    }

    backend::set_tf32(true);
    let train_data = RealUtf8Corpus::load(&train_corpus, Some(32 * 1024 * 1024))
        .expect("Failed to load training UTF-8 corpus");
    let val_data = RealUtf8Corpus::load(&val_corpus, Some(2 * 1024 * 1024))
        .expect("Failed to load validation UTF-8 corpus");

    let spec = resolve_preset(&preset);
    let mut model = BiUiceTurboModel::new(spec, BiUiceTurboHyperParams::default(), seed);
    println!(
        "[Bi-UICE Turbo] Preset `{}` | Unique={:.2}M | Steps={} | Batch={}x{}B",
        spec.name,
        (model.exact_unique_params() as f64) / 1e6,
        total_steps,
        batch_size,
        seq_bytes
    );

    let warmup = (total_steps / 20).clamp(15, 80);
    let decay_start = (total_steps * 62) / 100;
    let mut cursor = 0u64;
    let mut val_cur = 0u64;
    let v_owned: Vec<Vec<u8>> = val_data
        .next_batch(&mut val_cur, 6, seq_bytes)
        .into_iter()
        .map(|s| s.to_vec())
        .collect();
    let v_refs: Vec<&[u8]> = v_owned.iter().map(|v| v.as_slice()).collect();

    let t_start = Instant::now();
    for step in 1..=total_steps {
        let (lr, phase) = wsd_lr_at_step(step, total_steps, warmup, decay_start, base_lr, None);
        let batch = train_data.next_batch(&mut cursor, batch_size, seq_bytes);
        model.zero_grad();
        let st = model.run_batch_turbo(
            &batch,
            seed.wrapping_add(step as u64),
            true,
            true,
            false,
            None,
            None,
            None,
            None,
        );
        let _ = step_biuice_turbo_rc_muon_adamw(&mut model, step, lr, 0.04, 1.0);
        if step == 1 || step % eval_every.max(1) == 0 || step == total_steps {
            backend::sync();
            let (nelbo, flash1) = model.eval_variational_bpb(&v_refs, 2, false);
            println!(
                "  [step {:>5}/{}] {:<6} lr={:.2e} | train_bpb~={:.4} | val NELBO={:.4} (1+1={:.4}) | L_op={:.3} L_sc={:.4} | {:.1}s",
                step,
                total_steps,
                phase,
                lr,
                st.approx_bpb,
                nelbo,
                flash1,
                st.l_op_rev,
                st.l_shortcut,
                t_start.elapsed().as_secs_f64()
            );
        }
    }
    model
        .save_checkpoint(&ckpt_path, total_steps)
        .expect("Failed to save Bi-UICE Turbo checkpoint");
    println!(
        "[Bi-UICE Turbo] Saved checkpoint -> {}",
        ckpt_path.display()
    );
}

fn run_biuice_turbo_gen_subcmd(args: &[String]) {
    let mut ckpt_opt: Option<PathBuf> = None;
    let mut preset = String::from("mini-8m");
    let mut prompt = String::from("日本の科学技術と研究開発において、");
    let mut suffix_opt: Option<String> = None;
    let mut n_clauses = 14usize;
    let mut n_blocks = 1usize;
    let mut s_rev = 2usize;
    let mut s_surf = 3usize;
    let mut mode = String::from("quality");
    let mut temp = 0.55f32;
    let mut seed = 20261219u64;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" if i + 1 < args.len() => {
                ckpt_opt = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--prompt" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--suffix" | "--anchor" if i + 1 < args.len() => {
                suffix_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--clauses" if i + 1 < args.len() => {
                n_clauses = args[i + 1].parse().unwrap_or(n_clauses).clamp(1, 32);
                i += 2;
            }
            "--blocks" if i + 1 < args.len() => {
                n_blocks = args[i + 1].parse().unwrap_or(n_blocks).clamp(1, 32);
                i += 2;
            }
            "--s-rev" | "--sweeps" if i + 1 < args.len() => {
                s_rev = args[i + 1].parse().unwrap_or(s_rev).clamp(1, 8);
                i += 2;
            }
            "--s-surf" if i + 1 < args.len() => {
                s_surf = args[i + 1].parse().unwrap_or(s_surf).clamp(1, 6);
                i += 2;
            }
            "--mode" if i + 1 < args.len() => {
                mode = args[i + 1].clone();
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(temp);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(seed);
                i += 2;
            }
            _ => i += 1,
        }
    }

    backend::set_tf32(true);
    let candidates = [
        PathBuf::from("checkpoints_bi_uice/turbo_ja.biuicet.ckpt"),
        PathBuf::from("checkpoints_bi_uice/turbo_latest.biuicet.ckpt"),
    ];
    let chosen = ckpt_opt.or_else(|| candidates.into_iter().find(|p| p.exists()));
    let (model, src_label) = if let Some(ref cp) = chosen {
        let (m, st) =
            BiUiceTurboModel::load_checkpoint(cp).expect("Failed to load Bi-UICE Turbo checkpoint");
        (m, format!("{} (step {})", cp.display(), st))
    } else {
        let sp = resolve_preset(&preset);
        (
            BiUiceTurboModel::new(sp, BiUiceTurboHyperParams::default(), seed),
            format!("untrained `{}`", preset),
        )
    };

    let anchors: Vec<&[u8]> = if let Some(ref s) = suffix_opt {
        vec![s.as_bytes()]
    } else {
        Vec::new()
    };

    if mode == "sweep-trace" || mode == "trace" {
        println!(
            "[Bi-UICE Turbo Sweep Trace | Source={} | Prompt={:?} | Suffix={:?}]",
            src_label, prompt, suffix_opt
        );
        for &(sr, ss, tag) in &[
            (1usize, 1usize, "S1 [1+1 Flash Shortcut]"),
            (2usize, 3usize, "S2 [2+3 Geodesic Quality]"),
            (4usize, 4usize, "S4 [4+4 Deep Revision]"),
        ] {
            let det = model.generate_parallel_block_detailed(
                prompt.as_bytes(),
                &anchors,
                n_clauses,
                sr,
                ss,
                temp,
                seed,
            );
            let gen_b: usize = det.free_byte_lens.iter().sum();
            let kbs = (gen_b as f64 / 1024.0) / (det.elapsed_ms / 1000.0).max(1e-6);
            println!(
                "  {} ({:.2} ms, {:.1} KB/s, lens={:?}):",
                tag, det.elapsed_ms, kbs, det.free_byte_lens
            );
            println!(
                "    Clauses : {}",
                format_clause_ribbon(&det.free_clauses, &det.free_byte_lens)
            );
            println!("    FullText: {}", sanitize_utf8_display(&det.full_bytes));
        }
        return;
    }

    if n_blocks > 1 && anchors.is_empty() {
        backend::sync();
        let t0 = Instant::now();
        let out = if mode == "wavefront" || mode == "wavefront3" {
            model.generate_wavefront_pipeline_utf8(
                prompt.as_bytes(),
                n_blocks,
                s_rev.max(3),
                s_surf,
                temp,
                seed,
            )
        } else {
            let (sr, ss) = if mode == "flash11" {
                (1, 1)
            } else {
                (s_rev, s_surf)
            };
            model
                .generate_multiblock_batched_utf8(
                    &[prompt.as_bytes()],
                    n_blocks,
                    sr,
                    ss,
                    temp,
                    seed,
                )
                .into_iter()
                .next()
                .unwrap()
        };
        backend::sync();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gen_b = out.len().saturating_sub(prompt.len());
        let kbs = (gen_b as f64 / 1024.0) / (ms / 1000.0).max(1e-6);
        println!(
            "[Bi-UICE Turbo Multi-Block Gen | Blocks={} ({} clauses) | Mode={} | {:.2} ms | {} B ({:.1} KB/s) | Source={}]",
            n_blocks,
            n_blocks * model.hp.w_blk,
            mode,
            ms,
            gen_b,
            kbs,
            src_label
        );
        println!("{}", sanitize_utf8_display(&out));
    } else {
        let (sr, ss) = match mode.as_str() {
            "flash11" => (1, 1),
            "deep44" => (4, 4),
            _ => (s_rev, s_surf),
        };
        let det = model.generate_parallel_block_detailed(
            prompt.as_bytes(),
            &anchors,
            n_clauses,
            sr,
            ss,
            temp,
            seed,
        );
        let gen_b: usize = det.free_byte_lens.iter().sum();
        let kbs = (gen_b as f64 / 1024.0) / (det.elapsed_ms / 1000.0).max(1e-6);
        println!(
            "[Bi-UICE Turbo Parallel Block Gen | S_rev={}, S_surf={} | {:.2} ms | {} B ({:.1} KB/s) | Lens={:?} | Source={}]",
            sr, ss, det.elapsed_ms, gen_b, kbs, det.free_byte_lens, src_label
        );
        println!(
            "Clauses : {}",
            format_clause_ribbon(&det.free_clauses, &det.free_byte_lens)
        );
        println!("FullText:\n{}", sanitize_utf8_display(&det.full_bytes));
    }
}

fn run_biuice_turbo_demo_subcmd(args: &[String]) {
    let mut preset = String::from("mini-8m");
    let mut rev_secs = 24.0f64;
    let mut ja_secs = 65.0f64;
    let mut corpus_kb = 2048usize;
    let mut batch_size = 16usize;
    let mut seq_bytes = 1024usize;
    let base_lr = 2.4e-3f32;
    let mut no_train = false;
    let mut seed = 20261219u64;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--rev-secs" if i + 1 < args.len() => {
                rev_secs = args[i + 1].parse().unwrap_or(rev_secs);
                i += 2;
            }
            "--ja-secs" | "--secs" if i + 1 < args.len() => {
                ja_secs = args[i + 1].parse().unwrap_or(ja_secs);
                i += 2;
            }
            "--corpus-kb" if i + 1 < args.len() => {
                corpus_kb = args[i + 1].parse().unwrap_or(corpus_kb).max(16);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().unwrap_or(batch_size).max(1);
                i += 2;
            }
            "--seq-bytes" if i + 1 < args.len() => {
                seq_bytes = args[i + 1].parse().unwrap_or(seq_bytes).max(128);
                i += 2;
            }
            "--no-train" => {
                no_train = true;
                i += 1;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(seed);
                i += 2;
            }
            _ => i += 1,
        }
    }

    backend::set_tf32(true);
    let spec = resolve_preset(&preset);
    let _ = fs::create_dir_all("checkpoints_bi_uice");
    let rev_ckpt = PathBuf::from("checkpoints_bi_uice/turbo_rust_rev.biuicet.ckpt");
    let ja_ckpt = PathBuf::from("checkpoints_bi_uice/turbo_ja.biuicet.ckpt");

    println!("====================================================================================================================");
    println!(
        "  [Bi-UICE Turbo (v0.2) Live Generation Showcase — Preset `{}` ({:.2}M params)]",
        spec.name,
        (exact_biuice_turbo_unique_params_for_spec(&spec, 4).1 as f64) / 1e6
    );
    println!("====================================================================================================================");

    // -------------------------------------------------------------------------
    // PART 1: Future -> Past Suffix-Anchored Rust Synthesis (`0` Teacher Forcing!)
    // -------------------------------------------------------------------------
    let rev_model = if no_train && rev_ckpt.exists() {
        BiUiceTurboModel::load_checkpoint(&rev_ckpt).unwrap().0
    } else {
        let mut hp_r = BiUiceTurboHyperParams::default();
        hp_r.k_hyp = 6;
        hp_r.lambda_sig = 0.01;
        let mut m = BiUiceTurboModel::new(spec, hp_r, seed);
        let mut rng = Rng::new(seed + 77);
        let mut st = 0usize;
        let t0 = Instant::now();
        while t0.elapsed().as_secs_f64() < rev_secs {
            st += 1;
            let prog = (t0.elapsed().as_secs_f64() / rev_secs.max(0.1)).clamp(0.0, 1.0) as f32;
            let lr = if prog < 0.08 {
                base_lr * (prog / 0.08).max(0.05)
            } else if prog < 0.55 {
                base_lr
            } else {
                let dp = ((prog - 0.55) / 0.45).clamp(0.0, 1.0);
                base_lr * (0.03 + 0.97 * 0.5 * (1.0 + (std::f32::consts::PI * dp).cos()))
            };
            let b_own: Vec<Vec<u8>> = (0..8)
                .map(|_| generate_suffix_type_example(&mut rng).full_bytes)
                .collect();
            let br: Vec<&[u8]> = b_own.iter().map(|v| v.as_slice()).collect();
            m.zero_grad();
            let pat = if st % 2 == 0 {
                Some(CorruptionPattern::P2TrailingAnchorBackward)
            } else {
                None
            };
            let _ = m.run_batch_turbo(
                &br,
                seed + st as u64,
                true,
                true,
                false,
                None,
                None,
                pat,
                None,
            );
            let _ = step_biuice_turbo_rc_muon_adamw(&mut m, st, lr, 0.02, 1.0);
        }
        backend::sync();
        let _ = m.save_checkpoint(&rev_ckpt, st);
        println!(
            "  [Part 1 Trained] {} steps in {:.1}s -> saved `{}`",
            st,
            t0.elapsed().as_secs_f64(),
            rev_ckpt.display()
        );
        m
    };

    println!("\n  [Showcase 1: Trailing-Anchor Swap (SAME Prompt `fn task_42() {{ let buffer_entry`, ONLY Last Line Changed!)]");
    let fixed_prompt = b"fn task_42() {\nlet buffer_entry";
    let _ = rev_model.generate_parallel_block_detailed(
        fixed_prompt,
        &[b"return out as u32;\n"],
        15,
        3,
        6,
        0.0,
        777,
    );
    for &(ty_name, _, suffix_str) in &TYPE_FAMILIES {
        let det = rev_model.generate_parallel_block_detailed(
            fixed_prompt,
            &[suffix_str.as_bytes()],
            15,
            3,
            6,
            0.0,
            777,
        );
        let gen_b: usize = det.free_byte_lens.iter().sum();
        println!(
            "  --- Trailing Anchor = {:?} (expected leading type `{}`) | {:.2} ms | {} B | ClauseLens={:?} ---",
            suffix_str.trim(),
            ty_name,
            det.elapsed_ms,
            gen_b,
            det.free_byte_lens
        );
        println!(
            "    Clauses : {}",
            format_clause_ribbon(&det.free_clauses, &det.free_byte_lens)
        );
        for line in sanitize_utf8_display(&det.full_bytes).lines() {
            println!("    | {}", line);
        }
    }

    // -------------------------------------------------------------------------
    // PART 2: Real Japanese (`fineweb2_ja`) Parallel Block & Multi-Block Diffusion
    // -------------------------------------------------------------------------
    let scan_cap = (corpus_kb * 1024 * 4).max(4 * 1024 * 1024);
    let raw_ja_scan = RealUtf8Corpus::load(
        &PathBuf::from("data/flagship/fineweb2_ja_train.utf8"),
        Some(scan_cap),
    )
    .expect("Failed to load fineweb2_ja_train.utf8");
    let win_len = (corpus_kb * 1024).min(raw_ja_scan.bytes.len()).max(4096);
    let mut best_off = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_ja_pct = 0.0f64;
    let stride = 16 * 1024usize;
    let mut cand_off = 0usize;
    while cand_off + win_len <= raw_ja_scan.bytes.len() {
        let mut s = cand_off;
        while s < cand_off + 256
            && s + win_len <= raw_ja_scan.bytes.len()
            && (raw_ja_scan.bytes[s] & 0xC0) == 0x80
        {
            s += 1;
        }
        let mut e = (s + win_len).min(raw_ja_scan.bytes.len());
        while e > s + 1 && e < raw_ja_scan.bytes.len() && (raw_ja_scan.bytes[e] & 0xC0) == 0x80 {
            e -= 1;
        }
        let sub = &raw_ja_scan.bytes[s..e];
        let mut ja_leads = 0usize;
        let mut ascii_alpha = 0usize;
        for &b in sub {
            if (0xE3..=0xE9).contains(&b) {
                ja_leads += 1;
            } else if b.is_ascii_alphabetic() {
                ascii_alpha += 1;
            }
        }
        let ja_pct = (ja_leads * 3) as f64 / (sub.len().max(1) as f64);
        let alpha_pct = ascii_alpha as f64 / (sub.len().max(1) as f64);
        let sc = ja_pct - 2.5 * alpha_pct;
        if sc > best_score && std::str::from_utf8(sub).is_ok() {
            best_score = sc;
            best_off = s;
            best_ja_pct = ja_pct * 100.0;
        }
        cand_off += stride;
    }
    let mut best_end = (best_off + win_len).min(raw_ja_scan.bytes.len());
    while best_end > best_off + 1
        && best_end < raw_ja_scan.bytes.len()
        && (raw_ja_scan.bytes[best_end] & 0xC0) == 0x80
    {
        best_end -= 1;
    }
    let selected_ja_bytes = raw_ja_scan.bytes[best_off..best_end].to_vec();

    let ja_model = if no_train && ja_ckpt.exists() {
        BiUiceTurboModel::load_checkpoint(&ja_ckpt).unwrap().0
    } else {
        let train_data = RealUtf8Corpus {
            bytes: selected_ja_bytes.clone(),
            path: PathBuf::from("data/flagship/fineweb2_ja_train.utf8"),
        };
        println!(
            "  [Real Corpus Window] `fineweb2_ja_train.utf8` offset={} KB ({} KB, Japanese 3B UTF-8 density={:.1}%)",
            best_off / 1024,
            train_data.bytes.len() / 1024,
            best_ja_pct
        );
        let val_data = RealUtf8Corpus::load(
            &PathBuf::from("data/flagship/fineweb2_ja_val.utf8"),
            Some(512 * 1024),
        )
        .expect("Failed to load fineweb2_ja_val.utf8");
        let mut vc = 0u64;
        let v_own: Vec<Vec<u8>> = val_data
            .next_batch(&mut vc, 6, seq_bytes)
            .into_iter()
            .map(|s| s.to_vec())
            .collect();
        let v_refs: Vec<&[u8]> = v_own.iter().map(|v| v.as_slice()).collect();

        let mut hp_ja = BiUiceTurboHyperParams::default();
        hp_ja.k_hyp = 6;
        let mut m = BiUiceTurboModel::new(spec, hp_ja, seed + 100);
        let mut cur = 0u64;
        let mut st = 0usize;
        let mut bytes_seen = 0usize;
        let t0 = Instant::now();
        println!(
            "\n  [Part 2 Training on Real `fineweb2_ja_train.utf8` ({:.1}s WSD | batch={}x{}B = {:.1} KB/step)]",
            ja_secs,
            batch_size,
            seq_bytes,
            (batch_size * seq_bytes) as f64 / 1024.0
        );
        while t0.elapsed().as_secs_f64() < ja_secs {
            st += 1;
            let prog = (t0.elapsed().as_secs_f64() / ja_secs.max(0.1)).clamp(0.0, 1.0) as f32;
            let lr = if prog < 0.06 {
                base_lr * (prog / 0.06).max(0.04)
            } else if prog < 0.62 {
                base_lr
            } else {
                let dp = ((prog - 0.62) / 0.38).clamp(0.0, 1.0);
                base_lr * (0.03 + 0.97 * 0.5 * (1.0 + (std::f32::consts::PI * dp).cos()))
            };
            let batch = train_data.next_batch(&mut cur, batch_size, seq_bytes);
            bytes_seen += batch_size * seq_bytes;
            m.zero_grad();
            let stats = m.run_batch_turbo(
                &batch,
                seed + 10_000 + st as u64,
                true,
                true,
                false,
                None,
                None,
                None,
                None,
            );
            let _ = step_biuice_turbo_rc_muon_adamw(&mut m, st, lr, 0.04, 1.0);
            if st == 1 || st % 100 == 0 {
                backend::sync();
                let el = t0.elapsed().as_secs_f64().max(1e-6);
                let train_kbs = (bytes_seen as f64 / 1024.0) / el;
                println!(
                    "    step {:>4} ({:>4.1}s) lr={:.2e} | approx_bpb={:.4} | L_op={:.3} L_sc={:.4} | {:>6.1} KB/s ({:.1} MB seen)",
                    st,
                    el,
                    lr,
                    stats.approx_bpb,
                    stats.l_op_rev,
                    stats.l_shortcut,
                    train_kbs,
                    (bytes_seen as f64) / (1024.0 * 1024.0)
                );
            }
        }
        backend::sync();
        let train_el = t0.elapsed().as_secs_f64().max(1e-6);
        let avg_train_kbs = (bytes_seen as f64 / 1024.0) / train_el;
        let (nelbo, flash1) = m.eval_variational_bpb(&v_refs, 2, false);
        let (inf1, _) = m.eval_variational_bpb(&v_refs, 1, true);
        let (inf2, _) = m.eval_variational_bpb(&v_refs, 2, true);
        let (inf4, _) = m.eval_variational_bpb(&v_refs, 4, true);
        let _ = m.save_checkpoint(&ja_ckpt, st);
        println!(
            "  [Part 2 Complete] {} steps in {:.1}s ({:.1} KB/s, {:.2} MB seen) -> saved `{}` | Val NELBO={:.4} (1+1={:.4}) | Infill S1->S2->S4 = {:.4} -> {:.4} -> {:.4}",
            st,
            train_el,
            avg_train_kbs,
            (bytes_seen as f64) / (1024.0 * 1024.0),
            ja_ckpt.display(),
            nelbo,
            flash1,
            inf1,
            inf2,
            inf4
        );
        m
    };

    println!("\n  [Showcase 2A: Japanese Single-Block Parallel Elastic Clause Expansion (16 Clauses in Parallel!)]");
    // Extract an authentic Japanese opening directly from the selected `fineweb2_ja_train.utf8` window + general prompts!
    let p_real_0 = std::str::from_utf8(&selected_ja_bytes)
        .ok()
        .and_then(|s| {
            s.lines()
                .map(str::trim)
                .find(|ln| {
                    ln.chars().count() >= 18
                        && ln.chars().take(12).all(|c| !c.is_ascii_alphabetic())
                })
                .map(|ln| ln.chars().take(18).collect::<String>())
        })
        .unwrap_or_else(|| "日本の研究開発と技術革新において、".to_string());
    let ja_prompts = [
        (p_real_0.as_str(), 2026u64),
        ("日本の研究開発と技術革新において、", 2027u64),
        ("京都の歴史的な街並みと文化を訪ねると、", 2028u64),
    ];
    for &(jp, sd) in &ja_prompts {
        let det = ja_model.generate_parallel_block_detailed(jp.as_bytes(), &[], 14, 4, 4, 0.52, sd);
        let gen_b: usize = det.free_byte_lens.iter().sum();
        let kbs = (gen_b as f64 / 1024.0) / (det.elapsed_ms / 1000.0).max(1e-6);
        println!(
            "  * Prompt={:?} | {:.2} ms | {} B ({:.1} KB/s) | Lens={:?}",
            jp, det.elapsed_ms, gen_b, kbs, det.free_byte_lens
        );
        println!(
            "    Clauses : {}",
            format_clause_ribbon(&det.free_clauses, &det.free_byte_lens)
        );
        println!(
            "    Output  : {}",
            sanitize_utf8_display(&det.full_bytes).replace('\n', " ")
        );
    }

    println!("\n  [Showcase 2B: Sweep Trajectory Evolution on Identical Seed (`1+1 Flash` -> `3+3 Phase Cascade` -> `6+4 Deep Wave`)]");
    let trace_p = "人工知能の新しいアーキテクチャでは、";
    for &(sr, ss, tag) in &[
        (1usize, 1usize, "1+1 Flash Shortcut"),
        (3usize, 3usize, "3+3 UTF-8 Phase Wave"),
        (6usize, 4usize, "6+4 Deep Phase Wave"),
    ] {
        let det = ja_model.generate_parallel_block_detailed(
            trace_p.as_bytes(),
            &[],
            14,
            sr,
            ss,
            0.52,
            31415,
        );
        println!(
            "    [{:<20}] ({:>5.2} ms): {}",
            tag,
            det.elapsed_ms,
            sanitize_utf8_display(&det.full_bytes).replace('\n', " ")
        );
    }

    println!("\n  [Showcase 2C: Japanese Bidirectional Intro + Conclusion Anchor Infilling]");
    let intro_ja = "次世代のシステム開発においては、";
    let outro_ja = "以上の結果から、実用上の大きな効果が確認された。";
    let det_bi = ja_model.generate_parallel_block_detailed(
        intro_ja.as_bytes(),
        &[outro_ja.as_bytes()],
        10,
        5,
        4,
        0.50,
        7777,
    );
    println!(
        "    Pinned Intro={:?} | Pinned Conclusion={:?} ({} anchor macros) | {:.2} ms",
        intro_ja, outro_ja, det_bi.n_anchor_macros, det_bi.elapsed_ms
    );
    println!(
        "    Infilled Clauses: {}",
        format_clause_ribbon(&det_bi.free_clauses, &det_bi.free_byte_lens)
    );
    println!(
        "    Full Paragraph  : {}",
        sanitize_utf8_display(&det_bi.full_bytes).replace('\n', " ")
    );

    println!("\n  [Showcase 2D: Zero-Sync Multi-Block Free-Running Throughput & Long Sample (`4 blocks = 128 clauses`)]");
    let p_long = "双方向マクロ潜在ブロック拡散モデルの生成実験では、".as_bytes();
    let _ = ja_model.generate_multiblock_batched_utf8(&[p_long], 2, 1, 1, 0.55, 11);
    backend::sync();

    let t_f11 = Instant::now();
    let mut b_f11 = 0usize;
    let mut sample_long = Vec::new();
    for r in 0..8 {
        let outs = ja_model.generate_multiblock_batched_utf8(&[p_long], 4, 1, 1, 0.55, 100 + r);
        b_f11 += outs[0].len() - p_long.len();
        if r == 0 {
            sample_long = outs.into_iter().next().unwrap();
        }
    }
    backend::sync();
    let kbs_b1_f11 = (b_f11 as f64 / 1024.0) / t_f11.elapsed().as_secs_f64().max(1e-6);

    let _ = ja_model.generate_wavefront_pipeline_utf8(p_long, 3, 3, 2, 0.55, 22);
    backend::sync();
    let t_wf = Instant::now();
    let mut b_wf = 0usize;
    for r in 0..6 {
        let o = ja_model.generate_wavefront_pipeline_utf8(p_long, 6, 3, 2, 0.55, 200 + r);
        b_wf += o.len() - p_long.len();
    }
    backend::sync();
    let kbs_b1_wf = (b_wf as f64 / 1024.0) / t_wf.elapsed().as_secs_f64().max(1e-6);

    let p8: Vec<&[u8]> = vec![
        "日本の技術開発では、".as_bytes(),
        "新しい言語モデルは、".as_bytes(),
        "並列計算の高速化により、".as_bytes(),
        "東京から京都へ向かう、".as_bytes(),
        "科学研究の現場において、".as_bytes(),
        "情報処理システムの設計は、".as_bytes(),
        "自然言語処理の発展と、".as_bytes(),
        "次世代の計算機環境では、".as_bytes(),
    ];
    let _ = ja_model.generate_multiblock_batched_utf8(&p8, 2, 2, 3, 0.52, 33);
    backend::sync();
    let t_b8_q22 = Instant::now();
    let mut b_b8_q22 = 0usize;
    let mut sample_q23 = Vec::new();
    for r in 0..8 {
        let outs = ja_model.generate_multiblock_batched_utf8(&p8, 4, 2, 3, 0.52, 300 + r);
        for (idx, o) in outs.iter().enumerate() {
            assert!(std::str::from_utf8(o).is_ok());
            b_b8_q22 += o.len() - p8[idx].len();
        }
        if r == 0 {
            sample_q23 = outs.into_iter().next().unwrap();
        }
    }
    backend::sync();
    let kbs_b8_q22 = (b_b8_q22 as f64 / 1024.0) / t_b8_q22.elapsed().as_secs_f64().max(1e-6);

    let _ = ja_model.generate_multiblock_batched_utf8(&p8, 2, 1, 1, 0.52, 44);
    backend::sync();
    let t_b8_f11 = Instant::now();
    let mut b_b8_f11 = 0usize;
    for r in 0..10 {
        let outs = ja_model.generate_multiblock_batched_utf8(&p8, 4, 1, 1, 0.52, 400 + r);
        for (idx, o) in outs.iter().enumerate() {
            assert!(std::str::from_utf8(o).is_ok());
            b_b8_f11 += o.len() - p8[idx].len();
        }
    }
    backend::sync();
    let kbs_b8_f11 = (b_b8_f11 as f64 / 1024.0) / t_b8_f11.elapsed().as_secs_f64().max(1e-6);

    println!(
        "    [batch=1] 1+1 Flash Multi-Block (Zero-Sync GPU) : {:>8.1} KB/s",
        kbs_b1_f11
    );
    println!(
        "    [batch=1] Wavefront-3 Pipeline  (Zero-Sync GPU) : {:>8.1} KB/s",
        kbs_b1_wf
    );
    println!(
        "    [batch=8] 2+3 Phase-Cascade     (Zero-Sync GPU) : {:>8.1} KB/s ({:.2} MB/s)",
        kbs_b8_q22,
        kbs_b8_q22 / 1024.0
    );
    println!(
        "    [batch=8] 1+1 Flash Batched     (Zero-Sync GPU) : {:>8.1} KB/s ({:.2} MB/s)",
        kbs_b8_f11,
        kbs_b8_f11 / 1024.0
    );
    let preview_flash: String = sanitize_utf8_display(&sample_long)
        .replace('\n', " ")
        .chars()
        .take(220)
        .collect();
    let preview_q23: String = sanitize_utf8_display(&sample_q23)
        .replace('\n', " ")
        .chars()
        .take(220)
        .collect();
    println!(
        "    4-Block 1+1 Flash Sample (128 clauses)    : {}...",
        preview_flash
    );
    println!(
        "    4-Block 2+3 Phase-Cascade (128 clauses)   : {}...",
        preview_q23
    );
    println!("====================================================================================================================");
}

fn run_biuice_turbo_speed_subcmd(args: &[String]) {
    let mut preset = String::from("mini-8m");
    let mut secs_each = 6.0f64;
    let mut seed = 20261219u64;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--secs" if i + 1 < args.len() => {
                secs_each = args[i + 1].parse().unwrap_or(secs_each).max(2.0);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(seed);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let spec = resolve_preset(&preset);
    let corpus = RealUtf8Corpus::load(
        &PathBuf::from("data/flagship/fineweb2_ja_train.utf8"),
        Some(16 * 1024 * 1024),
    )
    .expect("Failed to load fineweb2_ja_train.utf8");

    println!("====================================================================================================================");
    println!(
        "  [Bi-UICE Turbo v0.4 Training Throughput Benchmark — Preset `{}` ({:.2}M params, 100%-Byte Complementary Dual-Mask)]",
        spec.name,
        (exact_biuice_turbo_unique_params_for_spec(&spec, 6).1 as f64) / 1e6
    );
    println!("====================================================================================================================");
    println!(
        "  {: <42} | {: >10} | {: >10} | {: >11} | {: >9}",
        "Configuration", "Batch KB", "Steps/sec", "Train KB/s", "vs 45KB/s"
    );
    println!("  -------------------------------------------+------------+------------+-------------+----------");

    let configs: &[(&str, bool, usize, usize)] = &[
        ("FP32 + Compact + ZeroSync (4 x 512 B)", false, 4, 512),
        ("BF16 + Compact + ZeroSync (4 x 512 B)", true, 4, 512),
        ("BF16 + Compact + ZeroSync (8 x 1024 B)", true, 8, 1024),
        ("BF16 + Compact + ZeroSync (16 x 1024 B)", true, 16, 1024),
        ("BF16 + Compact + ZeroSync (16 x 2048 B)", true, 16, 2048),
        ("BF16 + Compact + ZeroSync (24 x 2048 B)", true, 24, 2048),
    ];

    for &(label, use_bf16, bsz, seq_b) in configs {
        backend::set_tf32(use_bf16);
        let mut hp = BiUiceTurboHyperParams::default();
        hp.k_hyp = 6;
        let mut model = BiUiceTurboModel::new(spec, hp, seed);
        let mut cur = 0u64;

        // 4 warmup steps (captures BF16 weight cache + allocator slab steady-state)
        for w in 1..=4 {
            let batch = corpus.next_batch(&mut cur, bsz, seq_b);
            model.zero_grad();
            let _ =
                model.run_batch_turbo(&batch, seed + w, true, true, false, None, None, None, None);
            let _ = step_biuice_turbo_rc_muon_adamw(&mut model, w as usize, 1.8e-3, 0.04, 1.0);
        }
        backend::sync();

        let t0 = Instant::now();
        let mut steps = 0usize;
        while t0.elapsed().as_secs_f64() < secs_each {
            steps += 1;
            let batch = corpus.next_batch(&mut cur, bsz, seq_b);
            model.zero_grad();
            let _ = model.run_batch_turbo(
                &batch,
                seed + 100 + steps as u64,
                true,
                true,
                false,
                None,
                None,
                None,
                None,
            );
            let _ = step_biuice_turbo_rc_muon_adamw(&mut model, 4 + steps, 1.8e-3, 0.04, 1.0);
        }
        backend::sync();
        let el = t0.elapsed().as_secs_f64().max(1e-6);
        let batch_kb = (bsz * seq_b) as f64 / 1024.0;
        let sps = (steps as f64) / el;
        let kbs = (steps as f64 * batch_kb) / el;
        println!(
            "  {: <42} | {: >8.1}KB | {: >9.2}/s | {: >9.1} KB/s | {: >7.2}x",
            label,
            batch_kb,
            sps,
            kbs,
            kbs / 45.0
        );
    }
    println!("====================================================================================================================");
}
