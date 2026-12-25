//! `GOPA` (`src/next/gopa`) — Gauge-Operator Predictive Architecture
//! Parallel architectural research track to `Galois-02`:
//!   - **Multi-Mode `Spin(4)` Gauge-Operator Prediction** (`K_hyp = 4`, `(S^3_2)^B subset H^B`)
//!   - **Zero-EMA Non-Collapse** (`Spin(4)` Isometry + `SIGReg` Epps-Pulley 17-Point Quadrature)
//!   - **`S_ro`-Step Closed-Loop Self-Rollout & Orthogonal Literal Separation** (`Tier-2 U-MES-KV`)
//!   - **Reversible Shared-Bank Orbit Planning** (`Sync-Free Bit-Exact Undo Rewind`, `Algorithm 1`)

pub mod arena;
pub mod ffi;
pub mod model;
pub mod operator_head;
pub mod rewind_plan;
pub mod sigreg;
pub mod verify;

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use crate::backend;

use self::arena::{run_falsifiable_arena, ArenaRunConfig};
use self::model::{step_gopa_rc_muon_adamw, GopaHyperParams, GopaModel};
use self::rewind_plan::OrbitPlanConfig;
use self::verify::run_gopa_verification_suite;
use super::galois_02::spec::{
    resolve_preset, SPEC_BASE_145M, SPEC_GATE_48M, SPEC_MICRO, SPEC_MINI_8M, SPEC_PRO_385M,
};
use super::galois_02::train_wsd::{progressive_loops_at_step, wsd_lr_at_step, RealUtf8Corpus};

pub fn print_help() {
    println!("GOPA v0.2: Gauge-Operator Predictive Architecture (Trunk-Decoupled Rollout + ST 1-Hot + Contrastive Verifier + Undo Rewind)");
    println!("Usage:");
    println!("  galois gopa verify                        Run all 6 mandatory numerical & causal gates (G0..G5)");
    println!("  galois gopa spec                          Print GOPA v0.2 scale presets & Galois-02 parameter deltas");
    println!("  galois gopa arena [--preset mini-8m]      Run Section 6 4-way falsifiable showdown (C0/C1/C2/C3)");
    println!("  galois gopa train [options]               Train GOPA v0.2 with RC-Muon + WSD + S_ro=3 Rollout + SIGReg + Verifier");
    println!("  galois gopa generate [--ckpt <p>] [...]   Generate UTF-8 via Reversible Shared-Bank Orbit Planning");
}

pub fn print_gopa_presets() {
    println!("===================================================================================================================");
    println!("  GOPA v0.2: Gauge-Operator Predictive Architecture (`K_hyp = 4, S_ro = 3`) — Scale Presets & Galois-02 Deltas");
    println!("===================================================================================================================");
    println!(
        "  {: <16} | {: >10} | {: >10} | {: >9} | {: >11} | {: >9}",
        "Preset", "Galois-02", "GOPA(K=4)", "Delta", "Eff (R=3)", "d1/d2/d3"
    );
    for sp in [
        SPEC_MICRO,
        SPEC_MINI_8M,
        SPEC_GATE_48M,
        SPEC_BASE_145M,
        SPEC_PRO_385M,
    ] {
        let b = sp.breakdown(sp.default_loops);
        let b_q = sp.d3 / 4;
        let g02_clause = (5 * sp.d2) * sp.d3 + sp.d3;
        let gopa_enc = sp.d2 + 5 + sp.d3 * sp.d2;
        let gopa_halt = sp.d3 + sp.d3 + 6;
        let gopa_op = 4 * (10 * b_q * sp.d3) + 4 * b_q + 4 * sp.d3;
        let gopa_v02 = 4 * sp.d3 * sp.d3 + 3 * sp.d3;
        let delta = (gopa_enc + gopa_halt + gopa_op + gopa_v02) as isize - (g02_clause as isize);
        let gopa_u = (b.unique_total as isize + delta) as usize;
        let gopa_eff = (b.effective_total as isize + delta) as usize;
        let pct = 100.0 * (delta as f64) / (b.unique_total as f64);
        println!(
            "  {: <16} | {: >8.2}M | {: >8.2}M | {: >+7.2}% | {: >9.2}M | {:>3}/{:>3}/{:>4}",
            sp.name,
            (b.unique_total as f64) / 1e6,
            (gopa_u as f64) / 1e6,
            pct,
            (gopa_eff as f64) / 1e6,
            sp.d1,
            sp.d2,
            sp.d3,
        );
    }
    println!("===================================================================================================================");
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("verify");
    match sub {
        "help" | "--help" | "-h" => print_help(),
        "verify" | "--verify" | "test" => run_gopa_verification_suite(),
        "spec" | "--spec" | "presets" => print_gopa_presets(),
        "arena" | "--arena" | "showdown" => {
            let mut cfg = ArenaRunConfig::default();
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
            run_falsifiable_arena(cfg);
        }
        "train" => run_gopa_train_subcmd(&args[1..]),
        "generate" | "gen" | "plan" => run_gopa_generate_subcmd(&args[1..]),
        _ => print_help(),
    }
}

fn format_safe_utf8(bytes: &[u8]) -> String {
    let raw_str = String::from_utf8_lossy(bytes);
    let mut safe_str = String::with_capacity(raw_str.len());
    for ch in raw_str.chars() {
        if ch == '\n' || ch == '\t' || !ch.is_control() {
            safe_str.push(ch);
        } else {
            use std::fmt::Write as _;
            let _ = write!(&mut safe_str, "\\x{:02x}", ch as u32);
        }
    }
    safe_str
}

fn run_gopa_train_subcmd(args: &[String]) {
    let mut preset = String::from("mini-8m");
    let mut train_corpus = PathBuf::from("data/flagship/fineweb2_ja_train.utf8");
    let mut val_corpus = PathBuf::from("data/flagship/fineweb2_ja_val.utf8");
    let mut ckpt_dir = PathBuf::from("checkpoints_gopa");
    let mut batch_size = 8usize;
    let mut seq_bytes = 384usize;
    let mut total_steps = 2000usize;
    let mut wall_secs_opt: Option<f64> = None;
    let mut warmup_steps = 60usize;
    let decay_steps = 300usize;
    let mut base_lr = 2.2e-3f32;
    let mut wd = 0.03f32;
    let mut clip = 1.0f32;
    let mut k_hyp = 4usize;
    let mut s_ro = 3usize;
    let mut lambda_op_max = 0.20f32;
    let mut lambda_sig = 0.05f32;
    let mut p_drop = 0.05f32;
    let mut eval_every = 50usize;
    let mut log_interval_secs = 30.0f64;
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
            "--secs" | "--seconds" if i + 1 < args.len() => {
                if let Ok(s) = args[i + 1].parse::<f64>() {
                    wall_secs_opt = Some(s.max(5.0));
                }
                i += 2;
            }
            "--log-secs" if i + 1 < args.len() => {
                log_interval_secs = args[i + 1].parse().unwrap_or(log_interval_secs).max(5.0);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                base_lr = args[i + 1].parse().unwrap_or(base_lr);
                i += 2;
            }
            "--wd" if i + 1 < args.len() => {
                wd = args[i + 1].parse().unwrap_or(wd);
                i += 2;
            }
            "--clip" if i + 1 < args.len() => {
                clip = args[i + 1].parse().unwrap_or(clip);
                i += 2;
            }
            "--k-hyp" if i + 1 < args.len() => {
                k_hyp = args[i + 1].parse().unwrap_or(k_hyp).clamp(1, 8);
                i += 2;
            }
            "--rollout" if i + 1 < args.len() => {
                s_ro = args[i + 1].parse().unwrap_or(s_ro).clamp(0, 6);
                i += 2;
            }
            "--lambda-op" if i + 1 < args.len() => {
                lambda_op_max = args[i + 1].parse().unwrap_or(lambda_op_max).max(0.0);
                i += 2;
            }
            "--lambda-sig" if i + 1 < args.len() => {
                lambda_sig = args[i + 1].parse().unwrap_or(lambda_sig).max(0.0);
                i += 2;
            }
            "--p-drop" if i + 1 < args.len() => {
                p_drop = args[i + 1].parse().unwrap_or(p_drop).clamp(0.0, 0.8);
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
    let mut hp = GopaHyperParams::default();
    hp.k_hyp = k_hyp;
    hp.rollout_steps = s_ro;
    hp.lambda_max = lambda_op_max;
    hp.lambda_sig = lambda_sig;
    hp.p_drop_word = p_drop;
    hp.p_pred_max = 0.12;
    hp.t_warm = if wall_secs_opt.is_some() {
        600
    } else {
        (total_steps / 3).min(2000).max(10)
    };
    if k_hyp == 1 {
        hp.mode = self::model::GopaMode::C1UnimodalJepa;
        hp.lambda_bal = 0.0;
    }

    let mut model = GopaModel::new(spec, hp, seed);
    let budget_desc = if let Some(ws) = wall_secs_opt {
        format!("{:.0}s WSD Wall-Clock", ws)
    } else {
        format!("{} steps", total_steps)
    };
    println!("====================================================================================================================");
    println!(
        "  [GOPA Training] Preset=`{}` | Unique={:.2}M (Eff {:.2}M @ R={}) | K_hyp={} S_ro={} | Batch={}x{}B | Budget={}",
        spec.name,
        (model.exact_unique_params() as f64) / 1e6,
        (spec.breakdown(spec.default_loops).effective_total as f64) / 1e6,
        spec.default_loops,
        hp.k_hyp,
        hp.rollout_steps,
        batch_size,
        seq_bytes,
        budget_desc,
    );
    println!("====================================================================================================================");

    let decay_start = total_steps.saturating_sub(decay_steps);
    warmup_steps = warmup_steps.min(total_steps / 4).max(1);
    let mut cursor = 0u64;
    let run_t0 = Instant::now();
    let mut next_log_sec = log_interval_secs;
    let mut step = 0usize;
    let mut total_bytes_seen = 0u64;
    let mut best_val_bpb = f64::INFINITY;
    let mut last_loops = spec.default_loops;

    loop {
        let elapsed_pre = run_t0.elapsed().as_secs_f64();
        if let Some(ws) = wall_secs_opt {
            if step > 0 && elapsed_pre >= ws {
                break;
            }
        } else if step >= total_steps {
            break;
        }
        step += 1;

        let (r_loops, lr, phase) = if let Some(ws) = wall_secs_opt {
            let frac = (elapsed_pre / ws).clamp(0.0, 1.0);
            let r_cur = if spec.default_loops <= 1 || frac < 0.15 {
                1
            } else if spec.default_loops == 2 || frac < 0.40 {
                2.min(spec.default_loops)
            } else {
                spec.default_loops
            };
            // Time-proportional WSD: 8% linear warmup -> 72% stable -> 20% cosine cooldown
            let (lr_cur, ph) = if frac < 0.08 {
                let w = ((frac / 0.08) as f32).clamp(0.04, 1.0);
                (base_lr * w, "warmup")
            } else if frac < 0.80 {
                (base_lr, "stable")
            } else {
                let d = (((frac - 0.80) / 0.20) as f32).clamp(0.0, 1.0);
                let cos_w = 0.5 * (1.0 + (std::f32::consts::PI * d).cos());
                (base_lr * (0.08 + 0.92 * cos_w), "decay")
            };
            // Sync lambda_op & lambda_ver warmup smoothly to first 25% of wall-clock budget
            let op_frac = ((frac / 0.25) as f32).clamp(0.02, 1.0);
            model.hp.t_warm = 0;
            model.hp.lambda_max = lambda_op_max * op_frac;
            model.hp.lambda_ver = 0.15 * op_frac;
            model.hp.p_pred_max = if frac >= 0.30 { 0.12 } else { 0.0 };
            (r_cur, lr_cur, ph)
        } else {
            let r_cur = progressive_loops_at_step(step, total_steps, spec.default_loops, true);
            let (lr_cur, ph) =
                wsd_lr_at_step(step, total_steps, warmup_steps, decay_start, base_lr, None);
            (r_cur, lr_cur, ph)
        };
        last_loops = r_loops;

        let step_t0 = Instant::now();
        let batch = train_data.next_batch(&mut cursor, batch_size, seq_bytes);
        total_bytes_seen += (batch_size * seq_bytes) as u64;

        model.zero_grad();
        let now_after_est = run_t0.elapsed().as_secs_f64();
        let time_due = wall_secs_opt.is_some() && (step == 1 || now_after_est >= next_log_sec);
        let step_due = wall_secs_opt.is_none()
            && (step == 1 || step % eval_every.max(1) == 0 || step == total_steps);
        let collect = time_due || step_due;

        let st = model.run_batch(
            &batch,
            step,
            r_loops,
            seed.wrapping_add(step as u64),
            true,
            true,
            collect,
        );
        let _gn = step_gopa_rc_muon_adamw(&mut model, step, lr, wd, clip);
        backend::sync();
        let kb_s =
            ((batch_size * seq_bytes) as f64 / 1024.0) / step_t0.elapsed().as_secs_f64().max(1e-6);

        if collect {
            if wall_secs_opt.is_some() && step > 1 {
                while next_log_sec <= run_t0.elapsed().as_secs_f64() {
                    next_log_sec += log_interval_secs;
                }
            }
            // Multi-batch validation evaluation (8 x 384B = 3072B 1x, plus 2 x 1536B 4x long-context)
            let mut vc = 0u64;
            let mut val_bpb_acc = 0.0f64;
            let mut rh_last = Default::default();
            for vb_i in 0..2 {
                let vbatch = val_data.next_batch(&mut vc, 4, seq_bytes);
                let vst =
                    model.run_batch(&vbatch, step, r_loops, 42 + vb_i, false, false, vb_i == 0);
                val_bpb_acc += 0.5 * vst.bpb;
                if vb_i == 0 {
                    rh_last = vst.rep_health.unwrap_or_default();
                }
            }
            best_val_bpb = best_val_bpb.min(val_bpb_acc);

            let mut vc4 = 0u64;
            let vbatch_4x = val_data.next_batch(&mut vc4, 2, (seq_bytes * 4).min(2048));
            let vst_4x = model.run_batch(&vbatch_4x, step, r_loops, 99, false, false, false);

            let mu = &st.mode_usage;
            let m_str = if mu.len() >= 4 {
                format!(
                    "[{:.0},{:.0},{:.0},{:.0}]%",
                    mu[0] * 100.0,
                    mu[1] * 100.0,
                    mu[2] * 100.0,
                    mu[3] * 100.0
                )
            } else {
                String::from("[100]%")
            };
            println!(
                "  [{:>5.1}s | st {:>4} | {:>5.1}MB] {:<6} R={} lr={:.2e} | tr={:.4} val(1x/4x)={:.4}/{:.4} | L_op={:.2}+{:.2} π={} | Rank={:>4.1} Cos={:+.3} | {:>4.0} KB/s",
                run_t0.elapsed().as_secs_f64(),
                step,
                (total_bytes_seen as f64) / (1024.0 * 1024.0),
                phase,
                r_loops,
                lr,
                st.bpb,
                val_bpb_acc,
                vst_4x.bpb,
                st.l_op_base,
                st.l_op_rollout,
                m_str,
                rh_last.effective_rank,
                rh_last.mean_pairwise_cos,
                kb_s,
            );
        }
    }

    // Final validation snapshot after WSD cooldown completion
    let mut vc_f = 0u64;
    let mut final_val_1x = 0.0f64;
    let mut final_rh = Default::default();
    for vb_i in 0..4 {
        let vbatch = val_data.next_batch(&mut vc_f, 4, seq_bytes);
        let vst = model.run_batch(
            &vbatch,
            step,
            last_loops,
            700 + vb_i,
            false,
            false,
            vb_i == 0,
        );
        final_val_1x += 0.25 * vst.bpb;
        if vb_i == 0 {
            final_rh = vst.rep_health.unwrap_or_default();
        }
    }
    best_val_bpb = best_val_bpb.min(final_val_1x);
    let mut vc_8x = 0u64;
    let vbatch_8x = val_data.next_batch(&mut vc_8x, 1, (seq_bytes * 8).min(3072));
    let final_val_8x = model
        .run_batch(&vbatch_8x, step, last_loops, 777, false, false, false)
        .bpb;

    println!("====================================================================================================================");
    println!(
        "  [GOPA Final @ {:.1}s / {} steps ({:.2} MB seen)] val_bpb 1x={:.4} (best {:.4}) | 8x={:.4} | EffRank={:.2} Cos={:+.3}",
        run_t0.elapsed().as_secs_f64(),
        step,
        (total_bytes_seen as f64) / (1024.0 * 1024.0),
        final_val_1x,
        best_val_bpb,
        final_val_8x,
        final_rh.effective_rank,
        final_rh.mean_pairwise_cos,
    );

    let ckpt_path = ckpt_dir.join("latest.gopa.ckpt");
    model
        .save_checkpoint(&ckpt_path, step, last_loops)
        .expect("Failed to save GOPA checkpoint");
    let default_ckpt = PathBuf::from("checkpoints_gopa/arena_c2.gopa.ckpt");
    let _ = model.save_checkpoint(&default_ckpt, step, last_loops);
    println!(
        "  [GOPA Checkpoint] Saved -> {} (& {})",
        ckpt_path.display(),
        default_ckpt.display()
    );

    // Live Post-Training Reversible Shared-Bank Orbit Planning Showcase (B=1 Greedy vs B=4 H=3 Orbit Plan)
    let cfg_b1 = OrbitPlanConfig {
        b_beam: 1,
        h_plan: 3,
        max_loops: last_loops,
        ..OrbitPlanConfig::default()
    };
    let cfg_b4 = OrbitPlanConfig {
        b_beam: 4,
        h_plan: 3,
        max_loops: last_loops,
        ..OrbitPlanConfig::default()
    };
    println!("====================================================================================================================");
    println!("  [GOPA Reversible Orbit Planning Showcase: Greedy (B=1, H=3) vs Speculative Undo Rewind (B=4, H=3)]");
    println!("====================================================================================================================");
    for (p_idx, prompt_s) in [
        "日本の歴史において、",
        "近年、新しい技術の開発によって",
        "東京都にある",
    ]
    .iter()
    .enumerate()
    {
        let (_out1, rw1, en1) = model.generate_utf8_orbit(
            prompt_s.as_bytes(),
            140,
            &cfg_b1,
            0.72,
            0.88,
            seed + 100 + p_idx as u64,
        );
        let (out4, rw4, en4) = model.generate_utf8_orbit(
            prompt_s.as_bytes(),
            140,
            &cfg_b4,
            0.72,
            0.88,
            seed + 100 + p_idx as u64,
        );
        println!(
            "  [Sample {}] Undo Rewinds: {} -> {} | Mean Orbit Energy/step: {:.4} -> {:.4}",
            p_idx + 1,
            rw1,
            rw4,
            en1,
            en4
        );
        println!("    {}", format_safe_utf8(&out4).replace('\n', "\n    "));
    }
    println!("====================================================================================================================");
}

fn run_gopa_generate_subcmd(args: &[String]) {
    let mut ckpt_opt: Option<PathBuf> = None;
    let mut preset = String::from("mini-8m");
    let mut prompt = String::from("GOPA: ");
    let mut max_bytes = 96usize;
    let mut plan_cfg = OrbitPlanConfig::default();
    let mut temp = 0.8f32;
    let mut top_p = 0.9f32;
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
            "--bytes" if i + 1 < args.len() => {
                max_bytes = args[i + 1].parse().unwrap_or(max_bytes);
                i += 2;
            }
            "--beam" if i + 1 < args.len() => {
                plan_cfg.b_beam = args[i + 1].parse().unwrap_or(plan_cfg.b_beam).clamp(1, 8);
                i += 2;
            }
            "--horizon" if i + 1 < args.len() => {
                plan_cfg.h_plan = args[i + 1].parse().unwrap_or(plan_cfg.h_plan).clamp(1, 6);
                i += 2;
            }
            "--loops" if i + 1 < args.len() => {
                plan_cfg.max_loops = args[i + 1]
                    .parse()
                    .unwrap_or(plan_cfg.max_loops)
                    .clamp(1, 6);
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

    let auto_ckpt = PathBuf::from("checkpoints_gopa/arena_c2.gopa.ckpt");
    let chosen_ckpt = ckpt_opt.or_else(|| {
        if auto_ckpt.exists() {
            Some(auto_ckpt)
        } else {
            None
        }
    });

    let (model, ckpt_label) = if let Some(ref cp) = chosen_ckpt {
        let (m, st, r) = GopaModel::load_checkpoint(cp).expect("Failed to load GOPA checkpoint");
        plan_cfg.max_loops = r.clamp(1, 6);
        (m, format!("{} (step {})", cp.display(), st))
    } else {
        let sp = resolve_preset(&preset);
        plan_cfg.max_loops = sp.default_loops.clamp(1, 6);
        (
            GopaModel::new(sp, GopaHyperParams::default(), seed),
            format!("untrained-init `{}`", preset),
        )
    };

    let (out, rewinds, avg_e) =
        model.generate_utf8_orbit(prompt.as_bytes(), max_bytes, &plan_cfg, temp, top_p, seed);
    println!(
        "[GOPA Orbit Plan: B_beam={}, H_plan={}, Undo Rewinds={}, Mean Energy/step={:.3} | Source={}]",
        plan_cfg.b_beam, plan_cfg.h_plan, rewinds, avg_e, ckpt_label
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
