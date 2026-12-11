//! Generic Configurable CLI Benchmark (`galois-rs bench`)
//!
//! Supports arbitrary datasets (`u8` / `u16` / `u32`), presets (`38m`..`3b`),
//! gradient accumulation, checkpoint save/resume, and custom MES-KV hyperparameters.

use std::time::Instant;

use crate::backend;
use crate::data::TokenShard;
use crate::ffn_grid::{AttnKind, FfnGridTrainer, FfnKind};
use crate::mes_paper_bench::{cosine_lr, eval_windows, make_cfg, RichProgress};
use crate::model::Rng;

// =============================================================================
// Generic Configurable CLI Benchmark (`galois-rs bench`)
// Supports arbitrary datasets (u8 / u16 / u32), presets (38m..3b), grad accum,
// and custom model / MES-KV hyperparameters for third-party verification.
// =============================================================================

fn load_fixed_windows_range(
    shard: &mut TokenShard,
    start_tok: u64,
    end_tok: u64,
    n_wins: usize,
    seq_len: usize,
) -> Vec<(Vec<usize>, Vec<usize>)> {
    let span = end_tok.saturating_sub(start_tok);
    if span < (seq_len + 1) as u64 || n_wins == 0 {
        return Vec::new();
    }
    let max_rel = span.saturating_sub((seq_len + 1) as u64);
    let stride = (max_rel / n_wins.max(1) as u64).max(1);
    let mut out = Vec::with_capacity(n_wins);
    for w in 0..n_wins {
        let off = start_tok + (w as u64 * stride).min(max_rel);
        let (x, y) = shard.read_window(off, seq_len).expect("read_window failed");
        out.push((x, y));
    }
    out
}

fn open_shard_by_dtype(path: &str, dtype: &str) -> TokenShard {
    match dtype {
        "u8" => TokenShard::open_u8(path).unwrap_or_else(|e| panic!("failed to open u8 shard '{}': {}", path, e)),
        "u16" => TokenShard::open(path).unwrap_or_else(|e| panic!("failed to open u16 shard '{}': {}", path, e)),
        "u32" => TokenShard::open_u32(path).unwrap_or_else(|e| panic!("failed to open u32 shard '{}': {}", path, e)),
        other => panic!("unsupported --dtype '{}' (expected u8, u16, or u32)", other),
    }
}

fn print_mes_bench_help() {
    println!(
        r#"Usage: galois-rs bench --train <path> [OPTIONS]

Generic reproducible benchmark comparing FullCausal, SWA-Only, and Hybrid-MES-KV
on any raw binary token shard (u8 / u16 / u32) at scales from 38M up to 3B+.

Required:
  --train <path>          Path to training token shard (raw little-endian u8/u16/u32)

Data Options:
  --val <path>            Path to validation token shard (default: last 5% of --train)
  --dtype <u8|u16|u32>    Token ID element type (default: u8)
  --vocab <N>             Vocabulary size (default: 256 for u8, 50257 for u16, 100277 for u32)

Preset & Architecture Options:
  --preset <name>         Architecture preset: 38m, 114m (default), 500m, 1b, 3b
                            38m  : d=512,  H=8,  L=12, W=128, seq=4096, B=1, accum=1, lr=2e-3, stride=3
                            114m : d=768,  H=12, L=16, W=128, seq=4096, B=1, accum=1, lr=1.5e-3, stride=4
                            500m : d=1280, H=20, L=24, W=128, seq=4096, B=1, accum=2, lr=2e-4, stride=4
                            1b   : d=2048, H=32, L=20, W=128, seq=4096, B=1, accum=4, lr=1.5e-4, stride=4
                            3b   : d=2560, H=40, L=36, W=128, seq=4096, B=1, accum=8, lr=1e-4, stride=4
  --d <N>                 Model hidden dimension (overrides preset)
  --heads <N>             Number of attention heads (d/heads=64 recommended for SMEM64 fast path)
  --layers <N>            Number of Transformer layers
  --window <N>            Local SWA window size (default: 128)

Training & Evaluation Options:
  --seq <N>               Training sequence length (default: 4096)
  --batch <N>             Micro-batch size per forward/backward (default: 1)
  --accum <N>             Gradient accumulation micro-steps per optimizer step (default: preset)
  --steps <N>             Total optimizer steps (default: 500)
  --lr <F>                Peak learning rate (cosine decay to 10%, default: preset)
  --warmup <N>            Linear warmup steps (default: min(50, steps/10))
  --eval-every <N>        Intermediate 1x validation eval interval (0 = off, default: 0)
  --eval-windows <N>      Number of 1x validation windows (default: 8)
  --no-extrap             Skip 2x / 4x zero-shot length extrapolation evaluation
  --seed <N>              Random seed for init and data sampling (default: 42)

Checkpointing Options:
  --save <dir>            Directory to save full model+optimizer checkpoints (<dir>/<preset>_<model>.ckpt)
  --save-every <N>        Also save intermediate checkpoint every N steps (default: 0 = final only)
  --resume <dir|file>     Resume from checkpoint file (single model) or directory (<dir>/<preset>_<model>.ckpt)

Model Comparison & MES-KV Options:
  --models <csv>          Comma-separated models to run: full,swa,mes (default: full,mes)
  --mes-stride <N>        Insert 1 MES-KV layer every N layers (default: preset, e.g. 4 = 1/4 layers)
  --mes-cap <N>           Training MES-KV slot bank capacity C (default: 256)
  --tau <F>               MES-KV cosine merge threshold tau (default: 0.70)
  --no-ks                 Disable Shared Query-Aligned Key-Shift
  -h, --help              Show this help message

Examples:
  # 114M byte-level benchmark (auto 5% val split)
  galois-rs bench --preset 114m --train /path/to/train.bin --steps 500

  # 1B BPE (u16, vocab=50257) on 80 GB GPU
  galois-rs bench --preset 1b --train /data/fw_train.u16 --val /data/fw_val.u16 \
    --dtype u16 --vocab 50257 --steps 2000 --eval-every 500

  # 3B BPE (u16, vocab=50257) MES-KV vs FullCausal
  galois-rs bench --preset 3b --train /data/fw_train.u16 --val /data/fw_val.u16 \
    --dtype u16 --vocab 50257 --seq 4096 --batch 1 --accum 8 --steps 2000
"#
    );
}

pub fn run_generic_bench_cli(args: &[String]) {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_mes_bench_help();
        return;
    }

    // First pass: detect --preset so explicit flags override it cleanly
    let mut preset = "114m".to_string();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--preset" && i + 1 < args.len() {
            preset = args[i + 1].to_lowercase();
            i += 2;
        } else {
            i += 1;
        }
    }

    let (mut d_model, mut n_heads, mut n_layers, mut window, mut seq_len, mut batch, mut accum, mut lr, mut mes_stride) =
        match preset.as_str() {
            "38m"  => (512usize,  8usize,  12usize, 128usize, 4096usize, 1usize, 1usize, 2.0e-3f32, 3usize),
            "114m" => (768usize,  12usize, 16usize, 128usize, 4096usize, 1usize, 1usize, 1.5e-3f32, 4usize),
            "500m" => (1280usize, 20usize, 24usize, 128usize, 4096usize, 1usize, 2usize, 2.0e-4f32, 4usize),
            "1b"   => (2048usize, 32usize, 20usize, 128usize, 4096usize, 1usize, 4usize, 1.5e-4f32, 4usize),
            "3b"   => (2560usize, 40usize, 36usize, 128usize, 4096usize, 1usize, 8usize, 1.0e-4f32, 4usize),
            other => {
                eprintln!("Error: unknown --preset '{}' (expected: 38m, 114m, 500m, 1b, 3b)", other);
                std::process::exit(1);
            }
        };

    let mut train_path: Option<String> = None;
    let mut val_path: Option<String> = None;
    let mut dtype = "u8".to_string();
    let mut vocab_opt: Option<usize> = None;
    let mut steps = 500usize;
    let mut warmup_opt: Option<usize> = None;
    let mut eval_every = 0usize;
    let mut n_eval_wins = 8usize;
    let mut models_csv = "full,mes".to_string();
    let mut mes_cap = 256usize;
    let mut tau = 0.70f32;
    let mut do_extrap = true;
    let mut use_ks = true;
    let mut seed = 42u64;
    let mut save_dir: Option<String> = None;
    let mut save_every = 0usize;
    let mut resume_path: Option<String> = None;

    i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: usize, name: &str| -> &str {
            if idx + 1 >= args.len() {
                eprintln!("Error: {} requires a value", name);
                std::process::exit(1);
            }
            args[idx + 1].as_str()
        };
        match flag {
            "--preset" => { i += 2; }
            "--train" => { train_path = Some(next_val(i, flag).to_string()); i += 2; }
            "--val" => { val_path = Some(next_val(i, flag).to_string()); i += 2; }
            "--dtype" => { dtype = next_val(i, flag).to_lowercase(); i += 2; }
            "--vocab" => { vocab_opt = Some(next_val(i, flag).parse().expect("invalid --vocab")); i += 2; }
            "--d" => { d_model = next_val(i, flag).parse().expect("invalid --d"); i += 2; }
            "--heads" => { n_heads = next_val(i, flag).parse().expect("invalid --heads"); i += 2; }
            "--layers" => { n_layers = next_val(i, flag).parse().expect("invalid --layers"); i += 2; }
            "--window" => { window = next_val(i, flag).parse().expect("invalid --window"); i += 2; }
            "--seq" => { seq_len = next_val(i, flag).parse().expect("invalid --seq"); i += 2; }
            "--batch" => { batch = next_val(i, flag).parse().expect("invalid --batch"); i += 2; }
            "--accum" => { accum = next_val(i, flag).parse().expect("invalid --accum"); i += 2; }
            "--steps" => { steps = next_val(i, flag).parse().expect("invalid --steps"); i += 2; }
            "--lr" => { lr = next_val(i, flag).parse().expect("invalid --lr"); i += 2; }
            "--warmup" => { warmup_opt = Some(next_val(i, flag).parse().expect("invalid --warmup")); i += 2; }
            "--eval-every" => { eval_every = next_val(i, flag).parse().expect("invalid --eval-every"); i += 2; }
            "--eval-windows" => { n_eval_wins = next_val(i, flag).parse().expect("invalid --eval-windows"); i += 2; }
            "--models" => { models_csv = next_val(i, flag).to_lowercase(); i += 2; }
            "--mes-stride" => { mes_stride = next_val(i, flag).parse().expect("invalid --mes-stride"); i += 2; }
            "--mes-cap" => { mes_cap = next_val(i, flag).parse().expect("invalid --mes-cap"); i += 2; }
            "--tau" => { tau = next_val(i, flag).parse().expect("invalid --tau"); i += 2; }
            "--seed" => { seed = next_val(i, flag).parse().expect("invalid --seed"); i += 2; }
            "--save" | "--save-dir" => { save_dir = Some(next_val(i, flag).to_string()); i += 2; }
            "--save-every" => { save_every = next_val(i, flag).parse().expect("invalid --save-every"); i += 2; }
            "--resume" => { resume_path = Some(next_val(i, flag).to_string()); i += 2; }
            "--no-extrap" => { do_extrap = false; i += 1; }
            "--no-ks" => { use_ks = false; i += 1; }
            other => {
                eprintln!("Error: unknown option '{}' (run with --help for usage)", other);
                std::process::exit(1);
            }
        }
    }

    let train_path = match train_path {
        Some(p) => p,
        None => {
            eprintln!("Error: --train <path> is required (run with --help for usage)");
            std::process::exit(1);
        }
    };
    if d_model % n_heads != 0 {
        eprintln!("Error: --d ({}) must be divisible by --heads ({})", d_model, n_heads);
        std::process::exit(1);
    }
    let head_dim = d_model / n_heads;
    if head_dim != 64 {
        eprintln!(
            "Warning: head_dim={} (d={} / heads={}). MES-KV SMEM64 fast path is specialized for head_dim=64.",
            head_dim, d_model, n_heads
        );
    }
    if batch == 0 || accum == 0 || steps == 0 || mes_stride == 0 {
        eprintln!("Error: --batch, --accum, --steps, and --mes-stride must be >= 1");
        std::process::exit(1);
    }

    let vocab = vocab_opt.unwrap_or(match dtype.as_str() {
        "u8" => 256,
        "u16" => 50257,
        "u32" => 100277,
        other => panic!("unsupported --dtype '{}' (expected u8, u16, or u32)", other),
    });
    let warmup = warmup_opt.unwrap_or_else(|| (steps / 10).min(50).max(1));

    let mut train_shard = open_shard_by_dtype(&train_path, &dtype);
    let (train_end_tok, val_start_tok, val_end_tok, mut val_shard_opt) = if let Some(ref vp) = val_path {
        let vs = open_shard_by_dtype(vp, &dtype);
        let vn = vs.num_tokens;
        (train_shard.num_tokens, 0u64, vn, Some(vs))
    } else {
        let total = train_shard.num_tokens;
        let split = ((total as f64) * 0.95) as u64;
        (split, split, total, None)
    };

    let (val_1x, val_2x, val_4x) = {
        let vs: &mut TokenShard = val_shard_opt.as_mut().unwrap_or(&mut train_shard);
        let v1 = load_fixed_windows_range(vs, val_start_tok, val_end_tok, n_eval_wins, seq_len);
        let v2 = if do_extrap {
            load_fixed_windows_range(vs, val_start_tok, val_end_tok, (n_eval_wins / 2).max(1), seq_len * 2)
        } else {
            Vec::new()
        };
        let v4 = if do_extrap {
            load_fixed_windows_range(vs, val_start_tok, val_end_tok, (n_eval_wins / 4).max(1), seq_len * 4)
        } else {
            Vec::new()
        };
        (v1, v2, v4)
    };

    if val_1x.is_empty() {
        eprintln!(
            "Error: validation span ({} tokens) is too small for --seq {}",
            val_end_tok.saturating_sub(val_start_tok),
            seq_len
        );
        std::process::exit(1);
    }

    let n_mes_layers = (0..n_layers).filter(|&l| (l + 1) % mes_stride == 0).count();
    let mut specs: Vec<(String, &'static str, AttnKind, usize, Option<usize>)> = Vec::new();
    for tok in models_csv.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        match tok {
            "full" => specs.push((
                format!("FullCausal{}", if use_ks { " (+KS)" } else { "" }),
                "full",
                AttnKind::FullCausal,
                0,
                None,
            )),
            "swa" => specs.push((
                format!("SWA-Only (W={}{})", window, if use_ks { ",+KS" } else { "" }),
                "swa",
                AttnKind::MesKv,
                n_layers,
                None,
            )),
            "mes" => specs.push((
                format!(
                    "MES-KV ({}/{}, tau={:.2}{})",
                    n_mes_layers,
                    n_layers,
                    tau,
                    if use_ks { ",+KS" } else { "" }
                ),
                "mes",
                AttnKind::MesKv,
                0,
                Some(mes_stride),
            )),
            other => {
                eprintln!("Error: unknown model '{}' in --models (expected: full, swa, mes)", other);
                std::process::exit(1);
            }
        }
    }
    if specs.is_empty() {
        eprintln!("Error: --models produced no models to run");
        std::process::exit(1);
    }

    let tok_per_step = batch * accum * seq_len;
    println!("==========================================================================================");
    println!(
        "MES-BENCH (preset={}, d={}, H={} [hd={}], L={}, W={}, vocab={}, dtype={})",
        preset, d_model, n_heads, head_dim, n_layers, window, vocab, dtype
    );
    println!(
        "  Train: {} ({:.2}M tok) | Val: {} ({:.2}M tok)",
        train_path,
        train_end_tok as f64 / 1e6,
        val_path.as_deref().unwrap_or("<auto 5% tail>"),
        val_end_tok.saturating_sub(val_start_tok) as f64 / 1e6
    );
    println!(
        "  Opt  : seq={}, B={} x accum={} ({} tok/step), {} steps ({:.2}M tok), lr={:.2e}, warmup={}, seed={}",
        seq_len,
        batch,
        accum,
        tok_per_step,
        steps,
        (steps * tok_per_step) as f64 / 1e6,
        lr,
        warmup,
        seed
    );
    println!(
        "  Eval : 1x={} ({}w){}{} | MES-KV: stride={} ({}/{}L), C={}, tau={:.2}, KS={}",
        seq_len,
        val_1x.len(),
        if !val_2x.is_empty() { format!(", 2x={} ({}w)", seq_len * 2, val_2x.len()) } else { String::new() },
        if !val_4x.is_empty() { format!(", 4x={} ({}w)", seq_len * 4, val_4x.len()) } else { String::new() },
        mes_stride,
        n_mes_layers,
        n_layers,
        mes_cap,
        tau,
        use_ks
    );
    println!("==========================================================================================");

    if let Some(ref dir) = save_dir {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("failed to create --save dir '{}': {}", dir, e));
    }

    let mut summary: Vec<(String, f64, f64, f32, Option<f32>, Option<f32>, Option<f32>)> = Vec::new();
    let n_specs = specs.len();
    let max_off = train_end_tok.saturating_sub((seq_len + 1) as u64);

    for (spec_i, (name, tag, attn, swa_p, stride_opt)) in specs.iter().enumerate() {
        let cfg = make_cfg(vocab, d_model, n_heads, n_layers, window);
        let lut: Vec<usize> = (0..vocab).collect();
        let mut tr = FfnGridTrainer::new(cfg, seed, lut, *attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(*st);
        } else {
            tr.set_swa_prefix(*swa_p);
        }
        let is_mes = *attn == AttnKind::MesKv && (*swa_p < n_layers || stride_opt.is_some());
        if is_mes {
            tr.set_mes_ablation(mes_cap, tau, true, None);
        }
        if use_ks {
            tr.set_global_key_shift(true, 99);
        }
        let params_m = tr.num_params() as f64 / 1e6;

        let mut rng = Rng::new(seed.wrapping_add(2026));
        let mut start_step = 0usize;
        if let Some(ref rp) = resume_path {
            let p = std::path::Path::new(rp);
            let ckpt_file = if p.is_dir() {
                p.join(format!("{}_{}.ckpt", preset, tag)).to_string_lossy().into_owned()
            } else {
                rp.clone()
            };
            if std::path::Path::new(&ckpt_file).exists() {
                let mut muts = tr.state_mut();
                let (st, rstate) = crate::checkpoint::load_checkpoint(&ckpt_file, &mut muts)
                    .unwrap_or_else(|e| panic!("failed to load checkpoint '{}': {}", ckpt_file, e));
                tr.step_count = st;
                start_step = st;
                rng = Rng::from_state(rstate);
                println!("    [{}] resumed from {} @ step {}", name, ckpt_file, start_step);
            } else if !p.is_dir() {
                panic!("--resume file '{}' does not exist", ckpt_file);
            }
        }
        let ckpt_save_path = save_dir
            .as_ref()
            .map(|dir| std::path::Path::new(dir).join(format!("{}_{}.ckpt", preset, tag)).to_string_lossy().into_owned());

        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let run_steps = steps.saturating_sub(start_step);
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);
        let grad_scale = 1.0f32 / (accum as f32);

        for step in start_step..steps {
            let ts = Instant::now();
            tr.zero_grad();
            let mut step_loss = 0.0f32;
            for _ in 0..accum {
                let mut b_x = Vec::with_capacity(batch * seq_len);
                let mut b_y = Vec::with_capacity(batch * seq_len);
                for _ in 0..batch {
                    let off = rng.next_u64() % max_off.max(1);
                    let (x, y) = train_shard.read_window(off, seq_len).expect("mes-bench read");
                    b_x.extend_from_slice(&x);
                    b_y.extend_from_slice(&y);
                }
                step_loss += tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, grad_scale);
            }
            let cur_lr = cosine_lr(step, steps, lr, warmup);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let done_this_run = step + 1 - start_step;
            let cur_tps = (done_this_run * tok_per_step) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(step_loss / (accum as f32)), cur_tps);

            if eval_every > 0 && (step + 1) % eval_every == 0 && (step + 1) < steps {
                pb.status(&format!("eval @step {}...", step + 1));
                let v = eval_windows(&mut tr, &val_1x);
                println!(
                    "    [{}] step={:5}/{} ({:6.0} t/s, {:6.1}s) | val@1x={:.4}",
                    name,
                    step + 1,
                    steps,
                    cur_tps,
                    train_secs,
                    v
                );
            }
            if let Some(ref sp) = ckpt_save_path {
                if (save_every > 0 && (step + 1) % save_every == 0) || step + 1 == steps {
                    pb.status(&format!("saving ckpt @step {}...", step + 1));
                    backend::sync();
                    let refs = tr.state_refs();
                    crate::checkpoint::save_checkpoint(sp, step + 1, rng.state(), &refs)
                        .unwrap_or_else(|e| panic!("failed to save checkpoint '{}': {}", sp, e));
                    println!("    [{}] saved ckpt @ step {} -> {}", name, step + 1, sp);
                }
            }
        }

        pb.status("eval 1x/2x/4x...");
        let v1 = eval_windows(&mut tr, &val_1x);
        let v2 = if !val_2x.is_empty() { Some(eval_windows(&mut tr, &val_2x)) } else { None };
        let v4 = if !val_4x.is_empty() { Some(eval_windows(&mut tr, &val_4x)) } else { None };
        let v4_2c = if is_mes && !val_4x.is_empty() {
            pb.status(&format!("eval zero-shot C={} (4x)...", mes_cap * 2));
            tr.set_mes_ablation(mes_cap * 2, tau, true, None);
            Some(eval_windows(&mut tr, &val_4x))
        } else {
            None
        };
        pb.finish();

        let tok_s = if run_steps > 0 { (run_steps * tok_per_step) as f64 / train_secs.max(1e-6) } else { 0.0 };
        let s2 = v2.map(|v| format!(" | 2x={:.4}", v)).unwrap_or_default();
        let s4 = v4.map(|v| format!(" | 4x={:.4}", v)).unwrap_or_default();
        let s2c = v4_2c.map(|v| format!(" | C{}@4x={:.4}", mes_cap * 2, v)).unwrap_or_default();
        println!(
            "  {:<32} | {:7.2}M | {:6.0} t/s | 1x={:.4}{}{}{} ({:.1}s)",
            name,
            params_m,
            tok_s,
            v1,
            s2,
            s4,
            s2c,
            t0.elapsed().as_secs_f64()
        );
        summary.push((name.clone(), params_m, tok_s, v1, v2, v4, v4_2c));
    }

    if summary.len() >= 2 {
        let b1 = summary[0].3;
        let b2 = summary[0].4;
        let b4 = summary[0].5;
        println!("\n--- MES-BENCH Summary (Delta vs {}) ---", summary[0].0);
        for (name, pm, tps, v1, v2, v4, v4_2c) in &summary {
            let d2 = match (v2, b2) {
                (Some(a), Some(b)) => format!(" | 2x: {:.4} ({:+.4})", a, a - b),
                (Some(a), None) => format!(" | 2x: {:.4}", a),
                _ => String::new(),
            };
            let d4 = match (v4, b4) {
                (Some(a), Some(b)) => format!(" | 4x: {:.4} ({:+.4})", a, a - b),
                (Some(a), None) => format!(" | 4x: {:.4}", a),
                _ => String::new(),
            };
            let d2c = v4_2c.map(|v| format!(" | C{}@4x: {:.4}", mes_cap * 2, v)).unwrap_or_default();
            println!(
                "  {:<32} | {:7.2}M | {:6.0} t/s | 1x: {:.4} ({:+.4}){}{}{}",
                name, pm, tps, v1, v1 - b1, d2, d4, d2c
            );
        }
    }
}
