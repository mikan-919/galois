mod arena;
mod arch_arena;
mod backend;
mod bench_cli;
mod bpe;
mod byte_hnet;
mod cache;
mod checkpoint;
mod data;
mod deltastream_v11;
mod ffn_grid;
mod galois_engram;
mod galois_flagship;
mod galois_hnet;
mod galois_omega;
mod gga_bench;
mod hnet_arena;
mod hnet_sweet4;
mod icenet;
mod idea1_parasitic_tpr;
mod idea2_stiefel_tucker;
mod idea3_hybrid_labor;
mod idea4_gatesight_mes;
mod idea5_hnet_ube_factor;
mod infer;
mod lda_bench;
mod looped_comm;
mod req_board;
mod block_rr;
mod mes_paper_bench;
mod looped_mes_bench;
mod mes_bench;
mod mes_moe;
mod mhc_dsca;
mod model;
mod omega_core;
mod omni_hnet;
mod rc_muon_bench;
mod server;
mod spin_rope;
mod train;
mod tri_recur;

use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use data::TokenShard;
use model::{GaloisModel, LlamaModel, ModelConfig, Rng};
use train::{GaloisTrainer, LlamaTrainer};

fn argmax_last(logits: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn verify_suite(llama: &LlamaModel, galois: &GaloisModel) -> (f32, f32, f32, f32, f32) {
    backend::set_tf32(false);

    let mut rng = Rng::new(777);
    let xe = rng.normal_buf(16 * galois.cfg.dim, 1.0);
    let xo = rng.normal_buf(16 * galois.cfg.dim, 1.0);
    let (c, d) = galois.liftings[0].forward_lift(&xe, &xo, 16);
    let (xe_r, xo_r) = galois.liftings[0].inverse_lift(&c, &d, 16);
    let inv_err = max_abs_diff(&xe.to_vec(), &xe_r.to_vec()).max(max_abs_diff(&xo.to_vec(), &xo_r.to_vec()));
    assert!(inv_err < 1e-5, "Lifting invertibility failed: {:.3e}", inv_err);

    let v = galois.cfg.vocab_size;
    let x1: Vec<usize> = (0..65).map(|i| (i * 17 + 3) % v).collect();
    let mut x2 = x1.clone();
    for t in 32..65 {
        x2[t] = (x2[t] + 11) % v;
    }
    let l_o1 = llama.forward_full(&x1).to_vec();
    let l_o2 = llama.forward_full(&x2).to_vec();
    let llama_leak = max_abs_diff(&l_o1[..32 * v], &l_o2[..32 * v]);
    assert!(llama_leak < 1e-5, "Llama causality leak: {:.3e}", llama_leak);

    let g_o1 = galois.forward_full(&x1).to_vec();
    let g_o2 = galois.forward_full(&x2).to_vec();
    let galois_leak = max_abs_diff(&g_o1[..32 * v], &g_o2[..32 * v]);
    assert!(galois_leak < 1e-5, "Galois causality leak: {:.3e}", galois_leak);

    let w = galois.cfg.swa_window.unwrap_or(64);
    let l_pre = w + 19;
    let l_tot = l_pre + 25;
    let seq: Vec<usize> = (0..l_tot).map(|i| (i * 31 + 7) % v).collect();

    let l_full = llama.forward_full(&seq).to_vec();
    let mut l_cache = llama.alloc_cache(l_tot + 8);
    let l_pre_out = llama.forward_prefill(&seq[..l_pre], &mut l_cache).to_vec();
    let mut llama_eq = max_abs_diff(&l_pre_out, &l_full[(l_pre - 1) * v..l_pre * v]);
    for t in l_pre..l_tot {
        let st = llama.forward_step(seq[t], &mut l_cache).to_vec();
        llama_eq = llama_eq.max(max_abs_diff(&st, &l_full[t * v..(t + 1) * v]));
    }
    assert!(llama_eq < 1e-3, "Llama Prefill+Decode mismatch: {:.3e}", llama_eq);

    let g_full = galois.forward_full(&seq).to_vec();
    let mut g_cache = galois.alloc_cache(l_tot + 8);
    let g_pre_out = galois.forward_prefill(&seq[..l_pre], &mut g_cache).to_vec();
    let mut galois_eq = max_abs_diff(&g_pre_out, &g_full[(l_pre - 1) * v..l_pre * v]);
    for t in l_pre..l_tot {
        let st = galois.forward_step(seq[t], &mut g_cache).to_vec();
        galois_eq = galois_eq.max(max_abs_diff(&st, &g_full[t * v..(t + 1) * v]));
    }
    assert!(galois_eq < 1e-3, "Galois Prefill+Decode mismatch: {:.3e}", galois_eq);

    backend::set_tf32(true);
    (inv_err, llama_leak, galois_leak, llama_eq, galois_eq)
}

fn bench_llama(model: &LlamaModel, ctx_len: usize, decode_tokens: usize, repeats: usize) -> (f64, f64, f64) {
    let prompt: Vec<usize> = (0..ctx_len).map(|i| (i * 13 + 5) % model.cfg.vocab_size).collect();
    let max_len = ctx_len + decode_tokens + 8;

    let mut cache = model.alloc_cache(max_len);
    let mut tok = argmax_last(&model.forward_prefill(&prompt, &mut cache).to_vec());
    for _ in 0..2 {
        tok = argmax_last(&model.forward_step(tok, &mut cache).to_vec());
    }
    backend::sync();

    let mut pf_ms = Vec::with_capacity(repeats);
    let mut dc_ms = Vec::with_capacity(repeats);
    let mut kv_mb = 0.0;

    for _ in 0..repeats {
        let mut cache = model.alloc_cache(max_len);
        backend::sync();
        let t0 = Instant::now();
        let logits = model.forward_prefill(&prompt, &mut cache);
        backend::sync();
        pf_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let mut tok = argmax_last(&logits.to_vec());
        backend::sync();
        let t1 = Instant::now();
        for _ in 0..decode_tokens {
            let l = model.forward_step(tok, &mut cache);
            tok = argmax_last(&l.to_vec());
        }
        backend::sync();
        dc_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        kv_mb = (LlamaModel::cache_active_bytes(&cache) as f64) / (1024.0 * 1024.0);
    }

    pf_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dc_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (pf_ms[pf_ms.len() / 2], (decode_tokens as f64) / (dc_ms[dc_ms.len() / 2] / 1000.0), kv_mb)
}

fn bench_galois(model: &GaloisModel, ctx_len: usize, decode_tokens: usize, repeats: usize) -> (f64, f64, f64) {
    let prompt: Vec<usize> = (0..ctx_len).map(|i| (i * 13 + 5) % model.cfg.vocab_size).collect();
    let max_len = ctx_len + decode_tokens + 8;

    let mut cache = model.alloc_cache(max_len);
    let mut tok = argmax_last(&model.forward_prefill(&prompt, &mut cache).to_vec());
    for _ in 0..2 {
        tok = argmax_last(&model.forward_step(tok, &mut cache).to_vec());
    }
    backend::sync();

    let mut pf_ms = Vec::with_capacity(repeats);
    let mut dc_ms = Vec::with_capacity(repeats);
    let mut kv_mb = 0.0;

    for _ in 0..repeats {
        let mut cache = model.alloc_cache(max_len);
        backend::sync();
        let t0 = Instant::now();
        let logits = model.forward_prefill(&prompt, &mut cache);
        backend::sync();
        pf_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let mut tok = argmax_last(&logits.to_vec());
        backend::sync();
        let t1 = Instant::now();
        for _ in 0..decode_tokens {
            let l = model.forward_step(tok, &mut cache);
            tok = argmax_last(&l.to_vec());
        }
        backend::sync();
        dc_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        kv_mb = (cache.active_bytes() as f64) / (1024.0 * 1024.0);
    }

    pf_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dc_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (pf_ms[pf_ms.len() / 2], (decode_tokens as f64) / (dc_ms[dc_ms.len() / 2] / 1000.0), kv_mb)
}

fn cosine_lr(step: usize, total_steps: usize, max_lr: f32) -> f32 {
    let warmup = (total_steps / 20).max(1);
    if step < warmup {
        max_lr * ((step + 1) as f32 / warmup as f32)
    } else {
        let p = ((step - warmup) as f32 / (total_steps - warmup).max(1) as f32).min(1.0);
        max_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
    }
}

fn wsd_lr(step: usize, total_steps: usize, max_lr: f32) -> f32 {
    let warmup = (total_steps / 10).clamp(1, 500);
    let decay_start = (total_steps * 85) / 100;
    if step < warmup {
        max_lr * ((step + 1) as f32 / warmup as f32)
    } else if step < decay_start {
        max_lr
    } else {
        let p = ((step - decay_start) as f32 / (total_steps - decay_start).max(1) as f32).min(1.0);
        max_lr * (1.0 - 0.98 * p)
    }
}

fn append_csv(path: &Option<String>, step: usize, tokens: usize, loss: f32, val_loss: Option<f32>, lr: f32, tok_s: f64, elapsed_s: f64) {
    if let Some(p) = path {
        let need_header = !Path::new(p).exists();
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p) {
            if need_header {
                let _ = writeln!(f, "step,tokens,loss,val_loss,lr,tok_s,elapsed_s");
            }
            let v_str = val_loss.map(|v| format!("{:.6}", v)).unwrap_or_default();
            let _ = writeln!(f, "{},{},{:.6},{},{:.6e},{:.1},{:.2}", step, tokens, loss, v_str, lr, tok_s, elapsed_s);
            let _ = f.flush();
        }
    }
}

fn build_or_load_freq_lut(train_path: &Option<String>, vocab_size: usize) -> Vec<usize> {
    let lut_path = format!("data/freq_lut_{}.bin", vocab_size);
    if let Ok(bytes) = std::fs::read(&lut_path) {
        if bytes.len() == vocab_size * 4 {
            let mut lut = Vec::with_capacity(vocab_size);
            for c in bytes.chunks_exact(4) {
                lut.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize);
            }
            return lut;
        }
    }
    let mut counts = vec![0u64; vocab_size];
    if let Some(p) = train_path {
        if let Ok(mut f) = std::fs::File::open(p) {
            use std::io::Read;
            let mut buf = vec![0u8; 4 * 1024 * 1024]; // 2M tokens per read
            let max_tokens = 20_000_000usize;
            let mut seen = 0usize;
            while seen < max_tokens {
                let n = f.read(&mut buf).unwrap_or(0);
                if n < 2 { break; }
                for c in buf[..n & !1].chunks_exact(2) {
                    let id = u16::from_le_bytes([c[0], c[1]]) as usize;
                    if id < vocab_size { counts[id] += 1; }
                }
                seen += n / 2;
            }
        }
    }
    let mut order: Vec<usize> = (0..vocab_size).collect();
    order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));
    let mut tok_to_rank = vec![0usize; vocab_size];
    for (rank, &tok) in order.iter().enumerate() {
        tok_to_rank[tok] = rank;
    }
    if train_path.is_some() {
        let mut out = Vec::with_capacity(vocab_size * 4);
        for &r in &tok_to_rank {
            out.extend_from_slice(&(r as u32).to_le_bytes());
        }
        let _ = std::fs::write(lut_path, &out);
    }
    tok_to_rank
}

fn run_train_cli(args: &[String]) {
    let mut arch = "galois".to_string();
    let mut train_path: Option<String> = None;
    let mut val_path: Option<String> = None;
    let mut save_path: Option<String> = None;
    let mut resume_path: Option<String> = None;
    let mut log_csv: Option<String> = None;
    let mut dim = 768usize;
    let mut n_heads = 12usize;
    let mut n_layers = 12usize;
    let mut vocab_size = 50257usize;
    let mut seq_len = 2048usize;
    let mut batch_size = 4usize;   // micro-batch size (saturates Tensor Cores & SMs!)
    let mut grad_accum = 4usize;   // 4 x 4 x 2048 = 32,768 tok/step
    let mut steps = 74500usize;    // ~2.44B tokens (Chinchilla optimal for 122M!)
    let mut lr = 6.0e-4f32;
    let mut wd = 0.1f32;
    let mut grad_clip = 1.0f32;
    let mut log_every = 10usize;
    let mut eval_every = 250usize;
    let mut save_every = 1000usize;
    let mut max_minutes: Option<f64> = None;
    let mut outer_passes_opt: Option<usize> = None;
    let mut mtp_weight_opt: Option<f32> = None;
    let mut recycle_ffn_opt: Option<bool> = None;
    let mut use_relu2 = false;
    let mut use_canon = false;
    let mut use_v_res_opt: Option<bool> = None;
    let mut use_normuon = false;
    let mut adaptive_head = 0usize;
    let mut tail_rank = 192usize;
    let mut ffn_opt: Option<String> = None;
    let mut use_wsd = false;
    let mut stateful_kv = false;
    let mut train_stream = false;
    let mut grad_ckpt = false;
    let mut local_blocks = false;
    let mut surprise_scan = 0usize;
    let mut swa_prefix = 0usize;
    let mut loop_mode_str = String::from("none");
    let mut loop_iters = 1usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--arch" if i + 1 < args.len() => { arch = args[i + 1].clone(); i += 2; }
            "--train" if i + 1 < args.len() => { train_path = Some(args[i + 1].clone()); i += 2; }
            "--val" if i + 1 < args.len() => { val_path = Some(args[i + 1].clone()); i += 2; }
            "--save" if i + 1 < args.len() => { save_path = Some(args[i + 1].clone()); i += 2; }
            "--resume" if i + 1 < args.len() => { resume_path = Some(args[i + 1].clone()); i += 2; }
            "--log-csv" if i + 1 < args.len() => { log_csv = Some(args[i + 1].clone()); i += 2; }
            "--dim" if i + 1 < args.len() => { dim = args[i + 1].parse().unwrap(); i += 2; }
            "--heads" if i + 1 < args.len() => { n_heads = args[i + 1].parse().unwrap(); i += 2; }
            "--layers" if i + 1 < args.len() => { n_layers = args[i + 1].parse().unwrap(); i += 2; }
            "--vocab" if i + 1 < args.len() => { vocab_size = args[i + 1].parse().unwrap(); i += 2; }
            "--seq" if i + 1 < args.len() => { seq_len = args[i + 1].parse().unwrap(); i += 2; }
            "--batch" if i + 1 < args.len() => { batch_size = args[i + 1].parse().unwrap(); i += 2; }
            "--grad-accum" if i + 1 < args.len() => { grad_accum = args[i + 1].parse().unwrap(); i += 2; }
            "--steps" if i + 1 < args.len() => { steps = args[i + 1].parse().unwrap(); i += 2; }
            "--lr" if i + 1 < args.len() => { lr = args[i + 1].parse().unwrap(); i += 2; }
            "--wd" if i + 1 < args.len() => { wd = args[i + 1].parse().unwrap(); i += 2; }
            "--grad-clip" if i + 1 < args.len() => { grad_clip = args[i + 1].parse().unwrap(); i += 2; }
            "--log-every" if i + 1 < args.len() => { log_every = args[i + 1].parse().unwrap(); i += 2; }
            "--eval-every" if i + 1 < args.len() => { eval_every = args[i + 1].parse().unwrap(); i += 2; }
            "--save-every" if i + 1 < args.len() => { save_every = args[i + 1].parse().unwrap(); i += 2; }
            "--max-minutes" if i + 1 < args.len() => { max_minutes = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--outer-passes" if i + 1 < args.len() => { outer_passes_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--mtp-weight" if i + 1 < args.len() => { mtp_weight_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--recycle-detail-ffn" => { recycle_ffn_opt = Some(true); i += 1; }
            "--no-recycle-detail-ffn" => { recycle_ffn_opt = Some(false); i += 1; }
            "--relu2" => { use_relu2 = true; i += 1; }
            "--canon" => { use_canon = true; i += 1; }
            "--v-res" => { use_v_res_opt = Some(true); i += 1; }
            "--opt" if i + 1 < args.len() => { use_normuon = args[i + 1] == "muon" || args[i + 1] == "normuon"; i += 2; }
            "--adaptive-head" if i + 1 < args.len() => { adaptive_head = args[i + 1].parse().unwrap(); i += 2; }
            "--tail-rank" if i + 1 < args.len() => { tail_rank = args[i + 1].parse().unwrap(); i += 2; }
            "--ffn" if i + 1 < args.len() => { ffn_opt = Some(args[i + 1].clone()); i += 2; }
            "--wsd" => { use_wsd = true; i += 1; }
            "--stateful-kv" => { stateful_kv = true; i += 1; }
            "--train-stream" => { train_stream = true; i += 1; }
            "--grad-ckpt" => { grad_ckpt = true; i += 1; }
            "--local-blocks" => { local_blocks = true; i += 1; }
            "--surprise-scan" if i + 1 < args.len() => { surprise_scan = args[i + 1].parse().unwrap(); i += 2; }
            "--swa-prefix" if i + 1 < args.len() => { swa_prefix = args[i + 1].parse().unwrap(); i += 2; }
            "--loop-mode" if i + 1 < args.len() => { loop_mode_str = args[i + 1].clone(); i += 2; }
            "--loop-iters" if i + 1 < args.len() => { loop_iters = args[i + 1].parse().unwrap(); i += 2; }
            _ => { i += 1; }
        }
    }

    let (n_entry, n_exit, coarse_layers, coarse_loops, lifting_phases, def_outer, def_recycle, def_mtp, use_attn_gate, use_v_res, use_detail_mlp) = if arch == "galois4" {
        // Galois v4 (All 3 Margin-Spending Ideas):
        //   1. 2-Pass Staggered Outer-Loop (φ=0 -> φ=1) sharing all 122M weights (24 effective layers!)
        //   2. Dual-Scale Coarse FFN Weight Recycling on high-freq detail stream (0 extra matrix params!)
        //   3. Multi-Token Prediction (t+2) auxiliary loss during training (0 inference cost!)
        let rem = n_layers.saturating_sub(2).max(3);
        let nl2 = (rem / 5).max(1);
        let nl4 = (rem / 5).max(1);
        let nl8 = rem.saturating_sub(nl2 + nl4).max(1);
        (1usize, 1usize, vec![nl2, nl4, nl8], vec![1usize, 1usize, 1usize], vec![0usize], 2usize, true, 0.25f32, false, true, false)
    } else if arch == "galois3" {
        (3usize, 3usize, vec![2usize, 1usize], vec![1usize, 1usize], vec![0usize, 1usize], 1usize, false, 0.0f32, true, true, true)
    } else if arch == "galois2" {
        let rem = n_layers.saturating_sub(4).max(3);
        let nl8 = (rem / 4).max(1);
        let nl4 = (rem / 4).max(1);
        let nl2 = rem.saturating_sub(nl4 + nl8).max(1);
        (2usize, 2usize, vec![nl2, nl4, nl8], vec![1usize, 1usize, 3usize], vec![0usize], 1usize, false, 0.0f32, false, false, false)
    } else {
        let rem = n_layers.saturating_sub(2).max(3);
        let nl2 = (rem / 5).max(1);
        let nl4 = (rem / 5).max(1);
        let nl8 = rem.saturating_sub(nl2 + nl4).max(1);
        (1usize, 1usize, vec![nl2, nl4, nl8], vec![1usize, 1usize, 1usize], vec![0usize], 1usize, false, 0.0f32, false, false, false)
    };

    let cfg = ModelConfig {
        vocab_size,
        dim,
        n_heads,
        n_layers,
        n_entry,
        n_exit,
        coarse_layers,
        coarse_loops,
        lifting_phases,
        outer_passes: outer_passes_opt.unwrap_or(def_outer),
        recycle_detail_ffn: recycle_ffn_opt.unwrap_or(def_recycle),
        mtp_weight: mtp_weight_opt.unwrap_or(def_mtp),
        use_attn_gate,
        use_v_res: use_v_res_opt.unwrap_or(use_v_res),
        use_detail_mlp,
        use_relu2,
        use_canon,
        use_normuon,
        adaptive_head,
        tail_rank,
        coarse_scale_init: 0.8,
        even_gate_init: 0.5,
        swa_window: Some(256),
        rope_base: 10000.0,
    };

    let is_byte_mode = vocab_size <= 256 || arch == "byte_hnet";
    let mut train_shard = train_path.as_ref().map(|p| {
        if is_byte_mode { TokenShard::open_u8(p).expect("Failed to open --train u8 shard") }
        else { TokenShard::open(p).expect("Failed to open --train shard") }
    });
    let mut val_shard = val_path.as_ref().map(|p| {
        if is_byte_mode { TokenShard::open_u8(p).expect("Failed to open --val u8 shard") }
        else { TokenShard::open(p).expect("Failed to open --val shard") }
    });
    let mut rng = Rng::new(2026);
    let tok_per_step = batch_size * seq_len * grad_accum;

    println!("╭───────────────── Project Galois Rust+CUDA Trainer ─────────────────╮");
    println!("│ Backend : {:<56} │", backend::backend_name());
    println!("│ Arch    : {:<10} | d={}, H={}, L={} (coarse={:?})         │", arch, dim, n_heads, n_layers, cfg.coarse_layers);
    println!("│ Batch   : B={} x GA={} x L={} = {} tok/step                │", batch_size, grad_accum, seq_len, tok_per_step);
    println!("│ Budget  : {} steps = {:.2}B tokens                              │", steps, (steps * tok_per_step) as f64 / 1e9);
    if let Some(ref ts) = train_shard {
        println!("│ Dataset : {:.2}B train tokens (u16 shard)                        │", ts.num_tokens as f64 / 1e9);
    } else {
        println!("│ Dataset : synthetic pattern (pass --train data/train.bin)        │");
    }
    if let Some(ref sp) = save_path {
        println!("│ Ckpt    : {} (every {} steps, atomic save)       │", sp, save_every);
    }
    if let Some(ref cp) = log_csv {
        println!("│ CSV Log : {:<56} │", cp);
    }
    if let Some(mm) = max_minutes {
        println!("│ Limit   : {:<56} │", format!("{:.1} minutes (Wall-Clock auto-stop)", mm));
    }
    println!("╰────────────────────────────────────────────────────────────────────╯");

    let mut stdin_reader: Option<std::io::BufReader<std::io::Stdin>> = if train_stream {
        Some(std::io::BufReader::with_capacity(4 * 1024 * 1024, std::io::stdin()))
    } else {
        None
    };
    let mut read_stream_batch = |bsz: usize| -> (Vec<usize>, Vec<usize>) {
        use std::io::Read;
        let reader = stdin_reader.as_mut().expect("--train-stream stdin missing");
        let n_tok = seq_len + 1;
        let mut raw = vec![0u8; bsz * n_tok * 2];
        reader.read_exact(&mut raw).expect("EOF or error reading --train-stream u16 tokens from stdin");
        let mut bx = Vec::with_capacity(bsz * seq_len);
        let mut by = Vec::with_capacity(bsz * seq_len);
        for b in 0..bsz {
            let base = b * n_tok * 2;
            for k in 0..seq_len {
                let x_id = u16::from_le_bytes([raw[base + k * 2], raw[base + k * 2 + 1]]) as usize;
                let y_id = u16::from_le_bytes([raw[base + (k + 1) * 2], raw[base + (k + 1) * 2 + 1]]) as usize;
                bx.push(x_id % vocab_size);
                by.push(y_id % vocab_size);
            }
        }
        (bx, by)
    };

    let sample_batch = |shard: &mut Option<TokenShard>, rng: &mut Rng, bsz: usize| -> (Vec<usize>, Vec<usize>) {
        let mut bx = Vec::with_capacity(bsz * seq_len);
        let mut by = Vec::with_capacity(bsz * seq_len);
        for _ in 0..bsz {
            if let Some(s) = shard.as_mut() {
                let max_start = s.num_tokens - (seq_len as u64) - 1;
                let pos = rng.next_u64() % max_start.max(1);
                let (x, y) = s.read_window(pos, seq_len).expect("shard read error");
                bx.extend_from_slice(&x);
                by.extend_from_slice(&y);
            } else {
                let start = (rng.next_u64() as usize) % vocab_size;
                for k in 0..seq_len {
                    bx.push((start + k) % vocab_size);
                    by.push((start + k + 1) % vocab_size);
                }
            }
        }
        (bx, by)
    };

    // Fixed deterministic validation windows (16 x seq_len = 32K tokens, zero sampling jitter!)
    let mut val_rng = Rng::new(99999);
    let fixed_val_windows: Vec<(Vec<usize>, Vec<usize>)> = (0..16)
        .map(|_| sample_batch(&mut val_shard, &mut val_rng, 1))
        .collect();

    let t_run = Instant::now();
    let gscale = 1.0 / (grad_accum as f32);

    let is_ffn_grid = ffn_opt.is_some() && (arch == "llama" || arch == "gated_dsca" || arch == "lifting_dsca" || arch == "kvmerge_dsca" || arch == "kvmerge_unb" || arch == "mes_kv");
    if is_ffn_grid || arch == "galois_v2" || arch == "mhc_dsca" || arch == "tri_recur" || arch == "byte_hnet" || arch == "galois_engram" || arch == "bi_fwp" || arch == "gated_dsca" || arch == "lifting_dsca" || arch == "rev_mod" || arch == "sc_mor" {
        macro_rules! run_arena_loop {
            ($name:expr, $tr:expr) => {{
                let mut tr = $tr;
                let mut start_step = 0usize;
                if let Some(ref rp) = resume_path {
                    let mut muts = tr.state_mut();
                    let (st, rstate) = checkpoint::load_checkpoint(rp, &mut muts).expect("Failed to load --resume checkpoint");
                    tr.step_count = st;
                    start_step = st;
                    rng = Rng::from_state(rstate);
                    println!("Resumed {} from {} at step {} ({:.2}M params) [muon={}]", $name, rp, start_step, tr.num_params() as f64 / 1e6, cfg.use_normuon);
                } else {
                    println!("Initialized {} ({:.2}M params) [muon={}]", $name, tr.num_params() as f64 / 1e6, cfg.use_normuon);
                }
                let mut t_log = Instant::now();
                let mut last_log_step = start_step;
                let mut last_loss = 0.0f32;
                let mut last_tok_s = 0.0f64;
                let mut peak_vram = 0.0f32;
                for step in start_step..steps {
                    let cur_lr = if use_wsd { wsd_lr(step, steps, lr) } else { cosine_lr(step, steps, lr) };
                    let do_log = (step + 1) % log_every == 0 || step == start_step;
                    tr.zero_grad();
                    if do_log { backend::loss_reset(); }
                    let mut loss_cpu = 0.0f32;
                    let target_seqs = batch_size * grad_accum;
                    if surprise_scan > target_seqs {
                        let mut cands: Vec<(f32, Vec<usize>, Vec<usize>)> = Vec::with_capacity(surprise_scan);
                        for _ in 0..surprise_scan {
                            let (sx, sy) = if train_stream {
                                read_stream_batch(1)
                            } else {
                                sample_batch(&mut train_shard, &mut rng, 1)
                            };
                            let sl = tr.eval_loss(&sx, &sy);
                            cands.push((sl, sx, sy));
                        }
                        cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                        for ga in 0..grad_accum {
                            let mut bx = Vec::with_capacity(batch_size * seq_len);
                            let mut by = Vec::with_capacity(batch_size * seq_len);
                            for b in 0..batch_size {
                                let idx = ga * batch_size + b;
                                bx.extend_from_slice(&cands[idx].1);
                                by.extend_from_slice(&cands[idx].2);
                            }
                            loss_cpu += tr.forward_backward_batched_accum(&bx, &by, batch_size, seq_len, if do_log { gscale } else { 0.0 });
                        }
                    } else {
                        for _ in 0..grad_accum {
                            let (x, y) = if train_stream {
                                read_stream_batch(batch_size)
                            } else {
                                sample_batch(&mut train_shard, &mut rng, batch_size)
                            };
                            loss_cpu += tr.forward_backward_batched_accum(&x, &y, batch_size, seq_len, if do_log { gscale } else { 0.0 });
                        }
                    }
                    let gnorm = tr.step_opt(cur_lr, wd, gscale, grad_clip);
                    let cur_vram = backend::vram_used_mb();
                    if cur_vram > peak_vram { peak_vram = cur_vram; }
                    if do_log {
                        let loss_val = {
                            #[cfg(feature = "cuda")]
                            { let _ = loss_cpu; backend::loss_read() }
                            #[cfg(not(feature = "cuda"))]
                            { loss_cpu }
                        };
                        let el = t_log.elapsed().as_secs_f64();
                        let n_steps = (step + 1) - last_log_step;
                        let tok_s = ((n_steps * tok_per_step) as f64) / el.max(1e-6);
                        last_loss = loss_val;
                        last_tok_s = tok_s;
                        println!("step {:>6}/{} | loss {:.4} | gnorm {:.2} | lr {:.2e} | {:>8.0} tok/s | vram {:.0} MB", step + 1, steps, loss_val, gnorm, cur_lr, tok_s, peak_vram);
                        append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, loss_val, None, cur_lr, tok_s, t_run.elapsed().as_secs_f64());
                        t_log = Instant::now();
                        last_log_step = step + 1;
                    }
                    if (step + 1) % eval_every == 0 {
                        let mut vloss = 0.0f32;
                        let n_val = fixed_val_windows.len() as f32;
                        for (vx, vy) in &fixed_val_windows {
                            vloss += tr.eval_loss(vx, vy) / n_val;
                        }
                        if is_byte_mode {
                            println!("  [val @ step {}] val_loss = {:.4} (bpb = {:.4}) | peak_vram = {:.0} MB", step + 1, vloss, vloss / std::f32::consts::LN_2, peak_vram);
                        } else {
                            println!("  [val @ step {}] val_loss = {:.4} | peak_vram = {:.0} MB", step + 1, vloss, peak_vram);
                        }
                        append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, last_loss, Some(vloss), cur_lr, last_tok_s, t_run.elapsed().as_secs_f64());
                        t_log = Instant::now();
                        last_log_step = step + 1;
                    }
                    let time_up = max_minutes.map(|mm| t_run.elapsed().as_secs_f64() >= mm * 60.0).unwrap_or(false);
                    if (time_up || step + 1 == steps) && (step + 1) % eval_every != 0 {
                        let mut vloss = 0.0f32;
                        let n_val = fixed_val_windows.len() as f32;
                        for (vx, vy) in &fixed_val_windows {
                            vloss += tr.eval_loss(vx, vy) / n_val;
                        }
                        if is_byte_mode {
                            println!("  [final val @ step {}] val_loss = {:.4} (bpb = {:.4}, {:.1} min) | peak_vram = {:.0} MB", step + 1, vloss, vloss / std::f32::consts::LN_2, t_run.elapsed().as_secs_f64() / 60.0, peak_vram);
                        } else {
                            println!("  [final val @ step {}] val_loss = {:.4} ({:.1} min) | peak_vram = {:.0} MB", step + 1, vloss, t_run.elapsed().as_secs_f64() / 60.0, peak_vram);
                        }
                        append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, last_loss, Some(vloss), cur_lr, last_tok_s, t_run.elapsed().as_secs_f64());
                    }
                    if let Some(ref sp) = save_path {
                        if (save_every > 0 && (step + 1) % save_every == 0) || step + 1 == steps || time_up {
                            backend::sync();
                            let refs = tr.state_refs();
                            checkpoint::save_checkpoint(sp, step + 1, rng.state(), &refs).expect("failed to save checkpoint");
                            println!("  [ckpt @ step {}] saved full state -> {}", step + 1, sp);
                            t_log = Instant::now();
                            last_log_step = step + 1;
                        }
                    }
                    if time_up {
                        println!("Reached --max-minutes limit ({:.1} min). Stopping cleanly.", max_minutes.unwrap());
                        break;
                    }
                }
            }};
        }
        if arch == "galois_v2" || arch == "mhc_dsca" {
            let lut = if cfg.adaptive_head > 0 {
                build_or_load_freq_lut(&train_path, cfg.vocab_size)
            } else {
                (0..cfg.vocab_size).collect()
            };
            let tr = mhc_dsca::MhcDscaTrainer::new(cfg.clone(), 42, lut);
            run_arena_loop!("GaloisV2 (mHC 4-Stream x Gated-DSCA x Engram v2)", tr);
            return;
        }
        if arch == "tri_recur" {
            let lut = if cfg.adaptive_head > 0 {
                build_or_load_freq_lut(&train_path, cfg.vocab_size)
            } else {
                (0..cfg.vocab_size).collect()
            };
            let tr = tri_recur::TriRecurTrainer::new(cfg.clone(), 42, lut);
            run_arena_loop!("Tri-Memory (SWA+DeltaRule+Engram v2) x Recurrent-Depth Core", tr);
            return;
        }
        if arch == "byte_hnet" {
            let tr = byte_hnet::ByteHnetTrainer::new(cfg.clone(), 42);
            run_arena_loop!("Byte-Native H-Net x Gated-DSCA x Byte-Engram v2", tr);
            return;
        }
        if arch == "galois_engram" {
            let lut = if cfg.adaptive_head > 0 {
                build_or_load_freq_lut(&train_path, cfg.vocab_size)
            } else {
                (0..cfg.vocab_size).collect()
            };
            let tr = galois_engram::GaloisEngramTrainer::new(cfg.clone(), 42, lut);
            run_arena_loop!("Galois-Engram (Adaptive Lifting)", tr);
            return;
        }
        if is_ffn_grid {
            let ffn_name = ffn_opt.as_deref().unwrap();
            let ffn_kind = ffn_grid::FfnKind::from_str(ffn_name)
                .expect("Unknown --ffn (expected relu2|shared_moe|looped_ffn|block_pkm)");
            let attn_kind = match arch.as_str() {
                "llama" => ffn_grid::AttnKind::FullCausal,
                "gated_dsca" => ffn_grid::AttnKind::GatedDsca,
                "lifting_dsca" => ffn_grid::AttnKind::LiftingDsca,
                "kvmerge_dsca" => ffn_grid::AttnKind::KvMergeDsca,
                "kvmerge_unb" => ffn_grid::AttnKind::KvMergeUnb,
                "mes_kv" => ffn_grid::AttnKind::MesKv,
                _ => unreachable!(),
            };
            let lut = if cfg.adaptive_head > 0 {
                build_or_load_freq_lut(&train_path, cfg.vocab_size)
            } else {
                (0..cfg.vocab_size).collect()
            };
            let mut tr = ffn_grid::FfnGridTrainer::new(cfg.clone(), 42, lut, attn_kind, ffn_kind);
            if grad_ckpt {
                tr.grad_ckpt = true;
            }
            if local_blocks {
                tr.local_blocks = true;
            }
            if swa_prefix > 0 {
                tr.set_swa_prefix(swa_prefix);
                println!("Enabled SWA-prefix: first {} layers pure SWA, remaining {} layers full attention/kvmerge", swa_prefix, cfg.n_layers.saturating_sub(swa_prefix));
            }
            let lm = match loop_mode_str.as_str() {
                "shared" | "shared_bank" => ffn_grid::LoopMode::SharedBank,
                "full" | "full_write" => ffn_grid::LoopMode::FullWrite,
                _ => ffn_grid::LoopMode::None,
            };
            if lm != ffn_grid::LoopMode::None && loop_iters > 1 {
                tr.loop_mode = lm;
                tr.loop_iters = loop_iters;
                println!("Enabled Looped MES-KV: mode={:?}, K_train={}", lm, loop_iters);
            }
            if stateful_kv {
                tr.enable_stateful_kv(batch_size, 4096);
                let mut start_step = 0usize;
                if let Some(ref rp) = resume_path {
                    let mut muts = tr.state_mut();
                    let (st, rstate) = checkpoint::load_checkpoint(rp, &mut muts).expect("Failed to load --resume checkpoint");
                    tr.step_count = st;
                    start_step = st;
                    rng = Rng::from_state(rstate);
                }
                println!("Initialized Grid({}+{}) [stateful_kv=true, bank_cap=4096, muon={}] ({:.2}M params)",
                    arch, ffn_kind.as_str(), cfg.use_normuon, tr.num_params() as f64 / 1e6);
                let mut stream_pos: Vec<u64> = if let Some(ref s) = train_shard {
                    let stride = (s.num_tokens / (batch_size as u64)).max(1);
                    (0..batch_size).map(|b| (b as u64) * stride).collect()
                } else {
                    vec![0; batch_size]
                };
                let mut prev_had_eot: Vec<i32> = vec![1; batch_size];
                let mut t_log = Instant::now();
                let mut last_log_step = start_step;
                let mut last_loss = 0.0f32;
                let mut last_tok_s = 0.0f64;
                let mut peak_vram = 0.0f32;
                let mut inherit_cnt = 0usize;
                let mut total_lanes = 0usize;
                for step in start_step..steps {
                    let cur_lr = if use_wsd { wsd_lr(step, steps, lr) } else { cosine_lr(step, steps, lr) };
                    let do_log = (step + 1) % log_every == 0 || step == start_step;
                    tr.zero_grad();
                    if do_log { backend::loss_reset(); }
                    let mut loss_cpu = 0.0f32;
                    for _ in 0..grad_accum {
                        let mut bx = Vec::with_capacity(batch_size * seq_len);
                        let mut by = Vec::with_capacity(batch_size * seq_len);
                        let reset_lanes = prev_had_eot.clone();
                        for b in 0..batch_size {
                            if reset_lanes[b] == 0 { inherit_cnt += 1; }
                            total_lanes += 1;
                            if let Some(s) = train_shard.as_mut() {
                                if stream_pos[b] + (seq_len as u64) + 1 > s.num_tokens {
                                    stream_pos[b] = 0;
                                }
                                let (x, y) = s.read_window(stream_pos[b], seq_len).expect("shard read error");
                                stream_pos[b] += seq_len as u64;
                                prev_had_eot[b] = if x.iter().any(|&t| t == 50256) { 1 } else { 0 };
                                bx.extend_from_slice(&x);
                                by.extend_from_slice(&y);
                            } else {
                                for k in 0..seq_len {
                                    bx.push(((stream_pos[b] as usize) + k) % vocab_size);
                                    by.push(((stream_pos[b] as usize) + k + 1) % vocab_size);
                                }
                                stream_pos[b] += seq_len as u64;
                                prev_had_eot[b] = 0;
                            }
                        }
                        tr.set_reset_lanes(&reset_lanes);
                        loss_cpu += tr.forward_backward_batched_accum(&bx, &by, batch_size, seq_len, if do_log { gscale } else { 0.0 });
                    }
                    let gnorm = tr.step_opt(cur_lr, wd, gscale, grad_clip);
                    let cur_vram = backend::vram_used_mb();
                    if cur_vram > peak_vram { peak_vram = cur_vram; }
                    if do_log {
                        let loss_val = {
                            #[cfg(feature = "cuda")]
                            { let _ = loss_cpu; backend::loss_read() }
                            #[cfg(not(feature = "cuda"))]
                            { loss_cpu }
                        };
                        let el = t_log.elapsed().as_secs_f64();
                        let n_steps = (step + 1) - last_log_step;
                        let tok_s = ((n_steps * tok_per_step) as f64) / el.max(1e-6);
                        last_loss = loss_val;
                        last_tok_s = tok_s;
                        let inh_pct = 100.0 * (inherit_cnt as f64) / (total_lanes.max(1) as f64);
                        println!("step {:>6}/{} | loss {:.4} | gnorm {:.2} | lr {:.2e} | {:>8.0} tok/s | vram {:.0} MB | inherit {:.1}%",
                            step + 1, steps, loss_val, gnorm, cur_lr, tok_s, peak_vram, inh_pct);
                        append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, loss_val, None, cur_lr, tok_s, t_run.elapsed().as_secs_f64());
                        t_log = Instant::now();
                        last_log_step = step + 1;
                    }
                    if (step + 1) % eval_every == 0 {
                        let mut vloss = 0.0f32;
                        let n_val = fixed_val_windows.len() as f32;
                        for (vx, vy) in &fixed_val_windows {
                            vloss += tr.eval_loss(vx, vy) / n_val;
                        }
                        println!("  [val @ step {}] val_loss = {:.4} | peak_vram = {:.0} MB", step + 1, vloss, peak_vram);
                        append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, last_loss, Some(vloss), cur_lr, last_tok_s, t_run.elapsed().as_secs_f64());
                        t_log = Instant::now();
                        last_log_step = step + 1;
                    }
                    let time_up = max_minutes.map(|mm| t_run.elapsed().as_secs_f64() >= mm * 60.0).unwrap_or(false);
                    if (time_up || step + 1 == steps) && (step + 1) % eval_every != 0 {
                        let mut vloss = 0.0f32;
                        let n_val = fixed_val_windows.len() as f32;
                        for (vx, vy) in &fixed_val_windows {
                            vloss += tr.eval_loss(vx, vy) / n_val;
                        }
                        println!("  [final val @ step {}] val_loss = {:.4} ({:.1} min) | peak_vram = {:.0} MB",
                            step + 1, vloss, t_run.elapsed().as_secs_f64() / 60.0, peak_vram);
                        append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, last_loss, Some(vloss), cur_lr, last_tok_s, t_run.elapsed().as_secs_f64());
                    }
                    if let Some(ref sp) = save_path {
                        if (save_every > 0 && (step + 1) % save_every == 0) || step + 1 == steps || time_up {
                            backend::sync();
                            let refs = tr.state_refs();
                            checkpoint::save_checkpoint(sp, step + 1, rng.state(), &refs).expect("failed to save checkpoint");
                            println!("  [ckpt @ step {}] saved full state -> {}", step + 1, sp);
                            t_log = Instant::now();
                            last_log_step = step + 1;
                        }
                    }
                    if time_up {
                        println!("Reached --max-minutes limit ({:.1} min). Stopping cleanly.", max_minutes.unwrap());
                        break;
                    }
                }
                return;
            }
            let label = format!("Grid({}+{})", arch, ffn_kind.as_str());
            run_arena_loop!(label, &mut tr);
            if tr.loop_mode != ffn_grid::LoopMode::None && tr.loop_iters > 1 {
                let saved_k = tr.loop_iters;
                let n_val = fixed_val_windows.len() as f32;
                print!("  [Test-Time Loop Extrapolation val_loss]:");
                for &ke in &[1usize, 2, 3, 4, 5, 6] {
                    tr.loop_iters = ke;
                    let mut vl = 0.0f32;
                    for (vx, vy) in &fixed_val_windows {
                        vl += tr.eval_loss(vx, vy) / n_val;
                    }
                    print!(" K={}={:.4}", ke, vl);
                }
                println!();
                tr.loop_iters = saved_k;
            }
            return;
        }
        match arch.as_str() {
            "bi_fwp" => {
                let lut = if cfg.adaptive_head > 0 {
                    build_or_load_freq_lut(&train_path, cfg.vocab_size)
                } else {
                    (0..cfg.vocab_size).collect()
                };
                let tr = arena::BiFwpTrainer::new(cfg.clone(), 42, lut);
                let name = format!("Bi-FWP v2 (WY-TC, L={})", tr.n_layers());
                run_arena_loop!(name, tr);
            }
            "gated_dsca" => {
                let lut = if cfg.adaptive_head > 0 {
                    build_or_load_freq_lut(&train_path, cfg.vocab_size)
                } else {
                    (0..cfg.vocab_size).collect()
                };
                let tr = arena::GatedDscaTrainer::new(cfg.clone(), 42, lut, false);
                run_arena_loop!("Gated-DSCA v2", tr);
            }
            "lifting_dsca" => {
                let lut = if cfg.adaptive_head > 0 {
                    build_or_load_freq_lut(&train_path, cfg.vocab_size)
                } else {
                    (0..cfg.vocab_size).collect()
                };
                let tr = arena::GatedDscaTrainer::new(cfg.clone(), 42, lut, true);
                run_arena_loop!("Lifting-DSCA", tr);
            }
            "rev_mod" => {
                let tr = arena::RevCouplingTrainer::new(cfg.clone(), 42);
                let name = format!("Rev-Coupling (L={})", tr.n_layers());
                run_arena_loop!(name, tr);
            }
            _ => {
                let tr = arena::ScMorTrainer::new(cfg.clone(), 42);
                run_arena_loop!("SC-MoR", tr);
            }
        }
        return;
    }

    if arch == "llama" {
        let lut = if cfg.adaptive_head > 0 {
            build_or_load_freq_lut(&train_path, cfg.vocab_size)
        } else {
            (0..cfg.vocab_size).collect()
        };
        let mut tr = LlamaTrainer::new(LlamaModel::new_with_lut(cfg, 42, lut));
        let mut start_step = 0usize;
        if let Some(ref rp) = resume_path {
            let mut muts = tr.state_mut();
            let (st, rstate) = checkpoint::load_checkpoint(rp, &mut muts).expect("Failed to load --resume checkpoint");
            tr.step_count = st;
            start_step = st;
            rng = Rng::from_state(rstate);
            println!("Resumed Llama++ from {} at step {} ({:.2}M params)", rp, start_step, tr.model.num_params() as f64 / 1e6);
        } else {
            println!("Initialized Llama++ ({:.2}M params) [relu2={}, canon={}, v_res={}, muon={}, adapt_head={}/r={}]",
                tr.model.num_params() as f64 / 1e6, tr.model.cfg.use_relu2, tr.model.cfg.use_canon,
                tr.model.cfg.use_v_res, tr.model.cfg.use_normuon, tr.model.cfg.adaptive_head, tr.model.cfg.tail_rank);
        }
        let mut t_log = Instant::now();
        let mut last_log_step = start_step;
        let mut last_loss = 0.0f32;
        let mut last_tok_s = 0.0f64;
        let mut peak_vram = 0.0f32;

        for step in start_step..steps {
            let cur_lr = cosine_lr(step, steps, lr);
            let do_log = (step + 1) % log_every == 0 || step == start_step;
            tr.zero_grad();
            if do_log { backend::loss_reset(); }
            let mut loss_cpu = 0.0f32;
            for _ in 0..grad_accum {
                let (x, y) = sample_batch(&mut train_shard, &mut rng, batch_size);
                loss_cpu += tr.forward_backward_batched_accum(&x, &y, batch_size, seq_len, if do_log { gscale } else { 0.0 });
            }
            let gnorm = tr.step_adamw(cur_lr, wd, gscale, grad_clip);
            let cur_vram = backend::vram_used_mb();
            if cur_vram > peak_vram { peak_vram = cur_vram; }

            if do_log {
                let loss_val = {
                    #[cfg(feature = "cuda")]
                    { let _ = loss_cpu; backend::loss_read() }
                    #[cfg(not(feature = "cuda"))]
                    { loss_cpu }
                };
                let el = t_log.elapsed().as_secs_f64();
                let n_steps = (step + 1) - last_log_step;
                let tok_s = ((n_steps * tok_per_step) as f64) / el.max(1e-6);
                last_loss = loss_val;
                last_tok_s = tok_s;
                println!("step {:>6}/{} | loss {:.4} | gnorm {:.2} | lr {:.2e} | {:>8.0} tok/s | vram {:.0} MB", step + 1, steps, loss_val, gnorm, cur_lr, tok_s, peak_vram);
                append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, loss_val, None, cur_lr, tok_s, t_run.elapsed().as_secs_f64());
                t_log = Instant::now();
                last_log_step = step + 1;
            }
            if (step + 1) % eval_every == 0 {
                let mut vloss = 0.0f32;
                let n_val = fixed_val_windows.len() as f32;
                for (vx, vy) in &fixed_val_windows {
                    vloss += tr.eval_loss(vx, vy) / n_val;
                }
                println!("  [val @ step {}] val_loss = {:.4}", step + 1, vloss);
                append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, last_loss, Some(vloss), cur_lr, last_tok_s, t_run.elapsed().as_secs_f64());
                t_log = Instant::now();
                last_log_step = step + 1;
            }
            let time_up = max_minutes.map(|mm| t_run.elapsed().as_secs_f64() >= mm * 60.0).unwrap_or(false);
            if time_up && (step + 1) % eval_every != 0 {
                let mut vloss = 0.0f32;
                let n_val = fixed_val_windows.len() as f32;
                for (vx, vy) in &fixed_val_windows {
                    vloss += tr.eval_loss(vx, vy) / n_val;
                }
                println!("  [final val @ step {}] val_loss = {:.4} ({:.1} min)", step + 1, vloss, t_run.elapsed().as_secs_f64() / 60.0);
                append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, last_loss, Some(vloss), cur_lr, last_tok_s, t_run.elapsed().as_secs_f64());
            }
            if let Some(ref sp) = save_path {
                if (save_every > 0 && (step + 1) % save_every == 0) || step + 1 == steps || time_up {
                    backend::sync();
                    let refs = tr.state_refs();
                    checkpoint::save_checkpoint(sp, step + 1, rng.state(), &refs).expect("failed to save checkpoint");
                    println!("  [ckpt @ step {}] saved full state -> {}", step + 1, sp);
                    t_log = Instant::now();
                    last_log_step = step + 1;
                }
            }
            if time_up {
                println!("Reached --max-minutes limit ({:.1} min). Stopping cleanly.", max_minutes.unwrap());
                break;
            }
        }
    } else {
        let mut tr = GaloisTrainer::new(GaloisModel::new(cfg, 42));
        let mut start_step = 0usize;
        if let Some(ref rp) = resume_path {
            let mut muts = tr.state_mut();
            let (st, rstate) = checkpoint::load_checkpoint(rp, &mut muts).expect("Failed to load --resume checkpoint");
            tr.step_count = st;
            start_step = st;
            rng = Rng::from_state(rstate);
            println!("Resumed Galois v1.0 from {} at step {} ({:.2}M params)", rp, start_step, tr.model.num_params() as f64 / 1e6);
        } else {
            println!("Initialized {} ({:.2}M params, passes={}, recycle_ffn={}, mtp={}, clip={})", arch, tr.model.num_params() as f64 / 1e6, tr.model.cfg.outer_passes, tr.model.cfg.recycle_detail_ffn, tr.model.cfg.mtp_weight, grad_clip);
        }
        let mut t_log = Instant::now();
        let mut last_log_step = start_step;
        let mut last_loss = 0.0f32;
        let mut last_tok_s = 0.0f64;

        for step in start_step..steps {
            let cur_lr = cosine_lr(step, steps, lr);
            let do_log = (step + 1) % log_every == 0 || step == start_step;
            tr.zero_grad();
            if do_log { backend::loss_reset(); }
            let mut loss_cpu = 0.0f32;
            for _ in 0..grad_accum {
                let (x, y) = sample_batch(&mut train_shard, &mut rng, batch_size);
                loss_cpu += tr.forward_backward_batched_accum(&x, &y, batch_size, seq_len, if do_log { gscale } else { 0.0 });
            }
            let gnorm = tr.step_adamw(cur_lr, wd, gscale, grad_clip);

            if do_log {
                let loss_val = {
                    #[cfg(feature = "cuda")]
                    { let _ = loss_cpu; backend::loss_read() }
                    #[cfg(not(feature = "cuda"))]
                    { loss_cpu }
                };
                let el = t_log.elapsed().as_secs_f64();
                let n_steps = (step + 1) - last_log_step;
                let tok_s = ((n_steps * tok_per_step) as f64) / el.max(1e-6);
                last_loss = loss_val;
                last_tok_s = tok_s;
                println!("step {:>6}/{} | loss {:.4} | gnorm {:.2} | lr {:.2e} | {:>8.0} tok/s", step + 1, steps, loss_val, gnorm, cur_lr, tok_s);
                append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, loss_val, None, cur_lr, tok_s, t_run.elapsed().as_secs_f64());
                t_log = Instant::now();
                last_log_step = step + 1;
            }
            if (step + 1) % eval_every == 0 {
                let mut vloss = 0.0f32;
                let n_val = fixed_val_windows.len() as f32;
                for (vx, vy) in &fixed_val_windows {
                    vloss += tr.eval_loss(vx, vy) / n_val;
                }
                println!("  [val @ step {}] val_loss = {:.4}", step + 1, vloss);
                append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, last_loss, Some(vloss), cur_lr, last_tok_s, t_run.elapsed().as_secs_f64());
                t_log = Instant::now();
                last_log_step = step + 1;
            }
            let time_up = max_minutes.map(|mm| t_run.elapsed().as_secs_f64() >= mm * 60.0).unwrap_or(false);
            if time_up && (step + 1) % eval_every != 0 {
                let mut vloss = 0.0f32;
                let n_val = fixed_val_windows.len() as f32;
                for (vx, vy) in &fixed_val_windows {
                    vloss += tr.eval_loss(vx, vy) / n_val;
                }
                println!("  [final val @ step {}] val_loss = {:.4} ({:.1} min)", step + 1, vloss, t_run.elapsed().as_secs_f64() / 60.0);
                append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, last_loss, Some(vloss), cur_lr, last_tok_s, t_run.elapsed().as_secs_f64());
            }
            if let Some(ref sp) = save_path {
                if (save_every > 0 && (step + 1) % save_every == 0) || step + 1 == steps || time_up {
                    backend::sync();
                    let refs = tr.state_refs();
                    checkpoint::save_checkpoint(sp, step + 1, rng.state(), &refs).expect("failed to save checkpoint");
                    println!("  [ckpt @ step {}] saved full state -> {}", step + 1, sp);
                    t_log = Instant::now();
                    last_log_step = step + 1;
                }
            }
            if time_up {
                println!("Reached --max-minutes limit ({:.1} min). Stopping cleanly.", max_minutes.unwrap());
                break;
            }
        }
    }
}

fn run_generate_cli(args: &[String]) {
    let mut arch = "gated_dsca".to_string();
    let mut ffn = "engram_v2".to_string();
    let mut ckpt_path = String::new();
    let mut val_path: Option<String> = None;
    let mut prompt_ids_str = String::new();
    let mut dim = 768usize;
    let mut n_heads = 12usize;
    let mut n_layers = 12usize;
    let vocab_size = 50257usize;
    let mut seq_len = 2048usize;
    let mut adaptive_head = 8192usize;
    let mut tail_rank = 256usize;
    let mut max_tokens = 96usize;
    let mut temp = 0.8f32;
    let mut top_k = 40usize;
    let mut seed = 1234u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--arch" if i + 1 < args.len() => { arch = args[i + 1].clone(); i += 2; }
            "--ffn" if i + 1 < args.len() => { ffn = args[i + 1].clone(); i += 2; }
            "--ckpt" if i + 1 < args.len() => { ckpt_path = args[i + 1].clone(); i += 2; }
            "--val" if i + 1 < args.len() => { val_path = Some(args[i + 1].clone()); i += 2; }
            "--prompt-ids" if i + 1 < args.len() => { prompt_ids_str = args[i + 1].clone(); i += 2; }
            "--dim" if i + 1 < args.len() => { dim = args[i + 1].parse().unwrap(); i += 2; }
            "--heads" if i + 1 < args.len() => { n_heads = args[i + 1].parse().unwrap(); i += 2; }
            "--layers" if i + 1 < args.len() => { n_layers = args[i + 1].parse().unwrap(); i += 2; }
            "--seq" if i + 1 < args.len() => { seq_len = args[i + 1].parse().unwrap(); i += 2; }
            "--adaptive-head" if i + 1 < args.len() => { adaptive_head = args[i + 1].parse().unwrap(); i += 2; }
            "--tail-rank" if i + 1 < args.len() => { tail_rank = args[i + 1].parse().unwrap(); i += 2; }
            "--max-tokens" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap(); i += 2; }
            "--temp" if i + 1 < args.len() => { temp = args[i + 1].parse().unwrap(); i += 2; }
            "--top-k" if i + 1 < args.len() => { top_k = args[i + 1].parse().unwrap(); i += 2; }
            "--seed" if i + 1 < args.len() => { seed = args[i + 1].parse().unwrap(); i += 2; }
            _ => { i += 1; }
        }
    }
    let cfg = ModelConfig {
        vocab_size, dim, n_heads, n_layers, n_entry: 1, n_exit: 1,
        coarse_layers: vec![2, 2, 6], coarse_loops: vec![1, 1, 1], lifting_phases: vec![0],
        outer_passes: 1, recycle_detail_ffn: false, mtp_weight: 0.0,
        use_attn_gate: false, use_v_res: true, use_detail_mlp: false,
        use_relu2: false, use_canon: false, use_normuon: true,
        adaptive_head, tail_rank, coarse_scale_init: 0.8, even_gate_init: 0.5,
        swa_window: Some(256), rope_base: 10000.0,
    };
    let lut = if adaptive_head > 0 { build_or_load_freq_lut(&None, vocab_size) } else { (0..vocab_size).collect() };
    macro_rules! run_gen_with {
        ($tr:expr) => {{
            let mut tr = $tr;
            {
                let mut muts = tr.state_mut();
                let (step, _) = checkpoint::load_checkpoint(&ckpt_path, &mut muts).expect("Failed to load --ckpt");
                eprintln!("Loaded {} (step {}, {:.2}M params)", ckpt_path, step, tr.num_params() as f64 / 1e6);
                if let Some(ref vp) = val_path {
                    let mut vs = TokenShard::open(vp).expect("Failed to open --val");
                    let mut vrng = Rng::new(99999);
                    let mut vloss = 0.0f32;
                    for _ in 0..16 {
                        let max_start = vs.num_tokens - (seq_len as u64) - 1;
                        let pos = vrng.next_u64() % max_start.max(1);
                        let (vx, vy) = vs.read_window(pos, seq_len).expect("val read");
                        vloss += tr.eval_loss(&vx, &vy) / 16.0;
                    }
                    eprintln!("EXACT_VAL_AT_STEP_{} = {:.4}", step, vloss);
                }
            }
            if !prompt_ids_str.is_empty() {
                let mut toks: Vec<usize> = prompt_ids_str.split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
                let mut rng = Rng::new(seed);
                for _ in 0..max_tokens {
                    let next = tr.sample_next_token(&toks, temp, top_k, &mut rng);
                    toks.push(next);
                }
                let out_str: Vec<String> = toks.iter().map(|t| t.to_string()).collect();
                println!("TOKENS:{}", out_str.join(","));
            }
        }};
    }
    if arch == "galois_v2" || arch == "mhc_dsca" {
        run_gen_with!(mhc_dsca::MhcDscaTrainer::new(cfg, 42, lut));
        return;
    }
    let attn_kind = match arch.as_str() {
        "llama" => ffn_grid::AttnKind::FullCausal,
        "lifting_dsca" => ffn_grid::AttnKind::LiftingDsca,
        "kvmerge_dsca" => ffn_grid::AttnKind::KvMergeDsca,
        "kvmerge_unb" => ffn_grid::AttnKind::KvMergeUnb,
        "mes_kv" => ffn_grid::AttnKind::MesKv,
        _ => ffn_grid::AttnKind::GatedDsca,
    };
    let ffn_kind = ffn_grid::FfnKind::from_str(&ffn).expect("Unknown --ffn");
    run_gen_with!(ffn_grid::FfnGridTrainer::new(cfg, 42, lut, attn_kind, ffn_kind));
}

fn print_galois_help() {
    println!(
        r#"Project Galois (galois) — TPR + MES-KV + MLA Architecture Workspace

Usage: galois <COMMAND> [ARGS...]

Core Model & Training:
  train                Train Galois / baseline language model
  infer                Run inference with a trained checkpoint
  generate             Generate text from a checkpoint
  bench                Generic configurable benchmark (`galois bench --help`)
  serve                Serve training CSV metrics over HTTP

Galois Architecture & Submodule Verification:
  tpr <SUB>            Tri-Delta TPR (3rd-order Kronecker Delta-Rule TPR)
                         arena | speed | synth
  meskv <SUB>          MES-KV (O(1) SWA + Landmark Memory) verification suite
                         bench | looped | s1..s4 | ks | v29 | delta | 38m |
                         prof | ratio | extrap | merge | plan-a..c |
                         probe-merge | probe-1m | eval-stateful
  mla <SUB>            Multi-Head Latent Attention (MLA) & TPR+MES-KV+MLA verification
                         arena | speed
  arena <MODE>         Unified architecture arena (alias for `arch-arena`)

Other Research Benchmarks:
  arch-arena <MODE>    5-architecture & TPR+MES-KV arena (all|synth|lm|tpr-mes|speed)
  ds11 <SUB>           DeltaStream v1.1 (Zenodo 25110505) vs Galois comparison (`verify`|`lm`|`mqar`|`z-chase`|`s3`|`profile`|`all`)
  hnet-arena           BPE vs Byte vs H-Net arena
  omni-hnet <SUB>      Multimodal Galois-OmniHNet (`verify` | `pack` | `train` | `ask` | `demo`)
  gga-bench            Gauge-Transport Attention (GGA) benchmark
  gga-lm               GGA language modeling benchmark
  gga-mes              GGA + MES-KV benchmark
  lda-bench            LDA benchmark

Run `galois` with no arguments to run the default CausalLiftingLM vs Llama++ suite."#
    );
}

fn run_tpr_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    match sub {
        "arena" | "lm" => {
            let mut forwarded = vec!["tpr-mes".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "v2" => {
            let mut forwarded = vec!["tpr-v2".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "extrap" => {
            let mut forwarded = vec!["extrap".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "mqar" => {
            let mut forwarded = vec!["mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "sparse" => {
            let mut forwarded = vec!["tpr-sparse".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "sparse-mqar" => {
            let mut forwarded = vec!["sparse-mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "mes-tpr" => {
            let mut forwarded = vec!["mes-tpr".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "mes-v2-lm" => {
            let mut forwarded = vec!["mes-v2-lm".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "mes-v2-mqar" => {
            let mut forwarded = vec!["mes-v2-mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "auto-lm" => {
            let mut forwarded = vec!["auto-lm".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "auto-mqar" => {
            let mut forwarded = vec!["auto-mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "learn-lm" => {
            let mut forwarded = vec!["learn-lm".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "learn-mqar" => {
            let mut forwarded = vec!["learn-mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "learn10x-lm" => {
            let mut forwarded = vec!["learn10x-lm".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "learn10x-mqar" => {
            let mut forwarded = vec!["learn10x-mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "qaks-lm" => {
            let mut forwarded = vec!["qaks-lm".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "qaks-mqar" => {
            let mut forwarded = vec!["qaks-mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "qaks2-lm" => {
            let mut forwarded = vec!["qaks2-lm".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "qaks2-mqar" => {
            let mut forwarded = vec!["qaks2-mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "dqaks-lm" => {
            let mut forwarded = vec!["dqaks-lm".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "dqaks-mqar" => {
            let mut forwarded = vec!["dqaks-mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "hqaks-lm" => {
            let mut forwarded = vec!["hqaks-lm".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "hqaks-mqar" => {
            let mut forwarded = vec!["hqaks-mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "ds-lm" => {
            let mut forwarded = vec!["ds-lm".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "ds-mqar" => {
            let mut forwarded = vec!["ds-mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "hard-mqar" => {
            let mut forwarded = vec!["hard-mqar".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "speed" => {
            let mut forwarded = vec!["speed".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "synth" => {
            let mut forwarded = vec!["synth".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        _ => {
            println!(
                r#"Usage: galois tpr <SUBCOMMAND> [OPTIONS]

Subcommands:
  arena | lm    Run Tri-Delta TPR + MES-KV iso-param LM Wall-Clock / Equal-Step arena
  v2            Run Tri-Delta TPR v2 ablation (Sigmoid/Softplus r2/q2, OGate, Conv5, Galois v2)
  extrap        Run Zero-Shot Length Extrapolation (train T=512 -> eval 512..32K)
  mqar          Run Long-Range MQAR / NIAH exact recall benchmark (ID 512 -> OOD 2K/8K, 64-KV stress)
  speed         Measure forward / forward+backward throughput without training
  synth         Run 1-layer synthetic capability tests (Relational XOR, Pointer Chasing)

Examples:
  galois tpr speed --seq-len 16000 --batch 2
  galois tpr arena --seq-len 16000 --batch 2 --seconds 45 --curve-every 9"#
            );
        }
    }
}

fn run_mla_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    match sub {
        "arena" | "lm" => {
            let mut forwarded = vec!["mla".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        "speed" => {
            let mut forwarded = vec!["mla-speed".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            arch_arena::run_arch_arena_cli(&forwarded);
        }
        _ => {
            println!(
                r#"Usage: galois mla <SUBCOMMAND> [OPTIONS]

Subcommands:
  arena | lm    Run Iso-Param MLA & Galois (TPR + MES-KV + MLA) LM Wall-Clock / Equal-Step arena
  speed         Measure forward / forward+backward throughput without training

Examples:
  galois mla speed --seq-len 16000 --batch 2
  galois mla arena --seq-len 16000 --batch 2 --seconds 45 --curve-every 9
  galois mla arena --seq-len 512 --batch 8 --seconds 30"#
            );
        }
    }
}

fn run_meskv_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match sub {
        "bench" => mes_bench::run_mes_bench_cli(rest),
        "looped" => looped_mes_bench::run_looped_mes_bench_cli(rest),
        "s1" => mes_paper_bench::run_stage1_cli(rest),
        "s2" => mes_paper_bench::run_stage2_cli(rest),
        "s3" => mes_paper_bench::run_stage3_cli(rest),
        "s4" => mes_paper_bench::run_stage4_cli(rest),
        "ks" => mes_paper_bench::run_keyshift_confounder_cli(rest),
        "v29" => mes_paper_bench::run_v29_check_cli(rest),
        "delta" => mes_paper_bench::run_delta_overwrite_cli(rest),
        "38m" => mes_paper_bench::run_flagship_38m_cli(rest),
        "prof" => mes_paper_bench::run_prof_cli(rest),
        "ratio" => mes_paper_bench::run_ratio_cli(rest),
        "extrap" => mes_paper_bench::run_extrap_cli(rest),
        "merge" => mes_paper_bench::run_merge_stats_cli(rest),
        "plan-a" => mes_paper_bench::run_plan_a_cli(rest),
        "plan-b" => mes_paper_bench::run_plan_b_cli(rest),
        "plan-c" => mes_paper_bench::run_plan_c_cli(rest),
        "rev2" => mes_paper_bench::run_v2_revision_cli(rest),
        "probe-merge" => {
            let ckpt = &rest[0];
            let val_path = &rest[1];
            let cfg = ModelConfig {
                vocab_size: 50257, dim: 768, n_heads: 12, n_layers: 12, n_entry: 1, n_exit: 1,
                coarse_layers: vec![2, 2, 6], coarse_loops: vec![1, 1, 1], lifting_phases: vec![0],
                outer_passes: 1, recycle_detail_ffn: false, mtp_weight: 0.0,
                use_attn_gate: false, use_v_res: true, use_detail_mlp: false,
                use_relu2: true, use_canon: false, use_normuon: true,
                adaptive_head: 8192, tail_rank: 192, coarse_scale_init: 0.8, even_gate_init: 0.5,
                swa_window: Some(256), rope_base: 10000.0,
            };
            let lut = build_or_load_freq_lut(&Some("data/train.bin".to_string()), cfg.vocab_size);
            let mut tr = ffn_grid::FfnGridTrainer::new(cfg.clone(), 42, lut, ffn_grid::AttnKind::FullCausal, ffn_grid::FfnKind::Relu2);
            {
                let mut muts = tr.state_mut();
                let (step, _) = checkpoint::load_checkpoint(ckpt, &mut muts).expect("Failed to load ckpt");
                println!("Loaded {} at step {} ({:.2}M params)", ckpt, step, tr.num_params() as f64 / 1e6);
            }
            let mut vs = TokenShard::open(val_path).expect("Failed to open val.bin");
            let (seq, tgt) = vs.read_window(0, 2048).expect("Failed to read window");
            if rest.len() > 2 && rest[2] == "loss" {
                let (base_loss, base_n) = tr.eval_unbounded_kvmerge_loss(&seq, &tgt, 0, 2048, 1.0);
                let (swa_loss, swa_n) = tr.eval_unbounded_kvmerge_loss(&seq, &tgt, 1, 128, 1.0);
                println!("=== Zero-Shot Unbounded KV-Merge Eval on llama_v2_4h.ckpt (seq=2048) ===");
                println!("{:<32} | {:>9} | {:>8} | {:>10} | {:>8}", "Method", "Val Loss", "Delta", "Avg KV/2048", "KV Save%");
                println!("{:<32} | {:9.4} | {:+8.4} | {:10.1} | {:7.1}%", "Exact Full Causal (Baseline)", base_loss, 0.0, base_n, 0.0);
                println!("{:<32} | {:9.4} | {:+8.4} | {:10.1} | {:7.1}%", "SWA-128 Only (Drop >128)", swa_loss, swa_loss - base_loss, swa_n, 100.0 * (1.0 - swa_n / 2048.0));
                for &(mode, label) in &[(2usize, "SWA128+PostRoPE"), (3usize, "SWA128+PreRoPE-sim")] {
                    for &tau in &[0.70f32, 0.80, 0.85, 0.90] {
                        let (ml, mn) = tr.eval_unbounded_kvmerge_loss(&seq, &tgt, mode, 128, tau);
                        let name = format!("{} tau={:.2}", label, tau);
                        println!("{:<32} | {:9.4} | {:+8.4} | {:10.1} | {:7.1}%", name, ml, ml - base_loss, mn, 100.0 * (1.0 - mn / 2048.0));
                    }
                }
            } else {
                tr.probe_unbounded_kvmerge(&seq);
            }
        }
        "probe-1m" => {
            let ckpt = &rest[0];
            let val_path = &rest[1];
            let tau: f32 = if rest.len() > 2 { rest[2].parse().unwrap() } else { 0.80 };
            let cfg = ModelConfig {
                vocab_size: 50257, dim: 768, n_heads: 12, n_layers: 12, n_entry: 1, n_exit: 1,
                coarse_layers: vec![2, 2, 6], coarse_loops: vec![1, 1, 1], lifting_phases: vec![0],
                outer_passes: 1, recycle_detail_ffn: false, mtp_weight: 0.0,
                use_attn_gate: false, use_v_res: true, use_detail_mlp: false,
                use_relu2: true, use_canon: false, use_normuon: true,
                adaptive_head: 8192, tail_rank: 192, coarse_scale_init: 0.8, even_gate_init: 0.5,
                swa_window: Some(256), rope_base: 10000.0,
            };
            let lut = build_or_load_freq_lut(&Some("data/train.bin".to_string()), cfg.vocab_size);
            let mut tr = ffn_grid::FfnGridTrainer::new(cfg.clone(), 42, lut, ffn_grid::AttnKind::KvMergeUnb, ffn_grid::FfnKind::Relu2);
            {
                let mut muts = tr.state_mut();
                let (step, _) = checkpoint::load_checkpoint(ckpt, &mut muts).expect("Failed to load ckpt");
                println!("Loaded {} at step {} ({:.2}M params)", ckpt, step, tr.num_params() as f64 / 1e6);
            }
            let mut vs = TokenShard::open(val_path).expect("Failed to open val.bin");
            let (all_toks, _) = vs.read_window(0, 1048576).expect("Failed to read 1M window");
            tr.probe_1m_saturation(&all_toks, 2048, 131072, tau);
        }
        "eval-stateful" => {
            let ckpt = &rest[0];
            let val_path = &rest[1];
            let tau: f32 = if rest.len() > 2 { rest[2].parse().unwrap() } else { 0.80 };
            let dim: usize = if rest.len() > 3 { rest[3].parse().unwrap() } else { 768 };
            let n_heads: usize = if rest.len() > 4 { rest[4].parse().unwrap() } else { 12 };
            let n_layers: usize = if rest.len() > 5 { rest[5].parse().unwrap() } else { 12 };
            let cfg = ModelConfig {
                vocab_size: 50257, dim, n_heads, n_layers, n_entry: 1, n_exit: 1,
                coarse_layers: vec![2, 2, 6], coarse_loops: vec![1, 1, 1], lifting_phases: vec![0],
                outer_passes: 1, recycle_detail_ffn: false, mtp_weight: 0.0,
                use_attn_gate: false, use_v_res: true, use_detail_mlp: false,
                use_relu2: true, use_canon: false, use_normuon: true,
                adaptive_head: 8192, tail_rank: 192, coarse_scale_init: 0.8, even_gate_init: 0.5,
                swa_window: Some(256), rope_base: 10000.0,
            };
            let lut = build_or_load_freq_lut(&Some("data/train.bin".to_string()), cfg.vocab_size);
            let mut tr = ffn_grid::FfnGridTrainer::new(cfg.clone(), 42, lut, ffn_grid::AttnKind::KvMergeUnb, ffn_grid::FfnKind::Relu2);
            {
                let mut muts = tr.state_mut();
                let (step, _) = checkpoint::load_checkpoint(ckpt, &mut muts).expect("Failed to load ckpt");
                println!("Loaded {} at step {} ({:.2}M params)", ckpt, step, tr.num_params() as f64 / 1e6);
            }
            let mut vs = TokenShard::open(val_path).expect("Failed to open val.bin");
            let (all_toks, all_tgts) = vs.read_window(0, 32768).expect("Failed to read 32K window");
            tr.eval_stateful_32k(&all_toks, &all_tgts, 2048, tau);
        }
        _ => {
            println!(
                r#"Usage: galois meskv <SUBCOMMAND> [ARGS...]

Subcommands:
  bench       MES-KV microbenchmark (`mes_bench`)
  looped      Looped MES-KV benchmark
  s1..s4      MES-KV paper evaluation stages 1–4
  ks          Key-shift confounder check
  v29         v29 verification check
  delta       Delta-overwrite check
  38m         38M flagship MES-KV run
  prof        MES-KV kernel profiler
  ratio       Compression ratio sweep
  extrap      Length extrapolation benchmark
  merge       Merge statistics check
  plan-a..c   MES-KV paper plan A / B / C experiments
  probe-merge <ckpt> <val.bin> [loss]
  probe-1m    <ckpt> <val.bin> [tau]
  eval-stateful <ckpt> <val.bin> [tau] [dim] [heads] [layers]"#
            );
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() > 1 {
        match args[1].as_str() {
            "help" | "--help" | "-h" => { print_galois_help(); return; }
            "train" => { run_train_cli(&args[2..]); return; }
            "serve" => { server::run_serve_cli(&args[2..]); return; }
            "generate" => { run_generate_cli(&args[2..]); return; }
            "infer" => { infer::run_infer_cli(&args[2..]); return; }
            "bench" => { bench_cli::run_generic_bench_cli(&args[2..]); return; }
            "tpr" => { run_tpr_cli(&args[2..]); return; }
            "meskv" => { run_meskv_cli(&args[2..]); return; }
            "mla" => { run_mla_cli(&args[2..]); return; }
            "arena" | "arch-arena" => { arch_arena::run_arch_arena_cli(&args[2..]); return; }
            "ds11" | "deltastream" | "deltastream-v11" => { deltastream_v11::run_ds11_cli(&args[2..]); return; }
            "mes-moe" | "mesmoe" => { mes_moe::run_cli(&args[2..]); return; }
            "hnet-arena" => { hnet_arena::run_hnet_arena_cli(&args[2..]); return; }
            "omni-hnet" => { omni_hnet::run_omni_hnet_cli(&args[2..]); return; }
            "gga-bench" => { gga_bench::run_gga_bench_cli(&args[2..]); return; }
            "gga-lm" => { gga_bench::run_gga_lm_cli(&args[2..]); return; }
            "gga-mes" => { gga_bench::run_gga_mes_cli(&args[2..]); return; }
            "lda-bench" => { lda_bench::run_lda_bench_cli(&args[2..]); return; }
            "idea1" | "parasitic-tpr" => { idea1_parasitic_tpr::run_cli(&args[2..]); return; }
            "idea2" | "stiefel-tucker" => { idea2_stiefel_tucker::run_cli(&args[2..]); return; }
            "idea3" | "hybrid-labor" => { idea3_hybrid_labor::run_cli(&args[2..]); return; }
            "idea4" | "gatesight-mes" => { idea4_gatesight_mes::run_cli(&args[2..]); return; }
            "idea5" | "hnet-ube-factor" => { idea5_hnet_ube_factor::run_cli(&args[2..]); return; }
            "omega" | "galois-omega" | "all5" => { galois_omega::run_cli(&args[2..]); return; }
            "hnet-sweet4" | "sweet4" => { hnet_sweet4::run_cli(&args[2..]); return; }
            "icenet" | "ice-net" => { icenet::run_cli(&args[2..]); return; }
            "flagship" | "ice-moe" => { galois_flagship::run_cli(&args[2..]); return; }
            "chat" => { galois_flagship::run_chat_cli(&args[2..]); return; }
            "spin-rope" | "spinrope" => { spin_rope::run_cli(&args[2..]); return; }
            "rc-muon-general" | "rc-general" => { rc_muon_bench::run_cli(&args[2..]); return; }
            _ => {}
        }
    }

    let quick = args.iter().any(|a| a == "--quick");
    let mut dim = if quick { 128 } else { 384 };
    let mut n_heads = if quick { 4 } else { 6 };
    let mut vocab_size = if quick { 256 } else { 50257 };
    let mut swa_window = if quick { 32 } else { 256 };
    let mut decode_tokens = if quick { 16 } else { 64 };
    let mut repeats = if quick { 1 } else { 3 };
    let mut lengths: Vec<usize> = if quick { vec![128, 256] } else { vec![1024, 4096, 8192, 16384] };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dim" if i + 1 < args.len() => { dim = args[i + 1].parse().unwrap(); i += 2; }
            "--heads" if i + 1 < args.len() => { n_heads = args[i + 1].parse().unwrap(); i += 2; }
            "--vocab" if i + 1 < args.len() => { vocab_size = args[i + 1].parse().unwrap(); i += 2; }
            "--swa" if i + 1 < args.len() => { swa_window = args[i + 1].parse().unwrap(); i += 2; }
            "--decode" if i + 1 < args.len() => { decode_tokens = args[i + 1].parse().unwrap(); i += 2; }
            "--repeats" if i + 1 < args.len() => { repeats = args[i + 1].parse().unwrap(); i += 2; }
            "--lengths" if i + 1 < args.len() => {
                lengths = args[i + 1].split(',').map(|s| s.parse().unwrap()).collect();
                i += 2;
            }
            _ => { i += 1; }
        }
    }

    let cfg = ModelConfig {
        vocab_size,
        dim,
        n_heads,
        n_layers: 12,
        n_entry: 1,
        n_exit: 1,
        coarse_layers: vec![2, 2, 6],
        coarse_loops: vec![1, 1, 1],
        lifting_phases: vec![0],
        outer_passes: 1,
        recycle_detail_ffn: false,
        mtp_weight: 0.0,
        use_attn_gate: false,
        use_v_res: false,
        use_detail_mlp: false,
        use_relu2: false,
        use_canon: false,
        use_normuon: false,
        adaptive_head: 0,
        tail_rank: 192,
        coarse_scale_init: 0.8,
        even_gate_init: 0.5,
        swa_window: Some(swa_window),
        rope_base: 10000.0,
    };

    let llama = LlamaModel::new(cfg.clone(), 42);
    let galois = GaloisModel::new(cfg.clone(), 42);
    let (inv_err, l_leak, g_leak, l_eq, g_eq) = verify_suite(&llama, &galois);

    println!("╭───────────────────────── Project Galois (galois) ─────────────────────────╮");
    println!("│ Backend : {:<63} │", backend::backend_name());
    println!(
        "│ Config  : d={}, H={}, 12L iso-param (Llama {:.2}M vs Galois {:.2}M)       │",
        dim,
        n_heads,
        llama.num_params() as f64 / 1e6,
        galois.num_params() as f64 / 1e6
    );
    println!(
        "│ Checks  : InvErr={:.1e} | Leak=({:.0e}, {:.0e}) | Prefill+Decode Eq=({:.1e}, {:.1e}) │",
        inv_err, l_leak, g_leak, l_eq, g_eq
    );
    println!("╰───────────────────────────────────────────────────────────────────────────╯");
    println!();
    println!("┌─────────┬───────────┬───────────┬─────────┬───────────┬───────────┬─────────┬────────────┬────────────┬─────────┐");
    println!("│ Context │  Llama KV │ Galois KV │ KV Save │ Llama PF  │ Galois PF │ PF Gain │  Llama DC  │  Galois DC │ DC Gain │");
    println!("├─────────┼───────────┼───────────┼─────────┼───────────┼───────────┼─────────┼────────────┼────────────┼─────────┤");

    for &ctx in &lengths {
        let (lp, ld, lkv) = bench_llama(&llama, ctx, decode_tokens, repeats);
        let (gp, gd, gkv) = bench_galois(&galois, ctx, decode_tokens, repeats);
        let kv_save = (1.0 - gkv / lkv.max(1e-9)) * 100.0;
        let pf_gain = lp / gp.max(1e-9);
        let dc_gain = gd / ld.max(1e-9);
        println!(
            "│ {:>7} │ {:>6.2} MB │ {:>6.2} MB │ {:>5.1}%  │ {:>6.2} ms │ {:>6.2} ms │ {:>5.2}x  │ {:>5.1} t/s  │ {:>5.1} t/s  │ {:>5.2}x  │",
            ctx, lkv, gkv, -kv_save, lp, gp, pf_gain, ld, gd, dc_gain
        );
    }
    println!("└─────────┴───────────┴───────────┴─────────┴───────────┴───────────┴─────────┴────────────┴────────────┴─────────┘");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_causality_invertibility_and_kv_equivalence() {
        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 64,
            n_heads: 4,
            n_layers: 12,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![2, 2, 6],
            coarse_loops: vec![1, 1, 1],
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(32),
            rope_base: 10000.0,
        };
        let llama = LlamaModel::new(cfg.clone(), 123);
        let galois = GaloisModel::new(cfg, 123);
        let (inv, ll, gl, leq, geq) = verify_suite(&llama, &galois);
        assert!(inv < 1e-5);
        assert!(ll < 1e-5 && gl < 1e-5);
        assert!(leq < 1e-3 && geq < 1e-3);
    }

    #[test]
    fn test_galois_finite_difference_gradients_and_convergence() {
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 4,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![1, 1, 1],
            coarse_loops: vec![1, 1, 1],
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(8),
            rope_base: 10000.0,
        };
        let x: Vec<usize> = (0..19).map(|i| (i * 5 + 1) % 24).collect();
        let y: Vec<usize> = (0..19).map(|i| (i * 5 + 2) % 24).collect();

        let mut tr = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 99));
        tr.zero_grad();
        let _loss0 = tr.forward_backward(&x, &y);

        let check_param = |name: &str, eps: f32, analytic: f32, eval_perturbed: &mut dyn FnMut(f32) -> f32| {
            let lp = eval_perturbed(eps);
            let lm = eval_perturbed(-eps);
            let numeric = (lp - lm) / (2.0 * eps);
            let denom = analytic.abs().max(numeric.abs()).max(1e-3);
            let rel = (analytic - numeric).abs() / denom;
            assert!(rel < 5e-2, "Grad mismatch on {}: analytic={:.6e}, numeric={:.6e}, rel={:.3e}", name, analytic, numeric, rel);
        };

        let g_cs = tr.g_liftings[0].coarse_scale.to_vec()[0];
        check_param("lifting.coarse_scale[0]", 5e-2, g_cs, &mut |delta| {
            let mut m = GaloisModel::new(cfg.clone(), 99);
            let mut v = m.liftings[0].coarse_scale.to_vec();
            v[0] += delta;
            m.liftings[0].coarse_scale = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        });

        let g_eg = tr.g_liftings[0].even_gate.to_vec()[3];
        check_param("lifting.even_gate[3]", 5e-2, g_eg, &mut |delta| {
            let mut m = GaloisModel::new(cfg.clone(), 99);
            let mut v = m.liftings[0].even_gate.to_vec();
            v[3] += delta;
            m.liftings[0].even_gate = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        });

        let g_cw = tr.g_liftings[0].local_conv_w.to_vec()[2];
        check_param("lifting.local_conv_w[2]", 5e-2, g_cw, &mut |delta| {
            let mut m = GaloisModel::new(cfg.clone(), 99);
            let mut v = m.liftings[0].local_conv_w.to_vec();
            v[2] += delta;
            m.liftings[0].local_conv_w = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        });

        let g_pw = tr.g_liftings[0].predict.w1.to_vec()[5];
        check_param("lifting.predict.w1[5]", 5e-2, g_pw, &mut |delta| {
            let mut m = GaloisModel::new(cfg.clone(), 99);
            let mut v = m.liftings[0].predict.w1.to_vec();
            v[5] += delta;
            m.liftings[0].predict.w1 = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        });

        let g_qkv = tr.g_entry[0].qkv_w.to_vec()[10];
        check_param("entry_block.qkv_w[10]", 5e-3, g_qkv, &mut |delta| {
            let mut m = GaloisModel::new(cfg.clone(), 99);
            let mut v = m.entry_blocks[0].qkv_w.to_vec();
            v[10] += delta;
            m.entry_blocks[0].qkv_w = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        });

        let init_loss = tr.eval_loss(&x, &y);
        for _ in 0..35 {
            tr.zero_grad();
            tr.forward_backward(&x, &y);
            tr.step_adamw(5e-3, 0.01, 1.0, 1.0);
        }
        let final_loss = tr.eval_loss(&x, &y);
        assert!(final_loss < init_loss * 0.5, "Galois AdamW failed to converge: {:.4} -> {:.4}", init_loss, final_loss);
    }

    #[test]
    fn test_batched_gradient_equivalence() {
        // Verify batch=2 on odd L=19 produces IDENTICAL loss & gradients to 2 x batch=1!
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 4,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![1, 1, 1],
            coarse_loops: vec![1, 1, 1],
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(8),
            rope_base: 10000.0,
        };
        let x1: Vec<usize> = (0..19).map(|i| (i * 5 + 1) % 24).collect();
        let y1: Vec<usize> = (0..19).map(|i| (i * 5 + 2) % 24).collect();
        let x2: Vec<usize> = (0..19).map(|i| (i * 7 + 3) % 24).collect();
        let y2: Vec<usize> = (0..19).map(|i| (i * 7 + 4) % 24).collect();

        let mut bx = x1.clone();
        bx.extend_from_slice(&x2);
        let mut by = y1.clone();
        by.extend_from_slice(&y2);

        let mut t_seq = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 55));
        t_seq.zero_grad();
        let l_seq = 0.5 * (t_seq.forward_backward(&x1, &y1) + t_seq.forward_backward(&x2, &y2));

        let mut t_bat = GaloisTrainer::new(GaloisModel::new(cfg, 55));
        t_bat.zero_grad();
        let l_bat = t_bat.forward_backward_batched(&bx, &by, 2, 19);

        assert!((l_seq - l_bat).abs() < 1e-5, "Batched loss mismatch: {} vs {}", l_seq, l_bat);

        let g_seq: Vec<f32> = t_seq.g_entry[0].qkv_w.to_vec().into_iter().map(|v| v * 0.5).collect();
        let g_bat = t_bat.g_entry[0].qkv_w.to_vec();
        let diff_qkv = max_abs_diff(&g_seq, &g_bat);
        assert!(diff_qkv < 1e-5, "Batched entry qkv grad mismatch: {:.3e}", diff_qkv);

        let g_seq_c: Vec<f32> = t_seq.g_liftings[0].local_conv_w.to_vec().into_iter().map(|v| v * 0.5).collect();
        let g_bat_c = t_bat.g_liftings[0].local_conv_w.to_vec();
        let diff_conv = max_abs_diff(&g_seq_c, &g_bat_c);
        assert!(diff_conv < 1e-5, "Batched conv5 grad mismatch: {:.3e}", diff_conv);

        let g_seq_e: Vec<f32> = t_seq.g_emb.to_vec().into_iter().map(|v| v * 0.5).collect();
        let g_bat_e = t_bat.g_emb.to_vec();
        let diff_emb = max_abs_diff(&g_seq_e, &g_bat_e);
        assert!(diff_emb < 1e-5, "Batched emb grad mismatch: {:.3e}", diff_emb);
    }

    #[test]
    fn test_llama_convergence() {
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 2,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![1],
            coarse_loops: vec![1],
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: None,
            rope_base: 10000.0,
        };
        let x: Vec<usize> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
        let y: Vec<usize> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
        let mut tr = LlamaTrainer::new(LlamaModel::new(cfg, 77));
        let init_loss = tr.eval_loss(&x, &y);
        for _ in 0..20 {
            tr.zero_grad();
            tr.forward_backward(&x, &y);
            tr.step_adamw(5e-3, 0.01, 1.0, 1.0);
        }
        let final_loss = tr.eval_loss(&x, &y);
        assert!(final_loss < init_loss * 0.5, "Llama AdamW failed to converge: {:.4} -> {:.4}", init_loss, final_loss);
    }

    #[test]
    fn test_checkpoint_save_and_resume_exact() {
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 4,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![1, 1, 1],
            coarse_loops: vec![1, 1, 1],
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(8),
            rope_base: 10000.0,
        };
        let x: Vec<usize> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
        let y: Vec<usize> = (0..16).map(|i| (i * 3 + 2) % 24).collect();

        // Reference uninterrupted 8-step run
        let mut tr_ref = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 42));
        for _ in 0..8 {
            tr_ref.zero_grad();
            tr_ref.forward_backward(&x, &y);
            tr_ref.step_adamw(3e-3, 0.05, 1.0, 1.0);
        }
        let ref_loss = tr_ref.eval_loss(&x, &y);

        // Split run: 5 steps -> atomic save -> load into fresh trainer -> 3 steps
        let tmp_ckpt = std::env::temp_dir().join("galois_resume_test.ckpt");
        let mut tr_a = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 42));
        for _ in 0..5 {
            tr_a.zero_grad();
            tr_a.forward_backward(&x, &y);
            tr_a.step_adamw(3e-3, 0.05, 1.0, 1.0);
        }
        let refs = tr_a.state_refs();
        checkpoint::save_checkpoint(&tmp_ckpt, 5, 123456789u64, &refs).unwrap();

        let mut tr_b = GaloisTrainer::new(GaloisModel::new(cfg, 999));
        let mut muts = tr_b.state_mut();
        let (st, rstate) = checkpoint::load_checkpoint(&tmp_ckpt, &mut muts).unwrap();
        assert_eq!(st, 5);
        assert_eq!(rstate, 123456789u64);
        tr_b.step_count = st;
        for _ in 5..8 {
            tr_b.zero_grad();
            tr_b.forward_backward(&x, &y);
            tr_b.step_adamw(3e-3, 0.05, 1.0, 1.0);
        }
        let res_loss = tr_b.eval_loss(&x, &y);
        let _ = std::fs::remove_file(&tmp_ckpt);
        assert!((ref_loss - res_loss).abs() < 1e-4, "Resume mismatch: ref={} vs res={}", ref_loss, res_loss);
    }

    #[test]
    fn test_galois2_looped_gradients_and_kv_equivalence() {
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 8,
            n_entry: 2,
            n_exit: 2,
            coarse_layers: vec![2, 1, 1],
            coarse_loops: vec![1, 1, 3], // 3x weight-tied loop at L/8!
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(8),
            rope_base: 10000.0,
        };
        let llama = LlamaModel::new(cfg.clone(), 42);
        let galois2 = GaloisModel::new(cfg.clone(), 42);
        let (inv, ll, gl, leq, geq) = verify_suite(&llama, &galois2);
        assert!(inv < 1e-5 && ll < 1e-5 && gl < 1e-5 && leq < 1e-3 && geq < 1e-3);

        // Finite-difference gradient check through the 3x weight-tied looped L/8 block!
        let x: Vec<usize> = (0..19).map(|i| (i * 5 + 1) % 24).collect();
        let y: Vec<usize> = (0..19).map(|i| (i * 5 + 2) % 24).collect();
        let mut tr = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 77));
        tr.zero_grad();
        tr.forward_backward(&x, &y);

        // Extract analytical grad on the L/8 looped block's qkv_w[4]
        let g_l8 = tr.g_liftings[0].sub_stage.as_ref().unwrap().sub_stage.as_ref().unwrap().coarse_blocks[0].qkv_w.to_vec()[4];
        let eps = 5e-3f32;
        let eval_delta = |delta: f32| -> f32 {
            let mut m = GaloisModel::new(cfg.clone(), 77);
            let blk = &mut m.liftings[0].sub_stage.as_mut().unwrap().sub_stage.as_mut().unwrap().coarse_blocks[0];
            let mut v = blk.qkv_w.to_vec();
            v[4] += delta;
            blk.qkv_w = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        };
        let numeric = (eval_delta(eps) - eval_delta(-eps)) / (2.0 * eps);
        let rel = (g_l8 - numeric).abs() / g_l8.abs().max(numeric.abs()).max(1e-3);
        assert!(rel < 5e-2, "Galois v2 looped L/8 grad mismatch: analytic={:.6e}, numeric={:.6e}", g_l8, numeric);

        // Verify global grad-norm clipping runs & converges cleanly
        let gnorm = tr.step_adamw(5e-3, 0.01, 1.0, 1.0);
        assert!(gnorm > 0.0 && gnorm.is_finite());
    }

    #[test]
    fn test_galois4_outer_loop_recycle_mtp_and_kv_equivalence() {
        // Test all 3 margin-spending ideas together:
        //   1. 2-Pass Staggered Outer-Loop (φ=0 -> φ=1) sharing all weights
        //   2. Dual-Scale Coarse FFN Weight Recycling on high-freq detail stream
        //   3. Multi-Token Prediction (t+2) auxiliary loss during training
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 6,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![1, 1, 1],
            coarse_loops: vec![1, 1, 1],
            lifting_phases: vec![0],
            outer_passes: 2,
            recycle_detail_ffn: true,
            mtp_weight: 0.25,
            use_attn_gate: false,
            use_v_res: true,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(8),
            rope_base: 10000.0,
        };
        let llama = LlamaModel::new(cfg.clone(), 42);
        let galois4 = GaloisModel::new(cfg.clone(), 42);
        let (inv, ll, gl, leq, geq) = verify_suite(&llama, &galois4);
        assert!(inv < 1e-5 && ll < 1e-5 && gl < 1e-5 && leq < 1e-3 && geq < 1e-3);

        // Strict FP32 finite-difference checks (with MTP=0 for clean NTP objective, then MTP=0.25 convergence)
        backend::set_tf32(false);
        let mut cfg_ntp = cfg.clone();
        cfg_ntp.mtp_weight = 0.0;
        let x: Vec<usize> = (0..19).map(|i| (i * 5 + 1) % 24).collect();
        let y: Vec<usize> = (0..19).map(|i| (i * 5 + 2) % 24).collect();
        let mut tr = GaloisTrainer::new(GaloisModel::new(cfg_ntp.clone(), 77));
        tr.zero_grad();
        tr.forward_backward(&x, &y);

        let check = |name: &str, eps: f32, analytic: f32, f: &dyn Fn(f32) -> f32| {
            let numeric = (f(eps) - f(-eps)) / (2.0 * eps);
            let rel = (analytic - numeric).abs() / analytic.abs().max(numeric.abs()).max(1e-3);
            assert!(rel < 5e-2, "Galois v4 grad mismatch on {}: analytic={:.6e}, numeric={:.6e}, rel={:.3e}", name, analytic, numeric, rel);
        };

        // 1. 2-Pass Outer-Loop shared entry_blocks[0].qkv_w
        let g_qkv = tr.g_entry[0].qkv_w.to_vec()[7];
        check("outer2.entry_blocks[0].qkv_w[7]", 5e-3, g_qkv, &|delta| {
            let mut m = GaloisModel::new(cfg_ntp.clone(), 77);
            let mut v = m.entry_blocks[0].qkv_w.to_vec();
            v[7] += delta;
            m.entry_blocks[0].qkv_w = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg_ntp.vocab_size).0
        });

        // 2. Pass-1 staggered phase_init (used ONLY in Pass 1!)
        let g_pi = tr.g_liftings[0].phase_init.to_vec()[3];
        check("outer2.liftings[0].phase_init[3]", 5e-3, g_pi, &|delta| {
            let mut m = GaloisModel::new(cfg_ntp.clone(), 77);
            let mut v = m.liftings[0].phase_init.to_vec();
            v[3] += delta;
            m.liftings[0].phase_init = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg_ntp.vocab_size).0
        });

        // 3. Dual-Scale Recycled FFN: detail_scale[2] & shared coarse_blocks[0].w12[5]
        let g_ds = tr.g_liftings[0].detail_scale.to_vec()[2];
        check("recycle.detail_scale[2]", 1e-2, g_ds, &|delta| {
            let mut m = GaloisModel::new(cfg_ntp.clone(), 77);
            let mut v = m.liftings[0].detail_scale.to_vec();
            v[2] += delta;
            m.liftings[0].detail_scale = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg_ntp.vocab_size).0
        });
        let g_w12 = tr.g_liftings[0].coarse_blocks[0].w12.to_vec()[5];
        check("recycle.coarse_blocks[0].w12[5]", 5e-3, g_w12, &|delta| {
            let mut m = GaloisModel::new(cfg_ntp.clone(), 77);
            let mut v = m.liftings[0].coarse_blocks[0].w12.to_vec();
            v[5] += delta;
            m.liftings[0].coarse_blocks[0].w12 = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg_ntp.vocab_size).0
        });

        // 4. Full Galois v4 with MTP=0.25 convergence + non-zero MTP grad sanity
        let mut tr_mtp = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 77));
        let init_loss = tr_mtp.eval_loss(&x, &y);
        for _ in 0..30 {
            tr_mtp.zero_grad();
            tr_mtp.forward_backward(&x, &y);
            tr_mtp.step_adamw(5e-3, 0.01, 1.0, 1.0);
        }
        let final_loss = tr_mtp.eval_loss(&x, &y);
        backend::set_tf32(true);
        assert!(final_loss < init_loss * 0.5, "Galois v4 + MTP failed to converge: {:.4} -> {:.4}", init_loss, final_loss);
    }
}
