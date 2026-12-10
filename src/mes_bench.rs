//! Pure-Rust 3-Way Benchmark Arena: FullCausal vs KvMergeUnb vs MES-KV
//!
//! 1. State-Tracking (Multi-Overwrite Mutable Variable Tracking, seq=512)
//! 2. 4x Length-Extrapolation Passkey Recall (train seq=512 -> eval seq=512 & seq=2048)
//! 3. Japanese Real-Text Language Modeling (data/val_ja.bin 80/20 split, seq=512)

use std::time::Instant;

use crate::data::TokenShard;
use crate::ffn_grid::{AttnKind, FfnGridTrainer, FfnKind};
use crate::model::ModelConfig;

struct BenchRng(u64);
impl BenchRng {
    fn new(seed: u64) -> Self { Self(seed.max(1)) }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn make_cfg(vocab_size: usize) -> ModelConfig {
    ModelConfig {
        vocab_size,
        dim: 256,
        n_heads: 8,
        n_layers: 6,
        n_entry: 1,
        n_exit: 1,
        coarse_layers: vec![2, 2, 2],
        coarse_loops: vec![1, 1, 1],
        lifting_phases: vec![0],
        outer_passes: 1,
        recycle_detail_ffn: false,
        mtp_weight: 0.0,
        use_attn_gate: false,
        use_v_res: true,
        use_detail_mlp: false,
        use_relu2: true,
        use_canon: false,
        use_normuon: true,
        adaptive_head: 0,
        tail_rank: 0,
        coarse_scale_init: 0.8,
        even_gate_init: 0.5,
        swa_window: Some(64),
        rope_base: 10000.0,
    }
}

fn build_trainer(vocab_size: usize, attn: AttnKind, seed: u64) -> FfnGridTrainer {
    let cfg = make_cfg(vocab_size);
    let lut: Vec<usize> = (0..vocab_size).collect();
    let mut tr = FfnGridTrainer::new(cfg, seed, lut, attn, FfnKind::Relu2);
    if attn != AttnKind::FullCausal {
        // Hybrid 2L pure SWA + 4L global memory (matches Galois production design)
        tr.set_swa_prefix(2);
    }
    tr
}

fn cosine_lr(step: usize, total: usize, max_lr: f32, warmup: usize) -> f32 {
    if step < warmup {
        return max_lr * ((step + 1) as f32 / warmup as f32);
    }
    let p = (step - warmup) as f32 / (total.saturating_sub(warmup).max(1)) as f32;
    let min_lr = max_lr * 0.1;
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * p).cos())
}

// =============================================================================
// Task 1: State-Tracking (Multi-Overwrite Mutable Variables, seq=512)
// =============================================================================
// Vocab 128:
//   0..16  : VAR_0..15
//   16..32 : VAL_0..15
//   32     : SET
//   33     : QUERY
//   34..128: NOISE
fn gen_state_tracking_seq(seq_len: usize, rng: &mut BenchRng) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    const N_VARS: usize = 16;
    const SET_TOK: usize = 32;
    const QRY_TOK: usize = 33;
    const NOISE_LO: usize = 34;
    const NOISE_SZ: usize = 94;

    let mut raw = vec![0usize; seq_len + 1];
    for x in &mut raw {
        *x = NOISE_LO + rng.usize(NOISE_SZ);
    }

    let mut state = [0usize; N_VARS];
    // Ensure every variable is initialized first, then overwritten multiple times (48 writes total)
    let mut writes: Vec<(usize, usize)> = Vec::with_capacity(48);
    for v in 0..N_VARS {
        let val = 16 + rng.usize(16);
        writes.push((v, val));
    }
    for _ in 0..32 {
        let v = rng.usize(N_VARS);
        let val = 16 + rng.usize(16);
        writes.push((v, val));
    }
    // Shuffle the initial 16 writes slightly while keeping overwrites after
    for i in (1..N_VARS).rev() {
        let j = rng.usize(i + 1);
        writes.swap(i, j);
    }

    // Place 48 writes across [0 .. seq_len - 116] so ALL writes are strictly outside SWA(64) from queries!
    let write_zone = seq_len.saturating_sub(116);
    let stride = (write_zone / writes.len()).max(4);
    for (idx, &(var_id, val_id)) in writes.iter().enumerate() {
        let base = idx * stride;
        let jitter = if stride > 3 { rng.usize(stride - 3) } else { 0 };
        let pos = base + jitter;
        if pos + 3 <= write_zone {
            raw[pos] = SET_TOK;
            raw[pos + 1] = var_id;
            raw[pos + 2] = val_id;
            state[var_id] = val_id;
        }
    }

    // Place 16 queries at the end: [seq_len - 48 .. seq_len]
    let mut q_order: Vec<usize> = (0..N_VARS).collect();
    for i in (1..N_VARS).rev() {
        let j = rng.usize(i + 1);
        q_order.swap(i, j);
    }
    let q_start = seq_len - N_VARS * 3;
    let mut q_positions = Vec::with_capacity(N_VARS);
    for (qi, &var_id) in q_order.iter().enumerate() {
        let p = q_start + qi * 3;
        raw[p] = QRY_TOK;
        raw[p + 1] = var_id;
        raw[p + 2] = state[var_id];
        // At input position `p + 1` (seeing `QRY_TOK, var_id`), target is `raw[p + 2]` = `state[var_id]`
        q_positions.push(p + 1);
    }

    let tokens = raw[..seq_len].to_vec();
    let targets = raw[1..seq_len + 1].to_vec();
    (tokens, targets, q_positions)
}

// =============================================================================
// Task 2: 4x Length-Extrapolation Passkey Recall (train 512 -> eval 512 & 2048)
// =============================================================================
// Vocab 128:
//   0      : PASS
//   1      : QUERY
//   2..18  : KEY_A (16)
//   18..34 : KEY_B (16)
//   34..50 : VAL (16)
//   50..128: NOISE (78)
fn gen_passkey_seq(seq_len: usize, rng: &mut BenchRng) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    const PASS_TOK: usize = 0;
    const QRY_TOK: usize = 1;
    const NOISE_LO: usize = 50;
    const NOISE_SZ: usize = 78;

    let mut raw = vec![0usize; seq_len + 1];
    for x in &mut raw {
        *x = NOISE_LO + rng.usize(NOISE_SZ);
    }

    // 4 distinct (key_a, key_b) -> val pairs embedded near the beginning [4 .. 56]
    let mut pairs: Vec<(usize, usize, usize)> = Vec::with_capacity(4);
    while pairs.len() < 4 {
        let ka = 2 + rng.usize(16);
        let kb = 18 + rng.usize(16);
        if !pairs.iter().any(|&(a, b, _)| a == ka && b == kb) {
            let val = 34 + rng.usize(16);
            pairs.push((ka, kb, val));
        }
    }
    for (i, &(ka, kb, val)) in pairs.iter().enumerate() {
        let p = 4 + i * 12 + rng.usize(5);
        raw[p] = PASS_TOK;
        raw[p + 1] = ka;
        raw[p + 2] = kb;
        raw[p + 3] = val;
    }

    // Shuffle query order at the very end [seq_len - 16 .. seq_len]
    let mut q_order: Vec<usize> = (0..4).collect();
    for i in (1..4).rev() {
        let j = rng.usize(i + 1);
        q_order.swap(i, j);
    }
    let q_start = seq_len - 16;
    let mut q_positions = Vec::with_capacity(4);
    for (qi, &pi) in q_order.iter().enumerate() {
        let (ka, kb, val) = pairs[pi];
        let p = q_start + qi * 4;
        raw[p] = QRY_TOK;
        raw[p + 1] = ka;
        raw[p + 2] = kb;
        raw[p + 3] = val;
        // At input position `p + 2` (seeing `QRY_TOK, ka, kb`), target is `val`
        q_positions.push(p + 2);
    }

    let tokens = raw[..seq_len].to_vec();
    let targets = raw[1..seq_len + 1].to_vec();
    (tokens, targets, q_positions)
}

fn run_task_state_tracking(steps: usize, batch: usize, only_arch: Option<AttnKind>) {
    println!("\n======================================================================");
    println!("  TASK 1: State-Tracking (16 Vars x 48 Overwrites, seq=512, SWA=64, batch={})", batch);
    println!("  All writes strictly outside SWA window from queries!");
    println!("======================================================================");
    let (vocab, seq_len) = (128, 512);
    let archs = [
        ("FullCausal", AttnKind::FullCausal),
        ("KvMergeUnb", AttnKind::KvMergeUnb),
        ("MES-KV    ", AttnKind::MesKv),
    ];

    for (name, attn) in archs {
        if let Some(target) = only_arch {
            if attn != target { continue; }
        }
        let mut tr = build_trainer(vocab, attn, 42);
        let mut rng = BenchRng::new(202601);
        let t0 = Instant::now();
        let mut last_loss = 0.0f32;
        for s in 0..steps {
            let mut toks = Vec::with_capacity(batch * seq_len);
            let mut tgts = Vec::with_capacity(batch * seq_len);
            let mut qpos_all = Vec::with_capacity(batch * 16);
            for b_i in 0..batch {
                let (t, y, qp) = gen_state_tracking_seq(seq_len, &mut rng);
                toks.extend_from_slice(&t);
                tgts.extend_from_slice(&y);
                for p in qp { qpos_all.push(b_i * seq_len + p); }
            }
            tr.zero_grad();
            last_loss = tr.forward_backward_masked(&toks, &tgts, &qpos_all, batch, seq_len);
            let max_lr = if batch >= 16 { 3.0e-3 } else { 2.0e-3 };
            let lr = cosine_lr(s, steps, max_lr, 30);
            tr.step_opt(lr, 0.01, 1.0, 1.0);
            if (s + 1) % 250 == 0 && (s + 1) < steps {
                let mut prng = BenchRng::new(999001);
                let (mut c_sum, mut t_sum) = (0usize, 0usize);
                for _ in 0..8 {
                    let (t, y, qpos) = gen_state_tracking_seq(seq_len, &mut prng);
                    let (_, c, n) = tr.eval_positions_acc(&t, &y, &qpos);
                    c_sum += c; t_sum += n;
                }
                println!("    [{} @ step {:4}] quick Acc = {:6.2}% ({}/{})", name, s + 1, 100.0 * c_sum as f64 / t_sum as f64, c_sum, t_sum);
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let tok_s = (steps * batch * seq_len) as f64 / elapsed;

        // Evaluate on 32 unseen sequences (512 queries)
        let mut erng = BenchRng::new(999001);
        let (mut ce_sum, mut corr, mut tot) = (0.0f64, 0usize, 0usize);
        for _ in 0..32 {
            let (t, y, qpos) = gen_state_tracking_seq(seq_len, &mut erng);
            let (ce, c, n) = tr.eval_positions_acc(&t, &y, &qpos);
            ce_sum += ce as f64 * n as f64;
            corr += c;
            tot += n;
        }
        let acc = 100.0 * corr as f64 / tot as f64;
        let q_ce = ce_sum / tot as f64;
        println!(
            "  {} | params {:.2}M | train_loss {:.4} | Query Acc {:6.2}% ({}/{}) | Query CE {:.4} | {:.0} tok/s ({:.1}s)",
            name, tr.num_params() as f64 / 1e6, last_loss, acc, corr, tot, q_ce, tok_s, elapsed
        );
    }
}

fn run_task_passkey_extrap(steps: usize, only_arch: Option<AttnKind>) {
    println!("\n======================================================================");
    println!("  TASK 2: 4x Length-Extrapolation Passkey Recall");
    println!("  Train seq=512 (4 pairs at start) -> Eval seq=512 (1x) & seq=2048 (4x)");
    println!("======================================================================");
    let (vocab, batch, seq_len) = (128, 4, 512);
    let archs = [
        ("FullCausal", AttnKind::FullCausal),
        ("KvMergeUnb", AttnKind::KvMergeUnb),
        ("MES-KV    ", AttnKind::MesKv),
    ];

    for (name, attn) in archs {
        if let Some(target) = only_arch {
            if attn != target { continue; }
        }
        let mut tr = build_trainer(vocab, attn, 42);
        let mut rng = BenchRng::new(202602);
        let t0 = Instant::now();
        for s in 0..steps {
            let mut toks = Vec::with_capacity(batch * seq_len);
            let mut tgts = Vec::with_capacity(batch * seq_len);
            let mut qpos_all = Vec::with_capacity(batch * 4);
            for b_i in 0..batch {
                let (t, y, qp) = gen_passkey_seq(seq_len, &mut rng);
                toks.extend_from_slice(&t);
                tgts.extend_from_slice(&y);
                for p in qp { qpos_all.push(b_i * seq_len + p); }
            }
            tr.zero_grad();
            tr.forward_backward_masked(&toks, &tgts, &qpos_all, batch, seq_len);
            let lr = cosine_lr(s, steps, 2.0e-3, 30);
            tr.step_opt(lr, 0.01, 1.0, 1.0);
            if (s + 1) % 500 == 0 && (s + 1) < steps {
                let mut prng = BenchRng::new(888001);
                let (mut c5, mut t5) = (0usize, 0usize);
                for _ in 0..8 {
                    let (t, y, qpos) = gen_passkey_seq(512, &mut prng);
                    let (_, c, n) = tr.eval_positions_acc(&t, &y, &qpos);
                    c5 += c; t5 += n;
                }
                let mut prng2 = BenchRng::new(888002);
                let (mut c20, mut t20) = (0usize, 0usize);
                for _ in 0..8 {
                    let (t, y, qpos) = gen_passkey_seq(2048, &mut prng2);
                    let (_, c, n) = tr.eval_positions_acc(&t, &y, &qpos);
                    c20 += c; t20 += n;
                }
                println!("    [{} @ step {:4}] quick 1x@512={:5.1}% | 4x@2048={:5.1}%", name, s + 1, 100.0 * c5 as f64 / t5 as f64, 100.0 * c20 as f64 / t20 as f64);
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();

        // Eval at 1x (512) and 4x (2048)
        let mut eval_at = |elen: usize, seed: u64| -> (f64, f64) {
            let mut erng = BenchRng::new(seed);
            let (mut ce_sum, mut corr, mut tot) = (0.0f64, 0usize, 0usize);
            for _ in 0..32 {
                let (t, y, qpos) = gen_passkey_seq(elen, &mut erng);
                let (ce, c, n) = tr.eval_positions_acc(&t, &y, &qpos);
                ce_sum += ce as f64 * n as f64;
                corr += c;
                tot += n;
            }
            (100.0 * corr as f64 / tot as f64, ce_sum / tot as f64)
        };
        let (acc_512, ce_512) = eval_at(512, 888001);
        let (acc_2048, ce_2048) = eval_at(2048, 888002);
        println!(
            "  {} | 1x@512 Acc {:6.2}% (CE {:.4}) | 4x@2048 Acc {:6.2}% (CE {:.4}) | {:.1}s",
            name, acc_512, ce_512, acc_2048, ce_2048, elapsed
        );
    }
}

fn run_task_ja_lm(steps: usize) {
    println!("\n======================================================================");
    println!("  TASK 3: Japanese Real-Text LM (data/val_ja.bin 80/20 split, seq=512)");
    println!("======================================================================");
    let mut shard = TokenShard::open("data/val_ja.bin").expect("Failed to open data/val_ja.bin");
    let n_tot = shard.num_tokens as usize;
    let split = (n_tot * 80) / 100;
    let (vocab, batch, seq_len) = (32768, 4, 512);
    let archs = [
        ("FullCausal", AttnKind::FullCausal),
        ("KvMergeUnb", AttnKind::KvMergeUnb),
        ("MES-KV    ", AttnKind::MesKv),
    ];

    for (name, attn) in archs {
        let mut tr = build_trainer(vocab, attn, 42);
        let mut rng = BenchRng::new(202603);
        let t0 = Instant::now();
        for s in 0..steps {
            let mut toks = Vec::with_capacity(batch * seq_len);
            let mut tgts = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let start = rng.usize(split - seq_len - 1) as u64;
                let (x, y) = shard.read_window(start, seq_len).expect("read_window failed");
                toks.extend_from_slice(&x);
                tgts.extend_from_slice(&y);
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&toks, &tgts, batch, seq_len, 1.0);
            let lr = cosine_lr(s, steps, 1.5e-3, 15);
            tr.step_opt(lr, 0.01, 1.0, 1.0);
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let tok_s = (steps * batch * seq_len) as f64 / elapsed;

        // Deterministic validation on last 20% (16 chunks of 512)
        let mut val_sum = 0.0f64;
        let val_chunks = 16usize;
        let val_stride = (n_tot - split - seq_len - 1) / val_chunks;
        for c in 0..val_chunks {
            let st = (split + c * val_stride) as u64;
            let (toks, tgts) = shard.read_window(st, seq_len).expect("val read_window failed");
            val_sum += tr.eval_loss(&toks, &tgts) as f64;
        }
        let val_loss = val_sum / val_chunks as f64;
        println!(
            "  {} | params {:.2}M | val_loss {:.4} | {:.0} tok/s ({:.1}s)",
            name, tr.num_params() as f64 / 1e6, val_loss, tok_s, elapsed
        );
    }
}

pub fn run_mes_bench_cli(args: &[String]) {
    let mut steps = 250usize;
    let mut ja_steps = 150usize;
    let mut st_batch = 4usize;
    let mut only_task = 0usize;
    let mut only_arch: Option<AttnKind> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" if i + 1 < args.len() => { steps = args[i + 1].parse().unwrap_or(250); i += 2; }
            "--ja-steps" if i + 1 < args.len() => { ja_steps = args[i + 1].parse().unwrap_or(150); i += 2; }
            "--st-batch" if i + 1 < args.len() => { st_batch = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--only-task" if i + 1 < args.len() => { only_task = args[i + 1].parse().unwrap_or(0); i += 2; }
            "--only-arch" if i + 1 < args.len() => {
                only_arch = match args[i + 1].as_str() {
                    "full" => Some(AttnKind::FullCausal),
                    "unb" => Some(AttnKind::KvMergeUnb),
                    "mes" => Some(AttnKind::MesKv),
                    _ => None,
                };
                i += 2;
            }
            _ => { i += 1; }
        }
    }
    println!("MES-KV 3-Way Pure-Rust Benchmark Arena (6L, d=256, H=8, SWA=64, 2L SWA + 4L Mem)");
    if only_task == 0 || only_task == 1 {
        run_task_state_tracking(steps, st_batch, only_arch);
    }
    if only_task == 0 || only_task == 2 {
        run_task_passkey_extrap(steps, only_arch);
    }
    if (only_task == 0 || only_task == 3) && ja_steps > 0 {
        run_task_ja_lm(ja_steps);
    }
}
