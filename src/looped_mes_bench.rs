//! Looped MES-KV Head-to-Head Benchmark:
//!   Non-Looped (K=1) vs Shared-Bank Looped vs Full-Write Looped
//!
//! Task: Follow-Until-Sink Multi-Hop Pointer Chasing strictly outside SWA=64.
//! - Disjoint pointer nodes (`0..32`), independent random terminal sinks (`32..48`,
//!   sampled WITH replacement so SWA process-of-elimination gives 0% shortcut;
//!   random chance = 1/16 = 6.25%).
//! - Edges `[EDGE, u, v]` are placed in SHUFFLED order in `pos 0..160` so multi-hop
//!   chains cannot be pre-collapsed during prefix scanning.
//! - Queries `[QRY, start_node, sink]` sit at `pos seq_len-18..seq_len` (>= 334 tokens
//!   away from all edges, > 5.2x SWA=64), forcing 100% of every hop through MES-KV.
//! - Train ONLY on {1-hop, 2-hop, 3-hop} chains at K_train = 4, seq = 512.
//! - Evaluate zero-shot loop-depth extrapolation on UNSEEN {4-hop, 5-hop} chains
//!   across K_eval = 1, 2, 3, 4, 5, 6, 8 (plus 1-3 hop fixed-point stability at K_eval = 8)
//!   and 4x length extrapolation at seq = 2048.

use std::time::Instant;

use crate::ffn_grid::{AttnKind, FfnGridTrainer, FfnKind, LoopMode};
use crate::model::ModelConfig;

const VOCAB_SIZE: usize = 128;
const N_NODES: usize = 32;
const SINK_LO: usize = 32;
const N_SINKS: usize = 16;
const TOK_EDGE: usize = 48;
const TOK_QRY: usize = 49;
const NOISE_LO: usize = 50;
const NOISE_SZ: usize = VOCAB_SIZE - NOISE_LO;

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
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.usize(i + 1);
            slice.swap(i, j);
        }
    }
}

fn make_cfg() -> ModelConfig {
    ModelConfig {
        vocab_size: VOCAB_SIZE,
        dim: 256,
        n_heads: 8,
        n_layers: 2, // Layer 0: Prelude SWA, Layer 1: Looped MES-KV
        n_entry: 1,
        n_exit: 1,
        coarse_layers: vec![1, 1],
        coarse_loops: vec![1, 1],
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

fn build_trainer(loop_mode: LoopMode, loop_iters: usize, seed: u64) -> FfnGridTrainer {
    let cfg = make_cfg();
    let lut: Vec<usize> = (0..VOCAB_SIZE).collect();
    let mut tr = FfnGridTrainer::new(cfg, seed, lut, AttnKind::MesKv, FfnKind::Relu2);
    tr.set_swa_prefix(1); // Layer 0 = Prelude SWA (local 2-token binding), Layer 1 = MES-KV
    tr.loop_mode = loop_mode;
    tr.loop_iters = loop_iters;
    tr
}

fn cosine_lr(step: usize, total: usize, max_lr: f32, warmup: usize) -> f32 {
    if step < warmup {
        return max_lr * ((step + 1) as f32 / warmup as f32);
    }
    let p = (step - warmup) as f32 / (total.saturating_sub(warmup).max(1)) as f32;
    let min_lr = max_lr * 0.05;
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * p).cos())
}

/// Generate a Follow-Until-Sink Multi-Hop Pointer Chasing sequence.
/// Pointer nodes are disjoint per sequence (out-degree = 1, unambiguous), while
/// terminal sinks are sampled INDEPENDENTLY WITH REPLACEMENT (zero SWA shortcut!).
fn gen_multihop_seq(
    seq_len: usize,
    hop_spec: &[usize],
    rng: &mut BenchRng,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let n_chains = hop_spec.len();
    let mut nodes: Vec<usize> = (0..N_NODES).collect();
    rng.shuffle(&mut nodes);

    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut queries: Vec<(usize, usize)> = Vec::with_capacity(n_chains);
    let mut node_cursor = 0usize;

    for &hops in hop_spec {
        assert!(hops >= 1);
        let start = nodes[node_cursor];
        let sink = SINK_LO + rng.usize(N_SINKS); // Independent with replacement!
        let mut cur = start;
        node_cursor += 1;
        for _ in 1..hops {
            let nxt = nodes[node_cursor];
            node_cursor += 1;
            edges.push((cur, nxt));
            cur = nxt;
        }
        edges.push((cur, sink));
        queries.push((start, sink));
    }

    // Shuffle edges so multi-hop chains CANNOT be resolved sequentially in prefix!
    rng.shuffle(&mut edges);
    rng.shuffle(&mut queries);

    let mut raw = vec![0usize; seq_len + 1];
    for x in &mut raw {
        *x = NOISE_LO + rng.usize(NOISE_SZ);
    }

    // Place shuffled edges in prefix `pos 0..160`
    let prefix_limit = 160usize.min(seq_len.saturating_sub(n_chains * 3 + 96));
    let total_edge_toks = edges.len() * 3;
    assert!(total_edge_toks <= prefix_limit, "Too many edges ({}) for prefix_limit {}", total_edge_toks, prefix_limit);
    let slack = prefix_limit - total_edge_toks;
    let max_gap = if !edges.is_empty() { (slack / edges.len()).min(3) } else { 0 };
    let mut pos = 0usize;
    for &(u, v) in &edges {
        raw[pos] = TOK_EDGE;
        raw[pos + 1] = u;
        raw[pos + 2] = v;
        pos += 3;
        if max_gap > 0 && pos + 3 * edges.len() <= prefix_limit {
            pos += rng.usize(max_gap + 1);
        }
    }

    // Place queries at the very end (`pos >= seq_len - 3*n_chains`, strictly > 5x SWA away)
    let q_start = seq_len - n_chains * 3;
    let mut q_positions = Vec::with_capacity(n_chains);
    for (qi, &(start, sink)) in queries.iter().enumerate() {
        let p = q_start + qi * 3;
        raw[p] = TOK_QRY;
        raw[p + 1] = start;
        raw[p + 2] = sink;
        q_positions.push(p + 1);
    }

    let tokens = raw[..seq_len].to_vec();
    let targets = raw[1..seq_len + 1].to_vec();
    (tokens, targets, q_positions)
}

fn eval_hop_acc(
    tr: &mut FfnGridTrainer,
    seq_len: usize,
    hops: usize,
    k_eval: usize,
    n_seqs: usize,
    seed: u64,
) -> (f32, f32) {
    let saved_k = tr.loop_iters;
    tr.loop_iters = k_eval;
    let mut rng = BenchRng::new(seed);
    let hop_spec = vec![hops; 6]; // 6 chains x 5 hops = 30 <= N_NODES=32
    let mut ce_sum = 0.0f64;
    let mut ok_sum = 0usize;
    let mut tot_sum = 0usize;
    for _ in 0..n_seqs {
        let (toks, tgts, qpos) = gen_multihop_seq(seq_len, &hop_spec, &mut rng);
        let (ce, ok, tot) = tr.eval_positions_acc(&toks, &tgts, &qpos);
        ce_sum += ce as f64;
        ok_sum += ok;
        tot_sum += tot;
    }
    tr.loop_iters = saved_k;
    let acc = 100.0 * ok_sum as f32 / tot_sum.max(1) as f32;
    let ce = (ce_sum / n_seqs.max(1) as f64) as f32;
    (acc, ce)
}

struct ModelSummary {
    name: &'static str,
    tok_per_s: f64,
    elapsed_s: f64,
    grid_512: Vec<(usize, [f32; 5])>,
    grid_2048: Vec<(usize, [f32; 5])>,
}

fn train_and_eval_variant(
    name: &'static str,
    loop_mode: LoopMode,
    k_train: usize,
    steps: usize,
    batch: usize,
    seed: u64,
) -> ModelSummary {
    let seq_len = 512usize;
    let mut tr = build_trainer(loop_mode, k_train, seed);
    println!(
        "\n================================================================================\n\
         Training: {} (mode={:?}, K_train={}, params={:.2}M, steps={}, B={}, seq={})\n\
         ================================================================================",
        name,
        loop_mode,
        k_train,
        tr.num_params() as f64 / 1e6,
        steps,
        batch,
        seq_len
    );

    let mut rng = BenchRng::new(seed ^ 0x5EED_CAFE);
    // Training distribution: strictly {1-hop, 2-hop, 3-hop} (4-hop & 5-hop 100% UNSEEN!)
    let train_hops = [1usize, 1, 2, 2, 3, 3];
    let t0 = Instant::now();

    for step in 0..steps {
        let mut b_toks = Vec::with_capacity(batch * seq_len);
        let mut b_tgts = Vec::with_capacity(batch * seq_len);
        let mut b_qpos = Vec::with_capacity(batch * train_hops.len());
        for b in 0..batch {
            let (toks, tgts, qpos) = gen_multihop_seq(seq_len, &train_hops, &mut rng);
            let base = b * seq_len;
            b_toks.extend_from_slice(&toks);
            b_tgts.extend_from_slice(&tgts);
            for p in qpos {
                b_qpos.push(base + p);
            }
        }
        tr.zero_grad();
        let _ = tr.forward_backward_masked(&b_toks, &b_tgts, &b_qpos, batch, seq_len);
        let lr = cosine_lr(step, steps, 6e-3, 100);
        tr.step_opt(lr, 0.01, 1.0, 1.0);

        if (step + 1) % 300 == 0 || step == 0 {
            let el = t0.elapsed().as_secs_f64();
            let tps = ((step + 1) * batch * seq_len) as f64 / el.max(1e-6);
            let (a1, c1) = eval_hop_acc(&mut tr, 512, 1, k_train, 12, 9001);
            let (a2, c2) = eval_hop_acc(&mut tr, 512, 2, k_train, 12, 9002);
            let (a3, c3) = eval_hop_acc(&mut tr, 512, 3, k_train, 12, 9003);
            let ke4 = if loop_mode == LoopMode::None { 1 } else { 6 };
            let (a4, _) = eval_hop_acc(&mut tr, 512, 4, ke4, 12, 9004);
            println!(
                "  step {:4}/{} | {:6.0} tok/s | 1h={:5.1}%({:.2}) 2h={:5.1}%({:.2}) 3h={:5.1}%({:.2}) | unseen 4h(@K={})={:5.1}%",
                step + 1, steps, tps, a1, c1, a2, c2, a3, c3, ke4, a4
            );
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let tok_per_s = (steps * batch * seq_len) as f64 / elapsed_s.max(1e-6);

    // Full Zero-Shot Evaluation Matrix (240 queries per cell = 40 seqs x 6 chains)
    let k_list_512: Vec<usize> = if loop_mode == LoopMode::None {
        vec![1]
    } else {
        vec![1, 2, 3, 4, 5, 6, 8]
    };
    let mut grid_512 = Vec::new();
    println!("\n  [Zero-Shot Eval @ seq=512 (40 seqs x 6 = 240 queries/cell, chance=6.25%)]");
    println!("  K_eval |  1-hop  |  2-hop  |  3-hop  || 4-hop*  | 5-hop*  (*unseen)");
    for &ke in &k_list_512 {
        let mut row = [0.0f32; 5];
        for h in 1..=5 {
            let (acc, _) = eval_hop_acc(&mut tr, 512, h, ke, 40, 70000 + h as u64);
            row[h - 1] = acc;
        }
        println!(
            "    K={:<2} | {:6.2}% | {:6.2}% | {:6.2}% || {:6.2}% | {:6.2}%",
            ke, row[0], row[1], row[2], row[3], row[4]
        );
        grid_512.push((ke, row));
    }

    // 4x Length Extrapolation Eval @ seq=2048
    let k_list_2048: Vec<usize> = if loop_mode == LoopMode::None {
        vec![1]
    } else {
        vec![4, 6, 8]
    };
    let mut grid_2048 = Vec::new();
    println!("\n  [4x Length Extrapolation Eval @ seq=2048 (20 seqs x 6 = 120 queries/cell)]");
    println!("  K_eval |  1-hop  |  2-hop  |  3-hop  || 4-hop*  | 5-hop*  (*unseen)");
    for &ke in &k_list_2048 {
        let mut row = [0.0f32; 5];
        for h in 1..=5 {
            let (acc, _) = eval_hop_acc(&mut tr, 2048, h, ke, 20, 80000 + h as u64);
            row[h - 1] = acc;
        }
        println!(
            "    K={:<2} | {:6.2}% | {:6.2}% | {:6.2}% || {:6.2}% | {:6.2}%",
            ke, row[0], row[1], row[2], row[3], row[4]
        );
        grid_2048.push((ke, row));
    }

    ModelSummary {
        name,
        tok_per_s,
        elapsed_s,
        grid_512,
        grid_2048,
    }
}

pub fn run_looped_mes_bench_cli(args: &[String]) {
    let mut steps = 2400usize;
    let mut batch = 16usize;
    let mut seed = 42u64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" if i + 1 < args.len() => {
                steps = args[i + 1].parse().unwrap_or(steps);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch = args[i + 1].parse().unwrap_or(batch);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(seed);
                i += 2;
            }
            _ => i += 1,
        }
    }

    println!("================================================================================");
    println!("Looped MES-KV Showdown: Multi-Hop Reasoning & Zero-Shot Loop Extrapolation");
    println!("  Model: 1L Prelude SWA (W=64) + 1L Looped MES-KV (d=256, H=8, hd=32)");
    println!("  Task : Follow-Until-Sink (32 ptrs, 16 indep sinks -> 6.25% chance, ZERO SWA leak)");
    println!("  Train: {{1,2,3}}-hop shuffled edges (pos<160), queries (pos>=494), K_train=4");
    println!("  Eval : Zero-shot {{1..5}}-hop @ K_eval=1..8 (seq=512) + 4x Length (seq=2048)");
    println!("================================================================================");

    let s_none = train_and_eval_variant("Non-Looped MES-KV (K=1)", LoopMode::None, 1, steps, batch, seed);
    let s_shared = train_and_eval_variant("Shared-Bank Looped MES-KV (K_train=4)", LoopMode::SharedBank, 4, steps, batch, seed);
    let s_full = train_and_eval_variant("Full-Write Looped MES-KV (K_train=4)", LoopMode::FullWrite, 4, steps, batch, seed);

    println!("\n================================================================================");
    println!("FINAL SUMMARY");
    println!("================================================================================");
    for s in [&s_none, &s_shared, &s_full] {
        println!(
            "  {:38} | {:7.0} tok/s ({:5.1}s)",
            s.name, s.tok_per_s, s.elapsed_s
        );
        if let Some((ke, row)) = s.grid_512.iter().find(|(k, _)| *k == 4).or_else(|| s.grid_512.last()) {
            println!(
                "    seq=512  @ K={}: 1h={:5.1}% 2h={:5.1}% 3h={:5.1}% | unseen 4h={:5.1}% 5h={:5.1}%",
                ke, row[0], row[1], row[2], row[3], row[4]
            );
        }
        if let Some((ke, row)) = s.grid_512.iter().find(|(k, _)| *k == 8) {
            println!(
                "    seq=512  @ K={}: 1h={:5.1}% 2h={:5.1}% 3h={:5.1}% | unseen 4h={:5.1}% 5h={:5.1}%",
                ke, row[0], row[1], row[2], row[3], row[4]
            );
        }
        if let Some((ke, row)) = s.grid_2048.iter().find(|(k, _)| *k == 6).or_else(|| s.grid_2048.last()) {
            println!(
                "    seq=2048 @ K={}: 1h={:5.1}% 2h={:5.1}% 3h={:5.1}% | unseen 4h={:5.1}% 5h={:5.1}%",
                ke, row[0], row[1], row[2], row[3], row[4]
            );
        }
    }
}
