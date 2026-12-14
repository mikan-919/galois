//! MES-KV Publication Readiness Benchmark Suite (Stages 1 - 4)
//!
//! Stage 1 (`mes-paper-s1`): Apples-to-Apples LM Showdown on 2.15B-byte English Corpus
//!   - 1A: Medium (d=256, H=4 [hd=64], 6L, seq=512, W=64) — Pure vs Hybrid:
//!         FullCausal vs SWA-Only vs Pure-GDN vs SWA+GDN vs SWA+MES-KV vs Hybrid-GDN vs Hybrid-MES-KV
//!   - 1B: Scaled-Up (d=512, H=8 [hd=64], 12L, ~38M params, seq=1024, W=128) —
//!         FullCausal vs SWA-Only vs Hybrid-GDN vs Hybrid-MES-KV (equal tokens + equal wall-clock)
//!
//! Stage 2 (`mes-paper-s2`): Memory Capacity Ceiling & Long-Context Extrapolation
//!   - 2A: MQAR Capacity Sweep (N_kv in {16, 32, 64, 128} bindings strictly outside SWA=64)
//!   - 2B: Multi-Overwrite State Tracking (16 keys, 6 overwrites/key strictly outside SWA=64)
//!   - 2C: Zero-Shot Length Extrapolation (train seq=512 -> eval seq=512, 1024, 2048, 4096, 8192)
//!
//! Stage 3 (`mes-paper-s3`): v28 Minimal Core & 1-Component Ablation Table
//!   - Full v28 vs -KeyShift vs -LearnedBeta vs bank_cap={64,128} vs tau={0.50,0.85,0.99}
//!   - Evaluated on BOTH 2.15B English LM AND MQAR-64 + Multi-Overwrite State-Tracking
//!
//! Stage 4 (`mes-paper-s4`): Systems Reality Check on RTX 5060 Ti (d=512, H=8, 12L)
//!   - Measured GPU Prefill throughput & latency across L = 1K, 2K, 4K, 8K, 16K
//!   - Exact analytical KV/State Memory MB per sequence across L = 1K..128K

use std::io::{self, IsTerminal, Write};
use std::time::Instant;

use crate::backend;
use crate::data::TokenShard;
use crate::ffn_grid::{AttnKind, FfnGridTrainer, FfnKind, MesLayerStat, PosMode};
use crate::model::{ModelConfig, Rng};

/// Zero-dependency Python `rich.progress`-style ANSI live progress bar (renders to stderr when TTY).
pub(crate) struct RichProgress {
    label: String,
    total: usize,
    start: Instant,
    last_draw: Instant,
    is_tty: bool,
    cursor_hidden: bool,
    ema_loss: Option<f32>,
    spin: usize,
}

impl RichProgress {
    pub(crate) fn new(label: impl Into<String>, total: usize) -> Self {
        let now = Instant::now();
        let is_tty = io::stderr().is_terminal();
        Self {
            label: label.into(),
            total: total.max(1),
            start: now,
            last_draw: now - std::time::Duration::from_secs(1),
            is_tty,
            cursor_hidden: false,
            ema_loss: None,
            spin: 0,
        }
    }

    fn fmt_mmss(secs: f64) -> String {
        let s = secs.max(0.0).round() as u64;
        format!("{:02}:{:02}", s / 60, s % 60)
    }

    fn write_frame(&mut self, line: &str) {
        let mut buf = String::with_capacity(line.len() + 64);
        buf.push_str("\x1b[?2026h");
        if !self.cursor_hidden {
            buf.push_str("\x1b[?25l");
            self.cursor_hidden = true;
        }
        buf.push('\r');
        buf.push_str(line);
        buf.push_str("\x1b[K\x1b[?2026l");
        let mut err = io::stderr().lock();
        let _ = err.write_all(buf.as_bytes());
        let _ = err.flush();
    }

    pub(crate) fn update(&mut self, done: usize, loss: Option<f32>, tok_s: f64) {
        if let Some(l) = loss {
            if l.is_finite() {
                self.ema_loss = Some(match self.ema_loss {
                    Some(prev) => 0.9 * prev + 0.1 * l,
                    None => l,
                });
            }
        }
        if !self.is_tty {
            return;
        }
        if done < self.total && self.last_draw.elapsed().as_millis() < 160 {
            return;
        }
        self.last_draw = Instant::now();
        const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let frame = FRAMES[self.spin % FRAMES.len()];
        self.spin = self.spin.wrapping_add(1);

        let frac = (done as f64 / self.total as f64).clamp(0.0, 1.0);
        let width = 22usize;
        let filled = ((frac * width as f64).round() as usize).min(width);
        let bar_color = if done >= self.total { "\x1b[92m" } else { "\x1b[95m" };
        let mut bar = String::with_capacity(width * 4 + 32);
        bar.push_str(bar_color);
        for _ in 0..filled {
            bar.push('━');
        }
        if filled < width {
            bar.push_str("\x1b[90m");
            if filled > 0 {
                bar.push('╸');
                for _ in (filled + 1)..width {
                    bar.push('━');
                }
            } else {
                for _ in 0..width {
                    bar.push('━');
                }
            }
        }
        bar.push_str("\x1b[0m");

        let elapsed = self.start.elapsed().as_secs_f64();
        let eta = if done > 0 && done < self.total {
            elapsed * (self.total - done) as f64 / done as f64
        } else {
            0.0
        };
        let loss_str = match self.ema_loss {
            Some(l) => format!(" \x1b[33mloss {:.4}\x1b[0m", l),
            None => String::new(),
        };
        let tps_str = if tok_s > 0.0 {
            format!(" \x1b[36m{:5.1}k t/s\x1b[0m", tok_s / 1e3)
        } else {
            String::new()
        };

        let line = format!(
            "\x1b[96m{}\x1b[0m \x1b[1m{:<28.28}\x1b[0m {} {}{:3.0}%\x1b[0m \x1b[2m{:>4}/{:<4}\x1b[0m{}{} \x1b[32m{}\x1b[0m\x1b[2m<\x1b[0m\x1b[36m{}\x1b[0m",
            frame,
            self.label,
            bar,
            bar_color,
            frac * 100.0,
            done,
            self.total,
            loss_str,
            tps_str,
            Self::fmt_mmss(elapsed),
            Self::fmt_mmss(eta),
        );
        self.write_frame(&line);
    }

    pub(crate) fn status(&mut self, msg: &str) {
        if !self.is_tty {
            return;
        }
        const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let frame = FRAMES[self.spin % FRAMES.len()];
        self.spin = self.spin.wrapping_add(1);
        let elapsed = self.start.elapsed().as_secs_f64();
        let line = format!(
            "\x1b[96m{}\x1b[0m \x1b[1m{:<28.28}\x1b[0m \x1b[94m{}\x1b[0m \x1b[2m({})\x1b[0m",
            frame,
            self.label,
            msg,
            Self::fmt_mmss(elapsed),
        );
        self.write_frame(&line);
    }

    pub(crate) fn finish(&mut self) {
        if !self.is_tty {
            return;
        }
        let mut err = io::stderr().lock();
        if self.cursor_hidden {
            let _ = err.write_all(b"\x1b[?2026h\r\x1b[2K\x1b[?25h\x1b[?2026l");
            self.cursor_hidden = false;
        } else {
            let _ = err.write_all(b"\r\x1b[2K");
        }
        let _ = err.flush();
    }
}

impl Drop for RichProgress {
    fn drop(&mut self) {
        if self.is_tty && self.cursor_hidden {
            let mut err = io::stderr().lock();
            let _ = err.write_all(b"\r\x1b[2K\x1b[?25h");
            let _ = err.flush();
            self.cursor_hidden = false;
        }
    }
}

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

pub(crate) fn make_cfg(vocab: usize, dim: usize, n_heads: usize, n_layers: usize, swa_window: usize) -> ModelConfig {
    ModelConfig {
        vocab_size: vocab,
        dim,
        n_heads,
        n_layers,
        n_entry: 1,
        n_exit: 1,
        coarse_layers: vec![1, 1, 2],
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
        swa_window: Some(swa_window),
        rope_base: 10000.0,
    }
}

pub(crate) fn cosine_lr(step: usize, total: usize, max_lr: f32, warmup: usize) -> f32 {
    if step < warmup {
        return max_lr * ((step + 1) as f32 / warmup.max(1) as f32);
    }
    let p = (step - warmup) as f32 / total.saturating_sub(warmup).max(1) as f32;
    let min_lr = max_lr * 0.1;
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * p).cos())
}

fn load_fixed_windows(shard: &mut TokenShard, n_wins: usize, seq_len: usize) -> Vec<(Vec<usize>, Vec<usize>)> {
    let max_off = shard.num_tokens.saturating_sub((seq_len + 1) as u64);
    let stride = (max_off / n_wins.max(1) as u64).max(1);
    let mut out = Vec::with_capacity(n_wins);
    for w in 0..n_wins {
        let off = (w as u64 * stride).min(max_off);
        let (x, y) = shard.read_window(off, seq_len).expect("read_window failed");
        out.push((x, y));
    }
    out
}

pub(crate) fn eval_windows(tr: &mut FfnGridTrainer, wins: &[(Vec<usize>, Vec<usize>)]) -> f32 {
    let mut sum = 0.0f64;
    for (x, y) in wins {
        sum += tr.eval_loss(x, y) as f64;
    }
    (sum / wins.len().max(1) as f64) as f32
}

// =============================================================================
// Stage 1: Apples-to-Apples LM Showdown on 2.15B Real English Corpus
// =============================================================================

struct LmSpec {
    name: &'static str,
    attn: AttnKind,
    swa_prefix: usize,
    pure_global: bool,
    bank_cap: usize,
    tau: f32,
    use_key_shift: bool,
    fixed_beta: Option<f32>,
}

struct LmResult {
    name: &'static str,
    params_m: f64,
    tok_s: f64,
    val_mid: f32,
    val_final: f32,
    val_wc: Option<(usize, f32)>,
}

fn run_lm_trial(
    spec: &LmSpec,
    dim: usize,
    n_heads: usize,
    n_layers: usize,
    seq_len: usize,
    swa_window: usize,
    batch: usize,
    steps: usize,
    lr: f32,
    wc_checkpoint_secs: Option<f64>,
    train_shard: &mut TokenShard,
    val_wins: &[(Vec<usize>, Vec<usize>)],
) -> LmResult {
    let cfg = make_cfg(256, dim, n_heads, n_layers, swa_window);
    let lut: Vec<usize> = (0..256).collect();
    let mut tr = FfnGridTrainer::new(cfg, 42, lut, spec.attn, FfnKind::Relu2);
    tr.set_swa_prefix(spec.swa_prefix);
    tr.set_pure_global(spec.pure_global);
    if spec.attn == AttnKind::MesKv {
        tr.set_mes_ablation(spec.bank_cap, spec.tau, spec.use_key_shift, spec.fixed_beta);
    }
    let params_m = tr.num_params() as f64 / 1e6;

    let mut rng = Rng::new(2026);
    let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
    let t0 = Instant::now();
    let mut train_secs = 0.0f64;
    let mut val_mid = 0.0f32;
    let mut val_wc: Option<(usize, f32)> = None;
    let mid_step = steps / 2;

    for step in 0..steps {
        let mut b_x = Vec::with_capacity(batch * seq_len);
        let mut b_y = Vec::with_capacity(batch * seq_len);
        for _ in 0..batch {
            let off = rng.next_u64() % max_off.max(1);
            let (x, y) = train_shard.read_window(off, seq_len).expect("t1 read");
            b_x.extend_from_slice(&x);
            b_y.extend_from_slice(&y);
        }
        let ts = Instant::now();
        tr.zero_grad();
        let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
        let cur_lr = cosine_lr(step, steps, lr, 50);
        tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
        backend::sync();
        train_secs += ts.elapsed().as_secs_f64();

        if step + 1 == mid_step {
            val_mid = eval_windows(&mut tr, val_wins);
        }
        if let Some(wc_s) = wc_checkpoint_secs {
            if val_wc.is_none() && train_secs >= wc_s {
                let v = eval_windows(&mut tr, val_wins);
                val_wc = Some((step + 1, v));
            }
        }
    }

    let val_final = eval_windows(&mut tr, val_wins);
    let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
    let wc_str = match val_wc {
        Some((st, v)) => format!(" | WC@{:.0}s: step={:4} val={:.4}", wc_checkpoint_secs.unwrap(), st, v),
        None => String::new(),
    };
    println!(
        "  {:<22} | {:5.2}M | {:7.0} tok/s | mid={:.4} | final={:.4}{} ({:.1}s)",
        spec.name, params_m, tok_s, val_mid, val_final, wc_str, t0.elapsed().as_secs_f64()
    );
    LmResult { name: spec.name, params_m, tok_s, val_mid, val_final, val_wc }
}

pub fn run_stage1_cli(args: &[String]) {
    let mut only_1a = false;
    let mut only_1b = false;
    for a in args {
        if a == "--1a" { only_1a = true; }
        if a == "--1b" { only_1b = true; }
    }
    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");

    if !only_1b {
        println!("==========================================================================================");
        println!("STAGE 1A: Medium LM Showdown (d=256, H=4 [hd=64], 6L, seq=512, W=64, B=8, 1500 steps)");
        println!("  Corpus: /home/nixos/.hyph/data/train.bin (2.15B bytes, 100% fresh non-repeating)");
        println!("==========================================================================================");
        let val_wins = load_fixed_windows(&mut val_shard, 32, 512);
        let specs = [
            LmSpec { name: "FullCausal",          attn: AttnKind::FullCausal, swa_prefix: 0, pure_global: false, bank_cap: 256, tau: 0.70, use_key_shift: true, fixed_beta: None },
            LmSpec { name: "SWA-Only (W=64)",     attn: AttnKind::MesKv,      swa_prefix: 6, pure_global: false, bank_cap: 256, tau: 0.70, use_key_shift: true, fixed_beta: None },
            LmSpec { name: "Pure-GDN (no SWA)",   attn: AttnKind::Gdn,        swa_prefix: 0, pure_global: true,  bank_cap: 256, tau: 0.70, use_key_shift: true, fixed_beta: None },
            LmSpec { name: "SWA+GDN (all 6L)",    attn: AttnKind::Gdn,        swa_prefix: 0, pure_global: false, bank_cap: 256, tau: 0.70, use_key_shift: true, fixed_beta: None },
            LmSpec { name: "SWA+MES-KV (all 6L)", attn: AttnKind::MesKv,      swa_prefix: 0, pure_global: false, bank_cap: 256, tau: 0.70, use_key_shift: true, fixed_beta: None },
            LmSpec { name: "Hybrid-GDN (2+4)",    attn: AttnKind::Gdn,        swa_prefix: 2, pure_global: false, bank_cap: 256, tau: 0.70, use_key_shift: true, fixed_beta: None },
            LmSpec { name: "Hybrid-MES-KV (2+4)", attn: AttnKind::MesKv,      swa_prefix: 2, pure_global: false, bank_cap: 256, tau: 0.70, use_key_shift: true, fixed_beta: None },
        ];
        let mut res = Vec::new();
        for s in &specs {
            res.push(run_lm_trial(s, 256, 4, 6, 512, 64, 8, 1500, 3e-3, None, &mut train_shard, &val_wins));
        }
        let full_v = res[0].val_final;
        let swa_v = res[1].val_final;
        println!("\n--- Stage 1A Summary (vs SWA-Only={:.4}, vs FullCausal={:.4}) ---", swa_v, full_v);
        for r in &res {
            println!(
                "  {:<22} | {:5.2}M | {:7.0} tok/s | Val={:.4} | vs SWA={:+.4} | gap to Full={:+.4}",
                r.name, r.params_m, r.tok_s, r.val_final, r.val_final - swa_v, r.val_final - full_v
            );
        }
    }

    if !only_1a {
        println!("\n==========================================================================================");
        println!("STAGE 1B: Scaled-Up LM Showdown (d=512, H=8 [hd=64], 12L, ~38M params, seq=1024, W=128)");
        println!("  B=4, 1000 steps (4.10M fresh bytes) + Wall-Clock Checkpoint @ 45s");
        println!("==========================================================================================");
        let val_wins = load_fixed_windows(&mut val_shard, 16, 1024);
        let specs = [
            LmSpec { name: "FullCausal-38M",      attn: AttnKind::FullCausal, swa_prefix: 0,  pure_global: false, bank_cap: 256, tau: 0.70, use_key_shift: true, fixed_beta: None },
            LmSpec { name: "SWA-Only-38M (W=128)",attn: AttnKind::MesKv,      swa_prefix: 12, pure_global: false, bank_cap: 256, tau: 0.70, use_key_shift: true, fixed_beta: None },
            LmSpec { name: "Hybrid-GDN-38M",      attn: AttnKind::Gdn,        swa_prefix: 2,  pure_global: false, bank_cap: 256, tau: 0.70, use_key_shift: true, fixed_beta: None },
            LmSpec { name: "Hybrid-MES-KV-38M",   attn: AttnKind::MesKv,      swa_prefix: 2,  pure_global: false, bank_cap: 256, tau: 0.70, use_key_shift: true, fixed_beta: None },
        ];
        let mut res = Vec::new();
        for s in &specs {
            res.push(run_lm_trial(s, 512, 8, 12, 1024, 128, 4, 1000, 2e-3, Some(45.0), &mut train_shard, &val_wins));
        }
        let full_v = res[0].val_final;
        let swa_v = res[1].val_final;
        println!("\n--- Stage 1B Summary (38M, seq=1024, W=128) ---");
        for r in &res {
            let wc = match r.val_wc {
                Some((st, v)) => format!("step={:4} val={:.4}", st, v),
                None => format!("final val={:.4}", r.val_final),
            };
            println!(
                "  {:<22} | {:5.2}M | {:7.0} tok/s | 1k-Val={:.4} (vs SWA {:+.4}, vs Full {:+.4}) | WC@45s: {}",
                r.name, r.params_m, r.tok_s, r.val_final, r.val_final - swa_v, r.val_final - full_v, wc
            );
        }
    }
}

// =============================================================================
// Stage 2: Memory Capacity Ceiling (MQAR) + Multi-Overwrite + Length Extrap
// =============================================================================

const MQ_VOCAB: usize = 256;
const MQ_N_KEYS: usize = 128;   // 0..128
const MQ_VAL_LO: usize = 128;   // 128..192 (64 distinct values -> 1.56% random chance)
const MQ_N_VALS: usize = 64;
const MQ_TOK_BIND: usize = 192;
const MQ_TOK_QRY: usize = 193;
const MQ_NOISE_LO: usize = 194;
const MQ_NOISE_SZ: usize = MQ_VOCAB - MQ_NOISE_LO;

/// Generate an MQAR sequence with `n_kv` distinct `(BIND, key, val)` pairs placed at the start,
/// filler strictly separating bindings from queries by >= `min_gap` (> SWA=64),
/// and `n_queries` queries `(QRY, key, val)` at the end.
fn gen_mqar_seq(seq_len: usize, n_kv: usize, n_queries: usize, rng: &mut BenchRng) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut keys: Vec<usize> = (0..MQ_N_KEYS).collect();
    rng.shuffle(&mut keys);
    keys.truncate(n_kv);

    let mut vals = Vec::with_capacity(n_kv);
    for _ in 0..n_kv {
        vals.push(MQ_VAL_LO + rng.usize(MQ_N_VALS));
    }

    let mut seq = Vec::with_capacity(seq_len + 1);
    for i in 0..n_kv {
        seq.push(MQ_TOK_BIND);
        seq.push(keys[i]);
        seq.push(vals[i]);
    }
    let q_total = n_queries * 3;
    let target_before_q = (seq_len + 1).saturating_sub(q_total);
    while seq.len() < target_before_q {
        seq.push(MQ_NOISE_LO + rng.usize(MQ_NOISE_SZ));
    }

    let mut q_idx: Vec<usize> = (0..n_kv).collect();
    rng.shuffle(&mut q_idx);
    let mut qpos = Vec::with_capacity(n_queries);
    for qi in 0..n_queries {
        let idx = q_idx[qi % n_kv];
        seq.push(MQ_TOK_QRY);
        seq.push(keys[idx]);
        let ans_pos = seq.len() - 1; // predicting seq[seq.len()] from seq[ans_pos]
        seq.push(vals[idx]);
        if ans_pos < seq_len {
            qpos.push(ans_pos);
        }
    }
    while seq.len() < seq_len + 1 {
        seq.push(MQ_NOISE_LO + rng.usize(MQ_NOISE_SZ));
    }
    seq.truncate(seq_len + 1);
    let toks = seq[..seq_len].to_vec();
    let tgts = seq[1..seq_len + 1].to_vec();
    (toks, tgts, qpos)
}

/// Generate a Multi-Overwrite State-Tracking sequence:
/// `n_keys` keys are each overwritten `n_writes` times in shuffled order across the first 70%
/// of the sequence, then after a gap > SWA=64, `n_queries` keys are queried for their LATEST value.
fn gen_overwrite_seq(seq_len: usize, n_keys: usize, n_writes: usize, n_queries: usize, rng: &mut BenchRng) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut keys: Vec<usize> = (0..MQ_N_KEYS).collect();
    rng.shuffle(&mut keys);
    keys.truncate(n_keys);

    let mut events = Vec::with_capacity(n_keys * n_writes);
    for ki in 0..n_keys {
        for _ in 0..n_writes {
            events.push(ki);
        }
    }
    rng.shuffle(&mut events);

    let mut latest = vec![0usize; n_keys];
    let mut seq = Vec::with_capacity(seq_len + 1);
    for ki in events {
        let v = MQ_VAL_LO + rng.usize(MQ_N_VALS);
        latest[ki] = v;
        seq.push(MQ_TOK_BIND);
        seq.push(keys[ki]);
        seq.push(v);
    }

    let q_total = n_queries * 3;
    let target_before_q = (seq_len + 1).saturating_sub(q_total);
    while seq.len() < target_before_q {
        seq.push(MQ_NOISE_LO + rng.usize(MQ_NOISE_SZ));
    }

    let mut q_idx: Vec<usize> = (0..n_keys).collect();
    rng.shuffle(&mut q_idx);
    let mut qpos = Vec::with_capacity(n_queries);
    for qi in 0..n_queries {
        let ki = q_idx[qi % n_keys];
        seq.push(MQ_TOK_QRY);
        seq.push(keys[ki]);
        let ans_pos = seq.len() - 1;
        seq.push(latest[ki]);
        if ans_pos < seq_len {
            qpos.push(ans_pos);
        }
    }
    while seq.len() < seq_len + 1 {
        seq.push(MQ_NOISE_LO + rng.usize(MQ_NOISE_SZ));
    }
    seq.truncate(seq_len + 1);
    let toks = seq[..seq_len].to_vec();
    let tgts = seq[1..seq_len + 1].to_vec();
    (toks, tgts, qpos)
}

fn eval_mqar(tr: &mut FfnGridTrainer, seq_len: usize, n_kv: usize, n_queries: usize, n_seqs: usize, seed: u64) -> f32 {
    let mut rng = BenchRng::new(seed);
    let mut ok_tot = 0usize;
    let mut n_tot = 0usize;
    for _ in 0..n_seqs {
        let (toks, tgts, qpos) = gen_mqar_seq(seq_len, n_kv, n_queries, &mut rng);
        let (_, ok, tot) = tr.eval_positions_acc(&toks, &tgts, &qpos);
        ok_tot += ok;
        n_tot += tot;
    }
    100.0 * ok_tot as f32 / n_tot.max(1) as f32
}

fn eval_overwrite(tr: &mut FfnGridTrainer, seq_len: usize, n_keys: usize, n_writes: usize, n_queries: usize, n_seqs: usize, seed: u64) -> f32 {
    let mut rng = BenchRng::new(seed);
    let mut ok_tot = 0usize;
    let mut n_tot = 0usize;
    for _ in 0..n_seqs {
        let (toks, tgts, qpos) = gen_overwrite_seq(seq_len, n_keys, n_writes, n_queries, &mut rng);
        let (_, ok, tot) = tr.eval_positions_acc(&toks, &tgts, &qpos);
        ok_tot += ok;
        n_tot += tot;
    }
    100.0 * ok_tot as f32 / n_tot.max(1) as f32
}

fn train_synth_model(
    attn: AttnKind,
    bank_cap: usize,
    tau: f32,
    use_key_shift: bool,
    fixed_beta: Option<f32>,
    is_overwrite: bool,
    n_kv: usize,
    seq_len: usize,
    steps: usize,
    batch: usize,
) -> FfnGridTrainer {
    let cfg = make_cfg(MQ_VOCAB, 256, 4, 4, 64);
    let lut: Vec<usize> = (0..MQ_VOCAB).collect();
    let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
    tr.set_swa_prefix(1); // Layer 0 SWA builds 2-gram (BIND, key, val) representations; Layers 1..3 Global!
    if attn == AttnKind::MesKv {
        tr.set_mes_ablation(bank_cap, tau, use_key_shift, fixed_beta);
    }
    let mut rng = BenchRng::new(1337 + n_kv as u64);
    let n_queries = 12usize.min(n_kv);
    let tag = format!(
        "{:?} {} N={}",
        attn,
        if is_overwrite { "OW" } else { "MQAR" },
        n_kv
    );
    let mut pb = RichProgress::new(tag, steps);
    let mut train_secs = 0.0f64;
    for step in 0..steps {
        let mut b_toks = Vec::with_capacity(batch * seq_len);
        let mut b_tgts = Vec::with_capacity(batch * seq_len);
        let mut b_qpos = Vec::with_capacity(batch * n_queries);
        for b in 0..batch {
            let (toks, tgts, qpos) = if is_overwrite {
                gen_overwrite_seq(seq_len, 16, 6, 12, &mut rng)
            } else {
                gen_mqar_seq(seq_len, n_kv, n_queries, &mut rng)
            };
            let base = b * seq_len;
            b_toks.extend_from_slice(&toks);
            b_tgts.extend_from_slice(&tgts);
            for p in qpos { b_qpos.push(base + p); }
        }
        let ts = Instant::now();
        tr.zero_grad();
        let loss = tr.forward_backward_masked(&b_toks, &b_tgts, &b_qpos, batch, seq_len);
        let lr = cosine_lr(step, steps, 4e-3, 50);
        tr.step_opt(lr, 0.01, 1.0, 1.0);
        backend::sync();
        train_secs += ts.elapsed().as_secs_f64();
        let cur_tps = ((step + 1) * batch * seq_len) as f64 / train_secs.max(1e-6);
        pb.update(step + 1, Some(loss), cur_tps);
    }
    pb.finish();
    tr
}

pub fn run_stage2_cli(args: &[String]) {
    if args.iter().any(|a| a == "mes-only") {
        println!("==========================================================================================");
        println!("STAGE 2 QUICK CHECK (MES-KV ONLY): MQAR-64 (512..4096) & MQAR-32 16x Extrap (512..8192)");
        println!("==========================================================================================");
        let mut tr64 = train_synth_model(AttnKind::MesKv, 256, 0.85, true, None, false, 64, 512, 900, 16);
        let a512 = eval_mqar(&mut tr64, 512, 64, 12, 32, 9964);
        let a2k  = eval_mqar(&mut tr64, 2048, 64, 12, 16, 9965);
        let a4k  = eval_mqar(&mut tr64, 4096, 64, 12, 8,  9966);
        println!(
            "  MES-KV MQAR-64     | L=512: {:5.1}% | L=2048: {:5.1}% | L=4096: {:5.1}%",
            a512, a2k, a4k
        );

        let mut tr32 = train_synth_model(AttnKind::MesKv, 256, 0.85, true, None, false, 32, 512, 800, 16);
        let eval_lens = [512usize, 1024, 2048, 4096, 8192];
        let mut res_s = String::new();
        for &l in &eval_lens {
            let n_seqs = if l >= 4096 { 8 } else { 24 };
            let acc = eval_mqar(&mut tr32, l, 32, 12, n_seqs, 7700 + l as u64);
            res_s.push_str(&format!(" | L={:<4}: {:5.1}%", l, acc));
        }
        println!("  MES-KV MQAR-32 16x {}", res_s);
        return;
    }
    println!("==========================================================================================");
    println!("STAGE 2A: MQAR Memory Capacity Ceiling (d=256, H=4 [hd=64], 4L [1 SWA + 3 Global], W=64)");
    println!("  Random chance = 1.56% (64 values). All queries strictly outside SWA=64.");
    println!("==========================================================================================");
    let kv_counts = [16usize, 32, 64, 128];
    let archs = [
        ("FullCausal",       AttnKind::FullCausal),
        ("GDN (WY-64x64)",   AttnKind::Gdn),
        ("MES-KV v28 (256)", AttnKind::MesKv),
    ];

    let mut table: Vec<(&str, Vec<f32>)> = Vec::new();
    for &(name, attn) in &archs {
        let mut accs = Vec::new();
        for &n_kv in &kv_counts {
            let seq_len = if n_kv == 128 { 640 } else { 512 };
            let steps = if n_kv >= 64 { 900 } else { 700 };
            let mut tr = train_synth_model(attn, 256, 0.70, true, None, false, n_kv, seq_len, steps, 16);
            let acc = eval_mqar(&mut tr, seq_len, n_kv, 12, 32, 9900 + n_kv as u64);
            println!("  {:<18} | N_kv={:<3} (seq={}) | Acc={:5.1}%", name, n_kv, seq_len, acc);
            accs.push(acc);
        }
        table.push((name, accs));
    }
    println!("\n--- Stage 2A Summary (MQAR Accuracy %) ---");
    println!("  Model              | N_kv=16 | N_kv=32 | N_kv=64 | N_kv=128");
    for (name, accs) in &table {
        println!("  {:<18} | {:6.1}% | {:6.1}% | {:6.1}% | {:7.1}%", name, accs[0], accs[1], accs[2], accs[3]);
    }

    println!("\n==========================================================================================");
    println!("STAGE 2B: Multi-Overwrite State Tracking (16 keys x 6 overwrites = 96 writes, seq=512)");
    println!("==========================================================================================");
    for &(name, attn) in &archs {
        let mut tr = train_synth_model(attn, 256, 0.70, true, None, true, 16, 512, 900, 16);
        let acc_512 = eval_overwrite(&mut tr, 512, 16, 6, 12, 32, 8801);
        let acc_2048 = eval_overwrite(&mut tr, 2048, 16, 6, 12, 16, 8802);
        println!("  {:<18} | Overwrite@512={:5.1}% | Zero-Shot Overwrite@2048={:5.1}%", name, acc_512, acc_2048);
    }

    println!("\n==========================================================================================");
    println!("STAGE 2C: Zero-Shot Length Extrapolation (Train MQAR-32 @ seq=512 -> Eval 512..8192)");
    println!("==========================================================================================");
    let eval_lens = [512usize, 1024, 2048, 4096, 8192];
    for &(name, attn) in &archs {
        let mut tr = train_synth_model(attn, 256, 0.70, true, None, false, 32, 512, 800, 16);
        let mut res_s = String::new();
        for &l in &eval_lens {
            let n_seqs = if l >= 4096 { 8 } else { 24 };
            let acc = eval_mqar(&mut tr, l, 32, 12, n_seqs, 7700 + l as u64);
            res_s.push_str(&format!(" | L={:<4}: {:5.1}%", l, acc));
        }
        println!("  {:<18}{}", name, res_s);
    }
}

// =============================================================================
// Stage 3: v28 Minimal Core & 1-Component Ablation Table
// =============================================================================

pub fn run_stage3_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!("STAGE 3: MES-KV v28 Minimal Core & 1-Component Ablation Table");
    println!("  Each ablation evaluated on BOTH:");
    println!("    (1) 2.15B English LM (d=256, H=4, 6L, seq=512, W=64, 1000 steps)");
    println!("    (2) MQAR-64 (seq=512, 800 steps) & Multi-Overwrite 16x6 (seq=512, 800 steps)");
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 32, 512);

    struct AblSpec {
        name: &'static str,
        bank_cap: usize,
        tau: f32,
        use_key_shift: bool,
        fixed_beta: Option<f32>,
    }
    let ablations = [
        AblSpec { name: "MES-KV v28 (Full)",   bank_cap: 256, tau: 0.70, use_key_shift: true,  fixed_beta: None },
        AblSpec { name: "- Key-Shift",         bank_cap: 256, tau: 0.70, use_key_shift: false, fixed_beta: None },
        AblSpec { name: "- Learned beta (=0)", bank_cap: 256, tau: 0.70, use_key_shift: true,  fixed_beta: Some(0.0) },
        AblSpec { name: "bank_cap = 64",       bank_cap: 64,  tau: 0.70, use_key_shift: true,  fixed_beta: None },
        AblSpec { name: "bank_cap = 128",      bank_cap: 128, tau: 0.70, use_key_shift: true,  fixed_beta: None },
        AblSpec { name: "tau = 0.50 (aggr)",   bank_cap: 256, tau: 0.50, use_key_shift: true,  fixed_beta: None },
        AblSpec { name: "tau = 0.85 (cons)",   bank_cap: 256, tau: 0.85, use_key_shift: true,  fixed_beta: None },
        AblSpec { name: "tau = 0.99 (no-mrg)", bank_cap: 256, tau: 0.99, use_key_shift: true,  fixed_beta: None },
    ];

    let mut summary = Vec::new();
    for ab in &ablations {
        let lm_spec = LmSpec {
            name: ab.name, attn: AttnKind::MesKv, swa_prefix: 2, pure_global: false,
            bank_cap: ab.bank_cap, tau: ab.tau, use_key_shift: ab.use_key_shift, fixed_beta: ab.fixed_beta,
        };
        let lm = run_lm_trial(&lm_spec, 256, 4, 6, 512, 64, 8, 1000, 3e-3, None, &mut train_shard, &val_wins);

        let mut tr_mq = train_synth_model(AttnKind::MesKv, ab.bank_cap, ab.tau, ab.use_key_shift, ab.fixed_beta, false, 64, 512, 800, 16);
        let mq64 = eval_mqar(&mut tr_mq, 512, 64, 12, 32, 6601);

        let mut tr_ov = train_synth_model(AttnKind::MesKv, ab.bank_cap, ab.tau, ab.use_key_shift, ab.fixed_beta, true, 16, 512, 800, 16);
        let ov = eval_overwrite(&mut tr_ov, 512, 16, 6, 12, 32, 6602);

        println!("    -> [{}] LM={:.4} | MQAR-64={:5.1}% | Overwrite={:5.1}%", ab.name, lm.val_final, mq64, ov);
        summary.push((ab.name, lm.val_final, lm.tok_s, mq64, ov));
    }

    println!("\n--- Stage 3 Summary (v28 1-Component Ablations) ---");
    println!("  Variant              | LM Val | tok/s   | MQAR-64 | Overwrite(16x6)");
    for (name, v, tps, mq, ov) in &summary {
        println!("  {:<20} | {:.4} | {:7.0} | {:6.1}% | {:6.1}%", name, v, tps, mq, ov);
    }
}

// =============================================================================
// Stage 4: Systems Reality Check (Prefill Latency, Throughput & KV Memory)
// =============================================================================

pub fn run_stage4_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!("STAGE 4: Systems Reality Check on RTX 5060 Ti (d=512, H=8 [hd=64], 12L, W=128, B=1)");
    println!("==========================================================================================");

    let lens = [1024usize, 2048, 4096, 8192, 16384, 32768];
    // (name, attn, swa_prefix, global_stride_opt)
    let archs: [(&str, AttnKind, usize, Option<usize>); 4] = [
        ("FullCausal-38M",          AttnKind::FullCausal, 0usize, None),
        ("Hybrid-GDN-38M (10/12)",  AttnKind::Gdn,        2usize, None),
        ("Hybrid-MES-38M (10/12)",  AttnKind::MesKv,      2usize, None),
        ("Hybrid-MES-38M (4/12)",   AttnKind::MesKv,      0usize, Some(3)),
    ];

    println!("\n[4A] Measured GPU Forward (Prefill) Latency (ms) & Throughput (tok/s) at B=1:");
    for &(name, attn, swa_p, stride_opt) in &archs {
        let cfg = make_cfg(256, 512, 8, 12, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }

        println!("  {}:", name);
        for &l in &lens {
            let x: Vec<usize> = (0..l).map(|i| (i * 31 + 7) % 256).collect();
            let y: Vec<usize> = (0..l).map(|i| (i * 31 + 8) % 256).collect();
            let _ = tr.eval_loss(&x, &y);
            backend::sync();
            let iters = if l >= 16384 { 2 } else if l >= 8192 { 3 } else { 5 };
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = tr.eval_loss(&x, &y);
            }
            backend::sync();
            let ms = (t0.elapsed().as_secs_f64() * 1000.0) / iters as f64;
            let tps = (l as f64) / (ms / 1000.0);
            println!("    L={:<5}: {:7.1} ms  ({:7.0} tok/s)", l, ms, tps);
        }
    }

    println!("\n[4B] Exact KV / Recurrent State Memory per Sequence (BF16, 12L, d=512, H=8, hd=64, W=128, C=256):");
    println!("  Seq Len | FullCausal KV | Hybrid-GDN (10L) | MES-KV (10L) | MES-KV (4L) | Saving (10L / 4L)");
    let layers = 12.0f64;
    let h = 8.0f64;
    let hd = 64.0f64;
    let bytes_bf16 = 2.0f64;
    let w_swa = 128.0f64;
    let c_bank = 256.0f64;
    for &l in &[1024usize, 4096, 16384, 32768, 131072] {
        let full_mb = (layers * 2.0 * (l as f64) * h * hd * bytes_bf16) / (1024.0 * 1024.0);
        let swa_all = layers * 2.0 * w_swa * h * hd * bytes_bf16;
        let gdn_mat = 10.0 * h * hd * hd * 4.0;
        let gdn_mb = (swa_all + gdn_mat) / (1024.0 * 1024.0);
        let mes10_mb = (swa_all + 10.0 * 2.0 * c_bank * h * hd * bytes_bf16) / (1024.0 * 1024.0);
        let mes4_mb  = (swa_all +  4.0 * 2.0 * c_bank * h * hd * bytes_bf16) / (1024.0 * 1024.0);
        let sav10 = 100.0 * (1.0 - mes10_mb / full_mb);
        let sav4  = 100.0 * (1.0 - mes4_mb / full_mb);
        println!(
            "  {:>7} | {:9.2} MB  | {:12.2} MB  | {:8.2} MB  | {:7.2} MB  | {:+5.1}% / {:+5.1}%",
            l, full_mb, gdn_mb, mes10_mb, mes4_mb, sav10, sav4
        );
    }
}

// =============================================================================
// Confounder Check: Key-Shift Isolation Across FullCausal / SWA / GDN / MES-KV
// =============================================================================

fn run_lm_trial_with_ks(
    name: &'static str,
    attn: AttnKind,
    swa_prefix: usize,
    use_ks: bool,
    tau: f32,
    steps: usize,
    train_shard: &mut TokenShard,
    val_wins: &[(Vec<usize>, Vec<usize>)],
) -> LmResult {
    let dim = 256;
    let n_heads = 4;
    let n_layers = 6;
    let seq_len = 512;
    let swa_window = 64;
    let batch = 8;
    let lr = 3e-3;
    let cfg = make_cfg(256, dim, n_heads, n_layers, swa_window);
    let lut: Vec<usize> = (0..256).collect();
    let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
    tr.set_swa_prefix(swa_prefix);
    if attn == AttnKind::MesKv && swa_prefix < n_layers {
        tr.set_mes_ablation(256, tau, use_ks, None);
    } else if use_ks {
        tr.set_global_key_shift(true, 99);
    }
    let params_m = tr.num_params() as f64 / 1e6;

    let mut rng = Rng::new(2026);
    let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
    let t0 = Instant::now();
    let mut train_secs = 0.0f64;
    let mut val_mid = 0.0f32;
    let mid_step = steps / 2;

    for step in 0..steps {
        let mut b_x = Vec::with_capacity(batch * seq_len);
        let mut b_y = Vec::with_capacity(batch * seq_len);
        for _ in 0..batch {
            let off = rng.next_u64() % max_off.max(1);
            let (x, y) = train_shard.read_window(off, seq_len).expect("ks read");
            b_x.extend_from_slice(&x);
            b_y.extend_from_slice(&y);
        }
        let ts = Instant::now();
        tr.zero_grad();
        let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
        let cur_lr = cosine_lr(step, steps, lr, 50);
        tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
        backend::sync();
        train_secs += ts.elapsed().as_secs_f64();
        if step + 1 == mid_step {
            val_mid = eval_windows(&mut tr, val_wins);
        }
    }

    let val_final = eval_windows(&mut tr, val_wins);
    let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
    println!(
        "  {:<24} | {:5.2}M | {:7.0} tok/s | mid={:.4} | final={:.4} ({:.1}s)",
        name, params_m, tok_s, val_mid, val_final, t0.elapsed().as_secs_f64()
    );
    LmResult { name, params_m, tok_s, val_mid, val_final, val_wc: None }
}

fn train_synth_with_ks(
    attn: AttnKind,
    use_ks: bool,
    n_kv: usize,
    seq_len: usize,
    steps: usize,
    batch: usize,
) -> FfnGridTrainer {
    let cfg = make_cfg(MQ_VOCAB, 256, 4, 4, 64);
    let lut: Vec<usize> = (0..MQ_VOCAB).collect();
    let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
    tr.set_swa_prefix(1);
    if attn == AttnKind::MesKv {
        tr.set_mes_ablation(256, 0.85, use_ks, None);
    } else if use_ks {
        tr.set_global_key_shift(true, 99);
    }
    let mut rng = BenchRng::new(1337 + n_kv as u64);
    let n_queries = 12usize.min(n_kv);
    for step in 0..steps {
        let mut b_toks = Vec::with_capacity(batch * seq_len);
        let mut b_tgts = Vec::with_capacity(batch * seq_len);
        let mut b_qpos = Vec::with_capacity(batch * n_queries);
        for b in 0..batch {
            let (toks, tgts, qpos) = gen_mqar_seq(seq_len, n_kv, n_queries, &mut rng);
            let base = b * seq_len;
            b_toks.extend_from_slice(&toks);
            b_tgts.extend_from_slice(&tgts);
            for p in qpos { b_qpos.push(base + p); }
        }
        tr.zero_grad();
        let _ = tr.forward_backward_masked(&b_toks, &b_tgts, &b_qpos, batch, seq_len);
        let lr = cosine_lr(step, steps, 4e-3, 50);
        tr.step_opt(lr, 0.01, 1.0, 1.0);
    }
    tr
}

pub fn run_keyshift_confounder_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!("KEY-SHIFT CONFOUNDER CHECK: Separating Key-Shift Gain vs MES-KV Slot Bank Gain");
    println!("  Part A: 2.15B English LM (d=256, H=4 [hd=64], 6L, seq=512, W=64, B=8, 1500 steps)");
    println!("  Part B: MQAR-64 (seq=512, 800 steps) + Zero-Shot Extrap (L=512, 2048, 4096)");
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 32, 512);

    println!("\n[Part A] 2.15B English LM (1500 steps, equal seeds):");
    let lm_specs: [(&str, AttnKind, usize, bool, f32); 8] = [
        ("FullCausal (no KS)",       AttnKind::FullCausal, 0, false, 0.85),
        ("FullCausal (+ KS)",        AttnKind::FullCausal, 0, true,  0.85),
        ("SWA-Only (no KS)",         AttnKind::MesKv,      6, false, 0.85),
        ("SWA-Only (+ KS)",          AttnKind::MesKv,      6, true,  0.85),
        ("Hybrid-GDN (no KS)",       AttnKind::Gdn,        2, false, 0.85),
        ("Hybrid-GDN (+ KS)",        AttnKind::Gdn,        2, true,  0.85),
        ("Hybrid-MES-KV (no KS)",    AttnKind::MesKv,      2, false, 0.85),
        ("Hybrid-MES-KV (+ KS)",     AttnKind::MesKv,      2, true,  0.85),
    ];
    let mut lm_res = Vec::new();
    for &(name, attn, swa_p, use_ks, tau) in &lm_specs {
        lm_res.push(run_lm_trial_with_ks(name, attn, swa_p, use_ks, tau, 1500, &mut train_shard, &val_wins));
    }

    println!("\n--- Part A Summary (LM Val & Delta from Key-Shift) ---");
    for pair in 0..4 {
        let base = &lm_res[pair * 2];
        let ks = &lm_res[pair * 2 + 1];
        println!(
            "  {:<24} {:.4}  ->  {:<24} {:.4}  (KS delta: {:+.4})",
            base.name, base.val_final, ks.name, ks.val_final, ks.val_final - base.val_final
        );
    }

    println!("\n[Part B] MQAR-64 (train @ 512, 800 steps) + Zero-Shot Extrapolation (L=512, 2048, 4096):");
    let mq_specs: [(&str, AttnKind, bool); 6] = [
        ("FullCausal (no KS)",    AttnKind::FullCausal, false),
        ("FullCausal (+ KS)",     AttnKind::FullCausal, true),
        ("GDN (no KS)",           AttnKind::Gdn,        false),
        ("GDN (+ KS)",            AttnKind::Gdn,        true),
        ("MES-KV (no KS)",        AttnKind::MesKv,      false),
        ("MES-KV (+ KS)",         AttnKind::MesKv,      true),
    ];
    for &(name, attn, use_ks) in &mq_specs {
        let mut tr = train_synth_with_ks(attn, use_ks, 64, 512, 800, 16);
        let a512 = eval_mqar(&mut tr, 512, 64, 12, 32, 8801);
        let a2048 = eval_mqar(&mut tr, 2048, 64, 12, 16, 8802);
        let a4096 = eval_mqar(&mut tr, 4096, 64, 12, 8, 8803);
        println!("  {:<22} | L=512: {:5.1}% | L=2048: {:5.1}% | L=4096: {:5.1}%", name, a512, a2048, a4096);
    }
}

// =============================================================================
// v29 Verification: Multi-Scale Recency Heads + Zero-Shot Cap Scaling + SMEM64
// =============================================================================

pub fn run_v29_check_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!("MES-KV v29 VERIFICATION: Multi-Scale Recency + Zero-Shot Cap Scaling + SMEM64 Kernel");
    println!("==========================================================================================");

    println!("\n[1] Multi-Overwrite State Tracking (16 keys x 6 overwrites, tau=0.85):");
    {
        let mut tr = train_synth_model(AttnKind::MesKv, 256, 0.85, true, None, true, 16, 512, 800, 16);
        let a512 = eval_overwrite(&mut tr, 512, 16, 6, 12, 32, 9101);
        let a2048 = eval_overwrite(&mut tr, 2048, 16, 6, 12, 16, 9102);
        println!("  MES-KV v29 (C=256) | Overwrite@512={:5.1}% | Zero-Shot Overwrite@2048={:5.1}%", a512, a2048);
    }

    println!("\n[2] MQAR-64 + 16x Zero-Shot Extrap + Zero-Shot Capacity Scaling (train C=256 -> eval C=512/1024 on N_kv=128):");
    {
        let mut tr = train_synth_model(AttnKind::MesKv, 256, 0.85, true, None, false, 64, 512, 800, 16);
        let a512 = eval_mqar(&mut tr, 512, 64, 12, 32, 9201);
        let a2048 = eval_mqar(&mut tr, 2048, 64, 12, 16, 9202);
        let a8192 = eval_mqar(&mut tr, 8192, 64, 12, 8, 9203);
        println!("  MQAR-64 Extrap (C=256) | L=512: {:5.1}% | L=2048: {:5.1}% | L=8192: {:5.1}%", a512, a2048, a8192);

        let c256_128 = eval_mqar(&mut tr, 1024, 128, 12, 24, 9204);
        tr.set_mes_ablation(512, 0.85, true, None);
        let c512_128 = eval_mqar(&mut tr, 1024, 128, 12, 24, 9204);
        tr.set_mes_ablation(1024, 0.85, true, None);
        let c1024_128 = eval_mqar(&mut tr, 1024, 128, 12, 24, 9204);
        println!("  Zero-Shot MQAR-128 @ L=1024 | C=256: {:5.1}% | C=512: {:5.1}% | C=1024: {:5.1}%", c256_128, c512_128, c1024_128);
    }

    println!("\n[3] SMEM64 Kernel Prefill Speedup (38M, d=512, H=8 [hd=64], 12L, W=128, B=1):");
    {
        let cfg = make_cfg(256, 512, 8, 12, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, AttnKind::MesKv, FfnKind::Relu2);
        tr.set_swa_prefix(2);
        let mut line = String::from("  Hybrid-MES-KV-38M (SMEM64)");
        for &l in &[1024usize, 2048, 4096, 8192] {
            let x: Vec<usize> = (0..l).map(|i| (i * 31 + 7) % 256).collect();
            let y: Vec<usize> = (0..l).map(|i| (i * 31 + 8) % 256).collect();
            let _ = tr.eval_loss(&x, &y);
            backend::sync();
            let iters = if l >= 4096 { 3 } else { 5 };
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = tr.eval_loss(&x, &y);
            }
            backend::sync();
            let ms = (t0.elapsed().as_secs_f64() * 1000.0) / iters as f64;
            let tps = (l as f64) / (ms / 1000.0);
            line.push_str(&format!(" | L={:<4}: {:6.1}ms ({:7.0} t/s)", l, ms, tps));
        }
        println!("{}", line);
    }

    println!("\n[4] 2.15B English LM Check (d=256, H=4 [hd=64], 6L, seq=512, W=64, B=8, 1500 steps):");
    {
        let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
        let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
        let val_wins = load_fixed_windows(&mut val_shard, 32, 512);
        let _ = run_lm_trial_with_ks("Hybrid-MES-KV v29", AttnKind::MesKv, 2, true, 0.85, 1500, &mut train_shard, &val_wins);
    }
}

// =============================================================================
// Delta-Overwrite + Split-Tau Verification (Multi-Overwrite + MQAR + LM)
// =============================================================================

pub fn run_delta_overwrite_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!("DELTA-OVERWRITE + SPLIT-TAU BENCHMARK (alpha_v = 1 - exp(-4*alpha))");
    println!("  Testing Multi-Overwrite (16x6 @512/2048), MQAR-64 (@512/4096), and 2.15B English LM");
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 32, 512);

    let variants: [(&str, f32); 4] = [
        ("Delta (tau=0.50)",        0.50),
        ("Delta (tau=0.65)",        0.65),
        ("Delta Split (0.85/0.50)", -0.50),
        ("Delta Split (0.85/0.55)", -0.55),
    ];

    let mut summary = Vec::new();
    for &(name, tau) in &variants {
        let mut tr_ov = train_synth_model(AttnKind::MesKv, 256, tau, true, None, true, 16, 512, 800, 16);
        let ov512 = eval_overwrite(&mut tr_ov, 512, 16, 6, 12, 32, 9301);
        let ov2048 = eval_overwrite(&mut tr_ov, 2048, 16, 6, 12, 16, 9302);

        let mut tr_mq = train_synth_model(AttnKind::MesKv, 256, tau, true, None, false, 64, 512, 800, 16);
        let mq512 = eval_mqar(&mut tr_mq, 512, 64, 12, 32, 9303);
        let mq4096 = eval_mqar(&mut tr_mq, 4096, 64, 12, 8, 9304);

        let lm = run_lm_trial_with_ks(name, AttnKind::MesKv, 2, true, tau, 1500, &mut train_shard, &val_wins);
        println!(
            "    -> [{}] Overwrite@512={:5.1}% (@2048={:5.1}%) | MQAR-64@512={:5.1}% (@4096={:5.1}%) | LM={:.4}",
            name, ov512, ov2048, mq512, mq4096, lm.val_final
        );
        summary.push((name, ov512, ov2048, mq512, mq4096, lm.val_final, lm.tok_s));
    }

    println!("\n--- Delta-Overwrite Summary ---");
    println!("  Variant                 | Ov@512 | Ov@2K  | MQ@512 | MQ@4K  | LM Val | tok/s");
    for (name, o5, o2, m5, m4, lmv, tps) in &summary {
        println!("  {:<23} | {:5.1}% | {:5.1}% | {:5.1}% | {:5.1}% | {:.4} | {:7.0}", name, o5, o2, m5, m4, lmv, tps);
    }
}

// =============================================================================
// Flagship 38M Showdown: FullCausal(+KS) vs SWA(+KS) vs GDN(+KS) vs MES-KV(+KS, SMEM64)
// =============================================================================

pub fn run_flagship_38m_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!("FLAGSHIP 38M SHOWDOWN (d=512, H=8 [hd=64], 12L, seq=1024, W=128, B=4, 1000 steps)");
    println!("  Corpus: /home/nixos/.hyph/data/train.bin (2.15B bytes) | Equal Tokens + WC@45s & WC@90s");
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 16, 1024);

    let specs: [(&str, AttnKind, usize, Option<usize>, bool, f32); 6] = [
        ("FullCausal-38M (no KS)",       AttnKind::FullCausal, 0,  None,    false, 0.85),
        ("FullCausal-38M (+ KS)",        AttnKind::FullCausal, 0,  None,    true,  0.85),
        ("SWA-Only-38M (+ KS)",          AttnKind::MesKv,      12, None,    true,  0.85),
        ("Hybrid-GDN-38M (+ KS)",        AttnKind::Gdn,        2,  None,    true,  0.85),
        ("Hybrid-MES-KV-38M (10/12,+KS)",AttnKind::MesKv,      2,  None,    true,  0.85),
        ("Hybrid-MES-KV-38M (4/12,+KS)", AttnKind::MesKv,      0,  Some(3), true,  0.85),
    ];

    let mut summary = Vec::new();
    let n_specs = specs.len();
    for (spec_i, &(name, attn, swa_p, stride_opt, use_ks, tau)) in specs.iter().enumerate() {
        let cfg = make_cfg(256, 512, 8, 12, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        if attn == AttnKind::MesKv && (swa_p < 12 || stride_opt.is_some()) {
            tr.set_mes_ablation(256, tau, use_ks, None);
        }
        if use_ks {
            tr.set_global_key_shift(true, 99);
        }
        let params_m = tr.num_params() as f64 / 1e6;

        let seq_len = 1024usize;
        let batch = 4usize;
        let steps = 1000usize;
        let lr = 2e-3f32;
        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut val_mid = 0.0f32;
        let mut wc45: Option<(usize, f32)> = None;
        let mut wc90: Option<(usize, f32)> = None;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("38m read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * seq_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);

            if step + 1 == 500 {
                pb.status("eval @mid (step 500)...");
                val_mid = eval_windows(&mut tr, &val_wins);
            }
            if wc45.is_none() && train_secs >= 45.0 {
                pb.status("eval @WC45s...");
                wc45 = Some((step + 1, eval_windows(&mut tr, &val_wins)));
            }
            if wc90.is_none() && train_secs >= 90.0 {
                pb.status("eval @WC90s...");
                wc90 = Some((step + 1, eval_windows(&mut tr, &val_wins)));
            }
        }
        pb.status("eval @final...");
        let val_final = eval_windows(&mut tr, &val_wins);
        pb.finish();
        let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        let s45 = wc45.map(|(st, v)| format!("s={:3}/{:.4}", st, v)).unwrap_or_else(|| format!("fin/{:.4}", val_final));
        let s90 = wc90.map(|(st, v)| format!("s={:3}/{:.4}", st, v)).unwrap_or_else(|| format!("fin/{:.4}", val_final));
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | mid={:.4} | 1k={:.4} | WC45: {} | WC90: {} ({:.1}s)",
            name, params_m, tok_s, val_mid, val_final, s45, s90, t0.elapsed().as_secs_f64()
        );
        summary.push((name, params_m, tok_s, val_final, s45, s90));
    }

    let full_ks_v = summary[1].3;
    let swa_ks_v = summary[2].3;
    println!("\n--- Flagship 38M Summary (vs FullCausal+KS={:.4}, vs SWA+KS={:.4}) ---", full_ks_v, swa_ks_v);
    for (name, pm, tps, v, s45, s90) in &summary {
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | 1k={:.4} (vs Full+KS {:+.4}) | WC45: {} | WC90: {}",
            name, pm, tps, v, v - full_ks_v, s45, s90
        );
    }
}

pub fn run_prof_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!("MES-KV 38M SPEED PROFILE (d=512, H=8 [hd=64], 12L, seq=1024, W=128, B=4, 20 steps)");
    println!("==========================================================================================");

    let batch = 4usize;
    let seq_len = 1024usize;
    let steps = 20usize;
    let b_x: Vec<usize> = (0..(batch * seq_len)).map(|i| (i * 31 + 7) % 256).collect();
    let b_y: Vec<usize> = (0..(batch * seq_len)).map(|i| (i * 31 + 8) % 256).collect();

    for &(name, attn, swa_p) in &[
        ("FullCausal-38M (+KS)", AttnKind::FullCausal, 0usize),
        ("Hybrid-MES-KV-38M (+KS)", AttnKind::MesKv, 2usize),
    ] {
        let cfg = make_cfg(256, 512, 8, 12, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        tr.set_swa_prefix(swa_p);
        if attn == AttnKind::MesKv {
            tr.set_mes_ablation(256, 0.85, true, None);
        } else {
            tr.set_global_key_shift(true, 99);
        }
        // Warmup 2 steps
        for _ in 0..2 {
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            tr.step_opt(1e-3, 0.01, 1.0, 1.0);
        }
        backend::sync();
        let t0 = Instant::now();
        for _ in 0..steps {
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            tr.step_opt(1e-3, 0.01, 1.0, 1.0);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let ms_step = (secs * 1000.0) / steps as f64;
        let tps = (steps * batch * seq_len) as f64 / secs;
        println!("  {:<26} | {:6.2} ms/step | {:7.0} t/s", name, ms_step, tps);
    }

    // Isolated 10-layer MES-KV fwd vs bwd kernel timing at B=4, seq=1024, H=8, hd=64, W=128, C=256
    let n_heads = 8usize;
    let head_dim = 64usize;
    let chunk_sz = 128usize;
    let bank_cap = 256usize;
    let n_qkv = batch * seq_len * n_heads * head_dim;
    let n_b = batch * seq_len * n_heads;
    let q = backend::Buf::from_slice(&vec![0.1f32; n_qkv]);
    let k = backend::Buf::from_slice(&vec![0.1f32; n_qkv]);
    let v = backend::Buf::from_slice(&vec![0.1f32; n_qkv]);
    let beta = backend::Buf::from_slice(&vec![0.0f32; n_b]);
    let dout = backend::Buf::from_slice(&vec![0.1f32; n_qkv]);
    let mut dk = backend::Buf::zeros(n_qkv);
    let mut dv = backend::Buf::zeros(n_qkv);

    // Warmup
    let (tape, out, lse) = backend::mes_kv_fwd(&q, &k, &v, &beta, batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, 0.85);
    let _ = backend::mes_kv_bwd(&q, &k, &v, &beta, &tape, &out, &dout, &lse, &mut dk, &mut dv, batch, seq_len, n_heads, head_dim);
    backend::sync();

    let mut fwd_ms = 0.0f64;
    let mut bwd_ms = 0.0f64;
    let iters = 20usize;
    for _ in 0..iters {
        backend::sync();
        let tf = Instant::now();
        let (t, o, l) = backend::mes_kv_fwd(&q, &k, &v, &beta, batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, 0.85);
        backend::sync();
        fwd_ms += tf.elapsed().as_secs_f64() * 1000.0;

        let tb = Instant::now();
        let _ = backend::mes_kv_bwd(&q, &k, &v, &beta, &t, &o, &dout, &l, &mut dk, &mut dv, batch, seq_len, n_heads, head_dim);
        backend::sync();
        bwd_ms += tb.elapsed().as_secs_f64() * 1000.0;
    }
    let f1 = fwd_ms / iters as f64;
    let b1 = bwd_ms / iters as f64;
    println!(
        "\n  Isolated MES-KV (1 layer) : fwd={:.2}ms | bwd={:.2}ms | total={:.2}ms",
        f1, b1, f1 + b1
    );
    println!(
        "  10-layer MES-KV overhead  : fwd={:.2}ms | bwd={:.2}ms | total={:.2}ms",
        f1 * 10.0, b1 * 10.0, (f1 + b1) * 10.0
    );
}

pub fn run_ratio_cli(args: &[String]) {
    let lm_only = args.iter().any(|a| a == "lm");
    let v29_mode = args.iter().any(|a| a == "v29");
    println!("==========================================================================================");
    if v29_mode {
        println!("MES-KV v29 ABLATION (6L, d=256, seq=512, 1500 steps): Indep SWA-KS & Exact LSE-Merge");
    } else {
        println!("MES-KV v29 FAIR +KS CHECK: FullCausal(+KS) vs MES-KV 4/6 vs 2/6 (3:1) [Shared SWA+MES KS]");
    }
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 32, 512);

    println!("\n[1] Real-Corpus LM (d=256, H=4, 6L, seq=512, W=64, B=8, 1500 steps, all +KS):");
    let specs_v29: Vec<(&str, AttnKind, usize, Option<usize>, bool, bool)> = if v29_mode {
        vec![
            ("MES-KV 4/6 (IndepKS, Add)",  AttnKind::MesKv, 2, None, true,  false),
            ("MES-KV 4/6 (SharedKS, LSE)", AttnKind::MesKv, 2, None, false, true),
            ("MES-KV 4/6 (IndepKS, LSE)",  AttnKind::MesKv, 2, None, true,  true),
        ]
    } else {
        vec![
            ("FullCausal (+KS)",            AttnKind::FullCausal, 0, None,    false, false),
            ("MES-KV (4/6, prefix=2, +KS)", AttnKind::MesKv,      2, None,    false, false),
            ("MES-KV (2/6, 3:1, +KS)",      AttnKind::MesKv,      0, Some(3), false, false),
        ]
    };
    let n_v29 = specs_v29.len();
    for (spec_i, &(name, attn, swa_p, stride_opt, indep_ks, use_lse)) in specs_v29.iter().enumerate() {
        let cfg = make_cfg(256, 256, 4, 6, 64);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        if attn == AttnKind::MesKv {
            tr.set_mes_ablation(256, 0.85, true, None);
            tr.set_mes_v29(indep_ks, use_lse);
        }
        tr.set_global_key_shift(true, 99);
        let params_m = tr.num_params() as f64 / 1e6;

        let seq_len = 512usize;
        let batch = 8usize;
        let steps = 1500usize;
        let lr = 3e-3f32;
        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut val_mid = 0.0f32;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_v29, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("ratio read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * seq_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);
            if step + 1 == 750 {
                pb.status("eval @mid (step 750)...");
                val_mid = eval_windows(&mut tr, &val_wins);
            }
        }
        pb.status("eval @final...");
        let val_final = eval_windows(&mut tr, &val_wins);
        pb.finish();
        let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        println!(
            "  {:<28} | {:5.2}M | {:7.0} t/s | mid={:.4} | final={:.4} ({:.1}s)",
            name, params_m, tok_s, val_mid, val_final, t0.elapsed().as_secs_f64()
        );
    }

    if lm_only || v29_mode {
        return;
    }
    println!("\n[2] MQAR-64 Extrapolation (d=256, H=4, 4L, W=64, train L=512, 1200 steps):");
    for &(name, swa_p, stride_opt) in &[
        ("MES-KV (3/4, prefix=1)", 1usize, None),
        ("MES-KV (1/4, 3:1 stride=4)", 0usize, Some(4)),
    ] {
        let cfg = make_cfg(MQ_VOCAB, 256, 4, 4, 64);
        let lut: Vec<usize> = (0..MQ_VOCAB).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, AttnKind::MesKv, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        tr.set_mes_ablation(256, 0.85, true, None);
        let mut rng = BenchRng::new(1337 + 64);
        let seq_len = 512usize;
        let batch = 8usize;
        let n_kv = 64usize;
        let n_queries = 12usize;
        for step in 0..1200 {
            let mut b_toks = Vec::with_capacity(batch * seq_len);
            let mut b_tgts = Vec::with_capacity(batch * seq_len);
            let mut b_qpos = Vec::with_capacity(batch * n_queries);
            for b in 0..batch {
                let (toks, tgts, qpos) = gen_mqar_seq(seq_len, n_kv, n_queries, &mut rng);
                let base = b * seq_len;
                b_toks.extend_from_slice(&toks);
                b_tgts.extend_from_slice(&tgts);
                for p in qpos { b_qpos.push(base + p); }
            }
            tr.zero_grad();
            let _ = tr.forward_backward_masked(&b_toks, &b_tgts, &b_qpos, batch, seq_len);
            let lr = cosine_lr(step, 1200, 4e-3, 50);
            tr.step_opt(lr, 0.01, 1.0, 1.0);
        }
        let a512 = eval_mqar(&mut tr, 512, 64, 12, 32, 9101);
        let a2k  = eval_mqar(&mut tr, 2048, 64, 12, 32, 9102);
        let a4k  = eval_mqar(&mut tr, 4096, 64, 12, 32, 9103);
        println!(
            "  {:<28} | L=512: {:5.1}% | L=2048: {:5.1}% | L=4096: {:5.1}%",
            name, a512, a2k, a4k
        );
    }
}

/// Real-corpus zero-shot length extrapolation LM benchmark.
/// Default (6L): train at L=512 (d=256, H=4, W=64, B=8, 1500 steps), eval at 512 / 1024 / 2048 / 4096.
/// `38m` mode (12L): train at L=1024 (d=512, H=8, W=128, B=4, 1000 steps), eval at 1024 / 2048 / 4096 / 8192.
pub fn run_extrap_cli(args: &[String]) {
    let is_38m = args.iter().any(|a| a == "38m");
    let mes_only = args.iter().any(|a| a == "mes-only");
    let (dim, heads, layers, swa_w, train_len, batch, steps, lr) = if is_38m {
        (512usize, 8usize, 12usize, 128usize, 1024usize, 4usize, 1000usize, 2e-3f32)
    } else {
        (256usize, 4usize, 6usize, 64usize, 512usize, 8usize, 1500usize, 3e-3f32)
    };
    let eval_lens: [usize; 4] = [train_len, train_len * 2, train_len * 4, train_len * 8];
    let eval_tokens = 16384usize;

    println!("==========================================================================================");
    if is_38m {
        println!(
            "REAL-CORPUS ZERO-SHOT LENGTH EXTRAPOLATION (38M: d={}, H={}, {}L, W={}, train L={}, B={}, {} steps)",
            dim, heads, layers, swa_w, train_len, batch, steps
        );
    } else {
        println!(
            "REAL-CORPUS ZERO-SHOT LENGTH EXTRAPOLATION (6L: d={}, H={}, {}L, W={}, train L={}, B={}, {} steps)",
            dim, heads, layers, swa_w, train_len, batch, steps
        );
    }
    println!(
        "  Corpus: /home/nixos/.hyph/data/{{train,val}}.bin | All +KS | Eval: {} (1x), {} (2x), {} (4x), {} (8x) | Zero-shot C_eval: 256/512/1024",
        eval_lens[0], eval_lens[1], eval_lens[2], eval_lens[3]
    );
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let eval_sets: Vec<(usize, Vec<(Vec<usize>, Vec<usize>)>)> = eval_lens
        .iter()
        .map(|&el| {
            let n_wins = (eval_tokens / el).max(2);
            (el, load_fixed_windows(&mut val_shard, n_wins, el))
        })
        .collect();

    let mut specs: Vec<(&str, AttnKind, usize, Option<usize>)> = if is_38m {
        vec![
            ("FullCausal-38M (+KS)",        AttnKind::FullCausal, 0,  None),
            ("SWA-Only-38M (+KS)",          AttnKind::MesKv,      12, None),
            ("Hybrid-MES-KV (10/12, +KS)",  AttnKind::MesKv,      2,  None),
            ("Hybrid-MES-KV (4/12, +KS)",   AttnKind::MesKv,      0,  Some(3)),
        ]
    } else {
        vec![
            ("FullCausal (+KS)",            AttnKind::FullCausal, 0,  None),
            ("SWA-Only (+KS)",              AttnKind::MesKv,      6,  None),
            ("MES-KV (4/6, prefix=2, +KS)", AttnKind::MesKv,      2,  None),
            ("MES-KV (2/6, 3:1, +KS)",      AttnKind::MesKv,      0,  Some(3)),
        ]
    };
    if mes_only {
        specs.retain(|&(_, attn, swa_p, stride_opt)| attn == AttnKind::MesKv && (swa_p < layers || stride_opt.is_some()));
    }

    let mut summary: Vec<(String, f64, f64, [f32; 4])> = Vec::new();
    let n_specs = specs.len();
    for (spec_i, &(name, attn, swa_p, stride_opt)) in specs.iter().enumerate() {
        let is_mes = attn == AttnKind::MesKv && (swa_p < layers || stride_opt.is_some());
        let cfg = make_cfg(256, dim, heads, layers, swa_w);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        if is_mes {
            tr.set_mes_ablation(256, 0.85, true, None);
        }
        tr.set_global_key_shift(true, 99);
        let params_m = tr.num_params() as f64 / 1e6;

        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((train_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * train_len);
            let mut b_y = Vec::with_capacity(batch * train_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, train_len).expect("extrap read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, train_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * train_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);
        }
        let tok_s = (steps * batch * train_len) as f64 / train_secs.max(1e-6);

        let caps: &[usize] = if is_mes { &[256, 512, 1024] } else { &[256] };
        let mut cap_rows: Vec<(String, [f32; 4])> = Vec::with_capacity(caps.len());
        for &c_eval in caps {
            if is_mes {
                tr.set_mes_ablation(c_eval, 0.85, true, None);
            }
            let mut losses = [0.0f32; 4];
            for (i, &(el, ref wins)) in eval_sets.iter().enumerate() {
                if is_mes {
                    pb.status(&format!("eval C={} {}x (L={}) [{}/4]...", c_eval, 1usize << i, el, i + 1));
                } else {
                    pb.status(&format!("eval {}x (L={}) [{}/4]...", 1usize << i, el, i + 1));
                }
                losses[i] = eval_windows(&mut tr, wins);
            }
            let row_name = if is_mes && c_eval != 256 {
                format!("  -> zero-shot C={}", c_eval)
            } else {
                name.to_string()
            };
            cap_rows.push((row_name, losses));
        }
        pb.finish();
        for (idx, (row_name, losses)) in cap_rows.into_iter().enumerate() {
            let suffix = if idx == 0 {
                format!(" ({:.1}s)", t0.elapsed().as_secs_f64())
            } else {
                String::new()
            };
            println!(
                "  {:<28} | {:5.2}M | {:7.0} t/s | 1x({}): {:.4} | 2x({}): {:.4} | 4x({}): {:.4} | 8x({}): {:.4}{}",
                row_name, params_m, tok_s,
                eval_lens[0], losses[0],
                eval_lens[1], losses[1],
                eval_lens[2], losses[2],
                eval_lens[3], losses[3],
                suffix
            );
            summary.push((row_name, params_m, tok_s, losses));
        }
    }

    if let Some((base_name, _, _, base)) = summary.first().cloned() {
        println!(
            "\n--- Extrapolation Summary (Delta vs {} at 1x={}, 2x={}, 4x={}, 8x={}) ---",
            base_name, eval_lens[0], eval_lens[1], eval_lens[2], eval_lens[3]
        );
        for (name, params_m, tok_s, l) in &summary {
            println!(
                "  {:<28} | {:5.2}M | {:7.0} t/s | 1x: {:.4} ({:+.4}) | 2x: {:.4} ({:+.4}) | 4x: {:.4} ({:+.4}) | 8x: {:.4} ({:+.4})",
                name, params_m, tok_s,
                l[0], l[0] - base[0],
                l[1], l[1] - base[1],
                l[2], l[2] - base[2],
                l[3], l[3] - base[3],
            );
        }
    }
}

/// Measure per-layer and aggregate MES-KV bank compression / merge / evict / drop statistics.
/// Default (6L, ~1.5 min): d=256, H=4, W=64, train L=512, 1500 steps -> eval L={512, 2048, 4096} x C={256, 1024}.
/// `38m` mode (12L, ~4.5 min): d=512, H=8, W=128, train L=1024, 1000 steps -> eval L={1024, 4096, 8192} x C={256, 1024}.
pub fn run_merge_stats_cli(args: &[String]) {
    let is_38m = args.iter().any(|a| a == "38m");
    let (dim, heads, layers, swa_w, train_len, batch, steps, lr) = if is_38m {
        (512usize, 8usize, 12usize, 128usize, 1024usize, 4usize, 1000usize, 2e-3f32)
    } else {
        (256usize, 4usize, 6usize, 64usize, 512usize, 8usize, 1500usize, 3e-3f32)
    };
    let eval_lens: [usize; 3] = [train_len, train_len * 4, train_len * 8];
    let eval_tokens = 16384usize;

    println!("==========================================================================================");
    println!(
        "MES-KV LAYER-WISE MERGE & COMPRESSION ANALYSIS ({}: d={}, H={}, {}L, W={}, train L={}, {} steps)",
        if is_38m { "38M" } else { "6L" }, dim, heads, layers, swa_w, train_len, steps
    );
    println!("  Corpus: /home/nixos/.hyph/data/{{train,val}}.bin | C_train=256, tau=0.85 | Eval C={{256, 1024}}");
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let eval_sets: Vec<(usize, Vec<(Vec<usize>, Vec<usize>)>)> = eval_lens
        .iter()
        .map(|&el| {
            let n_wins = (eval_tokens / el).max(2);
            (el, load_fixed_windows(&mut val_shard, n_wins, el))
        })
        .collect();

    let specs: Vec<(&str, usize, Option<usize>)> = if is_38m {
        vec![
            ("Hybrid-MES-KV (10/12, +KS)", 2, None),
            ("Hybrid-MES-KV (4/12, +KS)",  0, Some(3)),
        ]
    } else {
        vec![
            ("MES-KV (4/6, prefix=2, +KS)", 2, None),
            ("MES-KV (2/6, 3:1, +KS)",      0, Some(3)),
        ]
    };

    let n_specs = specs.len();
    for (spec_i, &(name, swa_p, stride_opt)) in specs.iter().enumerate() {
        let cfg = make_cfg(256, dim, heads, layers, swa_w);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, AttnKind::MesKv, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        tr.set_mes_ablation(256, 0.85, true, None);
        tr.set_global_key_shift(true, 99);

        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((train_len + 1) as u64);
        let mut train_secs = 0.0f64;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * train_len);
            let mut b_y = Vec::with_capacity(batch * train_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, train_len).expect("merge read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, train_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * train_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);
        }
        pb.finish();

        println!("\n=== {} ===", name);
        for &c_eval in &[256usize, 1024usize] {
            tr.set_mes_ablation(c_eval, 0.85, true, None);
            for &(el, ref wins) in &eval_sets {
                let mut agg: Vec<MesLayerStat> = Vec::new();
                let mut loss_sum = 0.0f64;
                for (x, y) in wins {
                    let (l, st) = tr.eval_loss_with_mes_stats(x, y);
                    loss_sum += l as f64;
                    if agg.is_empty() {
                        agg = st;
                    } else {
                        for (a, s) in agg.iter_mut().zip(st.iter()) {
                            a.updated_tokens += s.updated_tokens;
                            a.inserts += s.inserts;
                            a.merges += s.merges;
                            a.evicts += s.evicts;
                            a.drops += s.drops;
                            a.active_slots_sum += s.active_slots_sum;
                        }
                    }
                }
                let n_w = wins.len().max(1);
                let mean_loss = loss_sum / n_w as f64;
                let tot_tok: usize = agg.iter().map(|s| s.updated_tokens).sum();
                let tot_ins: usize = agg.iter().map(|s| s.inserts).sum();
                let tot_mrg: usize = agg.iter().map(|s| s.merges).sum();
                let tot_evc: usize = agg.iter().map(|s| s.evicts).sum();
                let tot_drp: usize = agg.iter().map(|s| s.drops).sum();
                let tot_act: usize = agg.iter().map(|s| s.active_slots_sum).sum();
                let tot_h: usize = agg.iter().map(|s| s.n_heads).sum::<usize>() * n_w;
                let avg_act = tot_act as f64 / tot_h.max(1) as f64;
                let tok_per_head = tot_tok as f64 / tot_h.max(1) as f64;
                let comp_ratio = tok_per_head / avg_act.max(1e-6);
                let tf = tot_tok.max(1) as f64;
                println!(
                    "  [C={:<4} L={:<4}] val={:.4} | avg_slots={:6.1}/{} ({:5.1}x comp) | Merge={:5.1}% Insert={:5.1}% Evict={:5.1}% Drop={:5.1}%",
                    c_eval, el, mean_loss, avg_act, c_eval, comp_ratio,
                    100.0 * tot_mrg as f64 / tf,
                    100.0 * tot_ins as f64 / tf,
                    100.0 * tot_evc as f64 / tf,
                    100.0 * tot_drp as f64 / tf,
                );
                if (el == train_len || el == train_len * 8) && c_eval == 1024 {
                    for s in &agg {
                        let stf = s.updated_tokens.max(1) as f64;
                        let sh = (s.n_heads * n_w).max(1) as f64;
                        let s_act = s.active_slots_sum as f64 / sh;
                        let s_tph = s.updated_tokens as f64 / sh;
                        println!(
                            "    L{:02}: slots={:6.1}/{} ({:5.1}x) | Merge={:5.1}% | Insert={:5.1}% | Evict={:5.1}% | Drop={:5.1}%",
                            s.layer_idx, s_act, s.bank_cap, s_tph / s_act.max(1e-6),
                            100.0 * s.merges as f64 / stf,
                            100.0 * s.inserts as f64 / stf,
                            100.0 * s.evicts as f64 / stf,
                            100.0 * s.drops as f64 / stf,
                        );
                    }
                }
            }
        }
    }
}

pub fn run_plan_a_cli(args: &[String]) {
    let steps: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(600);
    let seq_len = 4096usize;
    let batch = 1usize;
    let lr = 2e-3f32;
    println!("==========================================================================================");
    println!("PLAN A: 38M LONG-CONTEXT TRAINING & RATIO SHOWDOWN (d=512, H=8 [hd=64], 12L, W=128)");
    println!("  Train: seq={}, B={} ({} tok/step), {} steps | Corpus: /home/nixos/.hyph/data/{{train,val}}.bin", seq_len, batch, batch * seq_len, steps);
    println!("  Eval : 1x (4096), 2x (8192), 4x (16384) + WC@45s | All +KS");
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_4k  = load_fixed_windows(&mut val_shard, 8, 4096);
    let val_8k  = load_fixed_windows(&mut val_shard, 4, 8192);
    let val_16k = load_fixed_windows(&mut val_shard, 2, 16384);

    let specs: [(&str, AttnKind, usize, Option<usize>); 5] = [
        ("FullCausal-38M (+KS)",        AttnKind::FullCausal, 0,  None),
        ("SWA-Only-38M (+KS)",          AttnKind::MesKv,      12, None),
        ("MES-KV-38M (3/12, 4:1, +KS)", AttnKind::MesKv,      0,  Some(4)),
        ("MES-KV-38M (4/12, 3:1, +KS)", AttnKind::MesKv,      0,  Some(3)),
        ("MES-KV-38M (10/12, p=2,+KS)", AttnKind::MesKv,      2,  None),
    ];

    let mut summary = Vec::new();
    let n_specs = specs.len();
    for (spec_i, &(name, attn, swa_p, stride_opt)) in specs.iter().enumerate() {
        let cfg = make_cfg(256, 512, 8, 12, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        if attn == AttnKind::MesKv && (swa_p < 12 || stride_opt.is_some()) {
            tr.set_mes_ablation(256, 0.85, true, None);
        }
        tr.set_global_key_shift(true, 99);
        let params_m = tr.num_params() as f64 / 1e6;

        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut wc45: Option<(usize, f32)> = None;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("plan_a read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * seq_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);

            if wc45.is_none() && train_secs >= 45.0 {
                pb.status("eval @WC45s...");
                wc45 = Some((step + 1, eval_windows(&mut tr, &val_4k)));
            }
        }
        pb.status("eval 4K/8K/16K...");
        let v4k  = eval_windows(&mut tr, &val_4k);
        let v8k  = eval_windows(&mut tr, &val_8k);
        let v16k = eval_windows(&mut tr, &val_16k);
        pb.finish();
        let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        let s45 = wc45.map(|(st, v)| format!("s={:3}/{:.4}", st, v)).unwrap_or_else(|| format!("fin/{:.4}", v4k));
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | 1x(4K)={:.4} | 2x(8K)={:.4} | 4x(16K)={:.4} | WC45: {} ({:.1}s)",
            name, params_m, tok_s, v4k, v8k, v16k, s45, t0.elapsed().as_secs_f64()
        );
        summary.push((name, params_m, tok_s, v4k, v8k, v16k, s45));
    }

    let f4 = summary[0].3;
    let f8 = summary[0].4;
    let f16 = summary[0].5;
    println!("\n--- Plan A Summary (Delta vs FullCausal-38M +KS) ---");
    for (name, pm, tps, v4, v8, v16, s45) in &summary {
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | 4K: {:.4} ({:+.4}) | 8K: {:.4} ({:+.4}) | 16K: {:.4} ({:+.4}) | WC45: {}",
            name, pm, tps, v4, v4 - f4, v8, v8 - f8, v16, v16 - f16, s45
        );
    }
}

pub fn run_plan_b_cli(args: &[String]) {
    let steps: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(600);
    let seq_len = 4096usize;
    let batch = 1usize;
    let lr = 2e-3f32;
    println!("==========================================================================================");
    println!("PLAN B: 38M MES-KV (4/12, 3:1) ARCHITECTURE ABLATION (d=512, H=8 [hd=64], 12L, W=128)");
    println!("  Train: seq={}, B={} ({} tok/step), {} steps | Eval: 4K / 8K / 16K (+ zero-shot C=512)", seq_len, batch, batch * seq_len, steps);
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_4k  = load_fixed_windows(&mut val_shard, 8, 4096);
    let val_8k  = load_fixed_windows(&mut val_shard, 4, 8192);
    let val_16k = load_fixed_windows(&mut val_shard, 2, 16384);

    // (name, tau, indep_ks, use_lse)
    let specs: [(&str, f32, bool, bool); 5] = [
        ("B0: Base (tau=0.85, Add)",    0.85, false, false),
        ("B1: LSE-Merge (tau=0.85)",    0.85, false, true),
        ("B2: IndepKS + Add (0.85)",    0.85, true,  false),
        ("B3: AggMerge (tau=0.70,Add)", 0.70, false, false),
        ("B4: CrispEvict (tau=0.95)",   0.95, false, false),
    ];

    let mut summary = Vec::new();
    let n_specs = specs.len();
    for (spec_i, &(name, tau, indep_ks, use_lse)) in specs.iter().enumerate() {
        let cfg = make_cfg(256, 512, 8, 12, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, AttnKind::MesKv, FfnKind::Relu2);
        tr.set_global_stride(3); // 4/12 MES-KV
        tr.set_mes_ablation(256, tau, true, None);
        tr.set_mes_v29(indep_ks, use_lse);
        tr.set_global_key_shift(true, 99);
        let params_m = tr.num_params() as f64 / 1e6;

        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("plan_b read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * seq_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);
        }
        pb.status("eval C=256 (4K/8K/16K)...");
        let v4k  = eval_windows(&mut tr, &val_4k);
        let v8k  = eval_windows(&mut tr, &val_8k);
        let v16k = eval_windows(&mut tr, &val_16k);
        pb.status("eval zero-shot C=512 (16K)...");
        tr.set_mes_ablation(512, tau, true, None);
        let v16k_512 = eval_windows(&mut tr, &val_16k);
        pb.finish();
        let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | 4K={:.4} | 8K={:.4} | 16K={:.4} | 16K(C512)={:.4} ({:.1}s)",
            name, params_m, tok_s, v4k, v8k, v16k, v16k_512, t0.elapsed().as_secs_f64()
        );
        summary.push((name, params_m, tok_s, v4k, v8k, v16k, v16k_512));
    }

    let b4 = summary[0].3;
    let b8 = summary[0].4;
    let b16 = summary[0].5;
    println!("\n--- Plan B Summary (Delta vs B0 Base) ---");
    for (name, pm, tps, v4, v8, v16, v16_512) in &summary {
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | 4K: {:.4} ({:+.4}) | 8K: {:.4} ({:+.4}) | 16K: {:.4} ({:+.4}) | C512@16K: {:.4}",
            name, pm, tps, v4, v4 - b4, v8, v8 - b8, v16, v16 - b16, v16_512
        );
    }
}

pub fn run_plan_c_cli(args: &[String]) {
    let steps: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(500);
    let long_mode = args.iter().any(|a| a == "long");
    let seq_len = 4096usize;
    let batch = 1usize;
    let lr = 1.5e-3f32;
    println!("==========================================================================================");
    println!("PLAN C: ~114M SCALE-UP SHOWDOWN (d=768, H=12 [hd=64], 16L, W=128)");
    println!("  Train: seq={}, B={} ({} tok/step), {} steps ({:.2}M tok) | Winner config from Plan A+B (4/16, tau=0.70)",
             seq_len, batch, batch * seq_len, steps, (steps * batch * seq_len) as f64 / 1e6);
    println!("  Eval : 1x (4096), 2x (8192), 4x (16384) + checkpoints every 500 steps | All +KS");
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_4k  = load_fixed_windows(&mut val_shard, 8, 4096);
    let val_8k  = load_fixed_windows(&mut val_shard, 4, 8192);
    let val_16k = load_fixed_windows(&mut val_shard, 2, 16384);

    let specs: Vec<(&str, AttnKind, usize, Option<usize>, f32)> = if long_mode {
        vec![
            ("FullCausal-114M (+KS)",            AttnKind::FullCausal, 0,  None,    0.70),
            ("MES-KV-114M (4/16, tau=0.70,+KS)", AttnKind::MesKv,      0,  Some(4), 0.70),
        ]
    } else {
        vec![
            ("FullCausal-114M (+KS)",            AttnKind::FullCausal, 0,  None,    0.70),
            ("SWA-Only-114M (+KS)",              AttnKind::MesKv,      16, None,    0.70),
            ("MES-KV-114M (4/16, tau=0.70,+KS)", AttnKind::MesKv,      0,  Some(4), 0.70),
        ]
    };

    let mut summary = Vec::new();
    let n_specs = specs.len();
    for (spec_i, &(name, attn, swa_p, stride_opt, tau)) in specs.iter().enumerate() {
        let cfg = make_cfg(256, 768, 12, 16, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        let is_mes = attn == AttnKind::MesKv && (swa_p < 16 || stride_opt.is_some());
        if is_mes {
            tr.set_mes_ablation(256, tau, true, None);
        }
        tr.set_global_key_shift(true, 99);
        let params_m = tr.num_params() as f64 / 1e6;

        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut wc90: Option<(usize, f32)> = None;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("plan_c read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * seq_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);

            if wc90.is_none() && train_secs >= 90.0 {
                pb.status("eval @WC90s...");
                wc90 = Some((step + 1, eval_windows(&mut tr, &val_4k)));
            }
            if long_mode && (step + 1) % 500 == 0 && (step + 1) < steps {
                pb.status(&format!("eval @step {}...", step + 1));
                let v = eval_windows(&mut tr, &val_4k);
                println!("    [{}] step={:4}/{} ({:6.0} t/s, {:5.1}s) | val@4K={:.4}", name, step + 1, steps, cur_tps, train_secs, v);
            }
        }
        pb.status("eval 4K/8K/16K...");
        let v4k  = eval_windows(&mut tr, &val_4k);
        let v8k  = eval_windows(&mut tr, &val_8k);
        let v16k = eval_windows(&mut tr, &val_16k);
        let v16k_512 = if is_mes {
            pb.status("eval zero-shot C=512 (16K)...");
            tr.set_mes_ablation(512, tau, true, None);
            Some(eval_windows(&mut tr, &val_16k))
        } else {
            None
        };
        pb.finish();
        let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        let s90 = wc90.map(|(st, v)| format!("s={:3}/{:.4}", st, v)).unwrap_or_else(|| format!("fin/{:.4}", v4k));
        let c512_s = v16k_512.map(|v| format!(" | C512@16K={:.4}", v)).unwrap_or_default();
        println!(
            "  {:<32} | {:6.2}M | {:6.0} t/s | 4K={:.4} | 8K={:.4} | 16K={:.4}{} | WC90: {} ({:.1}s)",
            name, params_m, tok_s, v4k, v8k, v16k, c512_s, s90, t0.elapsed().as_secs_f64()
        );
        summary.push((name, params_m, tok_s, v4k, v8k, v16k, s90));
    }

    let f4 = summary[0].3;
    let f8 = summary[0].4;
    let f16 = summary[0].5;
    println!("\n--- Plan C Summary (Delta vs FullCausal-114M +KS) ---");
    for (name, pm, tps, v4, v8, v16, s90) in &summary {
        println!(
            "  {:<32} | {:6.2}M | {:6.0} t/s | 4K: {:.4} ({:+.4}) | 8K: {:.4} ({:+.4}) | 16K: {:.4} ({:+.4}) | WC90: {}",
            name, pm, tps, v4, v4 - f4, v8, v8 - f8, v16, v16 - f16, s90
        );
    }
}

// =============================================================================
// MES-KV v2 Peer-Review Revision Suite (`galois meskv rev2 <subcmd>`)
//   - `gradcheck` : Finite-difference gradient verification for k_{t-1} Smeared-KS,
//                   GDN + ShortConv4 + SiLU + decoupled KS, NoPE, and YaRN.
//   - `exp-a`     : Reviewer Points 1 & 2 — q_{t-1} QAKS vs k_{t-1} Smeared-KS &
//                   Upgraded GDN (+ShortConv4 + Fair SWA-KS + LR sweep) on 6L LM & MQAR.
//   - `exp-b`     : Reviewer Point 3 — 38M 3-Seed (42, 43, 44) Statistical Table (256KB eval)
//                   + Upgraded GDN (+ShortConv4) 38M Prefill Latency (1K..32K).
//   - `exp-long`  : Reviewer Point 3 — 38M 5,000-step (20.48M bytes) Late-Convergence Check.
//   - `exp-c`     : Reviewer Point 4 — 38M Zero-Shot Extrapolation (1x..8x, 128KB/len x 3 seeds)
//                   vs FullCausal (RoPE), FullCausal (RoPE+YaRN), and FullCausal (NoPE).
// =============================================================================

#[derive(Clone, Copy, PartialEq)]
enum KsVariant {
    None,
    SmearedK, // k_{t-1} (Olsson et al. 2022 smeared keys)
    QaksQ,    // q_{t-1} (Query-Aligned Key-Shift)
}

#[derive(Clone, Copy)]
struct Rev2Spec {
    name: &'static str,
    attn: AttnKind,
    swa_prefix: usize,
    stride_opt: Option<usize>,
    pure_global: bool,
    ks: KsVariant,
    gdn_conv4: bool,
    gdn_branch_ks: bool,
    pos_mode: PosMode,
    lr_override: Option<f32>,
}

fn build_rev2_trainer(
    spec: &Rev2Spec,
    vocab: usize,
    dim: usize,
    heads: usize,
    layers: usize,
    swa_w: usize,
    seed: u64,
) -> FfnGridTrainer {
    let cfg = make_cfg(vocab, dim, heads, layers, swa_w);
    // NOTE: wy_bf16 uses chunk_sz=64, so for gradcheck at small seq we only test GDN at seq >= 64
    let lut: Vec<usize> = (0..vocab).collect();
    let mut tr = FfnGridTrainer::new(cfg, seed, lut, spec.attn, FfnKind::Relu2);
    if let Some(st) = spec.stride_opt {
        tr.set_global_stride(st);
    } else {
        tr.set_swa_prefix(spec.swa_prefix);
    }
    if spec.pure_global {
        tr.set_pure_global(true);
    }
    tr.set_pos_mode(spec.pos_mode);

    let has_ks = spec.ks != KsVariant::None;
    let use_k_prev = spec.ks == KsVariant::SmearedK;

    match spec.attn {
        AttnKind::MesKv => {
            let is_mes = spec.swa_prefix < layers || spec.stride_opt.is_some();
            if is_mes {
                tr.set_mes_ablation(256, 0.85, has_ks, None);
            }
            if has_ks {
                tr.set_global_key_shift(true, 99 + seed);
            }
        }
        AttnKind::Gdn => {
            if spec.gdn_conv4 {
                tr.set_gdn_short_conv(true, 300 + seed);
            }
            let swa_ks = has_ks && !spec.pure_global;
            let br_ks = has_ks && spec.gdn_branch_ks;
            tr.set_gdn_ks_decoupled(swa_ks, br_ks, 99 + seed);
        }
        AttnKind::FullCausal => {
            if has_ks {
                tr.set_global_key_shift(true, 99 + seed);
            }
        }
        _ => {}
    }
    if use_k_prev {
        tr.set_key_shift_k_prev(true);
    }
    tr
}

fn mean_std(vals: &[f32]) -> (f32, f32) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f64;
    let m = vals.iter().map(|&v| v as f64).sum::<f64>() / n;
    if vals.len() <= 1 {
        return (m as f32, 0.0);
    }
    let var = vals.iter().map(|&v| { let d = v as f64 - m; d * d }).sum::<f64>() / (n - 1.0);
    (m as f32, var.sqrt() as f32)
}

fn run_rev2_gradcheck() {
    println!("==========================================================================================");
    println!("REV2 FINITE-DIFFERENCE GRADCHECK (eps=1e-3, d=128, H=2 [hd=64], 2L, B=2, seq=64)");
    println!("==========================================================================================");
    let batch = 2usize;
    let seq_len = 64usize; // WY_C = 64 for GDN
    let b_x: Vec<usize> = (0..(batch * seq_len)).map(|i| (i * 37 + 11) % 64).collect();
    let b_y: Vec<usize> = (0..(batch * seq_len)).map(|i| (i * 41 + 19) % 64).collect();

    let cases: [Rev2Spec; 6] = [
        Rev2Spec {
            name: "FullCausal + Smeared-KS (k_{t-1})",
            attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None, pure_global: false,
            ks: KsVariant::SmearedK, gdn_conv4: false, gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE, lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal + YaRN(4x) + QAKS",
            attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None, pure_global: false,
            ks: KsVariant::QaksQ, gdn_conv4: false, gdn_branch_ks: false,
            pos_mode: PosMode::YaRN { scale: 4.0, orig_max_pos: 64 }, lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal + NoPE + QAKS",
            attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None, pure_global: false,
            ks: KsVariant::QaksQ, gdn_conv4: false, gdn_branch_ks: false,
            pos_mode: PosMode::NoPE, lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-MES-KV + Smeared-KS (k_{t-1})",
            attn: AttnKind::MesKv, swa_prefix: 0, stride_opt: None, pure_global: false,
            ks: KsVariant::SmearedK, gdn_conv4: false, gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE, lr_override: None,
        },
        Rev2Spec {
            name: "Pure-GDN + ShortConv4 + GDN-QAKS",
            attn: AttnKind::Gdn, swa_prefix: 0, stride_opt: None, pure_global: true,
            ks: KsVariant::QaksQ, gdn_conv4: true, gdn_branch_ks: true,
            pos_mode: PosMode::StandardRoPE, lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-GDN + ShortConv4 + SWA-KS + GDN-SmearedK",
            attn: AttnKind::Gdn, swa_prefix: 0, stride_opt: None, pure_global: false,
            ks: KsVariant::SmearedK, gdn_conv4: true, gdn_branch_ks: true,
            pos_mode: PosMode::StandardRoPE, lr_override: None,
        },
    ];

    backend::set_tf32(false);
    for c in &cases {
        let mut tr = build_rev2_trainer(c, 64, 128, 2, 2, 32, 42);
        let eps = if c.attn == AttnKind::Gdn { 2e-2 } else { 1e-3 };
        let probes = tr.finite_diff_check_layer(1, &b_x, &b_y, batch, seq_len, eps);
        print!("  {:<48} =>", c.name);
        for (p, mabs, mrel) in &probes {
            print!(" {}[rel={:.2e},abs={:.2e}]", p, mrel, mabs);
        }
        println!();
    }
    backend::set_tf32(true);
}

fn run_rev2_exp_a() {
    println!("==========================================================================================");
    println!("REV2 EXP-A (Points 1 & 2): q_{{t-1}} QAKS vs k_{{t-1}} Smeared-KS & Upgraded GDN (+ShortConv4)");
    println!("  Part A1: 6L LM (d=256, H=4 [hd=64], 6L, seq=512, W=64, B=8, 1500 steps, 256KB eval)");
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 512, 512); // 262,144 bytes (256 KiB)

    let specs: [Rev2Spec; 15] = [
        // 1. FullCausal: No-KS vs Smeared-K vs QAKS-Q
        Rev2Spec { name: "FullCausal (no KS)",          attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None, pure_global: false, ks: KsVariant::None,     gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "FullCausal (+Smeared k_t-1)", attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None, pure_global: false, ks: KsVariant::SmearedK, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "FullCausal (+QAKS q_t-1)",    attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None, pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        // 2. SWA-Only (W=64): No-KS vs Smeared-K vs QAKS-Q
        Rev2Spec { name: "SWA-Only (no KS)",            attn: AttnKind::MesKv, swa_prefix: 6, stride_opt: None, pure_global: false, ks: KsVariant::None,     gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "SWA-Only (+Smeared k_t-1)",   attn: AttnKind::MesKv, swa_prefix: 6, stride_opt: None, pure_global: false, ks: KsVariant::SmearedK, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "SWA-Only (+QAKS q_t-1)",      attn: AttnKind::MesKv, swa_prefix: 6, stride_opt: None, pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        // 3. Pure-GDN (6/6 GDN, no SWA confounder): Conv4 ablation x KS ablation
        Rev2Spec { name: "Pure-GDN (no Conv4, no KS)",  attn: AttnKind::Gdn, swa_prefix: 0, stride_opt: None, pure_global: true, ks: KsVariant::None,     gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Pure-GDN (+Conv4, no KS)",    attn: AttnKind::Gdn, swa_prefix: 0, stride_opt: None, pure_global: true, ks: KsVariant::None,     gdn_conv4: true,  gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Pure-GDN (+Conv4, +Smeared)", attn: AttnKind::Gdn, swa_prefix: 0, stride_opt: None, pure_global: true, ks: KsVariant::SmearedK, gdn_conv4: true,  gdn_branch_ks: true,  pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Pure-GDN (+Conv4, +QAKS)",    attn: AttnKind::Gdn, swa_prefix: 0, stride_opt: None, pure_global: true, ks: KsVariant::QaksQ,    gdn_conv4: true,  gdn_branch_ks: true,  pos_mode: PosMode::StandardRoPE, lr_override: None },
        // 4. Fair Hybrid-GDN (2+4, +ShortConv4, SWA-KS fixed): No-KS vs SWA-QAKS vs SWA+GDN-QAKS
        Rev2Spec { name: "Hybrid-GDN (+Conv4, no KS)",        attn: AttnKind::Gdn, swa_prefix: 2, stride_opt: None, pure_global: false, ks: KsVariant::None,  gdn_conv4: true, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-GDN (+Conv4, +SWA-QAKS)",    attn: AttnKind::Gdn, swa_prefix: 2, stride_opt: None, pure_global: false, ks: KsVariant::QaksQ, gdn_conv4: true, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-GDN (+Conv4, +SWA&GDN-QAKS)",attn: AttnKind::Gdn, swa_prefix: 2, stride_opt: None, pure_global: false, ks: KsVariant::QaksQ, gdn_conv4: true, gdn_branch_ks: true,  pos_mode: PosMode::StandardRoPE, lr_override: None },
        // 5. Hybrid-MES-KV (2+4, norm. util): No-KS vs Smeared-K vs QAKS-Q
        Rev2Spec { name: "Hybrid-MES-KV (no KS)",          attn: AttnKind::MesKv, swa_prefix: 2, stride_opt: None, pure_global: false, ks: KsVariant::None,     gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-MES-KV (+Smeared k_t-1)", attn: AttnKind::MesKv, swa_prefix: 2, stride_opt: None, pure_global: false, ks: KsVariant::SmearedK, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
    ];
    let mes_qaks = Rev2Spec {
        name: "Hybrid-MES-KV (+QAKS q_t-1)", attn: AttnKind::MesKv, swa_prefix: 2, stride_opt: None,
        pure_global: false, ks: KsVariant::QaksQ, gdn_conv4: false, gdn_branch_ks: false,
        pos_mode: PosMode::StandardRoPE, lr_override: None,
    };
    let mut all_specs: Vec<Rev2Spec> = specs.to_vec();
    all_specs.push(mes_qaks);

    // Also append 3-LR sweep for Hybrid-GDN (+Conv4, +SWA-QAKS): 1e-3, 2e-3, 4e-3 (3e-3 is default above)
    for &(lr_lbl, lr_v) in &[("Hybrid-GDN (+Conv4,+QAKS,lr=1e-3)", 1e-3f32), ("Hybrid-GDN (+Conv4,+QAKS,lr=2e-3)", 2e-3f32), ("Hybrid-GDN (+Conv4,+QAKS,lr=4e-3)", 4e-3f32)] {
        all_specs.push(Rev2Spec {
            name: lr_lbl, attn: AttnKind::Gdn, swa_prefix: 2, stride_opt: None, pure_global: false,
            ks: KsVariant::QaksQ, gdn_conv4: true, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE,
            lr_override: Some(lr_v),
        });
    }

    let seq_len = 512usize;
    let batch = 8usize;
    let steps = 1500usize;
    let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);

    for sp in &all_specs {
        let mut tr = build_rev2_trainer(sp, 256, 256, 4, 6, 64, 42);
        let params_m = tr.num_params() as f64 / 1e6;
        let lr = sp.lr_override.unwrap_or(3e-3f32);
        let mut rng = Rng::new(2026);
        let mut train_secs = 0.0f64;
        let mut v200 = 0.0f32;
        let mut v500 = 0.0f32;
        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("exp_a read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            if step + 1 == 200 { v200 = eval_windows(&mut tr, &val_wins[..128]); }
            if step + 1 == 500 { v500 = eval_windows(&mut tr, &val_wins[..128]); }
        }
        let vfin = eval_windows(&mut tr, &val_wins);
        let tps = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        println!(
            "  {:<34} | {:5.2}M | {:7.0} t/s | s200={:.4} | s500={:.4} | s1500={:.4}",
            sp.name, params_m, tps, v200, v500, vfin
        );
    }

    println!("\n[Part A2] MQAR-64 & MQAR-32 Exact Recall & 16x Extrapolation (d=256, H=4, 4L, W=64, train L=512, 800 steps):");
    let mq_specs: [Rev2Spec; 12] = [
        Rev2Spec { name: "FullCausal-RoPE (no KS)",         attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None, pure_global: false, ks: KsVariant::None,     gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "FullCausal-RoPE (+Smeared k_t-1)",attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None, pure_global: false, ks: KsVariant::SmearedK, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "FullCausal-RoPE (+QAKS q_t-1)",   attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None, pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "FullCausal-NoPE (+QAKS q_t-1)",   attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None, pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::NoPE,         lr_override: None },
        Rev2Spec { name: "Pure-GDN (+Conv4, no KS)",        attn: AttnKind::Gdn,        swa_prefix: 0, stride_opt: None, pure_global: true,  ks: KsVariant::None,     gdn_conv4: true,  gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Pure-GDN (+Conv4, +QAKS)",        attn: AttnKind::Gdn,        swa_prefix: 0, stride_opt: None, pure_global: true,  ks: KsVariant::QaksQ,    gdn_conv4: true,  gdn_branch_ks: true,  pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-GDN (+Conv4, no KS)",      attn: AttnKind::Gdn,        swa_prefix: 1, stride_opt: None, pure_global: false, ks: KsVariant::None,     gdn_conv4: true,  gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-GDN (+Conv4, +SWA-QAKS)",  attn: AttnKind::Gdn,        swa_prefix: 1, stride_opt: None, pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: true,  gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-GDN (+Conv4, +Both-QAKS)", attn: AttnKind::Gdn,        swa_prefix: 1, stride_opt: None, pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: true,  gdn_branch_ks: true,  pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "MES-KV (no KS)",                  attn: AttnKind::MesKv,      swa_prefix: 1, stride_opt: None, pure_global: false, ks: KsVariant::None,     gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "MES-KV (+Smeared k_t-1)",         attn: AttnKind::MesKv,      swa_prefix: 1, stride_opt: None, pure_global: false, ks: KsVariant::SmearedK, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "MES-KV (+QAKS q_t-1)",            attn: AttnKind::MesKv,      swa_prefix: 1, stride_opt: None, pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
    ];

    for &(n_kv, tag) in &[(64usize, "MQAR-64"), (32usize, "MQAR-32")] {
        println!("\n  --- {} (train L=512, 800 steps, B=16; early acc @ step 200) ---", tag);
        for sp in &mq_specs {
            let mut tr = build_rev2_trainer(sp, MQ_VOCAB, 256, 4, 4, 64, 42);
            let mut rng = BenchRng::new(1337 + n_kv as u64);
            let n_queries = 12usize.min(n_kv);
            let mq_batch = 16usize;
            let mq_steps = 800usize;
            let mut a_s200 = 0.0f32;
            for step in 0..mq_steps {
                let mut b_toks = Vec::with_capacity(mq_batch * 512);
                let mut b_tgts = Vec::with_capacity(mq_batch * 512);
                let mut b_qpos = Vec::with_capacity(mq_batch * n_queries);
                for b in 0..mq_batch {
                    let (toks, tgts, qpos) = gen_mqar_seq(512, n_kv, n_queries, &mut rng);
                    let base = b * 512;
                    b_toks.extend_from_slice(&toks);
                    b_tgts.extend_from_slice(&tgts);
                    for p in qpos { b_qpos.push(base + p); }
                }
                tr.zero_grad();
                let _ = tr.forward_backward_masked(&b_toks, &b_tgts, &b_qpos, mq_batch, 512);
                let lr = cosine_lr(step, mq_steps, 4e-3, 50);
                tr.step_opt(lr, 0.01, 1.0, 1.0);
                if step + 1 == 200 {
                    a_s200 = eval_mqar(&mut tr, 512, n_kv, n_queries, 16, 8800);
                }
            }
            let a512  = eval_mqar(&mut tr, 512,  n_kv, n_queries, 32, 8801);
            let a2048 = eval_mqar(&mut tr, 2048, n_kv, n_queries, 16, 8802);
            let a4096 = eval_mqar(&mut tr, 4096, n_kv, n_queries, 8,  8803);
            let a8192 = eval_mqar(&mut tr, 8192, n_kv, n_queries, 4,  8804);
            println!(
                "  {:<32} | s200={:5.1}% | @512={:5.1}% | @2K={:5.1}% | @4K={:5.1}% | @8K(16x)={:5.1}%",
                sp.name, a_s200, a512, a2048, a4096, a8192
            );
            // If FullCausal-RoPE (+QAKS), also evaluate zero-shot YaRN at 2K, 4K, 8K!
            if sp.attn == AttnKind::FullCausal && sp.pos_mode == PosMode::StandardRoPE && sp.ks == KsVariant::QaksQ {
                tr.set_pos_mode(PosMode::YaRN { scale: 4.0, orig_max_pos: 512 });
                let y2048 = eval_mqar(&mut tr, 2048, n_kv, n_queries, 16, 8802);
                tr.set_pos_mode(PosMode::YaRN { scale: 8.0, orig_max_pos: 512 });
                let y4096 = eval_mqar(&mut tr, 4096, n_kv, n_queries, 8,  8803);
                tr.set_pos_mode(PosMode::YaRN { scale: 16.0, orig_max_pos: 512 });
                let y8192 = eval_mqar(&mut tr, 8192, n_kv, n_queries, 4,  8804);
                println!(
                    "  {:<32} | s200={:5.1}% | @512={:5.1}% | @2K={:5.1}% | @4K={:5.1}% | @8K(16x)={:5.1}%",
                    "  -> zero-shot RoPE+YaRN (+QAKS)", a_s200, a512, y2048, y4096, y8192
                );
            }
            // If MES-KV (+QAKS), also evaluate zero-shot C=512 / C=1024 at 4K and 8K!
            if sp.attn == AttnKind::MesKv && sp.ks == KsVariant::QaksQ {
                tr.set_mes_ablation(1024, 0.85, true, None);
                let c4096 = eval_mqar(&mut tr, 4096, n_kv, n_queries, 8, 8803);
                let c8192 = eval_mqar(&mut tr, 8192, n_kv, n_queries, 4, 8804);
                println!(
                    "  {:<32} | s200={:5.1}% | @512={:5.1}% | @2K={:5.1}% | @4K={:5.1}% | @8K(16x)={:5.1}%",
                    "  -> zero-shot C=1024 (+QAKS)", a_s200, a512, a2048, c4096, c8192
                );
            }
        }
    }
}

fn run_rev2_exp_b() {
    println!("==========================================================================================");
    println!("REV2 EXP-B (Point 3): 38M 3-Seed Statistical Verification (262,144 eval bytes = 16x larger)");
    println!("  d=512, H=8 [hd=64], 12L, seq=1024, W=128, B=4, 1000 steps | Seeds = [42, 43, 44]");
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 256, 1024); // 262,144 bytes

    // First quick 38M LR check for Hybrid-GDN (+ShortConv4, +SWA-QAKS) across lr in {1e-3, 2e-3, 3e-3} on seed 42
    println!("\n[B0] 38M LR Sweep for Hybrid-GDN (+ShortConv4, +SWA-QAKS) on seed 42:");
    let mut best_gdn_lr = 2e-3f32;
    let mut best_gdn_val = f32::MAX;
    for &gdn_lr in &[1e-3f32, 2e-3f32, 3e-3f32] {
        let sp = Rev2Spec {
            name: "Hybrid-GDN-38M (+Conv4,+SWA-QAKS)",
            attn: AttnKind::Gdn, swa_prefix: 2, stride_opt: None, pure_global: false,
            ks: KsVariant::QaksQ, gdn_conv4: true, gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE, lr_override: Some(gdn_lr),
        };
        let mut tr = build_rev2_trainer(&sp, 256, 512, 8, 12, 128, 42);
        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub(1025);
        for step in 0..1000 {
            let mut b_x = Vec::with_capacity(4096);
            let mut b_y = Vec::with_capacity(4096);
            for _ in 0..4 {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, 1024).expect("read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&b_x, &b_y, 4, 1024, 1.0);
            tr.step_opt(cosine_lr(step, 1000, gdn_lr, 50), 0.01, 1.0, 1.0);
        }
        let v = eval_windows(&mut tr, &val_wins);
        println!("  Hybrid-GDN-38M (+Conv4, +SWA-QAKS) lr={:.0e} => 1k Val = {:.4}", gdn_lr, v);
        if v < best_gdn_val {
            best_gdn_val = v;
            best_gdn_lr = gdn_lr;
        }
    }
    println!("  => Selected optimal GDN 38M LR = {:.0e} (val={:.4})\n", best_gdn_lr, best_gdn_val);

    let specs: [Rev2Spec; 8] = [
        Rev2Spec { name: "FullCausal-38M (no KS)",              attn: AttnKind::FullCausal, swa_prefix: 0,  stride_opt: None,    pure_global: false, ks: KsVariant::None,     gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "FullCausal-38M (+Smeared k_t-1)",     attn: AttnKind::FullCausal, swa_prefix: 0,  stride_opt: None,    pure_global: false, ks: KsVariant::SmearedK, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "FullCausal-38M (+QAKS q_t-1)",        attn: AttnKind::FullCausal, swa_prefix: 0,  stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "SWA-Only-38M (+QAKS)",                attn: AttnKind::MesKv,      swa_prefix: 12, stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-GDN-38M (+Conv4, +SWA-QAKS)",  attn: AttnKind::Gdn,        swa_prefix: 2,  stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: true,  gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: Some(best_gdn_lr) },
        Rev2Spec { name: "Hybrid-GDN-38M (+Conv4, +Both-QAKS)", attn: AttnKind::Gdn,        swa_prefix: 2,  stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: true,  gdn_branch_ks: true,  pos_mode: PosMode::StandardRoPE, lr_override: Some(best_gdn_lr) },
        Rev2Spec { name: "Hybrid-MES-KV-38M (10/12, +QAKS)",    attn: AttnKind::MesKv,      swa_prefix: 2,  stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-MES-KV-38M (4/12, 3:1, +QAKS)",attn: AttnKind::MesKv,      swa_prefix: 0,  stride_opt: Some(3), pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
    ];

    let seeds = [42u64, 43, 44];
    let seq_len = 1024usize;
    let batch = 4usize;
    let steps = 1000usize;
    let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);

    println!("[B1] 38M 3-Seed Results (1000 steps, WC@45s, 256KB eval):");
    for sp in &specs {
        let mut vals = Vec::new();
        let mut wcs = Vec::new();
        let mut tpss = Vec::new();
        let mut pm = 0.0f64;
        for &sd in &seeds {
            let mut tr = build_rev2_trainer(sp, 256, 512, 8, 12, 128, sd);
            pm = tr.num_params() as f64 / 1e6;
            let lr = sp.lr_override.unwrap_or(2e-3f32);
            let mut rng = Rng::new(2026 + (sd - 42) * 997);
            let mut train_secs = 0.0f64;
            let mut wc45_v: Option<f32> = None;
            for step in 0..steps {
                let mut b_x = Vec::with_capacity(batch * seq_len);
                let mut b_y = Vec::with_capacity(batch * seq_len);
                for _ in 0..batch {
                    let off = rng.next_u64() % max_off.max(1);
                    let (x, y) = train_shard.read_window(off, seq_len).expect("exp_b read");
                    b_x.extend_from_slice(&x);
                    b_y.extend_from_slice(&y);
                }
                let ts = Instant::now();
                tr.zero_grad();
                let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
                tr.step_opt(cosine_lr(step, steps, lr, 50), 0.01, 1.0, 1.0);
                backend::sync();
                train_secs += ts.elapsed().as_secs_f64();
                if wc45_v.is_none() && train_secs >= 45.0 {
                    wc45_v = Some(eval_windows(&mut tr, &val_wins[..64]));
                }
            }
            let vf = eval_windows(&mut tr, &val_wins);
            let tps = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
            vals.push(vf);
            wcs.push(wc45_v.unwrap_or(vf));
            tpss.push(tps as f32);
        }
        let (vm, vs) = mean_std(&vals);
        let (wm, ws) = mean_std(&wcs);
        let (tm, _) = mean_std(&tpss);
        println!(
            "  {:<36} | {:5.2}M | {:6.0} t/s | 1k Val = {:.4} ± {:.4} {:?} | WC45 = {:.4} ± {:.4}",
            sp.name, pm, tm, vm, vs, vals, wm, ws
        );
    }

    // Also measure upgraded Hybrid-GDN (+ShortConv4) prefill latency at 1K..32K
    println!("\n[B2] Upgraded Hybrid-GDN-38M (+ShortConv4, +SWA-QAKS) Prefill Latency (B=1, 1K..32K):");
    {
        let sp = Rev2Spec {
            name: "Hybrid-GDN-38M (+Conv4,+SWA-QAKS)",
            attn: AttnKind::Gdn, swa_prefix: 2, stride_opt: None, pure_global: false,
            ks: KsVariant::QaksQ, gdn_conv4: true, gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE, lr_override: None,
        };
        let mut tr = build_rev2_trainer(&sp, 256, 512, 8, 12, 128, 42);
        for &slen in &[1024usize, 4096, 8192, 16384, 32768] {
            let toks: Vec<usize> = (0..slen).map(|i| (i * 17 + 3) % 256).collect();
            let tgts: Vec<usize> = (0..slen).map(|i| (i * 17 + 4) % 256).collect();
            let _ = tr.eval_loss(&toks, &tgts);
            backend::sync();
            let iters = if slen >= 16384 { 3 } else { 5 };
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = tr.eval_loss(&toks, &tgts);
            }
            backend::sync();
            let ms = (t0.elapsed().as_secs_f64() * 1000.0) / iters as f64;
            println!("  L={:5} => {:.1} ms ({:.0} tok/s)", slen, ms, (slen as f64) / (ms / 1000.0));
        }
    }
}

fn run_rev2_exp_long() {
    println!("==========================================================================================");
    println!("REV2 EXP-LONG (Point 3): 38M 5,000-Step (20.48M Bytes, 5x Horizon) Convergence Persistence");
    println!("  d=512, H=8 [hd=64], 12L, seq=1024, W=128, B=4, 5000 steps | 262,144-byte Eval @ 1k..5k");
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 256, 1024);

    let specs: [Rev2Spec; 6] = [
        Rev2Spec { name: "FullCausal-38M (no KS)",               attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None,    pure_global: false, ks: KsVariant::None,     gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "FullCausal-38M (+Smeared k_t-1)",      attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None,    pure_global: false, ks: KsVariant::SmearedK, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "FullCausal-38M (+QAKS q_t-1)",         attn: AttnKind::FullCausal, swa_prefix: 0, stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-GDN-38M (+Conv4, +SWA-QAKS)",   attn: AttnKind::Gdn,        swa_prefix: 2, stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: true,  gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-MES-KV-38M (4/12, 3:1, +QAKS)", attn: AttnKind::MesKv,      swa_prefix: 0, stride_opt: Some(3), pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-MES-KV-38M (10/12, +QAKS)",     attn: AttnKind::MesKv,      swa_prefix: 2, stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ,    gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
    ];

    let seq_len = 1024usize;
    let batch = 4usize;
    let steps = 5000usize;
    let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);

    for sp in &specs {
        let mut tr = build_rev2_trainer(sp, 256, 512, 8, 12, 128, 42);
        let pm = tr.num_params() as f64 / 1e6;
        let lr = sp.lr_override.unwrap_or(2e-3f32);
        let mut rng = Rng::new(2026);
        let mut train_secs = 0.0f64;
        let mut curve = [0.0f32; 5];
        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("exp_long read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            tr.step_opt(cosine_lr(step, steps, lr, 100), 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            if (step + 1) % 1000 == 0 {
                let idx = (step + 1) / 1000 - 1;
                curve[idx] = eval_windows(&mut tr, &val_wins);
            }
        }
        let tps = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        println!(
            "  {:<36} | {:5.2}M | {:6.0} t/s | 1k={:.4} | 2k={:.4} | 3k={:.4} | 4k={:.4} | 5k={:.4} ({:.1}s)",
            sp.name, pm, tps, curve[0], curve[1], curve[2], curve[3], curve[4], train_secs
        );
    }
}

fn run_rev2_exp_c() {
    println!("==========================================================================================");
    println!("REV2 EXP-C (Point 4): 38M Real-Corpus Zero-Shot Extrapolation vs NoPE & RoPE+YaRN");
    println!("  Train L=1024 (1000 steps x 3 seeds [42,43,44]) | Eval 1x(1K), 4x(4K), 8x(8K) @ 131KB/len");
    println!("==========================================================================================");

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let eval_lens = [1024usize, 4096, 8192];
    let eval_bytes = 131_072usize; // 128 KiB per length (8x larger than original 16 KiB)
    let eval_sets: Vec<(usize, Vec<(Vec<usize>, Vec<usize>)>)> = eval_lens
        .iter()
        .map(|&el| (el, load_fixed_windows(&mut val_shard, (eval_bytes / el).max(4), el)))
        .collect();

    let train_specs: [Rev2Spec; 6] = [
        Rev2Spec { name: "FullCausal-38M (RoPE, +QAKS)",         attn: AttnKind::FullCausal, swa_prefix: 0,  stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "FullCausal-38M (NoPE, +QAKS)",         attn: AttnKind::FullCausal, swa_prefix: 0,  stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::NoPE,         lr_override: None },
        Rev2Spec { name: "SWA-Only-38M (+QAKS, W=128)",          attn: AttnKind::MesKv,      swa_prefix: 12, stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-GDN-38M (+Conv4, +SWA-QAKS)",   attn: AttnKind::Gdn,        swa_prefix: 2,  stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ, gdn_conv4: true,  gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-MES-KV-38M (10/12, +QAKS)",     attn: AttnKind::MesKv,      swa_prefix: 2,  stride_opt: None,    pure_global: false, ks: KsVariant::QaksQ, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
        Rev2Spec { name: "Hybrid-MES-KV-38M (4/12, 3:1, +QAKS)", attn: AttnKind::MesKv,      swa_prefix: 0,  stride_opt: Some(3), pure_global: false, ks: KsVariant::QaksQ, gdn_conv4: false, gdn_branch_ks: false, pos_mode: PosMode::StandardRoPE, lr_override: None },
    ];

    let seeds = [42u64, 43, 44];
    let max_off = train_shard.num_tokens.saturating_sub(1025);

    for sp in &train_specs {
        let is_rope_fc = sp.attn == AttnKind::FullCausal && sp.pos_mode == PosMode::StandardRoPE;
        let is_mes = sp.attn == AttnKind::MesKv && (sp.swa_prefix < 12 || sp.stride_opt.is_some());
        let mut base_res: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut yarn_res: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut c1024_res: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for &sd in &seeds {
            let mut tr = build_rev2_trainer(sp, 256, 512, 8, 12, 128, sd);
            let mut rng = Rng::new(2026 + (sd - 42) * 997);
            for step in 0..1000 {
                let mut b_x = Vec::with_capacity(4096);
                let mut b_y = Vec::with_capacity(4096);
                for _ in 0..4 {
                    let off = rng.next_u64() % max_off.max(1);
                    let (x, y) = train_shard.read_window(off, 1024).expect("exp_c read");
                    b_x.extend_from_slice(&x);
                    b_y.extend_from_slice(&y);
                }
                tr.zero_grad();
                let _ = tr.forward_backward_batched_accum(&b_x, &b_y, 4, 1024, 1.0);
                tr.step_opt(cosine_lr(step, 1000, 2e-3, 50), 0.01, 1.0, 1.0);
            }

            if is_mes {
                tr.set_mes_ablation(256, 0.85, true, None);
            }
            for (li, &(_el, ref wins)) in eval_sets.iter().enumerate() {
                base_res[li].push(eval_windows(&mut tr, wins));
            }
            if is_rope_fc {
                for (li, &(el, ref wins)) in eval_sets.iter().enumerate() {
                    let sc = (el as f32) / 1024.0;
                    tr.set_pos_mode(PosMode::YaRN { scale: sc, orig_max_pos: 1024 });
                    yarn_res[li].push(eval_windows(&mut tr, wins));
                }
                tr.set_pos_mode(PosMode::StandardRoPE);
            }
            if is_mes {
                tr.set_mes_ablation(1024, 0.85, true, None);
                for (li, &(_el, ref wins)) in eval_sets.iter().enumerate() {
                    c1024_res[li].push(eval_windows(&mut tr, wins));
                }
            }
        }

        let (m1, s1) = mean_std(&base_res[0]);
        let (m4, s4) = mean_std(&base_res[1]);
        let (m8, s8) = mean_std(&base_res[2]);
        println!(
            "  {:<38} | 1x={:.4}±{:.4} | 4x={:.4}±{:.4} | 8x={:.4}±{:.4}",
            sp.name, m1, s1, m4, s4, m8, s8
        );
        if is_rope_fc {
            let (y1, ys1) = mean_std(&yarn_res[0]);
            let (y4, ys4) = mean_std(&yarn_res[1]);
            let (y8, ys8) = mean_std(&yarn_res[2]);
            println!(
                "  {:<38} | 1x={:.4}±{:.4} | 4x={:.4}±{:.4} | 8x={:.4}±{:.4}",
                "FullCausal-38M (RoPE+YaRN, +QAKS)", y1, ys1, y4, ys4, y8, ys8
            );
        }
        if is_mes {
            let (c1, cs1) = mean_std(&c1024_res[0]);
            let (c4, cs4) = mean_std(&c1024_res[1]);
            let (c8, cs8) = mean_std(&c1024_res[2]);
            println!(
                "  {:<38} | 1x={:.4}±{:.4} | 4x={:.4}±{:.4} | 8x={:.4}±{:.4}",
                "  -> zero-shot C=1024", c1, cs1, c4, cs4, c8, cs8
            );
        }
    }
}

pub fn run_v2_revision_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("gradcheck");
    match sub {
        "gradcheck" => run_rev2_gradcheck(),
        "exp-a" => run_rev2_exp_a(),
        "exp-b" => run_rev2_exp_b(),
        "exp-long" => run_rev2_exp_long(),
        "exp-c" => run_rev2_exp_c(),
        "all" => {
            run_rev2_gradcheck();
            run_rev2_exp_a();
            run_rev2_exp_b();
            run_rev2_exp_c();
            run_rev2_exp_long();
        }
        _ => eprintln!("Usage: galois meskv rev2 [gradcheck|exp-a|exp-b|exp-c|exp-long|all]"),
    }
}


