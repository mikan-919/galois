#[allow(unused_imports)]
use super::*;

/// Zero-dependency Python `rich.progress`-style ANSI live progress bar (renders to stderr when TTY).
pub(crate) struct RichProgress {
    pub(crate) label: String,
    pub(crate) total: usize,
    pub(crate) start: Instant,
    pub(crate) last_draw: Instant,
    pub(crate) is_tty: bool,
    pub(crate) cursor_hidden: bool,
    pub(crate) ema_loss: Option<f32>,
    pub(crate) spin: usize,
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

    pub(crate) fn fmt_mmss(secs: f64) -> String {
        let s = secs.max(0.0).round() as u64;
        format!("{:02}:{:02}", s / 60, s % 60)
    }

    pub(crate) fn write_frame(&mut self, line: &str) {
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
        let bar_color = if done >= self.total {
            "\x1b[92m"
        } else {
            "\x1b[95m"
        };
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

pub(crate) struct BenchRng(pub(crate) u64);
impl BenchRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub(crate) fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    pub(crate) fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.usize(i + 1);
            slice.swap(i, j);
        }
    }
}

pub(crate) fn make_cfg(
    vocab: usize,
    dim: usize,
    n_heads: usize,
    n_layers: usize,
    swa_window: usize,
) -> ModelConfig {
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

pub(crate) fn load_fixed_windows(
    shard: &mut TokenShard,
    n_wins: usize,
    seq_len: usize,
) -> Vec<(Vec<usize>, Vec<usize>)> {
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

pub(crate) struct LmSpec {
    pub(crate) name: &'static str,
    pub(crate) attn: AttnKind,
    pub(crate) swa_prefix: usize,
    pub(crate) pure_global: bool,
    pub(crate) bank_cap: usize,
    pub(crate) tau: f32,
    pub(crate) use_key_shift: bool,
    pub(crate) fixed_beta: Option<f32>,
}

#[allow(dead_code)]
pub(crate) struct LmResult {
    pub(crate) name: &'static str,
    pub(crate) params_m: f64,
    pub(crate) tok_s: f64,
    pub(crate) val_mid: f32,
    pub(crate) val_final: f32,
    pub(crate) val_wc: Option<(usize, f32)>,
}

pub(crate) fn run_lm_trial(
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
        Some((st, v)) => format!(
            " | WC@{:.0}s: step={:4} val={:.4}",
            wc_checkpoint_secs.unwrap(),
            st,
            v
        ),
        None => String::new(),
    };
    println!(
        "  {:<22} | {:5.2}M | {:7.0} tok/s | mid={:.4} | final={:.4}{} ({:.1}s)",
        spec.name,
        params_m,
        tok_s,
        val_mid,
        val_final,
        wc_str,
        t0.elapsed().as_secs_f64()
    );
    LmResult {
        name: spec.name,
        params_m,
        tok_s,
        val_mid,
        val_final,
        val_wc,
    }
}

pub fn run_stage1_cli(args: &[String]) {
    let mut only_1a = false;
    let mut only_1b = false;
    for a in args {
        if a == "--1a" {
            only_1a = true;
        }
        if a == "--1b" {
            only_1b = true;
        }
    }
    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");

    if !only_1b {
        println!("==========================================================================================");
        println!(
            "STAGE 1A: Medium LM Showdown (d=256, H=4 [hd=64], 6L, seq=512, W=64, B=8, 1500 steps)"
        );
        println!(
            "  Corpus: /home/nixos/.hyph/data/train.bin (2.15B bytes, 100% fresh non-repeating)"
        );
        println!("==========================================================================================");
        let val_wins = load_fixed_windows(&mut val_shard, 32, 512);
        let specs = [
            LmSpec {
                name: "FullCausal",
                attn: AttnKind::FullCausal,
                swa_prefix: 0,
                pure_global: false,
                bank_cap: 256,
                tau: 0.70,
                use_key_shift: true,
                fixed_beta: None,
            },
            LmSpec {
                name: "SWA-Only (W=64)",
                attn: AttnKind::MesKv,
                swa_prefix: 6,
                pure_global: false,
                bank_cap: 256,
                tau: 0.70,
                use_key_shift: true,
                fixed_beta: None,
            },
            LmSpec {
                name: "Pure-GDN (no SWA)",
                attn: AttnKind::Gdn,
                swa_prefix: 0,
                pure_global: true,
                bank_cap: 256,
                tau: 0.70,
                use_key_shift: true,
                fixed_beta: None,
            },
            LmSpec {
                name: "SWA+GDN (all 6L)",
                attn: AttnKind::Gdn,
                swa_prefix: 0,
                pure_global: false,
                bank_cap: 256,
                tau: 0.70,
                use_key_shift: true,
                fixed_beta: None,
            },
            LmSpec {
                name: "SWA+MES-KV (all 6L)",
                attn: AttnKind::MesKv,
                swa_prefix: 0,
                pure_global: false,
                bank_cap: 256,
                tau: 0.70,
                use_key_shift: true,
                fixed_beta: None,
            },
            LmSpec {
                name: "Hybrid-GDN (2+4)",
                attn: AttnKind::Gdn,
                swa_prefix: 2,
                pure_global: false,
                bank_cap: 256,
                tau: 0.70,
                use_key_shift: true,
                fixed_beta: None,
            },
            LmSpec {
                name: "Hybrid-MES-KV (2+4)",
                attn: AttnKind::MesKv,
                swa_prefix: 2,
                pure_global: false,
                bank_cap: 256,
                tau: 0.70,
                use_key_shift: true,
                fixed_beta: None,
            },
        ];
        let mut res = Vec::new();
        for s in &specs {
            res.push(run_lm_trial(
                s,
                256,
                4,
                6,
                512,
                64,
                8,
                1500,
                3e-3,
                None,
                &mut train_shard,
                &val_wins,
            ));
        }
        let full_v = res[0].val_final;
        let swa_v = res[1].val_final;
        println!(
            "\n--- Stage 1A Summary (vs SWA-Only={:.4}, vs FullCausal={:.4}) ---",
            swa_v, full_v
        );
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
            LmSpec {
                name: "FullCausal-38M",
                attn: AttnKind::FullCausal,
                swa_prefix: 0,
                pure_global: false,
                bank_cap: 256,
                tau: 0.70,
                use_key_shift: true,
                fixed_beta: None,
            },
            LmSpec {
                name: "SWA-Only-38M (W=128)",
                attn: AttnKind::MesKv,
                swa_prefix: 12,
                pure_global: false,
                bank_cap: 256,
                tau: 0.70,
                use_key_shift: true,
                fixed_beta: None,
            },
            LmSpec {
                name: "Hybrid-GDN-38M",
                attn: AttnKind::Gdn,
                swa_prefix: 2,
                pure_global: false,
                bank_cap: 256,
                tau: 0.70,
                use_key_shift: true,
                fixed_beta: None,
            },
            LmSpec {
                name: "Hybrid-MES-KV-38M",
                attn: AttnKind::MesKv,
                swa_prefix: 2,
                pure_global: false,
                bank_cap: 256,
                tau: 0.70,
                use_key_shift: true,
                fixed_beta: None,
            },
        ];
        let mut res = Vec::new();
        for s in &specs {
            res.push(run_lm_trial(
                s,
                512,
                8,
                12,
                1024,
                128,
                4,
                1000,
                2e-3,
                Some(45.0),
                &mut train_shard,
                &val_wins,
            ));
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

pub(crate) const MQ_VOCAB: usize = 256;
pub(crate) const MQ_N_KEYS: usize = 128; // 0..128
pub(crate) const MQ_VAL_LO: usize = 128; // 128..192 (64 distinct values -> 1.56% random chance)
pub(crate) const MQ_N_VALS: usize = 64;
pub(crate) const MQ_TOK_BIND: usize = 192;
pub(crate) const MQ_TOK_QRY: usize = 193;
pub(crate) const MQ_NOISE_LO: usize = 194;
pub(crate) const MQ_NOISE_SZ: usize = MQ_VOCAB - MQ_NOISE_LO;

/// Generate an MQAR sequence with `n_kv` distinct `(BIND, key, val)` pairs placed at the start,
/// filler strictly separating bindings from queries by >= `min_gap` (> SWA=64),
/// and `n_queries` queries `(QRY, key, val)` at the end.
pub(crate) fn gen_mqar_seq(
    seq_len: usize,
    n_kv: usize,
    n_queries: usize,
    rng: &mut BenchRng,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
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
pub(crate) fn gen_overwrite_seq(
    seq_len: usize,
    n_keys: usize,
    n_writes: usize,
    n_queries: usize,
    rng: &mut BenchRng,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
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

pub(crate) fn eval_mqar(
    tr: &mut FfnGridTrainer,
    seq_len: usize,
    n_kv: usize,
    n_queries: usize,
    n_seqs: usize,
    seed: u64,
) -> f32 {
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

pub(crate) fn eval_overwrite(
    tr: &mut FfnGridTrainer,
    seq_len: usize,
    n_keys: usize,
    n_writes: usize,
    n_queries: usize,
    n_seqs: usize,
    seed: u64,
) -> f32 {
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

pub(crate) fn train_synth_model(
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
            for p in qpos {
                b_qpos.push(base + p);
            }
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
        let mut tr64 = train_synth_model(
            AttnKind::MesKv,
            256,
            0.85,
            true,
            None,
            false,
            64,
            512,
            900,
            16,
        );
        let a512 = eval_mqar(&mut tr64, 512, 64, 12, 32, 9964);
        let a2k = eval_mqar(&mut tr64, 2048, 64, 12, 16, 9965);
        let a4k = eval_mqar(&mut tr64, 4096, 64, 12, 8, 9966);
        println!(
            "  MES-KV MQAR-64     | L=512: {:5.1}% | L=2048: {:5.1}% | L=4096: {:5.1}%",
            a512, a2k, a4k
        );

        let mut tr32 = train_synth_model(
            AttnKind::MesKv,
            256,
            0.85,
            true,
            None,
            false,
            32,
            512,
            800,
            16,
        );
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
    println!(
        "STAGE 2A: MQAR Memory Capacity Ceiling (d=256, H=4 [hd=64], 4L [1 SWA + 3 Global], W=64)"
    );
    println!("  Random chance = 1.56% (64 values). All queries strictly outside SWA=64.");
    println!("==========================================================================================");
    let kv_counts = [16usize, 32, 64, 128];
    let archs = [
        ("FullCausal", AttnKind::FullCausal),
        ("GDN (WY-64x64)", AttnKind::Gdn),
        ("MES-KV v28 (256)", AttnKind::MesKv),
    ];

    let mut table: Vec<(&str, Vec<f32>)> = Vec::new();
    for &(name, attn) in &archs {
        let mut accs = Vec::new();
        for &n_kv in &kv_counts {
            let seq_len = if n_kv == 128 { 640 } else { 512 };
            let steps = if n_kv >= 64 { 900 } else { 700 };
            let mut tr =
                train_synth_model(attn, 256, 0.70, true, None, false, n_kv, seq_len, steps, 16);
            let acc = eval_mqar(&mut tr, seq_len, n_kv, 12, 32, 9900 + n_kv as u64);
            println!(
                "  {:<18} | N_kv={:<3} (seq={}) | Acc={:5.1}%",
                name, n_kv, seq_len, acc
            );
            accs.push(acc);
        }
        table.push((name, accs));
    }
    println!("\n--- Stage 2A Summary (MQAR Accuracy %) ---");
    println!("  Model              | N_kv=16 | N_kv=32 | N_kv=64 | N_kv=128");
    for (name, accs) in &table {
        println!(
            "  {:<18} | {:6.1}% | {:6.1}% | {:6.1}% | {:7.1}%",
            name, accs[0], accs[1], accs[2], accs[3]
        );
    }

    println!("\n==========================================================================================");
    println!(
        "STAGE 2B: Multi-Overwrite State Tracking (16 keys x 6 overwrites = 96 writes, seq=512)"
    );
    println!("==========================================================================================");
    for &(name, attn) in &archs {
        let mut tr = train_synth_model(attn, 256, 0.70, true, None, true, 16, 512, 900, 16);
        let acc_512 = eval_overwrite(&mut tr, 512, 16, 6, 12, 32, 8801);
        let acc_2048 = eval_overwrite(&mut tr, 2048, 16, 6, 12, 16, 8802);
        println!(
            "  {:<18} | Overwrite@512={:5.1}% | Zero-Shot Overwrite@2048={:5.1}%",
            name, acc_512, acc_2048
        );
    }

    println!("\n==========================================================================================");
    println!(
        "STAGE 2C: Zero-Shot Length Extrapolation (Train MQAR-32 @ seq=512 -> Eval 512..8192)"
    );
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

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 32, 512);

    struct AblSpec {
        name: &'static str,
        bank_cap: usize,
        tau: f32,
        use_key_shift: bool,
        fixed_beta: Option<f32>,
    }
    let ablations = [
        AblSpec {
            name: "MES-KV v28 (Full)",
            bank_cap: 256,
            tau: 0.70,
            use_key_shift: true,
            fixed_beta: None,
        },
        AblSpec {
            name: "- Key-Shift",
            bank_cap: 256,
            tau: 0.70,
            use_key_shift: false,
            fixed_beta: None,
        },
        AblSpec {
            name: "- Learned beta (=0)",
            bank_cap: 256,
            tau: 0.70,
            use_key_shift: true,
            fixed_beta: Some(0.0),
        },
        AblSpec {
            name: "bank_cap = 64",
            bank_cap: 64,
            tau: 0.70,
            use_key_shift: true,
            fixed_beta: None,
        },
        AblSpec {
            name: "bank_cap = 128",
            bank_cap: 128,
            tau: 0.70,
            use_key_shift: true,
            fixed_beta: None,
        },
        AblSpec {
            name: "tau = 0.50 (aggr)",
            bank_cap: 256,
            tau: 0.50,
            use_key_shift: true,
            fixed_beta: None,
        },
        AblSpec {
            name: "tau = 0.85 (cons)",
            bank_cap: 256,
            tau: 0.85,
            use_key_shift: true,
            fixed_beta: None,
        },
        AblSpec {
            name: "tau = 0.99 (no-mrg)",
            bank_cap: 256,
            tau: 0.99,
            use_key_shift: true,
            fixed_beta: None,
        },
    ];

    let mut summary = Vec::new();
    for ab in &ablations {
        let lm_spec = LmSpec {
            name: ab.name,
            attn: AttnKind::MesKv,
            swa_prefix: 2,
            pure_global: false,
            bank_cap: ab.bank_cap,
            tau: ab.tau,
            use_key_shift: ab.use_key_shift,
            fixed_beta: ab.fixed_beta,
        };
        let lm = run_lm_trial(
            &lm_spec,
            256,
            4,
            6,
            512,
            64,
            8,
            1000,
            3e-3,
            None,
            &mut train_shard,
            &val_wins,
        );

        let mut tr_mq = train_synth_model(
            AttnKind::MesKv,
            ab.bank_cap,
            ab.tau,
            ab.use_key_shift,
            ab.fixed_beta,
            false,
            64,
            512,
            800,
            16,
        );
        let mq64 = eval_mqar(&mut tr_mq, 512, 64, 12, 32, 6601);

        let mut tr_ov = train_synth_model(
            AttnKind::MesKv,
            ab.bank_cap,
            ab.tau,
            ab.use_key_shift,
            ab.fixed_beta,
            true,
            16,
            512,
            800,
            16,
        );
        let ov = eval_overwrite(&mut tr_ov, 512, 16, 6, 12, 32, 6602);

        println!(
            "    -> [{}] LM={:.4} | MQAR-64={:5.1}% | Overwrite={:5.1}%",
            ab.name, lm.val_final, mq64, ov
        );
        summary.push((ab.name, lm.val_final, lm.tok_s, mq64, ov));
    }

    println!("\n--- Stage 3 Summary (v28 1-Component Ablations) ---");
    println!("  Variant              | LM Val | tok/s   | MQAR-64 | Overwrite(16x6)");
    for (name, v, tps, mq, ov) in &summary {
        println!(
            "  {:<20} | {:.4} | {:7.0} | {:6.1}% | {:6.1}%",
            name, v, tps, mq, ov
        );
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
        ("FullCausal-38M", AttnKind::FullCausal, 0usize, None),
        ("Hybrid-GDN-38M (10/12)", AttnKind::Gdn, 2usize, None),
        ("Hybrid-MES-38M (10/12)", AttnKind::MesKv, 2usize, None),
        ("Hybrid-MES-38M (4/12)", AttnKind::MesKv, 0usize, Some(3)),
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
            let iters = if l >= 16384 {
                2
            } else if l >= 8192 {
                3
            } else {
                5
            };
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
        let mes4_mb = (swa_all + 4.0 * 2.0 * c_bank * h * hd * bytes_bf16) / (1024.0 * 1024.0);
        let sav10 = 100.0 * (1.0 - mes10_mb / full_mb);
        let sav4 = 100.0 * (1.0 - mes4_mb / full_mb);
        println!(
            "  {:>7} | {:9.2} MB  | {:12.2} MB  | {:8.2} MB  | {:7.2} MB  | {:+5.1}% / {:+5.1}%",
            l, full_mb, gdn_mb, mes10_mb, mes4_mb, sav10, sav4
        );
    }
}
