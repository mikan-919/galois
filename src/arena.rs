//! Stage 2 Small-Scale 4-Axis Arena: Four Orthogonal Post-Llama++ Paradigms.
//!   1. `bi_fwp`     — Post-Transformer Bilinear Fast-Weight Programmer (SRAM 64x64 Delta-Rule, 2x deeper L=18!)
//!   2. `gated_dsca` — 100% Full-Res ReLU^2 FFN + Dual-Scale SWA + Compressed-Block Landmark + Post-SDPA Gated Attn
//!   3. `rev_mod`    — Exact Activation-Free Reversible Coupling Blocks (O(1) layer activation VRAM, L=24!)
//!   4. `sc_mor`     — Strictly-Causal Monotonic Recursive Routing (Token-Choice Stream Compaction, wide shared trunk)

use crate::backend::{self, Buf};
use crate::model::{ModelConfig, Rng, TransformerBlock};
use crate::train::{block_backward_ex, block_forward_train_ex, BlockGrads, BlockOpt, BlockTape};

// =============================================================================
// Shared Param/Opt Helper for Arena Models
// =============================================================================

struct Opt2D {
    m: Buf,
    v: Buf, // [rows] if NorMuon, else [rows * cols]
    rows: usize,
    cols: usize,
    use_normuon: bool,
}

impl Opt2D {
    fn new(rows: usize, cols: usize, use_normuon: bool) -> Self {
        let m = Buf::zeros(rows * cols);
        let v = Buf::zeros(if use_normuon { rows } else { rows * cols });
        Self { m, v, rows, cols, use_normuon }
    }

    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, step: usize, gscale: f32) {
        if self.use_normuon {
            backend::normuon_step(p, g, &mut self.m, &mut self.v, self.rows, self.cols, lr * 6.0, wd, step, gscale);
        } else {
            backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, step, gscale);
        }
    }
    fn push_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) { out.push(&self.m); out.push(&self.v); }
    fn push_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) { out.push(&mut self.m); out.push(&mut self.v); }
}

struct Opt1D {
    m: Buf,
    v: Buf,
}

impl Opt1D {
    fn new(len: usize) -> Self {
        Self { m: Buf::zeros(len), v: Buf::zeros(len) }
    }

    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, step: usize, gscale: f32) {
        backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, step, gscale);
    }
    fn push_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) { out.push(&self.m); out.push(&self.v); }
    fn push_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) { out.push(&mut self.m); out.push(&mut self.v); }
}

// =============================================================================
// 1. Bi-FWP: Post-Transformer Bilinear Fast-Weight Programmer (No Attn, No SwiGLU!)
// =============================================================================

struct BiFwpBlock {
    dim: usize,
    n_heads: usize,
    norm_in: Buf,   // [dim]
    canon_w: Buf,   // [4 * dim]
    w_qkvg: Buf,    // [4 * dim, dim] fused Q+K+V+G projection!
    w_a: Buf,       // [n_heads, dim] -> alpha logit
    b_a: Buf,       // [n_heads]
    w_b: Buf,       // [n_heads, dim] -> beta logit
    b_b: Buf,       // [n_heads]
    q_norm: Buf,    // [64] (init 1/8 = 0.125 -> unit L2 norm!)
    k_norm: Buf,    // [64] (init 1/8 = 0.125 -> unit L2 norm for Delta-Rule stability!)
    w_slow: Buf,    // [dim, dim] (static semantic memory W_slow @ q)
    norm_o: Buf,    // [dim]
    w_out: Buf,     // [dim, dim]
}

impl BiFwpBlock {
    fn new(dim: usize, n_heads: usize, rng: &mut Rng) -> Self {
        let mut canon_init = vec![0.0f32; 4 * dim];
        for d in 0..dim { canon_init[d] = 1.0; }
        // Multi-timescale decay bias: sigmoid(+1.5)=0.82 (local) -> sigmoid(+5.0)=0.9933 (long-horizon!)
        let b_a_init: Vec<f32> = (0..n_heads)
            .map(|h| {
                let frac = if n_heads > 1 { (h as f32) / ((n_heads - 1) as f32) } else { 0.5 };
                1.5 + 3.5 * frac
            })
            .collect();
        Self {
            dim,
            n_heads,
            norm_in: Buf::from_slice(&vec![1.0; dim]),
            canon_w: Buf::from_slice(&canon_init),
            w_qkvg: rng.normal_buf(4 * dim * dim, 0.02),
            w_a: rng.normal_buf(n_heads * dim, 0.01),
            b_a: Buf::from_slice(&b_a_init),
            w_b: rng.normal_buf(n_heads * dim, 0.01),
            b_b: Buf::from_slice(&vec![-1.5; n_heads]),
            q_norm: Buf::from_slice(&vec![0.125; 64]),
            k_norm: Buf::from_slice(&vec![0.125; 64]),
            w_slow: rng.normal_buf(dim * dim, 0.02),
            norm_o: Buf::from_slice(&vec![1.0; dim]),
            w_out: rng.normal_buf(dim * dim, 0.02),
        }
    }

    fn num_params(&self) -> usize {
        self.norm_in.len() + self.canon_w.len() + self.w_qkvg.len()
            + self.w_a.len() + self.b_a.len() + self.w_b.len() + self.b_b.len()
            + self.q_norm.len() + self.k_norm.len() + self.w_slow.len()
            + self.norm_o.len() + self.w_out.len()
    }
}

struct BiFwpGrads {
    norm_in: Buf, canon_w: Buf, w_qkvg: Buf,
    w_a: Buf, b_a: Buf, w_b: Buf, b_b: Buf,
    q_norm: Buf, k_norm: Buf, w_slow: Buf, norm_o: Buf, w_out: Buf,
}

impl BiFwpGrads {
    fn zeros_like(b: &BiFwpBlock) -> Self {
        Self {
            norm_in: Buf::zeros(b.norm_in.len()), canon_w: Buf::zeros(b.canon_w.len()),
            w_qkvg: Buf::zeros(b.w_qkvg.len()),
            w_a: Buf::zeros(b.w_a.len()), b_a: Buf::zeros(b.b_a.len()),
            w_b: Buf::zeros(b.w_b.len()), b_b: Buf::zeros(b.b_b.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            w_slow: Buf::zeros(b.w_slow.len()), norm_o: Buf::zeros(b.norm_o.len()),
            w_out: Buf::zeros(b.w_out.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm_in.zero_fill(); self.canon_w.zero_fill(); self.w_qkvg.zero_fill();
        self.w_a.zero_fill(); self.b_a.zero_fill(); self.w_b.zero_fill(); self.b_b.zero_fill();
        self.q_norm.zero_fill(); self.k_norm.zero_fill(); self.w_slow.zero_fill(); self.norm_o.zero_fill();
        self.w_out.zero_fill();
    }
}

struct BiFwpOpt {
    norm_in: Opt1D, canon_w: Opt1D, w_qkvg: Opt2D,
    w_a: Opt1D, b_a: Opt1D, w_b: Opt1D, b_b: Opt1D,
    q_norm: Opt1D, k_norm: Opt1D, w_slow: Opt2D, norm_o: Opt1D, w_out: Opt2D,
}

impl BiFwpOpt {
    fn new(b: &BiFwpBlock, nm: bool) -> Self {
        Self {
            norm_in: Opt1D::new(b.norm_in.len()), canon_w: Opt1D::new(b.canon_w.len()),
            w_qkvg: Opt2D::new(4 * b.dim, b.dim, nm),
            w_a: Opt1D::new(b.w_a.len()), b_a: Opt1D::new(b.b_a.len()),
            w_b: Opt1D::new(b.w_b.len()), b_b: Opt1D::new(b.b_b.len()),
            q_norm: Opt1D::new(b.q_norm.len()), k_norm: Opt1D::new(b.k_norm.len()),
            w_slow: Opt2D::new(b.dim, b.dim, nm), norm_o: Opt1D::new(b.norm_o.len()),
            w_out: Opt2D::new(b.dim, b.dim, nm),
        }
    }
    fn step(&mut self, b: &mut BiFwpBlock, g: &BiFwpGrads, lr: f32, wd: f32, s: usize, gs: f32) {
        self.norm_in.step(&mut b.norm_in, &g.norm_in, lr, 0.0, s, gs);
        self.canon_w.step(&mut b.canon_w, &g.canon_w, lr, 0.0, s, gs);
        self.w_qkvg.step(&mut b.w_qkvg, &g.w_qkvg, lr, wd, s, gs);
        self.w_a.step(&mut b.w_a, &g.w_a, lr, wd, s, gs);
        self.b_a.step(&mut b.b_a, &g.b_a, lr, 0.0, s, gs);
        self.w_b.step(&mut b.w_b, &g.w_b, lr, wd, s, gs);
        self.b_b.step(&mut b.b_b, &g.b_b, lr, 0.0, s, gs);
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, gs);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, gs);
        self.w_slow.step(&mut b.w_slow, &g.w_slow, lr, wd, s, gs);
        self.norm_o.step(&mut b.norm_o, &g.norm_o, lr, 0.0, s, gs);
        self.w_out.step(&mut b.w_out, &g.w_out, lr, wd, s, gs);
    }
}

struct BiFwpTape {
    x: Buf, h_norm: Buf, h: Buf,
    q_raw: Buf, k_raw: Buf, q: Buf, k: Buf, v: Buf, g_gate: Buf,
    alpha: Buf, beta: Buf, s_ckpt: Buf,
    o_sum: Buf,
    batch: usize, seq_len: usize,
}

enum HybridLayer {
    Fwp(BiFwpBlock),
    Attn(TransformerBlock),
}

enum HybridGrads {
    Fwp(BiFwpGrads),
    Attn(BlockGrads),
}

enum HybridOpt {
    Fwp(BiFwpOpt),
    Attn(BlockOpt),
}

enum HybridTape {
    Fwp(BiFwpTape),
    Attn(BlockTape),
}

pub struct BiFwpTrainer {
    pub cfg: ModelConfig,
    pub tok_emb: Buf,
    pub w_tail: Buf,
    pub p_tail: Buf,
    pub tok_to_rank: Vec<usize>,
    blocks: Vec<HybridLayer>,
    norm_f: Buf,
    g_emb: Buf,
    g_w_tail: Buf,
    g_p_tail: Buf,
    g_blocks: Vec<HybridGrads>,
    g_norm_f: Buf,
    opt_emb: Opt1D,
    opt_w_tail: Opt1D,
    opt_p_tail: Opt1D,
    opt_blocks: Vec<HybridOpt>,
    opt_norm_f: Opt1D,
    pub step_count: usize,
}

impl BiFwpTrainer {
    pub fn new(cfg: ModelConfig, seed: u64, tok_to_rank: Vec<usize>) -> Self {
        let mut rng = Rng::new(seed);
        // 3:1 Hybrid (75% Bi-FWP + 25% Full/SWA ReLU^2 Attention Induction Heads)
        let n_total = cfg.n_layers * 2;
        let (tok_emb, w_tail, p_tail) = if cfg.adaptive_head > 0 {
            let vh = cfg.adaptive_head;
            let vt = cfg.vocab_size - vh;
            let rt = cfg.tail_rank.max(64);
            (
                rng.normal_buf((vh + 1) * cfg.dim, 0.02),
                rng.normal_buf(vt * rt, 0.02),
                rng.normal_buf(cfg.dim * rt, 0.02),
            )
        } else {
            (
                rng.normal_buf(cfg.vocab_size * cfg.dim, 0.02),
                Buf::zeros(1),
                Buf::zeros(1),
            )
        };
        let blocks: Vec<HybridLayer> = (0..n_total)
            .map(|idx| {
                if idx % 4 == 3 {
                    // Every 4th layer: Full Causal Attention + ReLU^2 + Canon for exact Induction Heads!
                    HybridLayer::Attn(TransformerBlock::new_ex(
                        cfg.dim, cfg.n_heads, 2.66, None, 10000.0, false, true, true, &mut rng,
                    ))
                } else {
                    HybridLayer::Fwp(BiFwpBlock::new(cfg.dim, cfg.n_heads, &mut rng))
                }
            })
            .collect();
        let norm_f = Buf::from_slice(&vec![1.0; cfg.dim]);
        let g_emb = Buf::zeros(tok_emb.len());
        let g_w_tail = Buf::zeros(w_tail.len());
        let g_p_tail = Buf::zeros(p_tail.len());
        let g_blocks = blocks.iter().map(|b| match b {
            HybridLayer::Fwp(f) => HybridGrads::Fwp(BiFwpGrads::zeros_like(f)),
            HybridLayer::Attn(a) => HybridGrads::Attn(BlockGrads::zeros_like(a)),
        }).collect();
        let g_norm_f = Buf::zeros(norm_f.len());
        let opt_emb = Opt1D::new(tok_emb.len());
        let opt_w_tail = Opt1D::new(w_tail.len());
        let opt_p_tail = Opt1D::new(p_tail.len());
        let opt_blocks = blocks.iter().map(|b| match b {
            HybridLayer::Fwp(f) => HybridOpt::Fwp(BiFwpOpt::new(f, cfg.use_normuon)),
            HybridLayer::Attn(a) => HybridOpt::Attn(BlockOpt::new_ex(a, cfg.use_normuon)),
        }).collect();
        let opt_norm_f = Opt1D::new(norm_f.len());
        Self {
            cfg, tok_emb, w_tail, p_tail, tok_to_rank, blocks, norm_f,
            g_emb, g_w_tail, g_p_tail, g_blocks, g_norm_f,
            opt_emb, opt_w_tail, opt_p_tail, opt_blocks, opt_norm_f, step_count: 0,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut p = self.tok_emb.len() + self.norm_f.len() + self.blocks.iter().map(|b| match b {
            HybridLayer::Fwp(f) => f.num_params(),
            HybridLayer::Attn(a) => a.num_params(),
        }).sum::<usize>();
        if self.cfg.adaptive_head > 0 {
            p += self.w_tail.len() + self.p_tail.len();
        }
        p
    }

    pub fn n_layers(&self) -> usize { self.blocks.len() }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        self.g_w_tail.zero_fill();
        self.g_p_tail.zero_fill();
        for g in &mut self.g_blocks {
            match g {
                HybridGrads::Fwp(f) => f.zero_fill(),
                HybridGrads::Attn(a) => a.zero_fill(),
            }
        }
        self.g_norm_f.zero_fill();
    }

    fn forward_block(b: &BiFwpBlock, x: &Buf, batch: usize, seq_len: usize) -> (Buf, BiFwpTape) {
        let rows = batch * seq_len;
        let h_norm = backend::rmsnorm(x, &b.norm_in, rows, b.dim, 1e-6);
        let h = backend::canon4_fwd_batched(&h_norm, &b.canon_w, batch, seq_len, b.dim);
        let qkvg = backend::linear(&h, &b.w_qkvg, rows, b.dim, 4 * b.dim);
        let (q_raw, k_raw, v, g_gate) = backend::qkvg_split(&qkvg, rows, b.dim);
        let q = backend::rmsnorm(&q_raw, &b.q_norm, rows * b.n_heads, 64, 1e-6);
        let k = backend::rmsnorm(&k_raw, &b.k_norm, rows * b.n_heads, 64, 1e-6);

        let a_lin = backend::linear(&h, &b.w_a, rows, b.dim, b.n_heads);
        let alpha = backend::sigmoid_bias(&a_lin, &b.b_a, rows, b.n_heads);

        let b_lin = backend::linear(&h, &b.w_b, rows, b.dim, b.n_heads);
        let beta = backend::sigmoid_bias(&b_lin, &b.b_b, rows, b.n_heads);

        let (o_fast, s_ckpt) = backend::delta_fwp_fwd(&q, &k, &v, &alpha, &beta, batch, seq_len, b.n_heads);
        let o_slow = backend::linear(&q, &b.w_slow, rows, b.dim, b.dim);
        let o_sum = backend::axpy(&o_fast, &o_slow, 1.0);
        let o_norm = backend::rmsnorm(&o_sum, &b.norm_o, rows, b.dim, 1e-6);
        let gated = backend::mul_silu_fwd(&o_norm, &g_gate);
        let proj = backend::linear(&gated, &b.w_out, rows, b.dim, b.dim);
        let out = backend::axpy(x, &proj, 1.0);

        let mut xc = Buf::uninit(x.len());
        xc.copy_range_from(0, x, 0, x.len());
        let tape = BiFwpTape {
            x: xc, h_norm, h, q_raw, k_raw, q, k, v, g_gate, alpha, beta, s_ckpt, o_sum, batch, seq_len,
        };
        (out, tape)
    }

    fn backward_block(b: &BiFwpBlock, t: &BiFwpTape, dout: &Buf, g: &mut BiFwpGrads) -> Buf {
        let rows = t.batch * t.seq_len;
        // Recompute lightweight o_norm & gated (saves 2 full FP32 buffers/layer!)
        let o_norm = backend::rmsnorm(&t.o_sum, &b.norm_o, rows, b.dim, 1e-6);
        let gated = backend::mul_silu_fwd(&o_norm, &t.g_gate);

        let dgated = backend::linear_backward(dout, &gated, &b.w_out, &mut g.w_out, rows, b.dim, b.dim);
        let (do_norm, dg_gate) = backend::mul_silu_bwd(&o_norm, &t.g_gate, &dgated);
        let do_sum = backend::rmsnorm_backward(&t.o_sum, &b.norm_o, &do_norm, &mut g.norm_o, rows, b.dim, 1e-6);

        let dq_slow = backend::linear_backward(&do_sum, &t.q, &b.w_slow, &mut g.w_slow, rows, b.dim, b.dim);
        let (dq_fast, dk, dv, dalpha, dbeta) = backend::delta_fwp_bwd(
            &t.q, &t.k, &t.v, &t.alpha, &t.beta, &do_sum, &t.s_ckpt, t.batch, t.seq_len, b.n_heads,
        );
        let dq = backend::axpy(&dq_fast, &dq_slow, 1.0);

        let da_log = backend::sigmoid_bias_bwd(&t.alpha, &dalpha, &mut g.b_a, rows, b.n_heads);
        let dh_a = backend::linear_backward(&da_log, &t.h, &b.w_a, &mut g.w_a, rows, b.dim, b.n_heads);

        let db_log = backend::sigmoid_bias_bwd(&t.beta, &dbeta, &mut g.b_b, rows, b.n_heads);
        let dh_b = backend::linear_backward(&db_log, &t.h, &b.w_b, &mut g.w_b, rows, b.dim, b.n_heads);

        let dq_raw = backend::rmsnorm_backward(&t.q_raw, &b.q_norm, &dq, &mut g.q_norm, rows * b.n_heads, 64, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&t.k_raw, &b.k_norm, &dk, &mut g.k_norm, rows * b.n_heads, 64, 1e-6);
        let dqkvg = backend::qkvg_merge(&dq_raw, &dk_raw, &dv, &dg_gate, rows, b.dim);
        let mut dh = backend::linear_backward(&dqkvg, &t.h, &b.w_qkvg, &mut g.w_qkvg, rows, b.dim, 4 * b.dim);
        dh = backend::axpy(&dh, &dh_a, 1.0);
        dh = backend::axpy(&dh, &dh_b, 1.0);

        let dh_norm = backend::canon4_bwd_batched(&t.h_norm, &b.canon_w, &dh, &mut g.canon_w, t.batch, t.seq_len, b.dim);
        let dx_in = backend::rmsnorm_backward(&t.x, &b.norm_in, &dh_norm, &mut g.norm_in, rows, b.dim, 1e-6);
        backend::axpy(dout, &dx_in, 1.0)
    }

    pub fn forward_backward_batched_accum(&mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32) -> f32 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let vh = self.cfg.adaptive_head;

        let mut in_head_pos = Vec::new();
        let mut in_head_idx = Vec::new();
        let mut in_tail_pos = Vec::new();
        let mut in_tail_idx = Vec::new();
        let mut in_tail_emb: Option<Buf> = None;

        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(rows * d);
            in_head_pos.reserve(rows);
            in_head_idx.reserve(rows);
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh {
                    in_head_pos.push(pos as i32);
                    in_head_idx.push(r as i32);
                } else {
                    in_tail_pos.push(pos as i32);
                    in_tail_idx.push((r - vh) as i32);
                }
            }
            if !in_head_idx.is_empty() {
                let h_emb = backend::gather_rows(&self.tok_emb, &in_head_idx, d);
                backend::scatter_rows(&h_emb, &in_head_pos, &mut out, d);
            }
            if !in_tail_idx.is_empty() {
                let t_emb = backend::gather_rows(&self.w_tail, &in_tail_idx, rt);
                let t_proj = backend::linear(&t_emb, &self.p_tail, in_tail_idx.len(), rt, d);
                backend::scatter_rows(&t_proj, &in_tail_pos, &mut out, d);
                in_tail_emb = Some(t_emb);
            }
            out
        };

        let mut tapes = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            match blk {
                HybridLayer::Fwp(f) => {
                    let (xn, t) = Self::forward_block(f, &x, batch, seq_len);
                    x = xn;
                    tapes.push(HybridTape::Fwp(t));
                }
                HybridLayer::Attn(a) => {
                    let (xn, t, _) = block_forward_train_ex(a, &x, batch, seq_len, None);
                    x = xn;
                    tapes.push(HybridTape::Attn(t));
                }
            }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);

        let (loss, dh_f) = if vh == 0 {
            backend::lm_head_cross_entropy_backward_accum(&h_f, &self.tok_emb, targets, &mut self.g_emb, rows, d, v, loss_scale)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = v - vh;
            let mut head_tgts = Vec::with_capacity(rows);
            let mut tail_pos = Vec::new();
            let mut tail_tgts = Vec::new();
            for (pos, &tgt) in targets.iter().enumerate() {
                let r = self.tok_to_rank[tgt];
                if r < vh {
                    head_tgts.push(r);
                } else {
                    head_tgts.push(vh);
                    tail_pos.push(pos as i32);
                    tail_tgts.push(r - vh);
                }
            }
            let (mut total_loss, mut dh) = backend::lm_head_cross_entropy_backward_accum(
                &h_f, &self.tok_emb, &head_tgts, &mut self.g_emb, rows, d, vh + 1, loss_scale,
            );
            let n_tail = tail_pos.len();
            if n_tail > 0 {
                let tail_frac = (n_tail as f32) / (rows as f32);
                let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
                let (t_loss, dz_tail) = backend::lm_head_cross_entropy_backward_weighted(
                    &z_tail, &self.w_tail, &tail_tgts, &mut self.g_w_tail,
                    n_tail, rt, vt, loss_scale * tail_frac, tail_frac,
                );
                total_loss += t_loss;
                let dh_tail = backend::linear(&dz_tail, &self.p_tail, n_tail, rt, d);
                let _ = backend::linear_backward(&h_tail, &dz_tail, &self.p_tail, &mut self.g_p_tail, n_tail, rt, d);
                backend::scatter_add_rows(&dh_tail, &tail_pos, &mut dh, d);
            }
            (total_loss, dh)
        };

        let mut dx = backend::rmsnorm_backward(&x, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        for i in (0..self.blocks.len()).rev() {
            dx = match (&self.blocks[i], &tapes[i], &mut self.g_blocks[i]) {
                (HybridLayer::Fwp(f), HybridTape::Fwp(t), HybridGrads::Fwp(g)) => Self::backward_block(f, t, &dx, g),
                (HybridLayer::Attn(a), HybridTape::Attn(t), HybridGrads::Attn(g)) => block_backward_ex(a, t, &dx, g, None, None, None),
                _ => unreachable!(),
            };
        }

        if vh == 0 {
            backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        } else {
            let rt = self.cfg.tail_rank.max(64);
            if !in_head_pos.is_empty() {
                let dx_h = backend::gather_rows(&dx, &in_head_pos, d);
                backend::scatter_add_rows(&dx_h, &in_head_idx, &mut self.g_emb, d);
            }
            if let Some(ref t_emb) = in_tail_emb {
                let dx_t = backend::gather_rows(&dx, &in_tail_pos, d);
                let d_t_emb = backend::linear_backward(&dx_t, t_emb, &self.p_tail, &mut self.g_p_tail, in_tail_pos.len(), rt, d);
                backend::scatter_add_rows(&d_t_emb, &in_tail_idx, &mut self.g_w_tail, rt);
            }
        }
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let mut refs: Vec<&Buf> = vec![&self.g_emb, &self.g_norm_f];
        if self.cfg.adaptive_head > 0 {
            refs.push(&self.g_w_tail);
            refs.push(&self.g_p_tail);
        }
        for g in &self.g_blocks {
            match g {
                HybridGrads::Fwp(g) => {
                    refs.push(&g.norm_in); refs.push(&g.canon_w); refs.push(&g.w_qkvg);
                    refs.push(&g.w_a); refs.push(&g.b_a); refs.push(&g.w_b); refs.push(&g.b_b);
                    refs.push(&g.q_norm); refs.push(&g.k_norm); refs.push(&g.w_slow); refs.push(&g.norm_o); refs.push(&g.w_out);
                }
                HybridGrads::Attn(g) => {
                    refs.push(&g.norm1); refs.push(&g.canon1_w); refs.push(&g.qkv_w); refs.push(&g.q_norm); refs.push(&g.k_norm);
                    refs.push(&g.out_proj_w); refs.push(&g.norm2); refs.push(&g.canon2_w); refs.push(&g.w12); refs.push(&g.w3);
                }
            }
        }
        let gnorm = if max_grad_norm > 0.0 { backend::global_grad_norm(&refs, grad_scale) } else { 0.0 };
        let eff = if max_grad_norm > 0.0 && gnorm > max_grad_norm { grad_scale * (max_grad_norm / (gnorm + 1e-6)) } else { grad_scale };
        self.step_count += 1;
        let s = self.step_count;
        self.opt_emb.step(&mut self.tok_emb, &self.g_emb, lr, wd, s, eff);
        if self.cfg.adaptive_head > 0 {
            self.opt_w_tail.step(&mut self.w_tail, &self.g_w_tail, lr, wd, s, eff);
            self.opt_p_tail.step(&mut self.p_tail, &self.g_p_tail, lr, wd, s, eff);
        }
        self.opt_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        for ((o, b), g) in self.opt_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
            match (o, b, g) {
                (HybridOpt::Fwp(o), HybridLayer::Fwp(b), HybridGrads::Fwp(g)) => o.step(b, g, lr, wd, s, eff),
                (HybridOpt::Attn(o), HybridLayer::Attn(b), HybridGrads::Attn(g)) => o.step(b, g, lr, wd, s, eff),
                _ => unreachable!(),
            }
        }
        gnorm
    }

    pub fn eval_loss(&self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(l * d);
            let mut hp = Vec::new(); let mut hi = Vec::new();
            let mut tp = Vec::new(); let mut ti = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh { hp.push(pos as i32); hi.push(r as i32); }
                else { tp.push(pos as i32); ti.push((r - vh) as i32); }
            }
            if !hi.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &hi, d);
                backend::scatter_rows(&he, &hp, &mut out, d);
            }
            if !ti.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &ti, rt);
                let tproj = backend::linear(&te, &self.p_tail, ti.len(), rt, d);
                backend::scatter_rows(&tproj, &tp, &mut out, d);
            }
            out
        };
        for blk in &self.blocks {
            match blk {
                HybridLayer::Fwp(f) => {
                    let (xn, _) = Self::forward_block(f, &x, 1, l);
                    x = xn;
                }
                HybridLayer::Attn(a) => {
                    x = a.forward(&x, l, None);
                }
            }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        if vh == 0 {
            let logits = backend::linear(&h_f, &self.tok_emb, l, d, self.cfg.vocab_size);
            return backend::cross_entropy(&logits, targets, l, self.cfg.vocab_size).0;
        }
        let rt = self.cfg.tail_rank.max(64);
        let vt = self.cfg.vocab_size - vh;
        let mut head_tgts = Vec::with_capacity(l);
        let mut tail_pos = Vec::new();
        let mut tail_tgts = Vec::new();
        for (pos, &tgt) in targets.iter().enumerate() {
            let r = self.tok_to_rank[tgt];
            if r < vh { head_tgts.push(r); }
            else { head_tgts.push(vh); tail_pos.push(pos as i32); tail_tgts.push(r - vh); }
        }
        let head_logits = backend::linear(&h_f, &self.tok_emb, l, d, vh + 1);
        let mut total_loss = backend::cross_entropy(&head_logits, &head_tgts, l, vh + 1).0;
        if !tail_pos.is_empty() {
            let n_tail = tail_pos.len();
            let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
            let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
            let tail_logits = backend::linear(&z_tail, &self.w_tail, n_tail, rt, vt);
            let tail_ce = backend::cross_entropy(&tail_logits, &tail_tgts, n_tail, vt).0;
            total_loss += tail_ce * (n_tail as f32 / l as f32);
        }
        total_loss
    }

    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut out = Vec::new();
        out.push(&self.tok_emb); out.push(&self.w_tail); out.push(&self.p_tail); out.push(&self.norm_f);
        for b in &self.blocks {
            match b {
                HybridLayer::Fwp(b) => {
                    out.push(&b.norm_in); out.push(&b.canon_w); out.push(&b.w_qkvg);
                    out.push(&b.w_a); out.push(&b.b_a); out.push(&b.w_b); out.push(&b.b_b);
                    out.push(&b.q_norm); out.push(&b.k_norm); out.push(&b.w_slow); out.push(&b.norm_o); out.push(&b.w_out);
                }
                HybridLayer::Attn(b) => {
                    out.push(&b.norm1); out.push(&b.canon1_w); out.push(&b.qkv_w); out.push(&b.q_norm); out.push(&b.k_norm);
                    out.push(&b.out_proj_w); out.push(&b.norm2); out.push(&b.canon2_w); out.push(&b.w12); out.push(&b.w3);
                }
            }
        }
        self.opt_emb.push_refs(&mut out);
        self.opt_w_tail.push_refs(&mut out);
        self.opt_p_tail.push_refs(&mut out);
        self.opt_norm_f.push_refs(&mut out);
        for o in &self.opt_blocks {
            match o {
                HybridOpt::Fwp(o) => {
                    o.norm_in.push_refs(&mut out); o.canon_w.push_refs(&mut out); o.w_qkvg.push_refs(&mut out);
                    o.w_a.push_refs(&mut out); o.b_a.push_refs(&mut out); o.w_b.push_refs(&mut out); o.b_b.push_refs(&mut out);
                    o.q_norm.push_refs(&mut out); o.k_norm.push_refs(&mut out); o.w_slow.push_refs(&mut out);
                    o.norm_o.push_refs(&mut out); o.w_out.push_refs(&mut out);
                }
                HybridOpt::Attn(o) => {
                    out.push(&o.m.norm1); out.push(&o.m.canon1_w); out.push(&o.m.qkv_w); out.push(&o.m.q_norm); out.push(&o.m.k_norm);
                    out.push(&o.m.out_proj_w); out.push(&o.m.norm2); out.push(&o.m.canon2_w); out.push(&o.m.w12); out.push(&o.m.w3);
                    out.push(&o.v.norm1); out.push(&o.v.canon1_w); out.push(&o.v.qkv_w); out.push(&o.v.q_norm); out.push(&o.v.k_norm);
                    out.push(&o.v.out_proj_w); out.push(&o.v.norm2); out.push(&o.v.canon2_w); out.push(&o.v.w12); out.push(&o.v.w3);
                }
            }
        }
        out
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut out = Vec::new();
        out.push(&mut self.tok_emb); out.push(&mut self.w_tail); out.push(&mut self.p_tail); out.push(&mut self.norm_f);
        for b in &mut self.blocks {
            match b {
                HybridLayer::Fwp(b) => {
                    out.push(&mut b.norm_in); out.push(&mut b.canon_w); out.push(&mut b.w_qkvg);
                    out.push(&mut b.w_a); out.push(&mut b.b_a); out.push(&mut b.w_b); out.push(&mut b.b_b);
                    out.push(&mut b.q_norm); out.push(&mut b.k_norm); out.push(&mut b.w_slow); out.push(&mut b.norm_o); out.push(&mut b.w_out);
                }
                HybridLayer::Attn(b) => {
                    out.push(&mut b.norm1); out.push(&mut b.canon1_w); out.push(&mut b.qkv_w); out.push(&mut b.q_norm); out.push(&mut b.k_norm);
                    out.push(&mut b.out_proj_w); out.push(&mut b.norm2); out.push(&mut b.canon2_w); out.push(&mut b.w12); out.push(&mut b.w3);
                }
            }
        }
        self.opt_emb.push_mut(&mut out);
        self.opt_w_tail.push_mut(&mut out);
        self.opt_p_tail.push_mut(&mut out);
        self.opt_norm_f.push_mut(&mut out);
        for o in &mut self.opt_blocks {
            match o {
                HybridOpt::Fwp(o) => {
                    o.norm_in.push_mut(&mut out); o.canon_w.push_mut(&mut out); o.w_qkvg.push_mut(&mut out);
                    o.w_a.push_mut(&mut out); o.b_a.push_mut(&mut out); o.w_b.push_mut(&mut out); o.b_b.push_mut(&mut out);
                    o.q_norm.push_mut(&mut out); o.k_norm.push_mut(&mut out); o.w_slow.push_mut(&mut out);
                    o.norm_o.push_mut(&mut out); o.w_out.push_mut(&mut out);
                }
                HybridOpt::Attn(o) => {
                    out.push(&mut o.m.norm1); out.push(&mut o.m.canon1_w); out.push(&mut o.m.qkv_w); out.push(&mut o.m.q_norm); out.push(&mut o.m.k_norm);
                    out.push(&mut o.m.out_proj_w); out.push(&mut o.m.norm2); out.push(&mut o.m.canon2_w); out.push(&mut o.m.w12); out.push(&mut o.m.w3);
                    out.push(&mut o.v.norm1); out.push(&mut o.v.canon1_w); out.push(&mut o.v.qkv_w); out.push(&mut o.v.q_norm); out.push(&mut o.v.k_norm);
                    out.push(&mut o.v.out_proj_w); out.push(&mut o.v.norm2); out.push(&mut o.v.canon2_w); out.push(&mut o.v.w12); out.push(&mut o.v.w3);
                }
            }
        }
        out
    }
}

// =============================================================================
// 2. Gated-DSCA: 100% Full-Res ReLU^2 FFN + Dual-Scale SWA + Compressed-Block Landmark + Post-SDPA Gate
// =============================================================================

struct DscaBlock {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    hidden: usize,
    swa_window: usize,
    blk_sz: usize,
    use_lifting_pool: bool,
    norm1: Buf,
    qkv_w: Buf,
    q_norm: Buf,
    k_norm: Buf,
    v_res_alpha: Buf,
    lift_w: Buf,     // [n_heads * head_dim] (init 0 -> exact mean at step 0!)
    lift_pos: Buf,   // [blk_sz] (init 0)
    lift_gamma: Buf, // [n_heads * head_dim] (init 0)
    gate_loc_w: Buf, // [n_heads, dim]
    gate_glb_w: Buf, // [n_heads, dim]
    out_proj_w: Buf,
    norm2: Buf,
    w1: Buf,         // [hidden, dim] ReLU^2
    w2: Buf,         // [dim, hidden]
}

impl DscaBlock {
    fn new(dim: usize, n_heads: usize, swa_window: usize, blk_sz: usize, use_lifting_pool: bool, rng: &mut Rng) -> Self {
        let head_dim = dim / n_heads;
        let hidden = (((dim as f32 * 4.0) as usize) / 64 * 64).max(64);
        Self {
            dim, n_heads, head_dim, hidden, swa_window, blk_sz, use_lifting_pool,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, 0.02),
            q_norm: Buf::from_slice(&vec![1.0; head_dim]),
            k_norm: Buf::from_slice(&vec![1.0; head_dim]),
            v_res_alpha: Buf::from_slice(&vec![0.25; dim]),
            lift_w: Buf::zeros(n_heads * head_dim),
            lift_pos: Buf::zeros(blk_sz),
            lift_gamma: Buf::zeros(n_heads * head_dim),
            gate_loc_w: rng.normal_buf(n_heads * dim, 0.02),
            gate_glb_w: rng.normal_buf(n_heads * dim, 0.02),
            out_proj_w: rng.normal_buf(dim * dim, 0.02),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(hidden * dim, 0.02),
            w2: rng.normal_buf(dim * hidden, 0.02),
        }
    }
    fn num_params(&self) -> usize {
        let mut p = self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.v_res_alpha.len() + self.gate_loc_w.len() + self.gate_glb_w.len()
            + self.out_proj_w.len() + self.norm2.len() + self.w1.len() + self.w2.len();
        if self.use_lifting_pool {
            p += self.lift_w.len() + self.lift_pos.len() + self.lift_gamma.len();
        }
        p
    }
}

struct DscaGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    lift_w: Buf, lift_pos: Buf, lift_gamma: Buf,
    gate_loc_w: Buf, gate_glb_w: Buf, out_proj_w: Buf,
    norm2: Buf, w1: Buf, w2: Buf,
}

impl DscaGrads {
    fn zeros_like(b: &DscaBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
            lift_w: Buf::zeros(b.lift_w.len()), lift_pos: Buf::zeros(b.lift_pos.len()),
            lift_gamma: Buf::zeros(b.lift_gamma.len()),
            gate_loc_w: Buf::zeros(b.gate_loc_w.len()), gate_glb_w: Buf::zeros(b.gate_glb_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()), norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.v_res_alpha.zero_fill(); self.lift_w.zero_fill(); self.lift_pos.zero_fill(); self.lift_gamma.zero_fill();
        self.gate_loc_w.zero_fill(); self.gate_glb_w.zero_fill(); self.out_proj_w.zero_fill();
        self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
    }
}

struct DscaOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, v_res_alpha: Opt1D,
    lift_w: Opt1D, lift_pos: Opt1D, lift_gamma: Opt1D,
    gate_loc_w: Opt1D, gate_glb_w: Opt1D, out_proj_w: Opt2D,
    norm2: Opt1D, w1: Opt2D, w2: Opt2D,
}

impl DscaOpt {
    fn new(b: &DscaBlock, nm: bool) -> Self {
        Self {
            norm1: Opt1D::new(b.norm1.len()), qkv_w: Opt2D::new(3 * b.dim, b.dim, nm),
            q_norm: Opt1D::new(b.q_norm.len()), k_norm: Opt1D::new(b.k_norm.len()),
            v_res_alpha: Opt1D::new(b.v_res_alpha.len()),
            lift_w: Opt1D::new(b.lift_w.len()), lift_pos: Opt1D::new(b.lift_pos.len()),
            lift_gamma: Opt1D::new(b.lift_gamma.len()),
            gate_loc_w: Opt1D::new(b.gate_loc_w.len()), gate_glb_w: Opt1D::new(b.gate_glb_w.len()),
            out_proj_w: Opt2D::new(b.dim, b.dim, nm), norm2: Opt1D::new(b.norm2.len()),
            w1: Opt2D::new(b.hidden, b.dim, nm), w2: Opt2D::new(b.dim, b.hidden, nm),
        }
    }
    fn step(&mut self, b: &mut DscaBlock, g: &DscaGrads, lr: f32, wd: f32, s: usize, gs: f32) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, gs);
        self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, gs);
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, gs);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, gs);
        self.v_res_alpha.step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, gs);
        if b.use_lifting_pool {
            self.lift_w.step(&mut b.lift_w, &g.lift_w, lr, 0.0, s, gs);
            self.lift_pos.step(&mut b.lift_pos, &g.lift_pos, lr, 0.0, s, gs);
            self.lift_gamma.step(&mut b.lift_gamma, &g.lift_gamma, lr, 0.0, s, gs);
        }
        self.gate_loc_w.step(&mut b.gate_loc_w, &g.gate_loc_w, lr, wd, s, gs);
        self.gate_glb_w.step(&mut b.gate_glb_w, &g.gate_glb_w, lr, wd, s, gs);
        self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, gs);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, gs);
        self.w1.step(&mut b.w1, &g.w1, lr, wd, s, gs);
        self.w2.step(&mut b.w2, &g.w2, lr, wd, s, gs);
    }
}

struct DscaTape {
    x: Buf, h1: Buf, q_raw: Buf, k_raw: Buf, v_raw: Buf, v_eff: Buf, q_rot: Buf, k_rot: Buf,
    o_swa: Buf, lse_swa: Buf,
    kb: Buf, vb: Buf, pi_lift: Option<Buf>, o_lm: Buf, lse_lm: Buf,
    gloc: Buf, gglb: Buf, attn_out: Buf,
    x1: Buf, h2: Buf, pre: Buf,
    batch: usize, seq_len: usize,
}

pub struct GatedDscaTrainer {
    pub cfg: ModelConfig,
    pub tok_emb: Buf,
    pub w_tail: Buf,
    pub p_tail: Buf,
    pub tok_to_rank: Vec<usize>,
    blocks: Vec<DscaBlock>,
    norm_f: Buf,
    g_emb: Buf,
    g_w_tail: Buf,
    g_p_tail: Buf,
    g_blocks: Vec<DscaGrads>,
    g_norm_f: Buf,
    opt_emb: Opt1D,
    opt_w_tail: Opt1D,
    opt_p_tail: Opt1D,
    opt_blocks: Vec<DscaOpt>,
    opt_norm_f: Opt1D,
    pub step_count: usize,
}

impl GatedDscaTrainer {
    pub fn new(cfg: ModelConfig, seed: u64, tok_to_rank: Vec<usize>, use_lifting_pool: bool) -> Self {
        let mut rng = Rng::new(seed);
        let (tok_emb, w_tail, p_tail) = if cfg.adaptive_head > 0 {
            let vh = cfg.adaptive_head;
            let vt = cfg.vocab_size - vh;
            let rt = cfg.tail_rank.max(64);
            (
                rng.normal_buf((vh + 1) * cfg.dim, 0.02),
                rng.normal_buf(vt * rt, 0.02),
                rng.normal_buf(cfg.dim * rt, 0.02),
            )
        } else {
            (
                rng.normal_buf(cfg.vocab_size * cfg.dim, 0.02),
                Buf::zeros(1),
                Buf::zeros(1),
            )
        };
        let swa_w = cfg.swa_window.unwrap_or(256);
        let blk_sz = if swa_w >= 256 { 32 } else { 16 };
        let blocks: Vec<DscaBlock> = (0..cfg.n_layers)
            .map(|_| DscaBlock::new(cfg.dim, cfg.n_heads, swa_w, blk_sz, use_lifting_pool, &mut rng))
            .collect();
        let norm_f = Buf::from_slice(&vec![1.0; cfg.dim]);
        let g_emb = Buf::zeros(tok_emb.len());
        let g_w_tail = Buf::zeros(w_tail.len());
        let g_p_tail = Buf::zeros(p_tail.len());
        let g_blocks = blocks.iter().map(DscaGrads::zeros_like).collect();
        let g_norm_f = Buf::zeros(norm_f.len());
        let opt_emb = Opt1D::new(tok_emb.len());
        let opt_w_tail = Opt1D::new(w_tail.len());
        let opt_p_tail = Opt1D::new(p_tail.len());
        let opt_blocks = blocks.iter().map(|b| DscaOpt::new(b, cfg.use_normuon)).collect();
        let opt_norm_f = Opt1D::new(norm_f.len());
        Self {
            cfg, tok_emb, w_tail, p_tail, tok_to_rank, blocks, norm_f,
            g_emb, g_w_tail, g_p_tail, g_blocks, g_norm_f,
            opt_emb, opt_w_tail, opt_p_tail, opt_blocks, opt_norm_f, step_count: 0,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut p = self.tok_emb.len() + self.norm_f.len() + self.blocks.iter().map(|b| b.num_params()).sum::<usize>();
        if self.cfg.adaptive_head > 0 {
            p += self.w_tail.len() + self.p_tail.len();
        }
        p
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        self.g_w_tail.zero_fill();
        self.g_p_tail.zero_fill();
        for g in &mut self.g_blocks { g.zero_fill(); }
        self.g_norm_f.zero_fill();
    }

    fn forward_block(b: &DscaBlock, x: &Buf, batch: usize, seq_len: usize, v_first: Option<&Buf>) -> (Buf, DscaTape, Buf) {
        let rows = batch * seq_len;
        let h1 = backend::rmsnorm(x, &b.norm1, rows, b.dim, 1e-6);
        let qkv = backend::linear(&h1, &b.qkv_w, rows, b.dim, 3 * b.dim);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, b.dim);
        let mut v_raw_ret = Buf::uninit(v_raw.len());
        v_raw_ret.copy_range_from(0, &v_raw, 0, v_raw.len());

        let v_eff = if let Some(v1) = v_first {
            let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, rows, b.dim);
            backend::axpy(&v_raw, &diff, 1.0)
        } else {
            let mut vc = Buf::uninit(v_raw.len());
            vc.copy_range_from(0, &v_raw, 0, v_raw.len());
            vc
        };

        let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let mut k_rot = backend::rmsnorm(&k_raw, &b.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        backend::rope_inplace_batched(&mut q_rot, batch, seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_inplace_batched(&mut k_rot, batch, seq_len, b.n_heads, b.head_dim, 0, 10000.0);

        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, Some(b.swa_window));
        let (kb, vb, pi_lift, o_lm, lse_lm) = if b.use_lifting_pool {
            let (kb, vb, pi, o, lse) = backend::lifting_landmark_attn_fwd(
                &q_rot, &k_rot, &v_eff, &b.lift_w, &b.lift_pos, &b.lift_gamma,
                batch, seq_len, b.n_heads, b.head_dim, b.blk_sz,
            );
            (kb, vb, Some(pi), o, lse)
        } else {
            let (kb, vb, o, lse) = backend::landmark_attn_fwd(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, b.blk_sz);
            (kb, vb, None, o, lse)
        };

        let gloc = backend::linear(&h1, &b.gate_loc_w, rows, b.dim, b.n_heads);
        let gglb = backend::linear(&h1, &b.gate_glb_w, rows, b.dim, b.n_heads);
        let g_swa = backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
        let g_lm = backend::head_gate_fwd(&o_lm, &gglb, rows, b.n_heads, b.head_dim);
        let attn_out = backend::axpy(&g_swa, &g_lm, 1.0);

        let proj = backend::linear(&attn_out, &b.out_proj_w, rows, b.dim, b.dim);
        let x1 = backend::axpy(x, &proj, 1.0);

        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, b.dim, 1e-6);
        let pre = backend::linear(&h2, &b.w1, rows, b.dim, b.hidden);
        let act = backend::relu2(&pre);
        let mlp = backend::linear(&act, &b.w2, rows, b.hidden, b.dim);
        let out = backend::axpy(&x1, &mlp, 1.0);

        let mut xc = Buf::uninit(x.len());
        xc.copy_range_from(0, x, 0, x.len());
        let tape = DscaTape {
            x: xc, h1, q_raw, k_raw, v_raw, v_eff, q_rot, k_rot, o_swa, lse_swa, kb, vb, pi_lift, o_lm, lse_lm,
            gloc, gglb, attn_out, x1, h2, pre, batch, seq_len,
        };
        (out, tape, v_raw_ret)
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_block(
        b: &DscaBlock, t: &DscaTape, dout: &Buf, g: &mut DscaGrads,
        v_first: Option<&Buf>, dv_first_acc: Option<&mut Buf>, dv_extra_in: Option<&Buf>,
    ) -> Buf {
        let rows = t.batch * t.seq_len;
        let act = backend::relu2(&t.pre);
        let dact = backend::linear_backward(dout, &act, &b.w2, &mut g.w2, rows, b.hidden, b.dim);
        let dpre = backend::relu2_backward(&t.pre, &dact);
        let dh2 = backend::linear_backward(&dpre, &t.h2, &b.w1, &mut g.w1, rows, b.dim, b.hidden);
        let dx1_m = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, b.dim, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_m, 1.0);

        let d_attn = backend::linear_backward(&dx1, &t.attn_out, &b.out_proj_w, &mut g.out_proj_w, rows, b.dim, b.dim);
        let (do_swa, dgloc) = backend::head_gate_bwd(&t.o_swa, &t.gloc, &d_attn, rows, b.n_heads, b.head_dim);
        let (do_lm, dgglb) = backend::head_gate_bwd(&t.o_lm, &t.gglb, &d_attn, rows, b.n_heads, b.head_dim);
        let dh1_loc = backend::linear_backward(&dgloc, &t.h1, &b.gate_loc_w, &mut g.gate_loc_w, rows, b.dim, b.n_heads);
        let dh1_glb = backend::linear_backward(&dgglb, &t.h1, &b.gate_glb_w, &mut g.gate_glb_w, rows, b.dim, b.n_heads);

        let (dq_swa, mut dk_rot, mut dv_eff) = backend::online_sdpa_backward_batched(
            &t.q_rot, &t.k_rot, &t.v_eff, &t.o_swa, &do_swa, &t.lse_swa,
            t.batch, t.seq_len, b.n_heads, b.head_dim, Some(b.swa_window),
        );
        let dq_lm = if let Some(ref pi) = t.pi_lift {
            backend::lifting_landmark_attn_bwd(
                &t.q_rot, &t.k_rot, &t.v_eff, &t.kb, &t.vb, pi, &b.lift_w, &b.lift_gamma,
                &t.o_lm, &do_lm, &t.lse_lm, &mut dk_rot, &mut dv_eff,
                &mut g.lift_w, &mut g.lift_pos, &mut g.lift_gamma,
                t.batch, t.seq_len, b.n_heads, b.head_dim, b.blk_sz,
            )
        } else {
            backend::landmark_attn_bwd(
                &t.q_rot, &t.kb, &t.vb, &t.o_lm, &do_lm, &t.lse_lm,
                &mut dk_rot, &mut dv_eff, t.batch, t.seq_len, b.n_heads, b.head_dim, b.blk_sz,
            )
        };
        let mut dq_rot = backend::axpy(&dq_swa, &dq_lm, 1.0);
        backend::rope_backward_inplace_batched(&mut dq_rot, t.batch, t.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_backward_inplace_batched(&mut dk_rot, t.batch, t.seq_len, b.n_heads, b.head_dim, 0, 10000.0);

        let mut dv_raw = if let (Some(v1), Some(dv1_acc)) = (v_first, dv_first_acc) {
            let dv_diff = backend::scaled_diff_backward(v1, &t.v_raw, &b.v_res_alpha, &dv_eff, &mut g.v_res_alpha, rows, b.dim);
            *dv1_acc = backend::axpy(dv1_acc, &dv_diff, 1.0);
            backend::axpy(&dv_eff, &dv_diff, -1.0)
        } else {
            dv_eff
        };
        if let Some(dve) = dv_extra_in {
            dv_raw = backend::axpy(&dv_raw, dve, 1.0);
        }

        let dq_raw = backend::rmsnorm_backward(&t.q_raw, &b.q_norm, &dq_rot, &mut g.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&t.k_raw, &b.k_norm, &dk_rot, &mut g.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, b.dim);
        let mut dh1 = backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, b.dim, 3 * b.dim);
        dh1 = backend::axpy(&dh1, &dh1_loc, 1.0);
        dh1 = backend::axpy(&dh1, &dh1_glb, 1.0);
        let dx_a = backend::rmsnorm_backward(&t.x, &b.norm1, &dh1, &mut g.norm1, rows, b.dim, 1e-6);
        backend::axpy(&dx1, &dx_a, 1.0)
    }

    pub fn forward_backward_batched_accum(&mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32) -> f32 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let vh = self.cfg.adaptive_head;

        let mut in_head_pos = Vec::new();
        let mut in_head_idx = Vec::new();
        let mut in_tail_pos = Vec::new();
        let mut in_tail_idx = Vec::new();
        let mut in_tail_emb: Option<Buf> = None;

        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(rows * d);
            in_head_pos.reserve(rows);
            in_head_idx.reserve(rows);
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh { in_head_pos.push(pos as i32); in_head_idx.push(r as i32); }
                else { in_tail_pos.push(pos as i32); in_tail_idx.push((r - vh) as i32); }
            }
            if !in_head_idx.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &in_head_idx, d);
                backend::scatter_rows(&he, &in_head_pos, &mut out, d);
            }
            if !in_tail_idx.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &in_tail_idx, rt);
                let tproj = backend::linear(&te, &self.p_tail, in_tail_idx.len(), rt, d);
                backend::scatter_rows(&tproj, &in_tail_pos, &mut out, d);
                in_tail_emb = Some(te);
            }
            out
        };

        let mut tapes = Vec::with_capacity(self.blocks.len());
        let mut v_first: Option<Buf> = None;
        for (idx, blk) in self.blocks.iter().enumerate() {
            let vf_ref = if idx > 0 { v_first.as_ref() } else { None };
            let (xn, t, vr) = Self::forward_block(blk, &x, batch, seq_len, vf_ref);
            x = xn;
            tapes.push(t);
            if idx == 0 { v_first = Some(vr); }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);

        let (loss, dh_f) = if vh == 0 {
            backend::lm_head_cross_entropy_backward_accum(&h_f, &self.tok_emb, targets, &mut self.g_emb, rows, d, v, loss_scale)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = v - vh;
            let mut head_tgts = Vec::with_capacity(rows);
            let mut tail_pos = Vec::new();
            let mut tail_tgts = Vec::new();
            for (pos, &tgt) in targets.iter().enumerate() {
                let r = self.tok_to_rank[tgt];
                if r < vh { head_tgts.push(r); }
                else { head_tgts.push(vh); tail_pos.push(pos as i32); tail_tgts.push(r - vh); }
            }
            let (mut total_loss, mut dh) = backend::lm_head_cross_entropy_backward_accum(
                &h_f, &self.tok_emb, &head_tgts, &mut self.g_emb, rows, d, vh + 1, loss_scale,
            );
            let n_tail = tail_pos.len();
            if n_tail > 0 {
                let tail_frac = (n_tail as f32) / (rows as f32);
                let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
                let (t_loss, dz_tail) = backend::lm_head_cross_entropy_backward_weighted(
                    &z_tail, &self.w_tail, &tail_tgts, &mut self.g_w_tail,
                    n_tail, rt, vt, loss_scale * tail_frac, tail_frac,
                );
                total_loss += t_loss;
                let dh_tail = backend::linear(&dz_tail, &self.p_tail, n_tail, rt, d);
                let _ = backend::linear_backward(&h_tail, &dz_tail, &self.p_tail, &mut self.g_p_tail, n_tail, rt, d);
                backend::scatter_add_rows(&dh_tail, &tail_pos, &mut dh, d);
            }
            (total_loss, dh)
        };

        let mut dx = backend::rmsnorm_backward(&x, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        let mut dv_first_acc = if v_first.is_some() { Some(Buf::zeros(rows * d)) } else { None };
        for i in (0..self.blocks.len()).rev() {
            dx = if i > 0 {
                Self::backward_block(&self.blocks[i], &tapes[i], &dx, &mut self.g_blocks[i], v_first.as_ref(), dv_first_acc.as_mut(), None)
            } else {
                Self::backward_block(&self.blocks[i], &tapes[i], &dx, &mut self.g_blocks[i], None, None, dv_first_acc.as_ref())
            };
        }

        if vh == 0 {
            backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        } else {
            let rt = self.cfg.tail_rank.max(64);
            if !in_head_pos.is_empty() {
                let dx_h = backend::gather_rows(&dx, &in_head_pos, d);
                backend::scatter_add_rows(&dx_h, &in_head_idx, &mut self.g_emb, d);
            }
            if let Some(ref t_emb) = in_tail_emb {
                let dx_t = backend::gather_rows(&dx, &in_tail_pos, d);
                let d_t_emb = backend::linear_backward(&dx_t, t_emb, &self.p_tail, &mut self.g_p_tail, in_tail_pos.len(), rt, d);
                backend::scatter_add_rows(&d_t_emb, &in_tail_idx, &mut self.g_w_tail, rt);
            }
        }
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let mut refs: Vec<&Buf> = vec![&self.g_emb, &self.g_norm_f];
        if self.cfg.adaptive_head > 0 {
            refs.push(&self.g_w_tail);
            refs.push(&self.g_p_tail);
        }
        for g in &self.g_blocks {
            refs.push(&g.norm1); refs.push(&g.qkv_w); refs.push(&g.q_norm); refs.push(&g.k_norm);
            refs.push(&g.v_res_alpha); refs.push(&g.lift_w); refs.push(&g.lift_pos); refs.push(&g.lift_gamma);
            refs.push(&g.gate_loc_w); refs.push(&g.gate_glb_w); refs.push(&g.out_proj_w);
            refs.push(&g.norm2); refs.push(&g.w1); refs.push(&g.w2);
        }
        let gnorm = if max_grad_norm > 0.0 { backend::global_grad_norm(&refs, grad_scale) } else { 0.0 };
        let eff = if max_grad_norm > 0.0 && gnorm > max_grad_norm { grad_scale * (max_grad_norm / (gnorm + 1e-6)) } else { grad_scale };
        self.step_count += 1;
        let s = self.step_count;
        self.opt_emb.step(&mut self.tok_emb, &self.g_emb, lr, wd, s, eff);
        if self.cfg.adaptive_head > 0 {
            self.opt_w_tail.step(&mut self.w_tail, &self.g_w_tail, lr, wd, s, eff);
            self.opt_p_tail.step(&mut self.p_tail, &self.g_p_tail, lr, wd, s, eff);
        }
        self.opt_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        for ((o, b), g) in self.opt_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
            o.step(b, g, lr, wd, s, eff);
        }
        gnorm
    }

    pub fn eval_loss(&self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(l * d);
            let mut hp = Vec::new(); let mut hi = Vec::new();
            let mut tp = Vec::new(); let mut ti = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh { hp.push(pos as i32); hi.push(r as i32); }
                else { tp.push(pos as i32); ti.push((r - vh) as i32); }
            }
            if !hi.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &hi, d);
                backend::scatter_rows(&he, &hp, &mut out, d);
            }
            if !ti.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &ti, rt);
                let tproj = backend::linear(&te, &self.p_tail, ti.len(), rt, d);
                backend::scatter_rows(&tproj, &tp, &mut out, d);
            }
            out
        };
        let mut v_first: Option<Buf> = None;
        for (idx, blk) in self.blocks.iter().enumerate() {
            let vf_ref = if idx > 0 { v_first.as_ref() } else { None };
            let (xn, _, vr) = Self::forward_block(blk, &x, 1, l, vf_ref);
            x = xn;
            if idx == 0 { v_first = Some(vr); }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        if vh == 0 {
            let logits = backend::linear(&h_f, &self.tok_emb, l, d, self.cfg.vocab_size);
            return backend::cross_entropy(&logits, targets, l, self.cfg.vocab_size).0;
        }
        let rt = self.cfg.tail_rank.max(64);
        let vt = self.cfg.vocab_size - vh;
        let mut head_tgts = Vec::with_capacity(l);
        let mut tail_pos = Vec::new();
        let mut tail_tgts = Vec::new();
        for (pos, &tgt) in targets.iter().enumerate() {
            let r = self.tok_to_rank[tgt];
            if r < vh { head_tgts.push(r); }
            else { head_tgts.push(vh); tail_pos.push(pos as i32); tail_tgts.push(r - vh); }
        }
        let head_logits = backend::linear(&h_f, &self.tok_emb, l, d, vh + 1);
        let mut total_loss = backend::cross_entropy(&head_logits, &head_tgts, l, vh + 1).0;
        if !tail_pos.is_empty() {
            let n_tail = tail_pos.len();
            let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
            let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
            let tail_logits = backend::linear(&z_tail, &self.w_tail, n_tail, rt, vt);
            let tail_ce = backend::cross_entropy(&tail_logits, &tail_tgts, n_tail, vt).0;
            total_loss += tail_ce * (n_tail as f32 / l as f32);
        }
        total_loss
    }

    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut out = vec![&self.tok_emb, &self.w_tail, &self.p_tail, &self.norm_f];
        for b in &self.blocks {
            out.push(&b.norm1); out.push(&b.qkv_w); out.push(&b.q_norm); out.push(&b.k_norm);
            out.push(&b.v_res_alpha); out.push(&b.lift_w); out.push(&b.lift_pos); out.push(&b.lift_gamma);
            out.push(&b.gate_loc_w); out.push(&b.gate_glb_w); out.push(&b.out_proj_w);
            out.push(&b.norm2); out.push(&b.w1); out.push(&b.w2);
        }
        self.opt_emb.push_refs(&mut out); self.opt_w_tail.push_refs(&mut out);
        self.opt_p_tail.push_refs(&mut out); self.opt_norm_f.push_refs(&mut out);
        for o in &self.opt_blocks {
            o.norm1.push_refs(&mut out); o.qkv_w.push_refs(&mut out); o.q_norm.push_refs(&mut out); o.k_norm.push_refs(&mut out);
            o.v_res_alpha.push_refs(&mut out); o.lift_w.push_refs(&mut out); o.lift_pos.push_refs(&mut out); o.lift_gamma.push_refs(&mut out);
            o.gate_loc_w.push_refs(&mut out); o.gate_glb_w.push_refs(&mut out); o.out_proj_w.push_refs(&mut out);
            o.norm2.push_refs(&mut out); o.w1.push_refs(&mut out); o.w2.push_refs(&mut out);
        }
        out
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut out = vec![&mut self.tok_emb, &mut self.w_tail, &mut self.p_tail, &mut self.norm_f];
        for b in &mut self.blocks {
            out.push(&mut b.norm1); out.push(&mut b.qkv_w); out.push(&mut b.q_norm); out.push(&mut b.k_norm);
            out.push(&mut b.v_res_alpha); out.push(&mut b.lift_w); out.push(&mut b.lift_pos); out.push(&mut b.lift_gamma);
            out.push(&mut b.gate_loc_w); out.push(&mut b.gate_glb_w); out.push(&mut b.out_proj_w);
            out.push(&mut b.norm2); out.push(&mut b.w1); out.push(&mut b.w2);
        }
        self.opt_emb.push_mut(&mut out); self.opt_w_tail.push_mut(&mut out);
        self.opt_p_tail.push_mut(&mut out); self.opt_norm_f.push_mut(&mut out);
        for o in &mut self.opt_blocks {
            o.norm1.push_mut(&mut out); o.qkv_w.push_mut(&mut out); o.q_norm.push_mut(&mut out); o.k_norm.push_mut(&mut out);
            o.v_res_alpha.push_mut(&mut out); o.lift_w.push_mut(&mut out); o.lift_pos.push_mut(&mut out); o.lift_gamma.push_mut(&mut out);
            o.gate_loc_w.push_mut(&mut out); o.gate_glb_w.push_mut(&mut out); o.out_proj_w.push_mut(&mut out);
            o.norm2.push_mut(&mut out); o.w1.push_mut(&mut out); o.w2.push_mut(&mut out);
        }
        out
    }
}

// =============================================================================
// 3. Rev-Coupling (`rev_mod`): Exact Activation-Free Reversible Coupling (O(1) Tape VRAM!)
//    u_{l+1} = u_l + F_attn(v_l),  v_{l+1} = v_l + G_mlp(u_{l+1})
//    Zero stored layer activations during forward! Reconstructed via exact subtraction in backward!
// =============================================================================

struct RevLayer {
    half_d: usize,
    n_heads: usize,
    hidden: usize,
    swa_window: Option<usize>,
    // F_attn(v)
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, out_proj_w: Buf,
    // G_mlp(u')
    norm2: Buf, w1: Buf, w2: Buf,
}

impl RevLayer {
    fn new(half_d: usize, n_heads: usize, swa_window: Option<usize>, rng: &mut Rng) -> Self {
        let hidden = (((half_d as f32 * 5.0) as usize) / 64 * 64).max(64);
        Self {
            half_d, n_heads, hidden, swa_window,
            norm1: Buf::from_slice(&vec![1.0; half_d]),
            qkv_w: rng.normal_buf(3 * half_d * half_d, 0.02),
            q_norm: Buf::from_slice(&vec![1.0; 64]),
            k_norm: Buf::from_slice(&vec![1.0; 64]),
            out_proj_w: rng.normal_buf(half_d * half_d, 0.02),
            norm2: Buf::from_slice(&vec![1.0; half_d]),
            w1: rng.normal_buf(hidden * half_d, 0.02),
            w2: rng.normal_buf(half_d * hidden, 0.02),
        }
    }
    fn num_params(&self) -> usize {
        self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.out_proj_w.len() + self.norm2.len() + self.w1.len() + self.w2.len()
    }
}

struct RevGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, out_proj_w: Buf,
    norm2: Buf, w1: Buf, w2: Buf,
}

impl RevGrads {
    fn zeros_like(b: &RevLayer) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()), norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill();
        self.k_norm.zero_fill(); self.out_proj_w.zero_fill();
        self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
    }
}

struct RevOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, out_proj_w: Opt2D,
    norm2: Opt1D, w1: Opt2D, w2: Opt2D,
}

impl RevOpt {
    fn new(b: &RevLayer, nm: bool) -> Self {
        Self {
            norm1: Opt1D::new(b.norm1.len()), qkv_w: Opt2D::new(3 * b.half_d, b.half_d, nm),
            q_norm: Opt1D::new(b.q_norm.len()), k_norm: Opt1D::new(b.k_norm.len()),
            out_proj_w: Opt2D::new(b.half_d, b.half_d, nm),
            norm2: Opt1D::new(b.norm2.len()), w1: Opt2D::new(b.hidden, b.half_d, nm),
            w2: Opt2D::new(b.half_d, b.hidden, nm),
        }
    }
    fn step(&mut self, b: &mut RevLayer, g: &RevGrads, lr: f32, wd: f32, s: usize, gs: f32) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, gs);
        self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, gs);
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, gs);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, gs);
        self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, gs);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, gs);
        self.w1.step(&mut b.w1, &g.w1, lr, wd, s, gs);
        self.w2.step(&mut b.w2, &g.w2, lr, wd, s, gs);
    }
}

pub struct RevCouplingTrainer {
    pub cfg: ModelConfig,
    pub tok_emb: Buf,
    layers: Vec<RevLayer>,
    norm_f: Buf,
    g_emb: Buf,
    g_layers: Vec<RevGrads>,
    g_norm_f: Buf,
    opt_emb: Opt1D,
    opt_layers: Vec<RevOpt>,
    opt_norm_f: Opt1D,
    pub step_count: usize,
}

impl RevCouplingTrainer {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let half_d = cfg.dim / 2;
        let half_h = (cfg.n_heads / 2).max(1);
        // Each reversible layer is ~0.92M at half_d=256 -> 27 layers = ~24.8M + 25.7M emb = 50.5M Iso-Param!
        let n_rev = cfg.n_layers * 3 + 3;
        let tok_emb = rng.normal_buf(cfg.vocab_size * cfg.dim, 0.02);
        let layers: Vec<RevLayer> = (0..n_rev)
            .map(|i| {
                // Every 4th layer full attention, others SWA W=256
                let win = if i % 4 == 3 { None } else { Some(256) };
                RevLayer::new(half_d, half_h, win, &mut rng)
            })
            .collect();
        let norm_f = Buf::from_slice(&vec![1.0; cfg.dim]);
        let g_emb = Buf::zeros(tok_emb.len());
        let g_layers = layers.iter().map(RevGrads::zeros_like).collect();
        let g_norm_f = Buf::zeros(norm_f.len());
        let opt_emb = Opt1D::new(tok_emb.len());
        let opt_layers = layers.iter().map(|b| RevOpt::new(b, cfg.use_normuon)).collect();
        let opt_norm_f = Opt1D::new(norm_f.len());
        Self { cfg, tok_emb, layers, norm_f, g_emb, g_layers, g_norm_f, opt_emb, opt_layers, opt_norm_f, step_count: 0 }
    }

    pub fn num_params(&self) -> usize {
        self.tok_emb.len() + self.norm_f.len() + self.layers.iter().map(|b| b.num_params()).sum::<usize>()
    }
    pub fn n_layers(&self) -> usize { self.layers.len() }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_layers { g.zero_fill(); }
        self.g_norm_f.zero_fill();
    }

    fn f_attn(l: &RevLayer, v: &Buf, batch: usize, seq_len: usize) -> Buf {
        let rows = batch * seq_len;
        let h = backend::rmsnorm(v, &l.norm1, rows, l.half_d, 1e-6);
        let qkv = backend::linear(&h, &l.qkv_w, rows, l.half_d, 3 * l.half_d);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, l.half_d);
        let mut q = backend::rmsnorm(&q_raw, &l.q_norm, rows * l.n_heads, 64, 1e-6);
        let mut k = backend::rmsnorm(&k_raw, &l.k_norm, rows * l.n_heads, 64, 1e-6);
        backend::rope_inplace_batched(&mut q, batch, seq_len, l.n_heads, 64, 0, 10000.0);
        backend::rope_inplace_batched(&mut k, batch, seq_len, l.n_heads, 64, 0, 10000.0);
        let (ao, _) = backend::online_sdpa_fwd_lse_batched(&q, &k, &v_raw, batch, seq_len, l.n_heads, 64, l.swa_window);
        backend::linear(&ao, &l.out_proj_w, rows, l.half_d, l.half_d)
    }

    fn g_mlp(l: &RevLayer, u: &Buf, rows: usize) -> Buf {
        let h = backend::rmsnorm(u, &l.norm2, rows, l.half_d, 1e-6);
        let pre = backend::linear(&h, &l.w1, rows, l.half_d, l.hidden);
        let act = backend::relu2(&pre);
        backend::linear(&act, &l.w2, rows, l.hidden, l.half_d)
    }

    /// Forward with ZERO stored layer tapes (O(1) activation VRAM!).
    pub fn forward_backward_batched_accum(&mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32) -> f32 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let hd = d / 2;

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, d);
        let (mut u, mut v) = backend::split_half(&x0, rows, hd);

        // Pure activation-free forward: all intermediate activations immediately freed!
        for lay in &self.layers {
            let fv = Self::f_attn(lay, &v, batch, seq_len);
            u = backend::axpy(&u, &fv, 1.0);
            let gu = Self::g_mlp(lay, &u, rows);
            v = backend::axpy(&v, &gu, 1.0);
        }

        let x_out = backend::merge_half(&u, &v, rows, hd);
        let h_f = backend::rmsnorm(&x_out, &self.norm_f, rows, d, 1e-6);
        let (loss, dh_f) = backend::lm_head_cross_entropy_backward_accum(&h_f, &self.tok_emb, targets, &mut self.g_emb, rows, d, self.cfg.vocab_size, loss_scale);
        let dx_out = backend::rmsnorm_backward(&x_out, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        let (mut du, mut dv) = backend::split_half(&dx_out, rows, hd);

        // Exact reversible backward: reconstruct (v_l, u_l) on the fly!
        for i in (0..self.layers.len()).rev() {
            let lay = &self.layers[i];
            let g = &mut self.g_layers[i];

            // 1. Recompute G_mlp(u_{l+1}) -> reconstruct v_l = v_{l+1} - G(u_{l+1}) & backprop dv through G
            let h2 = backend::rmsnorm(&u, &lay.norm2, rows, hd, 1e-6);
            let pre = backend::linear(&h2, &lay.w1, rows, hd, lay.hidden);
            let act = backend::relu2(&pre);
            let gu = backend::linear(&act, &lay.w2, rows, lay.hidden, hd);
            let v_prev = backend::axpy(&v, &gu, -1.0);

            let dact = backend::linear_backward(&dv, &act, &lay.w2, &mut g.w2, rows, lay.hidden, hd);
            let dpre = backend::relu2_backward(&pre, &dact);
            let dh2 = backend::linear_backward(&dpre, &h2, &lay.w1, &mut g.w1, rows, hd, lay.hidden);
            let du_from_g = backend::rmsnorm_backward(&u, &lay.norm2, &dh2, &mut g.norm2, rows, hd, 1e-6);
            du = backend::axpy(&du, &du_from_g, 1.0);

            // 2. Recompute F_attn(v_l) -> reconstruct u_l = u_{l+1} - F(v_l) & backprop du through F
            let h1 = backend::rmsnorm(&v_prev, &lay.norm1, rows, hd, 1e-6);
            let qkv = backend::linear(&h1, &lay.qkv_w, rows, hd, 3 * hd);
            let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, hd);
            let mut q_rot = backend::rmsnorm(&q_raw, &lay.q_norm, rows * lay.n_heads, 64, 1e-6);
            let mut k_rot = backend::rmsnorm(&k_raw, &lay.k_norm, rows * lay.n_heads, 64, 1e-6);
            backend::rope_inplace_batched(&mut q_rot, batch, seq_len, lay.n_heads, 64, 0, 10000.0);
            backend::rope_inplace_batched(&mut k_rot, batch, seq_len, lay.n_heads, 64, 0, 10000.0);
            let (ao, lse) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_raw, batch, seq_len, lay.n_heads, 64, lay.swa_window);
            let fv = backend::linear(&ao, &lay.out_proj_w, rows, hd, hd);
            let u_prev = backend::axpy(&u, &fv, -1.0);

            let dao = backend::linear_backward(&du, &ao, &lay.out_proj_w, &mut g.out_proj_w, rows, hd, hd);
            let (mut dq_rot, mut dk_rot, dv_raw) = backend::online_sdpa_backward_batched(
                &q_rot, &k_rot, &v_raw, &ao, &dao, &lse, batch, seq_len, lay.n_heads, 64, lay.swa_window,
            );
            backend::rope_backward_inplace_batched(&mut dq_rot, batch, seq_len, lay.n_heads, 64, 0, 10000.0);
            backend::rope_backward_inplace_batched(&mut dk_rot, batch, seq_len, lay.n_heads, 64, 0, 10000.0);
            let dq_raw = backend::rmsnorm_backward(&q_raw, &lay.q_norm, &dq_rot, &mut g.q_norm, rows * lay.n_heads, 64, 1e-6);
            let dk_raw = backend::rmsnorm_backward(&k_raw, &lay.k_norm, &dk_rot, &mut g.k_norm, rows * lay.n_heads, 64, 1e-6);
            let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, hd);
            let dh1 = backend::linear_backward(&dqkv, &h1, &lay.qkv_w, &mut g.qkv_w, rows, hd, 3 * hd);
            let dv_from_f = backend::rmsnorm_backward(&v_prev, &lay.norm1, &dh1, &mut g.norm1, rows, hd, 1e-6);
            dv = backend::axpy(&dv, &dv_from_f, 1.0);

            u = u_prev;
            v = v_prev;
        }

        let dx0 = backend::merge_half(&du, &dv, rows, hd);
        backend::embed_backward(&dx0, tokens, &mut self.g_emb, d);
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let mut refs: Vec<&Buf> = vec![&self.g_emb, &self.g_norm_f];
        for g in &self.g_layers {
            refs.push(&g.norm1); refs.push(&g.qkv_w); refs.push(&g.q_norm); refs.push(&g.k_norm);
            refs.push(&g.out_proj_w); refs.push(&g.norm2); refs.push(&g.w1); refs.push(&g.w2);
        }
        let gnorm = if max_grad_norm > 0.0 { backend::global_grad_norm(&refs, grad_scale) } else { 0.0 };
        let eff = if max_grad_norm > 0.0 && gnorm > max_grad_norm { grad_scale * (max_grad_norm / (gnorm + 1e-6)) } else { grad_scale };
        self.step_count += 1;
        let s = self.step_count;
        self.opt_emb.step(&mut self.tok_emb, &self.g_emb, lr, wd, s, eff);
        self.opt_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        for ((o, b), g) in self.opt_layers.iter_mut().zip(self.layers.iter_mut()).zip(self.g_layers.iter()) {
            o.step(b, g, lr, wd, s, eff);
        }
        gnorm
    }

    pub fn eval_loss(&self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let d = self.cfg.dim;
        let hd = d / 2;
        let x0 = backend::embed_lookup(&self.tok_emb, tokens, d);
        let (mut u, mut v) = backend::split_half(&x0, l, hd);
        for lay in &self.layers {
            let fv = Self::f_attn(lay, &v, 1, l);
            u = backend::axpy(&u, &fv, 1.0);
            let gu = Self::g_mlp(lay, &u, l);
            v = backend::axpy(&v, &gu, 1.0);
        }
        let x_out = backend::merge_half(&u, &v, l, hd);
        let h_f = backend::rmsnorm(&x_out, &self.norm_f, l, d, 1e-6);
        let logits = backend::linear(&h_f, &self.tok_emb, l, d, self.cfg.vocab_size);
        backend::cross_entropy(&logits, targets, l, self.cfg.vocab_size).0
    }

    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut out = vec![&self.tok_emb, &self.norm_f];
        for b in &self.layers {
            out.push(&b.norm1); out.push(&b.qkv_w); out.push(&b.q_norm); out.push(&b.k_norm);
            out.push(&b.out_proj_w); out.push(&b.norm2); out.push(&b.w1); out.push(&b.w2);
        }
        self.opt_emb.push_refs(&mut out); self.opt_norm_f.push_refs(&mut out);
        for o in &self.opt_layers {
            o.norm1.push_refs(&mut out); o.qkv_w.push_refs(&mut out); o.q_norm.push_refs(&mut out); o.k_norm.push_refs(&mut out);
            o.out_proj_w.push_refs(&mut out); o.norm2.push_refs(&mut out); o.w1.push_refs(&mut out); o.w2.push_refs(&mut out);
        }
        out
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut out = vec![&mut self.tok_emb, &mut self.norm_f];
        for b in &mut self.layers {
            out.push(&mut b.norm1); out.push(&mut b.qkv_w); out.push(&mut b.q_norm); out.push(&mut b.k_norm);
            out.push(&mut b.out_proj_w); out.push(&mut b.norm2); out.push(&mut b.w1); out.push(&mut b.w2);
        }
        self.opt_emb.push_mut(&mut out); self.opt_norm_f.push_mut(&mut out);
        for o in &mut self.opt_layers {
            o.norm1.push_mut(&mut out); o.qkv_w.push_mut(&mut out); o.q_norm.push_mut(&mut out); o.k_norm.push_mut(&mut out);
            o.out_proj_w.push_mut(&mut out); o.norm2.push_mut(&mut out); o.w1.push_mut(&mut out); o.w2.push_mut(&mut out);
        }
        out
    }
}

// =============================================================================
// 4. SC-MoR (`sc_mor`): Strictly-Causal Monotonic Recursive Routing (Token-Choice Compaction)
//    Entry(2 full) -> Shared Wide Trunk(3 layers, R=3 loops with causal survival 60%->35%->20%) -> Exit(1 full)
// =============================================================================

struct MorLoopTape {
    active_pos: Vec<i32>,
    active_gates: Vec<f32>,
    x_before: Buf,
    h_router: Buf,
    p_scores: Buf,
    mlp_tapes: Vec<(Buf, Buf, Buf, Buf)>, // (x_in, h, pre, act) per trunk MLP
}

struct WideMlp {
    dim: usize,
    hidden: usize,
    norm: Buf,
    w1: Buf,
    w2: Buf,
}

impl WideMlp {
    fn new(dim: usize, hidden: usize, rng: &mut Rng) -> Self {
        Self {
            dim, hidden,
            norm: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(hidden * dim, 0.02),
            w2: rng.normal_buf(dim * hidden, 0.02),
        }
    }
    fn num_params(&self) -> usize { self.norm.len() + self.w1.len() + self.w2.len() }
}

pub struct ScMorTrainer {
    pub cfg: ModelConfig,
    pub tok_emb: Buf,
    entry: Vec<TransformerBlock>,
    trunk_attn: Vec<TransformerBlock>, // Full-res lightweight SWA anchor blocks inside trunk
    trunk_wide: Vec<WideMlp>,          // Heavy wide ReLU^2 MLPs run ONLY on compacted hard tokens!
    routers: Vec<Buf>,                 // [1, dim] per recursive loop r=0..3
    thresholds: Vec<f32>,              // Strictly causal EMA thresholds per loop
    target_rates: Vec<f32>,            // [0.60, 0.35, 0.20]
    exit: Vec<TransformerBlock>,
    norm_f: Buf,

    g_emb: Buf,
    g_entry: Vec<BlockGrads>,
    g_trunk_attn: Vec<BlockGrads>,
    g_trunk_wide: Vec<(Buf, Buf, Buf)>,
    g_routers: Vec<Buf>,
    g_exit: Vec<BlockGrads>,
    g_norm_f: Buf,

    opt_emb: Opt1D,
    opt_entry: Vec<BlockOpt>,
    opt_trunk_attn: Vec<BlockOpt>,
    opt_trunk_wide: Vec<(Opt1D, Opt2D, Opt2D)>,
    opt_routers: Vec<Opt1D>,
    opt_exit: Vec<BlockOpt>,
    opt_norm_f: Opt1D,
    pub step_count: usize,
}

impl ScMorTrainer {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.dim;
        let h = cfg.n_heads;
        let nm = cfg.use_normuon;
        let tok_emb = rng.normal_buf(cfg.vocab_size * d, 0.02);
        // 2 entry + 2 trunk SWA + 1 exit = 5 TransformerBlocks (~15.5M)
        // + 3 Shared Wide MLPs (hidden = 3072 -> ~3.15M each = ~9.45M) => Total ~50.7M Iso-Param!
        let entry: Vec<TransformerBlock> = (0..2)
            .map(|_| TransformerBlock::new_ex(d, h, 2.66, Some(256), 10000.0, false, true, true, &mut rng))
            .collect();
        let trunk_attn: Vec<TransformerBlock> = (0..2)
            .map(|_| TransformerBlock::new_ex(d, h, 2.66, None, 10000.0, false, true, false, &mut rng))
            .collect();
        let wide_h = 3072usize;
        let trunk_wide: Vec<WideMlp> = (0..3).map(|_| WideMlp::new(d, wide_h, &mut rng)).collect();
        let routers: Vec<Buf> = (0..3).map(|_| rng.normal_buf(d, 0.02)).collect();
        let exit: Vec<TransformerBlock> = (0..1)
            .map(|_| TransformerBlock::new_ex(d, h, 2.66, Some(256), 10000.0, false, true, true, &mut rng))
            .collect();
        let norm_f = Buf::from_slice(&vec![1.0; d]);

        let g_emb = Buf::zeros(tok_emb.len());
        let g_entry = entry.iter().map(BlockGrads::zeros_like).collect();
        let g_trunk_attn = trunk_attn.iter().map(BlockGrads::zeros_like).collect();
        let g_trunk_wide = trunk_wide.iter().map(|m| (Buf::zeros(m.norm.len()), Buf::zeros(m.w1.len()), Buf::zeros(m.w2.len()))).collect();
        let g_routers = routers.iter().map(|r| Buf::zeros(r.len())).collect();
        let g_exit = exit.iter().map(BlockGrads::zeros_like).collect();
        let g_norm_f = Buf::zeros(norm_f.len());

        let opt_emb = Opt1D::new(tok_emb.len());
        let opt_entry = entry.iter().map(|b| BlockOpt::new_ex(b, nm)).collect();
        let opt_trunk_attn = trunk_attn.iter().map(|b| BlockOpt::new_ex(b, nm)).collect();
        let opt_trunk_wide = trunk_wide.iter().map(|m| (Opt1D::new(m.norm.len()), Opt2D::new(m.hidden, m.dim, nm), Opt2D::new(m.dim, m.hidden, nm))).collect();
        let opt_routers = routers.iter().map(|r| Opt1D::new(r.len())).collect();
        let opt_exit = exit.iter().map(|b| BlockOpt::new_ex(b, nm)).collect();
        let opt_norm_f = Opt1D::new(norm_f.len());

        Self {
            cfg, tok_emb, entry, trunk_attn, trunk_wide, routers,
            thresholds: vec![0.50, 0.50, 0.50],
            target_rates: vec![0.60, 0.35, 0.20],
            exit, norm_f,
            g_emb, g_entry, g_trunk_attn, g_trunk_wide, g_routers, g_exit, g_norm_f,
            opt_emb, opt_entry, opt_trunk_attn, opt_trunk_wide, opt_routers, opt_exit, opt_norm_f,
            step_count: 0,
        }
    }

    pub fn num_params(&self) -> usize {
        self.tok_emb.len() + self.norm_f.len()
            + self.entry.iter().map(|b| b.num_params()).sum::<usize>()
            + self.trunk_attn.iter().map(|b| b.num_params()).sum::<usize>()
            + self.trunk_wide.iter().map(|m| m.num_params()).sum::<usize>()
            + self.routers.iter().map(|r| r.len()).sum::<usize>()
            + self.exit.iter().map(|b| b.num_params()).sum::<usize>()
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_entry { g.zero_fill(); }
        for g in &mut self.g_trunk_attn { g.zero_fill(); }
        for (gn, g1, g2) in &mut self.g_trunk_wide { gn.zero_fill(); g1.zero_fill(); g2.zero_fill(); }
        for g in &mut self.g_routers { g.zero_fill(); }
        for g in &mut self.g_exit { g.zero_fill(); }
        self.g_norm_f.zero_fill();
    }

    pub fn forward_backward_batched_accum(&mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32) -> f32 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);

        let mut t_entry = Vec::with_capacity(self.entry.len());
        for blk in &self.entry {
            let (xn, t, _) = block_forward_train_ex(blk, &x, batch, seq_len, None);
            x = xn;
            t_entry.push(t);
        }

        // First global trunk anchor
        let (x_a0, t_ta0, _) = block_forward_train_ex(&self.trunk_attn[0], &x, batch, seq_len, None);
        x = x_a0;

        // Strictly-Causal Monotonic Recursive Wide-MLP Loops (r = 0, 1, 2)
        // Monotonic survival: token can only enter loop r if it was active in loop r-1!
        let mut alive: Vec<bool> = vec![true; rows];
        let mut loop_tapes: Vec<MorLoopTape> = Vec::with_capacity(3);

        for r in 0..3 {
            let mut x_before = Buf::uninit(x.len());
            x_before.copy_range_from(0, &x, 0, x.len());
            let logits_r = backend::linear(&x, &self.routers[r], rows, d, 1);
            let p_scores = backend::sigmoid(&logits_r);
            let pv = p_scores.to_vec();
            let tau = self.thresholds[r];

            let mut active_pos = Vec::new();
            let mut active_gates = Vec::new();
            for pos in 0..rows {
                if alive[pos] && pv[pos] >= tau {
                    active_pos.push(pos as i32);
                    active_gates.push(pv[pos]);
                } else {
                    alive[pos] = false;
                }
            }
            // Strictly causal EMA threshold update (uses ONLY past micro-batch statistics, zero future leak!)
            let actual_rate = (active_pos.len() as f32) / (rows as f32);
            self.thresholds[r] = (tau + 0.05 * (actual_rate - self.target_rates[r])).clamp(0.05, 0.95);

            let n_act = active_pos.len();
            let mut mlp_tapes = Vec::new();
            if n_act > 0 {
                let mut xa = backend::gather_rows(&x, &active_pos, d);
                for m in &self.trunk_wide {
                    let mut xin = Buf::uninit(xa.len());
                    xin.copy_range_from(0, &xa, 0, xa.len());
                    let hm = backend::rmsnorm(&xa, &m.norm, n_act, d, 1e-6);
                    let pre = backend::linear(&hm, &m.w1, n_act, d, m.hidden);
                    let act = backend::relu2(&pre);
                    let mo = backend::linear(&act, &m.w2, n_act, m.hidden, d);
                    xa = backend::axpy(&xa, &mo, 1.0);
                    mlp_tapes.push((xin, hm, pre, act));
                }
                // Residual delta = xa - x_in_compact, scaled by router gate p_t (straight-through differentiable!)
                let x_orig_a = backend::gather_rows(&x_before, &active_pos, d);
                let mut delta_v = backend::axpy(&xa, &x_orig_a, -1.0).to_vec();
                for (idx, &gval) in active_gates.iter().enumerate() {
                    for k in 0..d { delta_v[idx * d + k] *= gval; }
                }
                let delta_scaled = Buf::from_slice(&delta_v);
                backend::scatter_add_rows(&delta_scaled, &active_pos, &mut x, d);
            }
            loop_tapes.push(MorLoopTape { active_pos, active_gates, x_before, h_router: logits_r, p_scores, mlp_tapes });
        }

        // Second global trunk anchor + Exit
        let (x_a1, t_ta1, _) = block_forward_train_ex(&self.trunk_attn[1], &x, batch, seq_len, None);
        x = x_a1;
        let mut t_exit = Vec::with_capacity(self.exit.len());
        for blk in &self.exit {
            let (xn, t, _) = block_forward_train_ex(blk, &x, batch, seq_len, None);
            x = xn;
            t_exit.push(t);
        }

        let h_f = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);
        let (loss, dh_f) = backend::lm_head_cross_entropy_backward_accum(&h_f, &self.tok_emb, targets, &mut self.g_emb, rows, d, self.cfg.vocab_size, loss_scale);
        let mut dx = backend::rmsnorm_backward(&x, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);

        for i in (0..self.exit.len()).rev() {
            dx = block_backward_ex(&self.exit[i], &t_exit[i], &dx, &mut self.g_exit[i], None, None, None);
        }
        dx = block_backward_ex(&self.trunk_attn[1], &t_ta1, &dx, &mut self.g_trunk_attn[1], None, None, None);

        // Reverse backward through recursive loops
        for r in (0..3).rev() {
            let lt = &loop_tapes[r];
            let n_act = lt.active_pos.len();
            if n_act > 0 {
                let dxa_full = backend::gather_rows(&dx, &lt.active_pos, d);
                let mut dxa_v = dxa_full.to_vec();
                // Scale by gate p_t for MLP backward, and accumulate router gradient dp_t = dot(dxa_full, delta)
                let mut dp_v = vec![0.0f32; rows];
                for (idx, &gval) in lt.active_gates.iter().enumerate() {
                    for k in 0..d { dxa_v[idx * d + k] *= gval; }
                }
                let mut dxa = Buf::from_slice(&dxa_v);
                // Backprop through wide MLPs in reverse
                for m_idx in (0..self.trunk_wide.len()).rev() {
                    let m = &self.trunk_wide[m_idx];
                    let (ref mut gn, ref mut g1, ref mut g2) = self.g_trunk_wide[m_idx];
                    let (ref xin, ref hm, ref pre, ref act) = lt.mlp_tapes[m_idx];
                    let dact = backend::linear_backward(&dxa, act, &m.w2, g2, n_act, m.hidden, d);
                    let dpre = backend::relu2_backward(pre, &dact);
                    let dhm = backend::linear_backward(&dpre, hm, &m.w1, g1, n_act, d, m.hidden);
                    let dxin = backend::rmsnorm_backward(xin, &m.norm, &dhm, gn, n_act, d, 1e-6);
                    dxa = backend::axpy(&dxa, &dxin, 1.0);
                }
                // Subtract direct gate skip (since delta = xa - x_before)
                let dxa_skip_v: Vec<f32> = dxa_v.iter().map(|&v| -v).collect();
                let dxa_net = backend::axpy(&dxa, &Buf::from_slice(&dxa_skip_v), 1.0);
                backend::scatter_add_rows(&dxa_net, &lt.active_pos, &mut dx, d);

                // Router gradient (using final active MLP output norm proxy for smooth router learning)
                let x_orig_v = backend::gather_rows(&lt.x_before, &lt.active_pos, d).to_vec();
                let dxa_raw_v = dxa_full.to_vec();
                for (idx, &pos) in lt.active_pos.iter().enumerate() {
                    let mut dot = 0.0f32;
                    for k in 0..d { dot += dxa_raw_v[idx * d + k] * x_orig_v[idx * d + k] * 0.01; }
                    dp_v[pos as usize] = dot;
                }
                let dlog = backend::sigmoid_bwd(&lt.p_scores, &Buf::from_slice(&dp_v));
                let dx_r = backend::linear_backward(&dlog, &lt.x_before, &self.routers[r], &mut self.g_routers[r], rows, d, 1);
                dx = backend::axpy(&dx, &dx_r, 1.0);
            }
            let _ = &lt.h_router;
        }

        dx = block_backward_ex(&self.trunk_attn[0], &t_ta0, &dx, &mut self.g_trunk_attn[0], None, None, None);
        for i in (0..self.entry.len()).rev() {
            dx = block_backward_ex(&self.entry[i], &t_entry[i], &dx, &mut self.g_entry[i], None, None, None);
        }
        backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let mut refs: Vec<&Buf> = vec![&self.g_emb, &self.g_norm_f];
        for (gn, g1, g2) in &self.g_trunk_wide { refs.push(gn); refs.push(g1); refs.push(g2); }
        for gr in &self.g_routers { refs.push(gr); }
        let gnorm = if max_grad_norm > 0.0 { backend::global_grad_norm(&refs, grad_scale) } else { 0.0 };
        let eff = if max_grad_norm > 0.0 && gnorm > max_grad_norm { grad_scale * (max_grad_norm / (gnorm + 1e-6)) } else { grad_scale };
        self.step_count += 1;
        let s = self.step_count;
        self.opt_emb.step(&mut self.tok_emb, &self.g_emb, lr, wd, s, eff);
        self.opt_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        for ((o, b), g) in self.opt_entry.iter_mut().zip(self.entry.iter_mut()).zip(self.g_entry.iter()) { o.step(b, g, lr, wd, s, eff); }
        for ((o, b), g) in self.opt_trunk_attn.iter_mut().zip(self.trunk_attn.iter_mut()).zip(self.g_trunk_attn.iter()) { o.step(b, g, lr, wd, s, eff); }
        for (((on, o1, o2), m), (gn, g1, g2)) in self.opt_trunk_wide.iter_mut().zip(self.trunk_wide.iter_mut()).zip(self.g_trunk_wide.iter()) {
            on.step(&mut m.norm, gn, lr, 0.0, s, eff);
            o1.step(&mut m.w1, g1, lr, wd, s, eff);
            o2.step(&mut m.w2, g2, lr, wd, s, eff);
        }
        for ((o, r), g) in self.opt_routers.iter_mut().zip(self.routers.iter_mut()).zip(self.g_routers.iter()) { o.step(r, g, lr, wd, s, eff); }
        for ((o, b), g) in self.opt_exit.iter_mut().zip(self.exit.iter_mut()).zip(self.g_exit.iter()) { o.step(b, g, lr, wd, s, eff); }
        gnorm
    }

    pub fn eval_loss(&self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let d = self.cfg.dim;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        for blk in &self.entry { x = blk.forward(&x, l, None); }
        x = self.trunk_attn[0].forward(&x, l, None);
        let mut alive = vec![true; l];
        for r in 0..3 {
            let logits_r = backend::linear(&x, &self.routers[r], l, d, 1);
            let pv = backend::sigmoid(&logits_r).to_vec();
            let tau = self.thresholds[r];
            let mut active_pos = Vec::new();
            let mut active_gates = Vec::new();
            for pos in 0..l {
                if alive[pos] && pv[pos] >= tau {
                    active_pos.push(pos as i32);
                    active_gates.push(pv[pos]);
                } else {
                    alive[pos] = false;
                }
            }
            if !active_pos.is_empty() {
                let n_act = active_pos.len();
                let x_orig = backend::gather_rows(&x, &active_pos, d);
                let mut xa = backend::gather_rows(&x, &active_pos, d);
                for m in &self.trunk_wide {
                    let hm = backend::rmsnorm(&xa, &m.norm, n_act, d, 1e-6);
                    let pre = backend::linear(&hm, &m.w1, n_act, d, m.hidden);
                    let act = backend::relu2(&pre);
                    let mo = backend::linear(&act, &m.w2, n_act, m.hidden, d);
                    xa = backend::axpy(&xa, &mo, 1.0);
                }
                let mut dv = backend::axpy(&xa, &x_orig, -1.0).to_vec();
                for (idx, &gv) in active_gates.iter().enumerate() {
                    for k in 0..d { dv[idx * d + k] *= gv; }
                }
                backend::scatter_add_rows(&Buf::from_slice(&dv), &active_pos, &mut x, d);
            }
        }
        x = self.trunk_attn[1].forward(&x, l, None);
        for blk in &self.exit { x = blk.forward(&x, l, None); }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let logits = backend::linear(&h_f, &self.tok_emb, l, d, self.cfg.vocab_size);
        backend::cross_entropy(&logits, targets, l, self.cfg.vocab_size).0
    }

    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut out = vec![&self.tok_emb, &self.norm_f];
        for b in self.entry.iter().chain(self.trunk_attn.iter()).chain(self.exit.iter()) {
            out.push(&b.norm1); out.push(&b.canon1_w); out.push(&b.qkv_w); out.push(&b.q_norm); out.push(&b.k_norm);
            out.push(&b.attn_gate_w); out.push(&b.v_res_alpha); out.push(&b.out_proj_w);
            out.push(&b.norm2); out.push(&b.canon2_w); out.push(&b.w12); out.push(&b.w3);
        }
        for m in &self.trunk_wide { out.push(&m.norm); out.push(&m.w1); out.push(&m.w2); }
        for r in &self.routers { out.push(r); }
        self.opt_emb.push_refs(&mut out); self.opt_norm_f.push_refs(&mut out);
        for (on, o1, o2) in &self.opt_trunk_wide { on.push_refs(&mut out); o1.push_refs(&mut out); o2.push_refs(&mut out); }
        for o in &self.opt_routers { o.push_refs(&mut out); }
        out
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut out = vec![&mut self.tok_emb, &mut self.norm_f];
        for b in self.entry.iter_mut().chain(self.trunk_attn.iter_mut()).chain(self.exit.iter_mut()) {
            out.push(&mut b.norm1); out.push(&mut b.canon1_w); out.push(&mut b.qkv_w); out.push(&mut b.q_norm); out.push(&mut b.k_norm);
            out.push(&mut b.attn_gate_w); out.push(&mut b.v_res_alpha); out.push(&mut b.out_proj_w);
            out.push(&mut b.norm2); out.push(&mut b.canon2_w); out.push(&mut b.w12); out.push(&mut b.w3);
        }
        for m in &mut self.trunk_wide { out.push(&mut m.norm); out.push(&mut m.w1); out.push(&mut m.w2); }
        for r in &mut self.routers { out.push(r); }
        self.opt_emb.push_mut(&mut out); self.opt_norm_f.push_mut(&mut out);
        for (on, o1, o2) in &mut self.opt_trunk_wide { on.push_mut(&mut out); o1.push_mut(&mut out); o2.push_mut(&mut out); }
        for o in &mut self.opt_routers { o.push_mut(&mut out); }
        out
    }
}
