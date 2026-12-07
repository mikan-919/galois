//! Project Galois — Tri-Memory Recurrent-Depth Architecture (`--arch tri_recur`):
//!   1. 3-Tier Human Memory per Block (100% O(1) inference state, ZERO O(N^2) attention!):
//!       - Sensory Buffer:   Local SWA (window=256, RoPE'd Q/K, exact verbatim recall)
//!       - Working Memory:   Gated Delta-Rule Fast-Weight S_t = a_t S_{t-1} + b_t (v_t - S_{t-1} k_t) k_t^T
//!                           (BF16 Tensor Core WY Chunkwise kernel, Pre-RoPE normalized Q/K, shared QKV!)
//!       - Static Memory:    4-Head Multi-Hash Engram v2 (Context Cosine Gate) + 3d ReLU^2 FFN
//!       - Dynamic Fusion:   Input-dependent Per-Head Gate (g_swa * SWA + g_delta * DeltaRule) + V-Residual
//!   2. Recurrent-Depth Core (Huginn-style Weight-Shared Iterative Thinking):
//!       - Prelude (2 unique layers) -> Shared Core (2 unique layers looped K=3 times = 6 effective layers!)
//!         with per-loop Input Re-Injection (x += inj_scale[k] * x_pre) -> Coda (2 unique layers)
//!       - Total: 6 unique layers -> 10 effective layers + 50% wider 3d FFN at ~37.3M Iso-Param!

use crate::backend::{self, Buf};
use crate::model::{ModelConfig, Rng};

const CORE_LOOPS: usize = 3;

fn engram_shape(dim: usize) -> (usize, usize, usize) {
    if dim >= 768 { (131072, 4, 48) } else { (65536, 4, 32) }
}

struct Opt2D { m: Buf, v: Buf, rows: usize, cols: usize, use_normuon: bool }
impl Opt2D {
    fn new(rows: usize, cols: usize, use_normuon: bool) -> Self {
        Self { m: Buf::zeros(rows * cols), v: Buf::zeros(if use_normuon { rows } else { rows * cols }), rows, cols, use_normuon }
    }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        if self.use_normuon { backend::normuon_step(p, g, &mut self.m, &mut self.v, self.rows, self.cols, lr * 6.0, wd, s, eff); }
        else { backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, s, eff); }
    }
    fn push_refs<'a>(&'a self, o: &mut Vec<&'a Buf>) { o.push(&self.m); o.push(&self.v); }
    fn push_mut<'a>(&'a mut self, o: &mut Vec<&'a mut Buf>) { o.push(&mut self.m); o.push(&mut self.v); }
}

struct Opt1D { m: Buf, v: Buf }
impl Opt1D {
    fn new(len: usize) -> Self { Self { m: Buf::zeros(len), v: Buf::zeros(len) } }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, s, eff);
    }
    fn push_refs<'a>(&'a self, o: &mut Vec<&'a Buf>) { o.push(&self.m); o.push(&self.v); }
    fn push_mut<'a>(&'a mut self, o: &mut Vec<&'a mut Buf>) { o.push(&mut self.m); o.push(&mut self.v); }
}

fn hash_engram_v2(tokens: &[usize], batch: usize, seq_len: usize, n_slots: usize) -> Vec<Vec<i32>> {
    let rows = batch * seq_len;
    let mask = (n_slots - 1) as u64;
    let mut bi_a = Vec::with_capacity(rows);
    let mut bi_b = Vec::with_capacity(rows);
    let mut tri = Vec::with_capacity(rows);
    let mut skip = Vec::with_capacity(rows);
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            let t0 = tokens[base + t] as u64;
            let t1 = if t >= 1 { tokens[base + t - 1] as u64 } else { 0x9E37_79B9u64 };
            let t2 = if t >= 2 { tokens[base + t - 2] as u64 } else { 0xBF58_476Du64 };
            let ha = (t1.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let hb = (t1.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ t0.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let h3 = (t2.wrapping_mul(0x94D0_49BB_1331_11EB) ^ t1.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            let hs = (t2.wrapping_mul(0xA076_1D64_78BD_642F) ^ t0.wrapping_mul(0xE703_7ED1_A0B4_28DB)).wrapping_mul(0x8EBC_6AF0_9C88_C6E3);
            bi_a.push(((ha >> 16) & mask) as i32);
            bi_b.push(((hb >> 16) & mask) as i32);
            tri.push(((h3 >> 16) & mask) as i32);
            skip.push(((hs >> 16) & mask) as i32);
        }
    }
    vec![bi_a, bi_b, tri, skip]
}

fn gather_engram(tables: &[Buf], ids: &[Vec<i32>], rows: usize, hd: usize) -> Buf {
    let e0 = backend::gather_rows(&tables[0], &ids[0], hd);
    let e1 = backend::gather_rows(&tables[1], &ids[1], hd);
    let e2 = backend::gather_rows(&tables[2], &ids[2], hd);
    let e3 = backend::gather_rows(&tables[3], &ids[3], hd);
    let a = backend::concat_halves(&e0, &e1, rows, hd);
    let b = backend::concat_halves(&e2, &e3, rows, hd);
    backend::concat_halves(&a, &b, rows, 2 * hd)
}

fn scatter_engram(gtables: &mut [Buf], ids: &[Vec<i32>], de_raw: &Buf, rows: usize, hd: usize) {
    let (da, db) = backend::split_halves(de_raw, rows, 2 * hd);
    let (d0, d1) = backend::split_halves(&da, rows, hd);
    let (d2, d3) = backend::split_halves(&db, rows, hd);
    backend::scatter_add_rows(&d0, &ids[0], &mut gtables[0], hd);
    backend::scatter_add_rows(&d1, &ids[1], &mut gtables[1], hd);
    backend::scatter_add_rows(&d2, &ids[2], &mut gtables[2], hd);
    backend::scatter_add_rows(&d3, &ids[3], &mut gtables[3], hd);
}

// =============================================================================
// Tri-Memory Block: SWA + Gated Delta-Rule Fast-Weight + Engram v2 + 3d ReLU^2
// =============================================================================
struct TriBlock {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    swa_window: usize,
    ffn_w: usize,

    norm1: Buf,
    qkv_w: Buf,
    q_norm: Buf,
    k_norm: Buf,
    v_res_alpha: Buf,
    // Gated Delta-Rule alpha (decay) and beta (write rate)
    w_a: Buf, b_a: Buf,
    w_b: Buf, b_b: Buf,
    // Dual-Branch Per-Head Gates (Local SWA vs Dynamic Delta-Rule)
    norm_del: Buf,
    gate_loc_w: Buf,
    gate_del_w: Buf,
    out_proj_w: Buf,

    norm2: Buf,
    w1: Buf, // [ffn_w, d]
    w2: Buf, // [d, ffn_w]
    engram_proj: Buf,
    engram_gate: Buf,
}

impl TriBlock {
    fn new(dim: usize, n_heads: usize, swa_window: usize, ffn_w: usize, rng: &mut Rng) -> Self {
        let head_dim = dim / n_heads;
        assert_eq!(head_dim, 64, "Tri-Memory Delta-Rule WY kernel requires head_dim == 64");
        let (_, nh, hd) = engram_shape(dim);
        Self {
            dim, n_heads, head_dim, swa_window, ffn_w,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, 0.02),
            q_norm: Buf::from_slice(&vec![1.0; head_dim]),
            k_norm: Buf::from_slice(&vec![1.0; head_dim]),
            v_res_alpha: Buf::from_slice(&vec![0.1; dim]),
            w_a: rng.normal_buf(n_heads * dim, 0.01),
            b_a: Buf::from_slice(&(0..n_heads).map(|h| 1.0 + 3.0 * (h as f32) / (n_heads.max(2) - 1) as f32).collect::<Vec<f32>>()),
            w_b: rng.normal_buf(n_heads * dim, 0.01),
            b_b: Buf::from_slice(&vec![-1.5; n_heads]),
            norm_del: Buf::from_slice(&vec![1.0; dim]),
            gate_loc_w: rng.normal_buf(n_heads * dim, 0.02),
            gate_del_w: rng.normal_buf(n_heads * dim, 0.02),
            out_proj_w: rng.normal_buf(dim * dim, 0.02),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(ffn_w * dim, 0.02),
            w2: rng.normal_buf(dim * ffn_w, 0.02),
            engram_proj: rng.normal_buf(dim * (nh * hd), 0.02),
            engram_gate: Buf::from_slice(&vec![0.25; dim]),
        }
    }
    fn num_params(&self) -> usize {
        self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.v_res_alpha.len() + self.w_a.len() + self.b_a.len() + self.w_b.len() + self.b_b.len()
            + self.norm_del.len() + self.gate_loc_w.len() + self.gate_del_w.len() + self.out_proj_w.len()
            + self.norm2.len() + self.w1.len() + self.w2.len()
            + self.engram_proj.len() + self.engram_gate.len()
    }
}

struct TriGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    w_a: Buf, b_a: Buf, w_b: Buf, b_b: Buf,
    norm_del: Buf, gate_loc_w: Buf, gate_del_w: Buf, out_proj_w: Buf,
    norm2: Buf, w1: Buf, w2: Buf, engram_proj: Buf, engram_gate: Buf,
}

impl TriGrads {
    fn zeros_like(b: &TriBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
            w_a: Buf::zeros(b.w_a.len()), b_a: Buf::zeros(b.b_a.len()),
            w_b: Buf::zeros(b.w_b.len()), b_b: Buf::zeros(b.b_b.len()),
            norm_del: Buf::zeros(b.norm_del.len()),
            gate_loc_w: Buf::zeros(b.gate_loc_w.len()), gate_del_w: Buf::zeros(b.gate_del_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()), w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
            engram_proj: Buf::zeros(b.engram_proj.len()), engram_gate: Buf::zeros(b.engram_gate.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.v_res_alpha.zero_fill(); self.w_a.zero_fill(); self.b_a.zero_fill(); self.w_b.zero_fill(); self.b_b.zero_fill();
        self.norm_del.zero_fill(); self.gate_loc_w.zero_fill(); self.gate_del_w.zero_fill(); self.out_proj_w.zero_fill();
        self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
        self.engram_proj.zero_fill(); self.engram_gate.zero_fill();
    }
}

struct TriOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, v_res_alpha: Opt1D,
    w_a: Opt1D, b_a: Opt1D, w_b: Opt1D, b_b: Opt1D,
    norm_del: Opt1D, gate_loc_w: Opt1D, gate_del_w: Opt1D, out_proj_w: Opt2D,
    norm2: Opt1D, w1: Opt2D, w2: Opt2D, engram_proj: Opt2D, engram_gate: Opt1D,
}

impl TriOpt {
    fn new(b: &TriBlock, nm: bool) -> Self {
        let d = b.dim;
        let (_, nh, hd) = engram_shape(d);
        Self {
            norm1: Opt1D::new(d), qkv_w: Opt2D::new(3 * d, d, nm),
            q_norm: Opt1D::new(b.head_dim), k_norm: Opt1D::new(b.head_dim),
            v_res_alpha: Opt1D::new(d),
            w_a: Opt1D::new(b.w_a.len()), b_a: Opt1D::new(b.b_a.len()),
            w_b: Opt1D::new(b.w_b.len()), b_b: Opt1D::new(b.b_b.len()),
            norm_del: Opt1D::new(d),
            gate_loc_w: Opt1D::new(b.gate_loc_w.len()), gate_del_w: Opt1D::new(b.gate_del_w.len()),
            out_proj_w: Opt2D::new(d, d, nm),
            norm2: Opt1D::new(d), w1: Opt2D::new(b.ffn_w, d, nm), w2: Opt2D::new(d, b.ffn_w, nm),
            engram_proj: Opt2D::new(d, nh * hd, nm), engram_gate: Opt1D::new(d),
        }
    }
    fn step(&mut self, b: &mut TriBlock, g: &TriGrads, lr: f32, wd: f32, s: usize, eff: f32) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.v_res_alpha.step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
        self.w_a.step(&mut b.w_a, &g.w_a, lr, wd, s, eff);
        self.b_a.step(&mut b.b_a, &g.b_a, lr, 0.0, s, eff);
        self.w_b.step(&mut b.w_b, &g.w_b, lr, wd, s, eff);
        self.b_b.step(&mut b.b_b, &g.b_b, lr, 0.0, s, eff);
        self.norm_del.step(&mut b.norm_del, &g.norm_del, lr, 0.0, s, eff);
        self.gate_loc_w.step(&mut b.gate_loc_w, &g.gate_loc_w, lr, wd, s, eff);
        self.gate_del_w.step(&mut b.gate_del_w, &g.gate_del_w, lr, wd, s, eff);
        self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
        self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
        self.engram_proj.step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff);
        self.engram_gate.step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
    }
}

struct TriTape {
    batch: usize, seq_len: usize,
    x: Buf, h1: Buf, q_raw: Buf, k_raw: Buf, v_raw: Buf, v_eff: Buf,
    q_normed: Buf, k_normed: Buf, q_rot: Buf, k_rot: Buf,
    alpha: Buf, beta: Buf, s_ckpt: Buf,
    o_swa: Buf, lse_swa: Buf, o_del_raw: Buf, o_del: Buf, gloc: Buf, gdel: Buf,
    attn_out: Buf, x1: Buf, h2: Buf, u: Buf, e_l: Buf,
}

// =============================================================================
// TriRecurTrainer: 2 Prelude + 2 Core (x3 loops) + 2 Coda = 10 Effective Layers
// =============================================================================
pub struct TriRecurTrainer {
    pub cfg: ModelConfig,
    pub tok_emb: Buf,
    pub w_tail: Buf,
    pub p_tail: Buf,
    pub tok_to_rank: Vec<usize>,
    prelude: Vec<TriBlock>,
    core: Vec<TriBlock>,
    coda: Vec<TriBlock>,
    // Per-loop input re-injection scales [CORE_LOOPS - 1][d]
    inj_scales: Vec<Buf>,
    engram_tables: Vec<Buf>,
    engram_n_slots: usize,
    engram_hd: usize,
    norm_f: Buf,

    g_emb: Buf, g_w_tail: Buf, g_p_tail: Buf,
    g_prelude: Vec<TriGrads>, g_core: Vec<TriGrads>, g_coda: Vec<TriGrads>,
    g_inj_scales: Vec<Buf>,
    g_engram_tables: Vec<Buf>, g_norm_f: Buf,

    opt_emb: Opt1D, opt_w_tail: Opt1D, opt_p_tail: Opt1D,
    opt_prelude: Vec<TriOpt>, opt_core: Vec<TriOpt>, opt_coda: Vec<TriOpt>,
    opt_inj_scales: Vec<Opt1D>,
    opt_engram_tables: Vec<Opt1D>, opt_norm_f: Opt1D,
    pub step_count: usize,
}

impl TriRecurTrainer {
    pub fn new(cfg: ModelConfig, seed: u64, tok_to_rank: Vec<usize>) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.dim;
        let (tok_emb, w_tail, p_tail) = if cfg.adaptive_head > 0 {
            let vh = cfg.adaptive_head;
            let vt = cfg.vocab_size - vh;
            let rt = cfg.tail_rank.max(64);
            (rng.normal_buf((vh + 1) * d, 0.02), rng.normal_buf(vt * rt, 0.02), rng.normal_buf(d * rt, 0.02))
        } else {
            (rng.normal_buf(cfg.vocab_size * d, 0.02), Buf::zeros(1), Buf::zeros(1))
        };
        let swa_w = cfg.swa_window.unwrap_or(256);
        // 6 unique layers (2 Prelude + 2 Core looped 3x + 2 Coda) -> 3d FFN keeps exact ~38M Iso-Param!
        let ffn_w = 3 * d;
        let n_pre = 2;
        let n_core = 2;
        let n_coda = 2;

        let prelude: Vec<TriBlock> = (0..n_pre).map(|_| TriBlock::new(d, cfg.n_heads, swa_w, ffn_w, &mut rng)).collect();
        let core: Vec<TriBlock> = (0..n_core).map(|_| TriBlock::new(d, cfg.n_heads, swa_w, ffn_w, &mut rng)).collect();
        let coda: Vec<TriBlock> = (0..n_coda).map(|_| TriBlock::new(d, cfg.n_heads, swa_w, ffn_w, &mut rng)).collect();
        let inj_scales: Vec<Buf> = (0..CORE_LOOPS.saturating_sub(1)).map(|_| Buf::from_slice(&vec![0.25; d])).collect();

        let (engram_n_slots, nh, engram_hd) = engram_shape(d);
        let engram_tables: Vec<Buf> = (0..nh).map(|_| rng.normal_buf(engram_n_slots * engram_hd, 0.02)).collect();
        let norm_f = Buf::from_slice(&vec![1.0; d]);

        let g_emb = Buf::zeros(tok_emb.len());
        let g_w_tail = Buf::zeros(w_tail.len());
        let g_p_tail = Buf::zeros(p_tail.len());
        let g_prelude = prelude.iter().map(TriGrads::zeros_like).collect();
        let g_core = core.iter().map(TriGrads::zeros_like).collect();
        let g_coda = coda.iter().map(TriGrads::zeros_like).collect();
        let g_inj_scales = inj_scales.iter().map(|_| Buf::zeros(d)).collect();
        let g_engram_tables = engram_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_norm_f = Buf::zeros(d);

        let nm = cfg.use_normuon;
        let opt_emb = Opt1D::new(tok_emb.len());
        let opt_w_tail = Opt1D::new(w_tail.len());
        let opt_p_tail = Opt1D::new(p_tail.len());
        let opt_prelude = prelude.iter().map(|b| TriOpt::new(b, nm)).collect();
        let opt_core = core.iter().map(|b| TriOpt::new(b, nm)).collect();
        let opt_coda = coda.iter().map(|b| TriOpt::new(b, nm)).collect();
        let opt_inj_scales = inj_scales.iter().map(|_| Opt1D::new(d)).collect();
        let opt_engram_tables = engram_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let opt_norm_f = Opt1D::new(d);

        Self {
            cfg, tok_emb, w_tail, p_tail, tok_to_rank,
            prelude, core, coda, inj_scales,
            engram_tables, engram_n_slots, engram_hd, norm_f,
            g_emb, g_w_tail, g_p_tail, g_prelude, g_core, g_coda, g_inj_scales, g_engram_tables, g_norm_f,
            opt_emb, opt_w_tail, opt_p_tail, opt_prelude, opt_core, opt_coda, opt_inj_scales, opt_engram_tables, opt_norm_f,
            step_count: 0,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut p = self.tok_emb.len() + self.norm_f.len()
            + self.inj_scales.iter().map(|s| s.len()).sum::<usize>()
            + self.prelude.iter().map(|b| b.num_params()).sum::<usize>()
            + self.core.iter().map(|b| b.num_params()).sum::<usize>()
            + self.coda.iter().map(|b| b.num_params()).sum::<usize>()
            + self.engram_tables.iter().map(|t| t.len()).sum::<usize>();
        if self.cfg.adaptive_head > 0 { p += self.w_tail.len() + self.p_tail.len(); }
        p
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill(); self.g_w_tail.zero_fill(); self.g_p_tail.zero_fill();
        for g in &mut self.g_prelude { g.zero_fill(); }
        for g in &mut self.g_core { g.zero_fill(); }
        for g in &mut self.g_coda { g.zero_fill(); }
        for g in &mut self.g_inj_scales { g.zero_fill(); }
        for t in &mut self.g_engram_tables { t.zero_fill(); }
        self.g_norm_f.zero_fill();
    }

    fn fwd_block(b: &TriBlock, eraw: &Buf, x: &Buf, batch: usize, seq_len: usize, v_first: Option<&Buf>) -> (Buf, TriTape, Buf) {
        let rows = batch * seq_len;
        let d = b.dim;
        let (_, nh, hd) = engram_shape(d);
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, d);
        let mut vr_ret = Buf::uninit(v_raw.len());
        vr_ret.copy_range_from(0, &v_raw, 0, v_raw.len());

        let v_eff = if let Some(v1) = v_first {
            let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, rows, d);
            backend::axpy(&v_raw, &diff, 1.0)
        } else {
            let mut vc = Buf::uninit(v_raw.len());
            vc.copy_range_from(0, &v_raw, 0, v_raw.len());
            vc
        };

        // Strict unit-L2 normalized Q, K (frozen gamma=0.125 -> ||k_normed||_2 == 1.0 FOREVER!)
        // for Delta-Rule spectral stability; learned Q/K RMSNorm + RoPE for Local SWA!
        let unit_gamma = Buf::from_slice(&vec![0.125; b.head_dim]);
        let q_normed = backend::rmsnorm(&q_raw, &unit_gamma, rows * b.n_heads, b.head_dim, 1e-6);
        let k_normed = backend::rmsnorm(&k_raw, &unit_gamma, rows * b.n_heads, b.head_dim, 1e-6);
        let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let mut k_rot = backend::rmsnorm(&k_raw, &b.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        backend::rope_inplace_batched(&mut q_rot, batch, seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_inplace_batched(&mut k_rot, batch, seq_len, b.n_heads, b.head_dim, 0, 10000.0);

        // Tier 1: Local Exact SWA
        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, Some(b.swa_window));

        // Tier 2: Dynamic Working Memory (BF16 Tensor Core WY Gated Delta-Rule + RMSNorm!)
        let a_lin = backend::linear(&h1, &b.w_a, rows, d, b.n_heads);
        let alpha = backend::sigmoid_bias(&a_lin, &b.b_a, rows, b.n_heads);
        let b_lin = backend::linear(&h1, &b.w_b, rows, d, b.n_heads);
        let beta = backend::sigmoid_bias(&b_lin, &b.b_b, rows, b.n_heads);
        let (o_del_raw, s_ckpt) = backend::delta_fwp_fwd(&q_normed, &k_normed, &v_eff, &alpha, &beta, batch, seq_len, b.n_heads);
        let o_del = backend::rmsnorm(&o_del_raw, &b.norm_del, rows, d, 1e-6);

        // Input-dependent Per-Head Gate Fusion
        let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
        let gdel = backend::linear(&h1, &b.gate_del_w, rows, d, b.n_heads);
        let g_swa = backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
        let g_del = backend::head_gate_fwd(&o_del, &gdel, rows, b.n_heads, b.head_dim);
        let attn_out = backend::axpy(&g_swa, &g_del, 1.0);
        let proj = backend::linear(&attn_out, &b.out_proj_w, rows, d, d);
        let x1 = backend::axpy(x, &proj, 1.0);

        // Tier 3: 3d ReLU^2 FFN + Static Engram v2 Memory
        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let u = backend::linear(&h2, &b.w1, rows, d, b.ffn_w);
        let act = backend::relu2(&u);
        let mlp = backend::linear(&act, &b.w2, rows, b.ffn_w, d);
        let x2_a = backend::axpy(&x1, &mlp, 1.0);
        let e_l = backend::linear(eraw, &b.engram_proj, rows, nh * hd, d);
        let x2 = backend::ctx_gate_add_fwd(&x2_a, &h2, &e_l, &b.engram_gate, rows, d);

        let mut xc = Buf::uninit(x.len());
        xc.copy_range_from(0, x, 0, x.len());
        (x2, TriTape {
            batch, seq_len, x: xc, h1, q_raw, k_raw, v_raw, v_eff,
            q_normed, k_normed, q_rot, k_rot, alpha, beta, s_ckpt,
            o_swa, lse_swa, o_del_raw, o_del, gloc, gdel, attn_out, x1, h2, u, e_l,
        }, vr_ret)
    }

    #[allow(clippy::too_many_arguments)]
    fn bwd_block(
        b: &TriBlock, eraw: &Buf, t: &TriTape, dx2: &Buf, g: &mut TriGrads, d_eraw: &mut Buf,
        v_first: Option<&Buf>, mut dv_acc: Option<&mut Buf>, dv_in: Option<&Buf>,
    ) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let (_, nh, hd) = engram_shape(d);
        let (dh2_eg, de_l) = backend::ctx_gate_bwd(&t.h2, &t.e_l, &b.engram_gate, dx2, &mut g.engram_gate, rows, d);
        let de_r = backend::linear_backward(&de_l, eraw, &b.engram_proj, &mut g.engram_proj, rows, nh * hd, d);
        *d_eraw = backend::axpy(d_eraw, &de_r, 1.0);

        let act = backend::relu2(&t.u);
        let dact = backend::linear_backward(dx2, &act, &b.w2, &mut g.w2, rows, b.ffn_w, d);
        let du = backend::relu2_backward(&t.u, &dact);
        let dh2_ffn = backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, b.ffn_w);
        let dh2 = backend::axpy(&dh2_ffn, &dh2_eg, 1.0);

        let dx1_norm = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dx2, &dx1_norm, 1.0);

        let d_attn_out = backend::linear_backward(&dx1, &t.attn_out, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);
        let (do_swa, dgloc) = backend::head_gate_bwd(&t.o_swa, &t.gloc, &d_attn_out, rows, b.n_heads, b.head_dim);
        let (do_del, dgdel) = backend::head_gate_bwd(&t.o_del, &t.gdel, &d_attn_out, rows, b.n_heads, b.head_dim);
        let dh1_loc = backend::linear_backward(&dgloc, &t.h1, &b.gate_loc_w, &mut g.gate_loc_w, rows, d, b.n_heads);
        let dh1_del = backend::linear_backward(&dgdel, &t.h1, &b.gate_del_w, &mut g.gate_del_w, rows, d, b.n_heads);

        // SWA backward -> un-rotate dq_swa, dk_swa to Pre-RoPE space
        let (mut dq_swa, mut dk_swa, dv_swa) = backend::online_sdpa_backward_batched(
            &t.q_rot, &t.k_rot, &t.v_eff, &t.o_swa, &do_swa, &t.lse_swa,
            t.batch, t.seq_len, b.n_heads, b.head_dim, Some(b.swa_window),
        );
        backend::rope_backward_inplace_batched(&mut dq_swa, t.batch, t.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_backward_inplace_batched(&mut dk_swa, t.batch, t.seq_len, b.n_heads, b.head_dim, 0, 10000.0);

        // Delta-Rule backward (through norm_del + frozen unit-L2 norm!)
        let do_del_raw = backend::rmsnorm_backward(&t.o_del_raw, &b.norm_del, &do_del, &mut g.norm_del, rows, d, 1e-6);
        let (dq_del, dk_del, dv_del, dalpha, dbeta) = backend::delta_fwp_bwd(
            &t.q_normed, &t.k_normed, &t.v_eff, &t.alpha, &t.beta, &do_del_raw, &t.s_ckpt,
            t.batch, t.seq_len, b.n_heads,
        );
        let da_log = backend::sigmoid_bias_bwd(&t.alpha, &dalpha, &mut g.b_a, rows, b.n_heads);
        let dh1_a = backend::linear_backward(&da_log, &t.h1, &b.w_a, &mut g.w_a, rows, d, b.n_heads);
        let db_log = backend::sigmoid_bias_bwd(&t.beta, &dbeta, &mut g.b_b, rows, b.n_heads);
        let dh1_b = backend::linear_backward(&db_log, &t.h1, &b.w_b, &mut g.w_b, rows, d, b.n_heads);

        let unit_gamma = Buf::from_slice(&vec![0.125; b.head_dim]);
        let mut dummy_g = Buf::zeros(b.head_dim);
        let dq_raw_swa = backend::rmsnorm_backward(&t.q_raw, &b.q_norm, &dq_swa, &mut g.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let dk_raw_swa = backend::rmsnorm_backward(&t.k_raw, &b.k_norm, &dk_swa, &mut g.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let dq_raw_del = backend::rmsnorm_backward(&t.q_raw, &unit_gamma, &dq_del, &mut dummy_g, rows * b.n_heads, b.head_dim, 1e-6);
        let dk_raw_del = backend::rmsnorm_backward(&t.k_raw, &unit_gamma, &dk_del, &mut dummy_g, rows * b.n_heads, b.head_dim, 1e-6);
        let dq_raw = backend::axpy(&dq_raw_swa, &dq_raw_del, 1.0);
        let dk_raw = backend::axpy(&dk_raw_swa, &dk_raw_del, 1.0);
        let dv_eff = backend::axpy(&dv_swa, &dv_del, 1.0);
        let mut dv_raw = if let Some(v1) = v_first {
            let dv1 = backend::scaled_diff_backward(v1, &t.v_raw, &b.v_res_alpha, &dv_eff, &mut g.v_res_alpha, rows, d);
            if let Some(acc) = dv_acc.as_deref_mut() { *acc = backend::axpy(acc, &dv1, 1.0); }
            backend::axpy(&dv_eff, &dv1, -1.0)
        } else { dv_eff };
        if let Some(dvi) = dv_in { dv_raw = backend::axpy(&dv_raw, dvi, 1.0); }

        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
        let mut dh1 = backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
        dh1 = backend::axpy(&dh1, &dh1_loc, 1.0);
        dh1 = backend::axpy(&dh1, &dh1_del, 1.0);
        dh1 = backend::axpy(&dh1, &dh1_a, 1.0);
        dh1 = backend::axpy(&dh1, &dh1_b, 1.0);
        let dx_norm = backend::rmsnorm_backward(&t.x, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }

    pub fn forward_backward_batched_accum(
        &mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let vh = self.cfg.adaptive_head;

        let mut in_head_pos = Vec::new(); let mut in_head_idx = Vec::new();
        let mut in_tail_pos = Vec::new(); let mut in_tail_idx = Vec::new();
        let mut in_tail_emb: Option<Buf> = None;
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(rows * d);
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh { in_head_pos.push(pos as i32); in_head_idx.push(r as i32); }
                else { in_tail_pos.push(pos as i32); in_tail_idx.push((r - vh) as i32); }
            }
            if !in_head_idx.is_empty() { let he = backend::gather_rows(&self.tok_emb, &in_head_idx, d); backend::scatter_rows(&he, &in_head_pos, &mut out, d); }
            if !in_tail_idx.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &in_tail_idx, rt);
                let tproj = backend::linear(&te, &self.p_tail, in_tail_idx.len(), rt, d);
                backend::scatter_rows(&tproj, &in_tail_pos, &mut out, d);
                in_tail_emb = Some(te);
            }
            out
        };

        let eg_ids = hash_engram_v2(tokens, batch, seq_len, self.engram_n_slots);
        let eraw = gather_engram(&self.engram_tables, &eg_ids, rows, self.engram_hd);

        // 1. Prelude (2 unique layers)
        let mut pre_tapes = Vec::with_capacity(self.prelude.len());
        let mut v_first: Option<Buf> = None;
        for (i, b) in self.prelude.iter().enumerate() {
            let (nx, tape, vr) = Self::fwd_block(b, &eraw, &x, batch, seq_len, if i > 0 { v_first.as_ref() } else { None });
            x = nx;
            pre_tapes.push(tape);
            if i == 0 { v_first = Some(vr); }
        }
        let mut x_pre = Buf::uninit(x.len());
        x_pre.copy_range_from(0, &x, 0, x.len());

        // 2. Recurrent-Depth Core (2 unique layers looped CORE_LOOPS=3 times = 6 effective layers!)
        let mut core_tapes: Vec<Vec<TriTape>> = Vec::with_capacity(CORE_LOOPS);
        for k in 0..CORE_LOOPS {
            if k > 0 {
                // Input Re-Injection: x = x + inj_scales[k-1] * x_pre
                x = backend::vec_scale_add_fwd(&x, &x_pre, &self.inj_scales[k - 1], rows, d);
            }
            let mut loop_tapes = Vec::with_capacity(self.core.len());
            for b in &self.core {
                let (nx, tape, _) = Self::fwd_block(b, &eraw, &x, batch, seq_len, v_first.as_ref());
                x = nx;
                loop_tapes.push(tape);
            }
            core_tapes.push(loop_tapes);
        }

        // 3. Coda (2 unique layers)
        let mut coda_tapes = Vec::with_capacity(self.coda.len());
        for b in &self.coda {
            let (nx, tape, _) = Self::fwd_block(b, &eraw, &x, batch, seq_len, v_first.as_ref());
            x = nx;
            coda_tapes.push(tape);
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);

        let (loss, dh_f) = if vh == 0 {
            backend::lm_head_cross_entropy_backward_accum(&h_f, &self.tok_emb, targets, &mut self.g_emb, rows, d, v, loss_scale)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = v - vh;
            let mut head_tgts = Vec::with_capacity(rows);
            let mut tail_pos = Vec::new(); let mut tail_tgts = Vec::new();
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

        // === Exact BPTT Backward ===
        let mut dx = backend::rmsnorm_backward(&x, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        let mut dv_first_acc = Buf::zeros(rows * d);
        let mut d_eraw = Buf::zeros(rows * self.engram_tables.len() * self.engram_hd);
        let mut dx_pre_acc = Buf::zeros(rows * d);

        // Coda backward
        for i in (0..self.coda.len()).rev() {
            dx = Self::bwd_block(&self.coda[i], &eraw, &coda_tapes[i], &dx, &mut self.g_coda[i], &mut d_eraw, v_first.as_ref(), Some(&mut dv_first_acc), None);
        }

        // Recurrent Core backward (accumulates into shared g_core across all K loops!)
        for k in (0..CORE_LOOPS).rev() {
            for i in (0..self.core.len()).rev() {
                dx = Self::bwd_block(&self.core[i], &eraw, &core_tapes[k][i], &dx, &mut self.g_core[i], &mut d_eraw, v_first.as_ref(), Some(&mut dv_first_acc), None);
            }
            if k > 0 {
                let d_xpre = backend::vec_scale_bwd(&x_pre, &self.inj_scales[k - 1], &dx, &mut self.g_inj_scales[k - 1], rows, d);
                dx_pre_acc = backend::axpy(&dx_pre_acc, &d_xpre, 1.0);
            }
        }
        dx = backend::axpy(&dx, &dx_pre_acc, 1.0);

        // Prelude backward
        for i in (0..self.prelude.len()).rev() {
            dx = if i > 0 {
                Self::bwd_block(&self.prelude[i], &eraw, &pre_tapes[i], &dx, &mut self.g_prelude[i], &mut d_eraw, v_first.as_ref(), Some(&mut dv_first_acc), None)
            } else {
                Self::bwd_block(&self.prelude[i], &eraw, &pre_tapes[i], &dx, &mut self.g_prelude[i], &mut d_eraw, None, None, Some(&dv_first_acc))
            };
        }
        scatter_engram(&mut self.g_engram_tables, &eg_ids, &d_eraw, rows, self.engram_hd);

        if vh == 0 {
            backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        } else {
            let rt = self.cfg.tail_rank.max(64);
            if !in_head_pos.is_empty() { let dx_h = backend::gather_rows(&dx, &in_head_pos, d); backend::scatter_add_rows(&dx_h, &in_head_idx, &mut self.g_emb, d); }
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
        if self.cfg.adaptive_head > 0 { refs.push(&self.g_w_tail); refs.push(&self.g_p_tail); }
        for g in &self.g_inj_scales { refs.push(g); }
        for t in &self.g_engram_tables { refs.push(t); }
        for gs in [&self.g_prelude, &self.g_core, &self.g_coda] {
            for g in gs {
                refs.push(&g.norm1); refs.push(&g.qkv_w); refs.push(&g.q_norm); refs.push(&g.k_norm);
                refs.push(&g.v_res_alpha); refs.push(&g.w_a); refs.push(&g.b_a); refs.push(&g.w_b); refs.push(&g.b_b);
                refs.push(&g.norm_del); refs.push(&g.gate_loc_w); refs.push(&g.gate_del_w); refs.push(&g.out_proj_w);
                refs.push(&g.norm2); refs.push(&g.w1); refs.push(&g.w2);
                refs.push(&g.engram_proj); refs.push(&g.engram_gate);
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
        for ((o, p), g) in self.opt_inj_scales.iter_mut().zip(self.inj_scales.iter_mut()).zip(self.g_inj_scales.iter()) {
            o.step(p, g, lr, 0.0, s, eff);
        }
        for ((o, t), g) in self.opt_engram_tables.iter_mut().zip(self.engram_tables.iter_mut()).zip(self.g_engram_tables.iter()) {
            o.step(t, g, lr * 4.0, 0.0, s, eff);
        }
        for ((o, b), g) in self.opt_prelude.iter_mut().zip(self.prelude.iter_mut()).zip(self.g_prelude.iter()) { o.step(b, g, lr, wd, s, eff); }
        for ((o, b), g) in self.opt_core.iter_mut().zip(self.core.iter_mut()).zip(self.g_core.iter()) { o.step(b, g, lr, wd, s, eff); }
        for ((o, b), g) in self.opt_coda.iter_mut().zip(self.coda.iter_mut()).zip(self.g_coda.iter()) { o.step(b, g, lr, wd, s, eff); }
        gnorm
    }

    pub fn eval_loss(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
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
            if !hi.is_empty() { let he = backend::gather_rows(&self.tok_emb, &hi, d); backend::scatter_rows(&he, &hp, &mut out, d); }
            if !ti.is_empty() { let te = backend::gather_rows(&self.w_tail, &ti, rt); let tpj = backend::linear(&te, &self.p_tail, ti.len(), rt, d); backend::scatter_rows(&tpj, &tp, &mut out, d); }
            out
        };
        let eg_ids = hash_engram_v2(tokens, 1, l, self.engram_n_slots);
        let eraw = gather_engram(&self.engram_tables, &eg_ids, l, self.engram_hd);

        let mut v_first: Option<Buf> = None;
        for (i, b) in self.prelude.iter().enumerate() {
            let (nx, _, vr) = Self::fwd_block(b, &eraw, &x, 1, l, if i > 0 { v_first.as_ref() } else { None });
            x = nx;
            if i == 0 { v_first = Some(vr); }
        }
        let mut x_pre = Buf::uninit(x.len());
        x_pre.copy_range_from(0, &x, 0, x.len());
        for k in 0..CORE_LOOPS {
            if k > 0 { x = backend::vec_scale_add_fwd(&x, &x_pre, &self.inj_scales[k - 1], l, d); }
            for b in &self.core {
                let (nx, _, _) = Self::fwd_block(b, &eraw, &x, 1, l, v_first.as_ref());
                x = nx;
            }
        }
        for b in &self.coda {
            let (nx, _, _) = Self::fwd_block(b, &eraw, &x, 1, l, v_first.as_ref());
            x = nx;
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        if vh == 0 {
            let logits = backend::linear(&h_f, &self.tok_emb, l, d, self.cfg.vocab_size);
            backend::cross_entropy(&logits, targets, l, self.cfg.vocab_size).0
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = self.cfg.vocab_size - vh;
            let mut head_tgts = Vec::with_capacity(l);
            let mut tail_pos = Vec::new(); let mut tail_tgts = Vec::new();
            for (pos, &tgt) in targets.iter().enumerate() {
                let r = self.tok_to_rank[tgt];
                if r < vh { head_tgts.push(r); }
                else { head_tgts.push(vh); tail_pos.push(pos as i32); tail_tgts.push(r - vh); }
            }
            let logits_h = backend::linear(&h_f, &self.tok_emb, l, d, vh + 1);
            let mut total_loss = backend::cross_entropy(&logits_h, &head_tgts, l, vh + 1).0;
            let n_tail = tail_pos.len();
            if n_tail > 0 {
                let tail_frac = (n_tail as f32) / (l as f32);
                let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
                let logits_t = backend::linear(&z_tail, &self.w_tail, n_tail, rt, vt);
                total_loss += backend::cross_entropy(&logits_t, &tail_tgts, n_tail, vt).0 * tail_frac;
            }
            total_loss
        }
    }

    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut r: Vec<&Buf> = vec![&self.tok_emb, &self.w_tail, &self.p_tail, &self.norm_f];
        self.opt_emb.push_refs(&mut r); self.opt_w_tail.push_refs(&mut r);
        self.opt_p_tail.push_refs(&mut r); self.opt_norm_f.push_refs(&mut r);
        for (s, o) in self.inj_scales.iter().zip(self.opt_inj_scales.iter()) { r.push(s); o.push_refs(&mut r); }
        for (t, o) in self.engram_tables.iter().zip(self.opt_engram_tables.iter()) { r.push(t); o.push_refs(&mut r); }
        for (bs, os) in [(&self.prelude, &self.opt_prelude), (&self.core, &self.opt_core), (&self.coda, &self.opt_coda)] {
            for (b, o) in bs.iter().zip(os.iter()) {
                r.push(&b.norm1); r.push(&b.qkv_w); r.push(&b.q_norm); r.push(&b.k_norm); r.push(&b.v_res_alpha);
                r.push(&b.w_a); r.push(&b.b_a); r.push(&b.w_b); r.push(&b.b_b);
                r.push(&b.norm_del); r.push(&b.gate_loc_w); r.push(&b.gate_del_w); r.push(&b.out_proj_w);
                r.push(&b.norm2); r.push(&b.w1); r.push(&b.w2); r.push(&b.engram_proj); r.push(&b.engram_gate);
                o.norm1.push_refs(&mut r); o.qkv_w.push_refs(&mut r); o.q_norm.push_refs(&mut r); o.k_norm.push_refs(&mut r);
                o.v_res_alpha.push_refs(&mut r); o.w_a.push_refs(&mut r); o.b_a.push_refs(&mut r); o.w_b.push_refs(&mut r); o.b_b.push_refs(&mut r);
                o.norm_del.push_refs(&mut r); o.gate_loc_w.push_refs(&mut r); o.gate_del_w.push_refs(&mut r); o.out_proj_w.push_refs(&mut r);
                o.norm2.push_refs(&mut r); o.w1.push_refs(&mut r); o.w2.push_refs(&mut r);
                o.engram_proj.push_refs(&mut r); o.engram_gate.push_refs(&mut r);
            }
        }
        r
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut r: Vec<&mut Buf> = vec![&mut self.tok_emb, &mut self.w_tail, &mut self.p_tail, &mut self.norm_f];
        self.opt_emb.push_mut(&mut r); self.opt_w_tail.push_mut(&mut r);
        self.opt_p_tail.push_mut(&mut r); self.opt_norm_f.push_mut(&mut r);
        for (s, o) in self.inj_scales.iter_mut().zip(self.opt_inj_scales.iter_mut()) { r.push(s); o.push_mut(&mut r); }
        for (t, o) in self.engram_tables.iter_mut().zip(self.opt_engram_tables.iter_mut()) { r.push(t); o.push_mut(&mut r); }
        for (bs, os) in [(&mut self.prelude, &mut self.opt_prelude), (&mut self.core, &mut self.opt_core), (&mut self.coda, &mut self.opt_coda)] {
            for (b, o) in bs.iter_mut().zip(os.iter_mut()) {
                r.push(&mut b.norm1); r.push(&mut b.qkv_w); r.push(&mut b.q_norm); r.push(&mut b.k_norm); r.push(&mut b.v_res_alpha);
                r.push(&mut b.w_a); r.push(&mut b.b_a); r.push(&mut b.w_b); r.push(&mut b.b_b);
                r.push(&mut b.norm_del); r.push(&mut b.gate_loc_w); r.push(&mut b.gate_del_w); r.push(&mut b.out_proj_w);
                r.push(&mut b.norm2); r.push(&mut b.w1); r.push(&mut b.w2); r.push(&mut b.engram_proj); r.push(&mut b.engram_gate);
                o.norm1.push_mut(&mut r); o.qkv_w.push_mut(&mut r); o.q_norm.push_mut(&mut r); o.k_norm.push_mut(&mut r);
                o.v_res_alpha.push_mut(&mut r); o.w_a.push_mut(&mut r); o.b_a.push_mut(&mut r); o.w_b.push_mut(&mut r); o.b_b.push_mut(&mut r);
                o.norm_del.push_mut(&mut r); o.gate_loc_w.push_mut(&mut r); o.gate_del_w.push_mut(&mut r); o.out_proj_w.push_mut(&mut r);
                o.norm2.push_mut(&mut r); o.w1.push_mut(&mut r); o.w2.push_mut(&mut r);
                o.engram_proj.push_mut(&mut r); o.engram_gate.push_mut(&mut r);
            }
        }
        r
    }
}
