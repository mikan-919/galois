//! Gated-DSCA × Engram v2 × DeepSeek mHC (Manifold-Constrained Hyper-Connections, n=4 streams):
//!   - Expands residual stream from [rows, d] -> [rows, 4, d] (4 parallel information highways!)
//!   - Every Attention and FFN+Engram sub-layer still runs at exact width d (~0% extra FLOPs, +0.0004M params!)
//!   - Stream mixing matrix H_res in R^{4x4} is projected onto the Birkhoff polytope (Doubly Stochastic)
//!     via 10-step Sinkhorn-Knopp with exact reverse-mode analytical gradients -> guaranteed spectral norm <= 1!

use crate::backend::{self, Buf};
use crate::model::{ModelConfig, Rng};

const SINKHORN_ITERS: usize = 10;

fn engram_shape(dim: usize) -> (usize, usize, usize) {
    if dim >= 768 { (131072, 4, 48) } else { (65536, 4, 32) }
}

fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

/// Exact 10-step Sinkhorn-Knopp forward & reverse-mode backward on a 4x4 matrix.
struct SinkhornCache {
    p0: [f32; 16],
    b_hist: [[f32; 16]; SINKHORN_ITERS],
    p_hist: [[f32; 16]; SINKHORN_ITERS],
    r_hist: [[f32; 4]; SINKHORN_ITERS],
    c_hist: [[f32; 4]; SINKHORN_ITERS],
}

fn sinkhorn_fwd(m: &[f32; 16]) -> ([f32; 16], SinkhornCache) {
    let mut mx = f32::NEG_INFINITY;
    for &v in m { if v > mx { mx = v; } }
    let mut p0 = [0.0f32; 16];
    for i in 0..16 { p0[i] = (m[i] - mx).exp(); }
    let mut p = p0;
    let mut b_hist = [[0.0f32; 16]; SINKHORN_ITERS];
    let mut p_hist = [[0.0f32; 16]; SINKHORN_ITERS];
    let mut r_hist = [[0.0f32; 4]; SINKHORN_ITERS];
    let mut c_hist = [[0.0f32; 4]; SINKHORN_ITERS];
    for it in 0..SINKHORN_ITERS {
        let mut b = [0.0f32; 16];
        for i in 0..4 {
            let rs = (p[i * 4] + p[i * 4 + 1] + p[i * 4 + 2] + p[i * 4 + 3]).max(1e-12);
            r_hist[it][i] = rs;
            for j in 0..4 { b[i * 4 + j] = p[i * 4 + j] / rs; }
        }
        b_hist[it] = b;
        for j in 0..4 {
            let cs = (b[j] + b[4 + j] + b[8 + j] + b[12 + j]).max(1e-12);
            c_hist[it][j] = cs;
            for i in 0..4 { p[i * 4 + j] = b[i * 4 + j] / cs; }
        }
        p_hist[it] = p;
    }
    (p, SinkhornCache { p0, b_hist, p_hist, r_hist, c_hist })
}

fn sinkhorn_bwd(dp_out: &[f32; 16], cache: &SinkhornCache) -> [f32; 16] {
    let mut dp = *dp_out;
    for it in (0..SINKHORN_ITERS).rev() {
        let mut db = [0.0f32; 16];
        for j in 0..4 {
            let mut dot = 0.0f32;
            for i in 0..4 { dot += dp[i * 4 + j] * cache.p_hist[it][i * 4 + j]; }
            let inv_c = 1.0 / cache.c_hist[it][j];
            for i in 0..4 { db[i * 4 + j] = (dp[i * 4 + j] - dot) * inv_c; }
        }
        let mut da = [0.0f32; 16];
        for i in 0..4 {
            let mut dot = 0.0f32;
            for j in 0..4 { dot += db[i * 4 + j] * cache.b_hist[it][i * 4 + j]; }
            let inv_r = 1.0 / cache.r_hist[it][i];
            for j in 0..4 { da[i * 4 + j] = (db[i * 4 + j] - dot) * inv_r; }
        }
        dp = da;
    }
    let mut dm = [0.0f32; 16];
    for i in 0..16 { dm[i] = dp[i] * cache.p0[i]; }
    dm
}

/// Tiny 24-float CPU-resident mHC sublayer module (zero GPU optimizer overhead!)
struct MhcSub {
    theta_pre: [f32; 4],
    theta_post: [f32; 4],
    m_res: [f32; 16],
    g_pre: [f32; 4],
    g_post: [f32; 4],
    g_res: [f32; 16],
    m_pre: [f32; 4], v_pre: [f32; 4],
    m_post: [f32; 4], v_post: [f32; 4],
    m_mres: [f32; 16], v_mres: [f32; 16],
}

impl MhcSub {
    fn new(rng: &mut Rng) -> Self {
        let noise = rng.normal_buf(24, 0.05).to_vec();
        let mut theta_pre = [-1.0986f32; 4]; // sigmoid(-1.0986) = 0.25
        let mut theta_post = [0.0f32; 4];    // 2*sigmoid(0.0) = 1.0
        let mut m_res = [0.0f32; 16];
        for i in 0..4 {
            theta_pre[i] += noise[i];
            theta_post[i] += noise[4 + i];
            for j in 0..4 {
                m_res[i * 4 + j] = (if i == j { 3.0 } else { 0.0 }) + noise[8 + i * 4 + j];
            }
        }
        Self {
            theta_pre, theta_post, m_res,
            g_pre: [0.0; 4], g_post: [0.0; 4], g_res: [0.0; 16],
            m_pre: [0.0; 4], v_pre: [0.0; 4],
            m_post: [0.0; 4], v_post: [0.0; 4],
            m_mres: [0.0; 16], v_mres: [0.0; 16],
        }
    }
    fn zero_grad(&mut self) {
        self.g_pre = [0.0; 4]; self.g_post = [0.0; 4]; self.g_res = [0.0; 16];
    }
    fn eval_params(&self) -> ([f32; 4], [f32; 20], SinkhornCache) {
        let mut h_pre = [0.0f32; 4];
        let mut h_and_hp = [0.0f32; 20];
        let (h_res, cache) = sinkhorn_fwd(&self.m_res);
        h_and_hp[..16].copy_from_slice(&h_res);
        for i in 0..4 {
            h_pre[i] = sigmoid(self.theta_pre[i]);
            h_and_hp[16 + i] = 2.0 * sigmoid(self.theta_post[i]);
        }
        (h_pre, h_and_hp, cache)
    }
    fn accum_grads(&mut self, dh_pre: &[f32], dg_post: &[f32], cache: &SinkhornCache) {
        for i in 0..4 {
            let sp = sigmoid(self.theta_pre[i]);
            self.g_pre[i] += dh_pre[i] * sp * (1.0 - sp);
            let sq = sigmoid(self.theta_post[i]);
            self.g_post[i] += dg_post[16 + i] * 2.0 * sq * (1.0 - sq);
        }
        let mut dh_res = [0.0f32; 16];
        dh_res.copy_from_slice(&dg_post[..16]);
        let dm = sinkhorn_bwd(&dh_res, cache);
        for i in 0..16 { self.g_res[i] += dm[i]; }
    }
    fn step(&mut self, lr: f32, s: usize, eff: f32) {
        let b1 = 0.9f32; let b2 = 0.95f32; let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(s as i32);
        let bc2 = 1.0 - b2.powi(s as i32);
        let mhc_lr = lr * 2.0; // slightly faster adaptation for tiny 24-param routing
        let upd = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32]| {
            for i in 0..p.len() {
                let gi = g[i] * eff;
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                p[i] -= mhc_lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
            }
        };
        upd(&mut self.theta_pre, &self.g_pre, &mut self.m_pre, &mut self.v_pre);
        upd(&mut self.theta_post, &self.g_post, &mut self.m_post, &mut self.v_post);
        upd(&mut self.m_res, &self.g_res, &mut self.m_mres, &mut self.v_mres);
    }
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

fn hash_engram_v2(tokens: &[usize], batch: usize, seq_len: usize, n_slots: usize) -> Vec<i32> {
    let rows = batch * seq_len;
    let mask = (n_slots - 1) as u64;
    let mut idx4 = vec![0i32; 4 * rows];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            let r = base + t;
            let t0 = tokens[r] as u64;
            let t1 = if t >= 1 { tokens[r - 1] as u64 } else { 0x9E37_79B9u64 };
            let t2 = if t >= 2 { tokens[r - 2] as u64 } else { 0xBF58_476Du64 };
            let ha = (t1.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let hb = (t1.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ t0.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let h3 = (t2.wrapping_mul(0x94D0_49BB_1331_11EB) ^ t1.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            let hs = (t2.wrapping_mul(0xA076_1D64_78BD_642F) ^ t0.wrapping_mul(0xE703_7ED1_A0B4_28DB)).wrapping_mul(0x8EBC_6AF0_9C88_C6E3);
            idx4[r] = ((ha >> 16) & mask) as i32;
            idx4[rows + r] = ((hb >> 16) & mask) as i32;
            idx4[2 * rows + r] = ((h3 >> 16) & mask) as i32;
            idx4[3 * rows + r] = ((hs >> 16) & mask) as i32;
        }
    }
    idx4
}

fn gather_engram(tables: &[Buf], idx4: &[i32], rows: usize, hd: usize) -> Buf {
    backend::engram4_gather(tables, idx4, rows, hd)
}

fn scatter_engram(gtables: &mut [Buf], idx4: &[i32], de_raw: &Buf, rows: usize, hd: usize) {
    backend::engram4_scatter_add(gtables, idx4, de_raw, rows, hd);
}

struct MhcBlock {
    dim: usize, n_heads: usize, head_dim: usize, swa_window: usize, blk_sz: usize,
    mhc_attn: MhcSub,
    mhc_ffn: MhcSub,
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    gate_loc_w: Buf, gate_glb_w: Buf, out_proj_w: Buf,
    norm2: Buf, w1: Buf, w2: Buf, engram_proj: Buf, engram_gate: Buf,
}

impl MhcBlock {
    fn new(dim: usize, n_heads: usize, swa_window: usize, blk_sz: usize, rng: &mut Rng) -> Self {
        let head_dim = dim / n_heads;
        let (_, nh, hd) = engram_shape(dim);
        Self {
            dim, n_heads, head_dim, swa_window, blk_sz,
            mhc_attn: MhcSub::new(rng),
            mhc_ffn: MhcSub::new(rng),
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, 0.02),
            q_norm: Buf::from_slice(&vec![1.0; head_dim]),
            k_norm: Buf::from_slice(&vec![1.0; head_dim]),
            v_res_alpha: Buf::from_slice(&vec![0.1; dim]),
            gate_loc_w: rng.normal_buf(n_heads * dim, 0.02),
            gate_glb_w: rng.normal_buf(n_heads * dim, 0.02),
            out_proj_w: rng.normal_buf(dim * dim, 0.02),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(2 * dim * dim, 0.02),
            w2: rng.normal_buf(dim * 2 * dim, 0.02),
            engram_proj: rng.normal_buf(dim * (nh * hd), 0.02),
            engram_gate: Buf::from_slice(&vec![0.25; dim]),
        }
    }
    fn num_params(&self) -> usize {
        48 + self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.v_res_alpha.len() + self.gate_loc_w.len() + self.gate_glb_w.len()
            + self.out_proj_w.len() + self.norm2.len() + self.w1.len() + self.w2.len()
            + self.engram_proj.len() + self.engram_gate.len()
    }
}

struct MhcGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    gate_loc_w: Buf, gate_glb_w: Buf, out_proj_w: Buf,
    norm2: Buf, w1: Buf, w2: Buf, engram_proj: Buf, engram_gate: Buf,
}
impl MhcGrads {
    fn zeros_like(b: &MhcBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
            gate_loc_w: Buf::zeros(b.gate_loc_w.len()), gate_glb_w: Buf::zeros(b.gate_glb_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()), w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
            engram_proj: Buf::zeros(b.engram_proj.len()), engram_gate: Buf::zeros(b.engram_gate.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.v_res_alpha.zero_fill(); self.gate_loc_w.zero_fill(); self.gate_glb_w.zero_fill();
        self.out_proj_w.zero_fill(); self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
        self.engram_proj.zero_fill(); self.engram_gate.zero_fill();
    }
}

struct MhcOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, v_res_alpha: Opt1D,
    gate_loc_w: Opt1D, gate_glb_w: Opt1D, out_proj_w: Opt2D,
    norm2: Opt1D, w1: Opt2D, w2: Opt2D, engram_proj: Opt2D, engram_gate: Opt1D,
}
impl MhcOpt {
    fn new(b: &MhcBlock, nm: bool) -> Self {
        let d = b.dim;
        let (_, nh, hd) = engram_shape(d);
        Self {
            norm1: Opt1D::new(d), qkv_w: Opt2D::new(3 * d, d, nm),
            q_norm: Opt1D::new(b.head_dim), k_norm: Opt1D::new(b.head_dim),
            v_res_alpha: Opt1D::new(d), gate_loc_w: Opt1D::new(b.gate_loc_w.len()),
            gate_glb_w: Opt1D::new(b.gate_glb_w.len()), out_proj_w: Opt2D::new(d, d, nm),
            norm2: Opt1D::new(d), w1: Opt2D::new(2 * d, d, nm), w2: Opt2D::new(d, 2 * d, nm),
            engram_proj: Opt2D::new(d, nh * hd, nm), engram_gate: Opt1D::new(d),
        }
    }
    fn step(&mut self, b: &mut MhcBlock, g: &MhcGrads, lr: f32, wd: f32, s: usize, eff: f32) {
        b.mhc_attn.step(lr, s, eff);
        b.mhc_ffn.step(lr, s, eff);
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.v_res_alpha.step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
        self.gate_loc_w.step(&mut b.gate_loc_w, &g.gate_loc_w, lr, wd, s, eff);
        self.gate_glb_w.step(&mut b.gate_glb_w, &g.gate_glb_w, lr, wd, s, eff);
        self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
        self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
        self.engram_proj.step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff);
        self.engram_gate.step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
    }
}

struct MhcTape {
    batch: usize, seq_len: usize,
    x_stream_in_bf16: Buf, h1_16: (Buf, usize),
    h_pre1: [f32; 4], h_and_hp1: [f32; 20], sk1: SinkhornCache,
    q_raw_16: (Buf, usize), k_raw_16: (Buf, usize), v_raw_16: (Buf, usize),
    q_rot_16: (Buf, usize), k_rot_16: (Buf, usize),
    o_swa_16: (Buf, usize), lse_swa: Buf, kb: Buf, vb: Buf, o_lm_16: (Buf, usize), lse_lm: Buf,
    gloc: Buf, gglb: Buf, attn_out_16: (Buf, usize), y_attn_16: (Buf, usize),
    x_stream_mid_bf16: Buf, h2_16: (Buf, usize),
    h_pre2: [f32; 4], h_and_hp2: [f32; 20], sk2: SinkhornCache,
    u_16: (Buf, usize), e_l_16: (Buf, usize), y_ffn_16: (Buf, usize),
}

pub struct MhcDscaTrainer {
    pub cfg: ModelConfig,
    pub tok_emb: Buf, pub w_tail: Buf, pub p_tail: Buf,
    pub tok_to_rank: Vec<usize>,
    blocks: Vec<MhcBlock>,
    engram_tables: Vec<Buf>, engram_n_slots: usize, engram_hd: usize,
    norm_f: Buf,

    g_emb: Buf, g_w_tail: Buf, g_p_tail: Buf,
    g_blocks: Vec<MhcGrads>, g_engram_tables: Vec<Buf>, g_norm_f: Buf,
    opt_emb: Opt1D, opt_w_tail: Opt1D, opt_p_tail: Opt1D,
    opt_blocks: Vec<MhcOpt>, opt_engram_tables: Vec<Opt1D>, opt_norm_f: Opt1D,
    pub step_count: usize,
}

impl MhcDscaTrainer {
    pub fn new(cfg: ModelConfig, seed: u64, tok_to_rank: Vec<usize>) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.dim;
        let (tok_emb, w_tail, p_tail) = if cfg.adaptive_head > 0 {
            let vh = cfg.adaptive_head; let vt = cfg.vocab_size - vh; let rt = cfg.tail_rank.max(64);
            (rng.normal_buf((vh + 1) * d, 0.02), rng.normal_buf(vt * rt, 0.02), rng.normal_buf(d * rt, 0.02))
        } else {
            (rng.normal_buf(cfg.vocab_size * d, 0.02), Buf::zeros(1), Buf::zeros(1))
        };
        let swa_w = cfg.swa_window.unwrap_or(256);
        let blk_sz = if swa_w >= 256 { 32 } else { 16 };
        let blocks: Vec<MhcBlock> = (0..cfg.n_layers).map(|_| MhcBlock::new(d, cfg.n_heads, swa_w, blk_sz, &mut rng)).collect();
        let (engram_n_slots, nh, engram_hd) = engram_shape(d);
        let engram_tables: Vec<Buf> = (0..nh).map(|_| rng.normal_buf(engram_n_slots * engram_hd, 0.02)).collect();
        let norm_f = Buf::from_slice(&vec![1.0; d]);

        let g_emb = Buf::zeros(tok_emb.len()); let g_w_tail = Buf::zeros(w_tail.len()); let g_p_tail = Buf::zeros(p_tail.len());
        let g_blocks = blocks.iter().map(MhcGrads::zeros_like).collect();
        let g_engram_tables = engram_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_norm_f = Buf::zeros(d);

        let opt_emb = Opt1D::new(tok_emb.len()); let opt_w_tail = Opt1D::new(w_tail.len()); let opt_p_tail = Opt1D::new(p_tail.len());
        let opt_blocks = blocks.iter().map(|b| MhcOpt::new(b, cfg.use_normuon)).collect();
        let opt_engram_tables = engram_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let opt_norm_f = Opt1D::new(d);

        Self {
            cfg, tok_emb, w_tail, p_tail, tok_to_rank, blocks, engram_tables, engram_n_slots, engram_hd, norm_f,
            g_emb, g_w_tail, g_p_tail, g_blocks, g_engram_tables, g_norm_f,
            opt_emb, opt_w_tail, opt_p_tail, opt_blocks, opt_engram_tables, opt_norm_f, step_count: 0,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut p = self.tok_emb.len() + self.norm_f.len()
            + self.blocks.iter().map(|b| b.num_params()).sum::<usize>()
            + self.engram_tables.iter().map(|t| t.len()).sum::<usize>();
        if self.cfg.adaptive_head > 0 { p += self.w_tail.len() + self.p_tail.len(); }
        p
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill(); self.g_w_tail.zero_fill(); self.g_p_tail.zero_fill();
        for b in &mut self.blocks { b.mhc_attn.zero_grad(); b.mhc_ffn.zero_grad(); }
        for g in &mut self.g_blocks { g.zero_fill(); }
        for t in &mut self.g_engram_tables { t.zero_fill(); }
        self.g_norm_f.zero_fill();
    }

    fn fwd_block(b: &MhcBlock, eraw: &Buf, x_stream_bf16: &Buf, batch: usize, seq_len: usize, v_first: Option<&Buf>) -> (Buf, MhcTape, Buf) {
        let rows = batch * seq_len;
        let d = b.dim;
        let (_, nh, hd) = engram_shape(d);

        // --- Sub-layer 1: BF16-Native mHC Pre -> Gated-DSCA Attention -> BF16-Native mHC Post ---
        let (h_pre1, h_and_hp1, sk1) = b.mhc_attn.eval_params();
        let x_in1 = backend::mhc_pre_fwd_bf16(x_stream_bf16, &h_pre1, rows, d);
        let h1 = backend::rmsnorm(&x_in1, &b.norm1, rows, d, 1e-6);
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
        let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let mut k_rot = backend::rmsnorm(&k_raw, &b.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        backend::rope_inplace_batched(&mut q_rot, batch, seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_inplace_batched(&mut k_rot, batch, seq_len, b.n_heads, b.head_dim, 0, 10000.0);

        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, Some(b.swa_window));
        let (kb, vb, o_lm, lse_lm) = backend::landmark_attn_fwd(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, b.blk_sz);
        let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
        let gglb = backend::linear(&h1, &b.gate_glb_w, rows, d, b.n_heads);
        let g_swa = backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
        let g_lm = backend::head_gate_fwd(&o_lm, &gglb, rows, b.n_heads, b.head_dim);
        let attn_out = backend::axpy(&g_swa, &g_lm, 1.0);
        let y_attn = backend::linear(&attn_out, &b.out_proj_w, rows, d, d);
        let x_stream_mid_bf16 = backend::mhc_post_fwd_bf16(x_stream_bf16, &y_attn, &h_and_hp1, rows, d);

        // --- Sub-layer 2: BF16-Native mHC Pre -> 2d ReLU^2 + Engram v2 -> BF16-Native mHC Post ---
        let (h_pre2, h_and_hp2, sk2) = b.mhc_ffn.eval_params();
        let x_in2 = backend::mhc_pre_fwd_bf16(&x_stream_mid_bf16, &h_pre2, rows, d);
        let h2 = backend::rmsnorm(&x_in2, &b.norm2, rows, d, 1e-6);
        let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
        let act = backend::relu2(&u);
        let mlp = backend::linear(&act, &b.w2, rows, 2 * d, d);
        let e_l = backend::linear(eraw, &b.engram_proj, rows, nh * hd, d);
        let y_ffn = backend::ctx_gate_add_fwd(&mlp, &h2, &e_l, &b.engram_gate, rows, d);
        let x_stream_out_bf16 = backend::mhc_post_fwd_bf16(&x_stream_mid_bf16, &y_ffn, &h_and_hp2, rows, d);

        let mut xs_in_bf16 = Buf::uninit(x_stream_bf16.len());
        xs_in_bf16.copy_range_from(0, x_stream_bf16, 0, x_stream_bf16.len());
        (x_stream_out_bf16, MhcTape {
            batch, seq_len,
            x_stream_in_bf16: xs_in_bf16,
            h1_16: backend::pack_bf16(&h1),
            h_pre1, h_and_hp1, sk1,
            q_raw_16: backend::pack_bf16(&q_raw),
            k_raw_16: backend::pack_bf16(&k_raw),
            v_raw_16: backend::pack_bf16(&v_raw),
            q_rot_16: backend::pack_bf16(&q_rot),
            k_rot_16: backend::pack_bf16(&k_rot),
            o_swa_16: backend::pack_bf16(&o_swa),
            lse_swa, kb, vb,
            o_lm_16: backend::pack_bf16(&o_lm),
            lse_lm, gloc, gglb,
            attn_out_16: backend::pack_bf16(&attn_out),
            y_attn_16: backend::pack_bf16(&y_attn),
            x_stream_mid_bf16,
            h2_16: backend::pack_bf16(&h2),
            h_pre2, h_and_hp2, sk2,
            u_16: backend::pack_bf16(&u),
            e_l_16: backend::pack_bf16(&e_l),
            y_ffn_16: backend::pack_bf16(&y_ffn),
        }, vr_ret)
    }

    #[allow(clippy::too_many_arguments)]
    fn bwd_block(
        b: &MhcBlock, layer_idx: usize, eraw: &Buf, t: &MhcTape, dx_stream_out_bf16: &Buf,
        g: &mut MhcGrads, d_eraw: &mut Buf, mhc_grad_dev: &mut Buf,
        v_first: Option<&Buf>, mut dv_acc: Option<&mut Buf>, dv_in: Option<&Buf>,
    ) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let (_, nh, hd) = engram_shape(d);
        let base_off = layer_idx * 48;

        // --- Sub-layer 2 backward (BF16-Native mHC!) ---
        let y_ffn = backend::unpack_bf16(&t.y_ffn_16);
        let x_in2 = backend::mhc_pre_fwd_bf16(&t.x_stream_mid_bf16, &t.h_pre2, rows, d);
        let h2 = backend::unpack_bf16(&t.h2_16);
        let e_l = backend::unpack_bf16(&t.e_l_16);
        let u = backend::unpack_bf16(&t.u_16);

        let (mut dx_mid_bf16, dy_ffn) = backend::mhc_post_bwd_bf16(&t.x_stream_mid_bf16, &y_ffn, dx_stream_out_bf16, &t.h_and_hp2, mhc_grad_dev, base_off + 28, rows, d);
        let (dh2_eg, de_l) = backend::ctx_gate_bwd(&h2, &e_l, &b.engram_gate, &dy_ffn, &mut g.engram_gate, rows, d);
        let de_r = backend::linear_backward(&de_l, eraw, &b.engram_proj, &mut g.engram_proj, rows, nh * hd, d);
        *d_eraw = backend::axpy(d_eraw, &de_r, 1.0);

        let act = backend::relu2(&u);
        let dact = backend::linear_backward(&dy_ffn, &act, &b.w2, &mut g.w2, rows, 2 * d, d);
        let du = backend::relu2_backward(&u, &dact);
        let dh2_ffn = backend::linear_backward_bf16_x(&du, &t.h2_16, &b.w1, &mut g.w1, rows, d, 2 * d);
        let dh2 = backend::axpy(&dh2_ffn, &dh2_eg, 1.0);
        let dx_in2 = backend::rmsnorm_backward(&x_in2, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        backend::mhc_pre_bwd_bf16(&t.x_stream_mid_bf16, &dx_in2, &t.h_pre2, &mut dx_mid_bf16, mhc_grad_dev, base_off + 24, rows, d);

        // --- Sub-layer 1 backward ---
        let y_attn = backend::unpack_bf16(&t.y_attn_16);
        let o_swa = backend::unpack_bf16(&t.o_swa_16);
        let o_lm = backend::unpack_bf16(&t.o_lm_16);
        let x_in1 = backend::mhc_pre_fwd_bf16(&t.x_stream_in_bf16, &t.h_pre1, rows, d);

        let (mut dx_in_stream_bf16, dy_attn) = backend::mhc_post_bwd_bf16(&t.x_stream_in_bf16, &y_attn, &dx_mid_bf16, &t.h_and_hp1, mhc_grad_dev, base_off + 4, rows, d);
        let d_attn_out = backend::linear_backward_bf16_x(&dy_attn, &t.attn_out_16, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);
        let (do_swa, dgloc) = backend::head_gate_bwd(&o_swa, &t.gloc, &d_attn_out, rows, b.n_heads, b.head_dim);
        let (do_lm, dgglb) = backend::head_gate_bwd(&o_lm, &t.gglb, &d_attn_out, rows, b.n_heads, b.head_dim);
        let dh1_loc = backend::linear_backward_bf16_x(&dgloc, &t.h1_16, &b.gate_loc_w, &mut g.gate_loc_w, rows, d, b.n_heads);
        let dh1_glb = backend::linear_backward_bf16_x(&dgglb, &t.h1_16, &b.gate_glb_w, &mut g.gate_glb_w, rows, d, b.n_heads);

        let q_raw = backend::unpack_bf16(&t.q_raw_16);
        let k_raw = backend::unpack_bf16(&t.k_raw_16);
        let v_raw = backend::unpack_bf16(&t.v_raw_16);
        let v_eff = if let Some(v1) = v_first {
            let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, rows, d);
            backend::axpy(&v_raw, &diff, 1.0)
        } else {
            let mut vc = Buf::uninit(v_raw.len());
            vc.copy_range_from(0, &v_raw, 0, v_raw.len());
            vc
        };
        let q_rot = backend::unpack_bf16(&t.q_rot_16);
        let k_rot = backend::unpack_bf16(&t.k_rot_16);

        let (dq_swa, mut dk_swa, mut dv_swa) = backend::online_sdpa_backward_batched(
            &q_rot, &k_rot, &v_eff, &o_swa, &do_swa, &t.lse_swa,
            t.batch, t.seq_len, b.n_heads, b.head_dim, Some(b.swa_window),
        );
        let dq_lm = backend::landmark_attn_bwd(
            &q_rot, &t.kb, &t.vb, &o_lm, &do_lm, &t.lse_lm,
            &mut dk_swa, &mut dv_swa, t.batch, t.seq_len, b.n_heads, b.head_dim, b.blk_sz,
        );
        let mut dq_rot = backend::axpy(&dq_swa, &dq_lm, 1.0);
        backend::rope_backward_inplace_batched(&mut dq_rot, t.batch, t.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_backward_inplace_batched(&mut dk_swa, t.batch, t.seq_len, b.n_heads, b.head_dim, 0, 10000.0);

        let dq_raw = backend::rmsnorm_backward(&q_raw, &b.q_norm, &dq_rot, &mut g.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&k_raw, &b.k_norm, &dk_swa, &mut g.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let mut dv_raw = if let Some(v1) = v_first {
            let dv1 = backend::scaled_diff_backward(v1, &v_raw, &b.v_res_alpha, &dv_swa, &mut g.v_res_alpha, rows, d);
            if let Some(acc) = dv_acc.as_deref_mut() { *acc = backend::axpy(acc, &dv1, 1.0); }
            backend::axpy(&dv_swa, &dv1, -1.0)
        } else { dv_swa };
        if let Some(dvi) = dv_in { dv_raw = backend::axpy(&dv_raw, dvi, 1.0); }

        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
        let mut dh1 = backend::linear_backward_bf16_x(&dqkv, &t.h1_16, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
        dh1 = backend::axpy(&dh1, &dh1_loc, 1.0);
        dh1 = backend::axpy(&dh1, &dh1_glb, 1.0);
        let dx_in1 = backend::rmsnorm_backward(&x_in1, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::mhc_pre_bwd_bf16(&t.x_stream_in_bf16, &dx_in1, &t.h_pre1, &mut dx_in_stream_bf16, mhc_grad_dev, base_off, rows, d);
        dx_in_stream_bf16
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
        let x_emb = if vh == 0 {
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

        // Expand x_emb [rows, d] -> X_bf16 [rows, 4, d] (stays in BF16 through all layers!)
        let zeros_4_bf16 = Buf::zeros((rows * 4 * d + 1) / 2);
        let bcast_hp = [0.0f32,0.0,0.0,0.0, 0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0, 1.0,1.0,1.0,1.0];
        let mut x_stream_bf16 = backend::mhc_post_fwd_bf16(&zeros_4_bf16, &x_emb, &bcast_hp, rows, d);

        let mut tapes = Vec::with_capacity(self.blocks.len());
        let mut v_first: Option<Buf> = None;
        for (i, b) in self.blocks.iter().enumerate() {
            let (nx, tape, vr) = Self::fwd_block(b, &eraw, &x_stream_bf16, batch, seq_len, if i > 0 { v_first.as_ref() } else { None });
            x_stream_bf16 = nx;
            tapes.push(tape);
            if i == 0 { v_first = Some(vr); }
        }

        // Collapse 4 BF16 streams -> single FP32 [rows, d] via mean (0.25 each)
        let mean_w = [0.25f32; 4];
        let x_out = backend::mhc_pre_fwd_bf16(&x_stream_bf16, &mean_w, rows, d);
        let h_f = backend::rmsnorm(&x_out, &self.norm_f, rows, d, 1e-6);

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

        // === Zero-Sync Async BF16 Backward ===
        let dx_out = backend::rmsnorm_backward(&x_out, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        let mut dx_stream_bf16 = Buf::zeros((rows * 4 * d + 1) / 2);
        let mut dummy_collapse = Buf::zeros(4);
        backend::mhc_pre_bwd_bf16(&x_stream_bf16, &dx_out, &mean_w, &mut dx_stream_bf16, &mut dummy_collapse, 0, rows, d);

        let mut mhc_grad_dev = Buf::zeros(self.blocks.len() * 48);
        let mut dv_first_acc = Buf::zeros(rows * d);
        let mut d_eraw = Buf::zeros(rows * self.engram_tables.len() * self.engram_hd);
        for i in (0..self.blocks.len()).rev() {
            dx_stream_bf16 = if i > 0 {
                Self::bwd_block(&self.blocks[i], i, &eraw, &tapes[i], &dx_stream_bf16, &mut self.g_blocks[i], &mut d_eraw, &mut mhc_grad_dev, v_first.as_ref(), Some(&mut dv_first_acc), None)
            } else {
                Self::bwd_block(&self.blocks[i], i, &eraw, &tapes[i], &dx_stream_bf16, &mut self.g_blocks[i], &mut d_eraw, &mut mhc_grad_dev, None, None, Some(&dv_first_acc))
            };
        }
        scatter_engram(&mut self.g_engram_tables, &eg_ids, &d_eraw, rows, self.engram_hd);

        let mhc_grads_cpu = mhc_grad_dev.to_vec();
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let o = i * 48;
            b.mhc_attn.accum_grads(&mhc_grads_cpu[o..o + 4], &mhc_grads_cpu[o + 4..o + 24], &tapes[i].sk1);
            b.mhc_ffn.accum_grads(&mhc_grads_cpu[o + 24..o + 28], &mhc_grads_cpu[o + 28..o + 48], &tapes[i].sk2);
        }

        // Sum 4 stream grads back into dx_emb
        let sum_w = [1.0f32; 4];
        let dx_emb = backend::mhc_pre_fwd_bf16(&dx_stream_bf16, &sum_w, rows, d);
        if vh == 0 {
            backend::embed_backward(&dx_emb, tokens, &mut self.g_emb, d);
        } else {
            let rt = self.cfg.tail_rank.max(64);
            if !in_head_pos.is_empty() { let dx_h = backend::gather_rows(&dx_emb, &in_head_pos, d); backend::scatter_add_rows(&dx_h, &in_head_idx, &mut self.g_emb, d); }
            if let Some(ref t_emb) = in_tail_emb {
                let dx_t = backend::gather_rows(&dx_emb, &in_tail_pos, d);
                let d_t_emb = backend::linear_backward(&dx_t, t_emb, &self.p_tail, &mut self.g_p_tail, in_tail_pos.len(), rt, d);
                backend::scatter_add_rows(&d_t_emb, &in_tail_idx, &mut self.g_w_tail, rt);
            }
        }
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let mut refs: Vec<&Buf> = vec![&self.g_emb, &self.g_norm_f];
        if self.cfg.adaptive_head > 0 { refs.push(&self.g_w_tail); refs.push(&self.g_p_tail); }
        for t in &self.g_engram_tables { refs.push(t); }
        for g in &self.g_blocks {
            refs.push(&g.norm1); refs.push(&g.qkv_w); refs.push(&g.q_norm); refs.push(&g.k_norm);
            refs.push(&g.v_res_alpha); refs.push(&g.gate_loc_w); refs.push(&g.gate_glb_w);
            refs.push(&g.out_proj_w); refs.push(&g.norm2); refs.push(&g.w1); refs.push(&g.w2);
            refs.push(&g.engram_proj); refs.push(&g.engram_gate);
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
        for ((o, t), g) in self.opt_engram_tables.iter_mut().zip(self.engram_tables.iter_mut()).zip(self.g_engram_tables.iter()) {
            o.step(t, g, lr * 4.0, 0.0, s, eff);
        }
        for ((o, b), g) in self.opt_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
            o.step(b, g, lr, wd, s, eff);
        }
        gnorm
    }

    pub fn eval_loss(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let x_emb = if vh == 0 {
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

        let zeros_4_bf16 = Buf::zeros((l * 4 * d + 1) / 2);
        let bcast_hp = [0.0f32,0.0,0.0,0.0, 0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0, 1.0,1.0,1.0,1.0];
        let mut x_stream_bf16 = backend::mhc_post_fwd_bf16(&zeros_4_bf16, &x_emb, &bcast_hp, l, d);
        let mut v_first: Option<Buf> = None;
        for (i, b) in self.blocks.iter().enumerate() {
            let (nx, _, vr) = Self::fwd_block(b, &eraw, &x_stream_bf16, 1, l, if i > 0 { v_first.as_ref() } else { None });
            x_stream_bf16 = nx;
            if i == 0 { v_first = Some(vr); }
        }
        let x_out = backend::mhc_pre_fwd_bf16(&x_stream_bf16, &[0.25; 4], l, d);
        let h_f = backend::rmsnorm(&x_out, &self.norm_f, l, d, 1e-6);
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

    pub fn sample_next_token(&self, prompt: &[usize], temperature: f32, top_k: usize, rng: &mut Rng) -> usize {
        let l = prompt.len();
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let x_emb = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, prompt, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(l * d);
            let mut hp = Vec::new(); let mut hi = Vec::new();
            let mut tp = Vec::new(); let mut ti = Vec::new();
            for (pos, &tok) in prompt.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh { hp.push(pos as i32); hi.push(r as i32); }
                else { tp.push(pos as i32); ti.push((r - vh) as i32); }
            }
            if !hi.is_empty() { let he = backend::gather_rows(&self.tok_emb, &hi, d); backend::scatter_rows(&he, &hp, &mut out, d); }
            if !ti.is_empty() { let te = backend::gather_rows(&self.w_tail, &ti, rt); let tpj = backend::linear(&te, &self.p_tail, ti.len(), rt, d); backend::scatter_rows(&tpj, &tp, &mut out, d); }
            out
        };
        let eg_ids = hash_engram_v2(prompt, 1, l, self.engram_n_slots);
        let eraw = gather_engram(&self.engram_tables, &eg_ids, l, self.engram_hd);
        let zeros_4_bf16 = Buf::zeros((l * 4 * d + 1) / 2);
        let bcast_hp = [0.0f32,0.0,0.0,0.0, 0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0, 1.0,1.0,1.0,1.0];
        let mut x_stream_bf16 = backend::mhc_post_fwd_bf16(&zeros_4_bf16, &x_emb, &bcast_hp, l, d);
        let mut v_first: Option<Buf> = None;
        for (i, b) in self.blocks.iter().enumerate() {
            let (nx, _, vr) = Self::fwd_block(b, &eraw, &x_stream_bf16, 1, l, if i > 0 { v_first.as_ref() } else { None });
            x_stream_bf16 = nx;
            if i == 0 { v_first = Some(vr); }
        }
        let x_out = backend::mhc_pre_fwd_bf16(&x_stream_bf16, &[0.25; 4], l, d);
        let h_f = backend::rmsnorm(&x_out, &self.norm_f, l, d, 1e-6);
        let mut h_last = Buf::uninit(d);
        h_last.copy_range_from(0, &h_f, (l - 1) * d, d);

        let log_probs = if vh == 0 {
            let lv = backend::linear(&h_last, &self.tok_emb, 1, d, self.cfg.vocab_size).to_vec();
            let mx = lv.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx + lv.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln();
            lv.into_iter().map(|v| v - lse).collect::<Vec<f32>>()
        } else {
            let mut rank_to_tok = vec![0usize; self.cfg.vocab_size];
            for (tok, &r) in self.tok_to_rank.iter().enumerate() { if r < self.cfg.vocab_size { rank_to_tok[r] = tok; } }
            let rt = self.cfg.tail_rank.max(64);
            let vt = self.cfg.vocab_size - vh;
            let lh = backend::linear(&h_last, &self.tok_emb, 1, d, vh + 1).to_vec();
            let mxh = lh.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lseh = mxh + lh.iter().map(|&v| (v - mxh).exp()).sum::<f32>().ln();
            let log_p_tail_gate = lh[vh] - lseh;
            let zt = backend::matmul_nn(&h_last, &self.p_tail, 1, d, rt);
            let lt = backend::linear(&zt, &self.w_tail, 1, rt, vt).to_vec();
            let mxt = lt.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lset = mxt + lt.iter().map(|&v| (v - mxt).exp()).sum::<f32>().ln();
            let mut lp = vec![f32::NEG_INFINITY; self.cfg.vocab_size];
            for r in 0..vh { lp[rank_to_tok[r]] = lh[r] - lseh; }
            for r in 0..vt { lp[rank_to_tok[vh + r]] = log_p_tail_gate + (lt[r] - lset); }
            lp
        };

        if temperature <= 1e-4 {
            return log_probs.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap_or(0);
        }
        let mut indexed: Vec<(usize, f32)> = log_probs.into_iter().enumerate().collect();
        let k = top_k.max(1).min(indexed.len());
        indexed.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed.truncate(k);
        let mx = indexed.iter().map(|&(_, v)| v / temperature).fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = indexed.iter().map(|&(_, v)| (v / temperature - mx).exp()).collect();
        let sum: f32 = weights.iter().sum();
        let mut r = (((rng.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)) * sum;
        for (&(tok, _), &w) in indexed.iter().zip(weights.iter()) {
            r -= w;
            if r <= 0.0 { return tok; }
        }
        indexed[0].0
    }

    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut r: Vec<&Buf> = vec![&self.tok_emb, &self.w_tail, &self.p_tail, &self.norm_f];
        self.opt_emb.push_refs(&mut r); self.opt_w_tail.push_refs(&mut r);
        self.opt_p_tail.push_refs(&mut r); self.opt_norm_f.push_refs(&mut r);
        for (t, o) in self.engram_tables.iter().zip(self.opt_engram_tables.iter()) { r.push(t); o.push_refs(&mut r); }
        for (b, o) in self.blocks.iter().zip(self.opt_blocks.iter()) {
            r.push(&b.norm1); r.push(&b.qkv_w); r.push(&b.q_norm); r.push(&b.k_norm); r.push(&b.v_res_alpha);
            r.push(&b.gate_loc_w); r.push(&b.gate_glb_w); r.push(&b.out_proj_w); r.push(&b.norm2);
            r.push(&b.w1); r.push(&b.w2); r.push(&b.engram_proj); r.push(&b.engram_gate);
            o.norm1.push_refs(&mut r); o.qkv_w.push_refs(&mut r); o.q_norm.push_refs(&mut r); o.k_norm.push_refs(&mut r);
            o.v_res_alpha.push_refs(&mut r); o.gate_loc_w.push_refs(&mut r); o.gate_glb_w.push_refs(&mut r);
            o.out_proj_w.push_refs(&mut r); o.norm2.push_refs(&mut r); o.w1.push_refs(&mut r); o.w2.push_refs(&mut r);
            o.engram_proj.push_refs(&mut r); o.engram_gate.push_refs(&mut r);
        }
        r
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut r: Vec<&mut Buf> = vec![&mut self.tok_emb, &mut self.w_tail, &mut self.p_tail, &mut self.norm_f];
        self.opt_emb.push_mut(&mut r); self.opt_w_tail.push_mut(&mut r);
        self.opt_p_tail.push_mut(&mut r); self.opt_norm_f.push_mut(&mut r);
        for (t, o) in self.engram_tables.iter_mut().zip(self.opt_engram_tables.iter_mut()) { r.push(t); o.push_mut(&mut r); }
        for (b, o) in self.blocks.iter_mut().zip(self.opt_blocks.iter_mut()) {
            r.push(&mut b.norm1); r.push(&mut b.qkv_w); r.push(&mut b.q_norm); r.push(&mut b.k_norm); r.push(&mut b.v_res_alpha);
            r.push(&mut b.gate_loc_w); r.push(&mut b.gate_glb_w); r.push(&mut b.out_proj_w); r.push(&mut b.norm2);
            r.push(&mut b.w1); r.push(&mut b.w2); r.push(&mut b.engram_proj); r.push(&mut b.engram_gate);
            o.norm1.push_mut(&mut r); o.qkv_w.push_mut(&mut r); o.q_norm.push_mut(&mut r); o.k_norm.push_mut(&mut r);
            o.v_res_alpha.push_mut(&mut r); o.gate_loc_w.push_mut(&mut r); o.gate_glb_w.push_mut(&mut r);
            o.out_proj_w.push_mut(&mut r); o.norm2.push_mut(&mut r); o.w1.push_mut(&mut r); o.w2.push_mut(&mut r);
            o.engram_proj.push_mut(&mut r); o.engram_gate.push_mut(&mut r);
        }
        r
    }
}
