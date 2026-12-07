//! Byte-Native H-Net × Gated-DSCA × Byte-Engram v2 (`--arch byte_hnet`):
//!   - ZERO Tokenizer (Vocab = 256 raw UTF-8 bytes -> 0.065M emb/head vs 17.26M on BPE!)
//!   - Stage 1 (Byte Encoder, 2 layers, d_byte = d/2): SWA(128) + 4-Head Byte-Engram v2 (2/3/4/6-byte hash!)
//!   - Stage 2 (H-Net Cosine Boundary Detector): p_t = 0.5*(1 - cos(q_t, k_{t-1})), strictly causal 4:1 chunking
//!       * Packed into FIXED [B, L_byte/4, d_trunk] tensor -> ZERO VRAM fragmentation, 100% Tensor Core BF16!
//!       * Because Trunk Attention is strictly causal, trailing padded slots m >= M_b have EXACTLY ZERO effect!
//!   - Stage 3 (Deep Chunk Trunk, L_trunk layers, d_trunk = d): Full Gated-DSCA (SWA+Landmark+HeadGate+V-Res)
//!   - Stage 4 (H-Net Causal EMA De-Chunker + Fine Skip + Byte Decoder, 2 layers, d_byte = d/2):
//!       * c_bar[m] = p_m*c_m + (1-p_m)*c_bar[m-1], broadcast to all L_byte bytes + fine skip -> 256-way byte head!

use crate::backend::{self, Buf};
use crate::model::{ModelConfig, Rng};

const BND_DIM: usize = 128;
const CHUNK_RATIO: usize = 4;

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

/// 4-Head Multi-Byte Hash Memory (strictly causal): 2-byte, 3-byte, 4-byte, 6-byte!
fn hash_byte_engram(tokens: &[usize], batch: usize, seq_len: usize, n_slots: usize) -> Vec<Vec<i32>> {
    let rows = batch * seq_len;
    let mask = (n_slots - 1) as u64;
    let mut h2 = Vec::with_capacity(rows);
    let mut h3 = Vec::with_capacity(rows);
    let mut h4 = Vec::with_capacity(rows);
    let mut h6 = Vec::with_capacity(rows);
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            let b0 = tokens[base + t] as u64;
            let b1 = if t >= 1 { tokens[base + t - 1] as u64 } else { 256 };
            let b2 = if t >= 2 { tokens[base + t - 2] as u64 } else { 257 };
            let b3 = if t >= 3 { tokens[base + t - 3] as u64 } else { 258 };
            let b4 = if t >= 4 { tokens[base + t - 4] as u64 } else { 259 };
            let b5 = if t >= 5 { tokens[base + t - 5] as u64 } else { 260 };

            // Exact collision-free 2-byte hash when n_slots >= 65536
            let v2 = ((b1 & 0xFF) << 8) | (b0 & 0xFF);
            let v3 = (b2.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b1.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ b0.wrapping_mul(0x94D0_49BB_1331_11EB)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            let v4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let v6 = (((b5 << 40) | (b4 << 32) | (b3 << 24) | (b2 << 16) | (b1 << 8) | b0).wrapping_mul(0x94D0_49BB_1331_11EB) ^ 0xA076_1D64_78BD_642F).wrapping_mul(0xE703_7ED1_A0B4_28DB);

            h2.push((v2 & mask) as i32);
            h3.push(((v3 >> 16) & mask) as i32);
            h4.push(((v4 >> 16) & mask) as i32);
            h6.push(((v6 >> 16) & mask) as i32);
        }
    }
    vec![h2, h3, h4, h6]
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
// Lightweight Byte Block (SWA-only + 2d FFN + Byte-Engram v2)
// =============================================================================
struct ByteBlock {
    dim: usize, n_heads: usize, head_dim: usize, swa_window: usize, eg_in: usize,
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, out_proj_w: Buf,
    norm2: Buf, w1: Buf, w2: Buf, engram_proj: Buf, engram_gate: Buf,
}
impl ByteBlock {
    fn new(dim: usize, n_heads: usize, swa_window: usize, eg_in: usize, rng: &mut Rng) -> Self {
        let head_dim = dim / n_heads;
        Self {
            dim, n_heads, head_dim, swa_window, eg_in,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, 0.02),
            q_norm: Buf::from_slice(&vec![1.0; head_dim]),
            k_norm: Buf::from_slice(&vec![1.0; head_dim]),
            out_proj_w: rng.normal_buf(dim * dim, 0.02),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(2 * dim * dim, 0.02),
            w2: rng.normal_buf(dim * 2 * dim, 0.02),
            engram_proj: rng.normal_buf(dim * eg_in, 0.02),
            engram_gate: Buf::from_slice(&vec![0.25; dim]),
        }
    }
    fn num_params(&self) -> usize {
        self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.out_proj_w.len() + self.norm2.len() + self.w1.len() + self.w2.len()
            + self.engram_proj.len() + self.engram_gate.len()
    }
}

struct ByteGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, out_proj_w: Buf,
    norm2: Buf, w1: Buf, w2: Buf, engram_proj: Buf, engram_gate: Buf,
}
impl ByteGrads {
    fn zeros_like(b: &ByteBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()), norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
            engram_proj: Buf::zeros(b.engram_proj.len()), engram_gate: Buf::zeros(b.engram_gate.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.out_proj_w.zero_fill(); self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
        self.engram_proj.zero_fill(); self.engram_gate.zero_fill();
    }
}

struct ByteOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, out_proj_w: Opt2D,
    norm2: Opt1D, w1: Opt2D, w2: Opt2D, engram_proj: Opt2D, engram_gate: Opt1D,
}
impl ByteOpt {
    fn new(b: &ByteBlock, nm: bool) -> Self {
        let d = b.dim;
        Self {
            norm1: Opt1D::new(d), qkv_w: Opt2D::new(3 * d, d, nm),
            q_norm: Opt1D::new(b.head_dim), k_norm: Opt1D::new(b.head_dim),
            out_proj_w: Opt2D::new(d, d, nm), norm2: Opt1D::new(d),
            w1: Opt2D::new(2 * d, d, nm), w2: Opt2D::new(d, 2 * d, nm),
            engram_proj: Opt2D::new(d, b.eg_in, nm), engram_gate: Opt1D::new(d),
        }
    }
    fn step(&mut self, b: &mut ByteBlock, g: &ByteGrads, lr: f32, wd: f32, s: usize, eff: f32) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
        self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
        self.engram_proj.step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff);
        self.engram_gate.step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
    }
}

struct ByteTape {
    batch: usize, seq_len: usize,
    x: Buf, h1: Buf, q_raw: Buf, k_raw: Buf, v_raw: Buf, q_rot: Buf, k_rot: Buf,
    o_swa: Buf, lse_swa: Buf, x1: Buf, h2: Buf, u: Buf, e_l: Buf,
}

// =============================================================================
// Deep Chunk Trunk Block (Full Gated-DSCA + V-Res + ReLU² 2d FFN)
// =============================================================================
struct TrunkBlock {
    dim: usize, n_heads: usize, head_dim: usize, swa_window: usize, blk_sz: usize,
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    gate_loc_w: Buf, gate_glb_w: Buf, out_proj_w: Buf,
    norm2: Buf, w1: Buf, w2: Buf,
}
impl TrunkBlock {
    fn new(dim: usize, n_heads: usize, swa_window: usize, blk_sz: usize, rng: &mut Rng) -> Self {
        let head_dim = dim / n_heads;
        Self {
            dim, n_heads, head_dim, swa_window, blk_sz,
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
        }
    }
    fn num_params(&self) -> usize {
        self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.v_res_alpha.len() + self.gate_loc_w.len() + self.gate_glb_w.len()
            + self.out_proj_w.len() + self.norm2.len() + self.w1.len() + self.w2.len()
    }
}

struct TrunkGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    gate_loc_w: Buf, gate_glb_w: Buf, out_proj_w: Buf, norm2: Buf, w1: Buf, w2: Buf,
}
impl TrunkGrads {
    fn zeros_like(b: &TrunkBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
            gate_loc_w: Buf::zeros(b.gate_loc_w.len()), gate_glb_w: Buf::zeros(b.gate_glb_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()), norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.v_res_alpha.zero_fill(); self.gate_loc_w.zero_fill(); self.gate_glb_w.zero_fill();
        self.out_proj_w.zero_fill(); self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
    }
}

struct TrunkOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, v_res_alpha: Opt1D,
    gate_loc_w: Opt1D, gate_glb_w: Opt1D, out_proj_w: Opt2D, norm2: Opt1D, w1: Opt2D, w2: Opt2D,
}
impl TrunkOpt {
    fn new(b: &TrunkBlock, nm: bool) -> Self {
        let d = b.dim;
        Self {
            norm1: Opt1D::new(d), qkv_w: Opt2D::new(3 * d, d, nm),
            q_norm: Opt1D::new(b.head_dim), k_norm: Opt1D::new(b.head_dim),
            v_res_alpha: Opt1D::new(d), gate_loc_w: Opt1D::new(b.gate_loc_w.len()),
            gate_glb_w: Opt1D::new(b.gate_glb_w.len()), out_proj_w: Opt2D::new(d, d, nm),
            norm2: Opt1D::new(d), w1: Opt2D::new(2 * d, d, nm), w2: Opt2D::new(d, 2 * d, nm),
        }
    }
    fn step(&mut self, b: &mut TrunkBlock, g: &TrunkGrads, lr: f32, wd: f32, s: usize, eff: f32) {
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
    }
}

struct TrunkTape {
    batch: usize, m_max: usize,
    x: Buf, h1: Buf, q_raw: Buf, k_raw: Buf, v_raw: Buf, v_eff: Buf, q_rot: Buf, k_rot: Buf,
    o_swa: Buf, lse_swa: Buf, kb: Buf, vb: Buf, o_lm: Buf, lse_lm: Buf, gloc: Buf, gglb: Buf,
    attn_out: Buf, x1: Buf, h2: Buf, u: Buf,
}

// =============================================================================
// ByteHnetTrainer
// =============================================================================
pub struct ByteHnetTrainer {
    pub cfg: ModelConfig,
    d_byte: usize,
    d_trunk: usize,
    pub tok_emb: Buf, // [256, d_byte]
    enc_blocks: Vec<ByteBlock>,
    trunk_blocks: Vec<TrunkBlock>,
    dec_blocks: Vec<ByteBlock>,
    // Boundary Detector & Up/Down Projections
    bnd_norm: Buf,
    w_bnd_q: Buf, // [BND_DIM, d_byte]
    w_bnd_k: Buf, // [BND_DIM, d_byte]
    w_up: Buf,    // [d_trunk, d_byte]
    w_down: Buf,  // [d_byte, d_trunk]
    coarse_scale: Buf, // [d_byte]
    tau_ema: f32,
    // Shared Byte-Engram v2 tables
    engram_tables: Vec<Buf>,
    engram_n_slots: usize,
    engram_hd: usize,
    norm_f: Buf, // [d_byte]

    g_emb: Buf,
    g_enc: Vec<ByteGrads>,
    g_trunk: Vec<TrunkGrads>,
    g_dec: Vec<ByteGrads>,
    g_bnd_norm: Buf, g_w_bnd_q: Buf, g_w_bnd_k: Buf, g_w_up: Buf, g_w_down: Buf, g_coarse_scale: Buf,
    g_engram_tables: Vec<Buf>,
    g_norm_f: Buf,

    opt_emb: Opt1D,
    opt_enc: Vec<ByteOpt>,
    opt_trunk: Vec<TrunkOpt>,
    opt_dec: Vec<ByteOpt>,
    opt_bnd_norm: Opt1D, opt_w_bnd_q: Opt2D, opt_w_bnd_k: Opt2D, opt_w_up: Opt2D, opt_w_down: Opt2D, opt_coarse_scale: Opt1D,
    opt_engram_tables: Vec<Opt1D>,
    opt_norm_f: Opt1D,
    pub step_count: usize,
}

impl ByteHnetTrainer {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d_trunk = cfg.dim;
        let head_dim = d_trunk / cfg.n_heads;
        let d_byte = (d_trunk / 2).max(head_dim * 2);
        let h_byte = d_byte / head_dim;
        let (engram_n_slots, nh, engram_hd) = engram_shape(d_trunk);
        let eg_in = nh * engram_hd;

        let tok_emb = rng.normal_buf(cfg.vocab_size * d_byte, 0.02);
        let swa_trunk = cfg.swa_window.unwrap_or(256);
        let blk_sz = if swa_trunk >= 256 { 32 } else { 16 };

        let enc_blocks: Vec<ByteBlock> = (0..2).map(|_| ByteBlock::new(d_byte, h_byte, 128, eg_in, &mut rng)).collect();
        let trunk_blocks: Vec<TrunkBlock> = (0..cfg.n_layers).map(|_| TrunkBlock::new(d_trunk, cfg.n_heads, swa_trunk, blk_sz, &mut rng)).collect();
        let dec_blocks: Vec<ByteBlock> = (0..2).map(|_| ByteBlock::new(d_byte, h_byte, 128, eg_in, &mut rng)).collect();

        let bnd_norm = Buf::from_slice(&vec![1.0; d_byte]);
        let w_bnd_q = rng.normal_buf(BND_DIM * d_byte, 0.02);
        let w_bnd_k = rng.normal_buf(BND_DIM * d_byte, 0.02);
        let w_up = rng.normal_buf(d_trunk * d_byte, 0.02);
        let w_down = rng.normal_buf(d_byte * d_trunk, 0.02);
        let coarse_scale = Buf::from_slice(&vec![1.0; d_byte]);
        let engram_tables: Vec<Buf> = (0..nh).map(|_| rng.normal_buf(engram_n_slots * engram_hd, 0.02)).collect();
        let norm_f = Buf::from_slice(&vec![1.0; d_byte]);

        let g_emb = Buf::zeros(tok_emb.len());
        let g_enc = enc_blocks.iter().map(ByteGrads::zeros_like).collect();
        let g_trunk = trunk_blocks.iter().map(TrunkGrads::zeros_like).collect();
        let g_dec = dec_blocks.iter().map(ByteGrads::zeros_like).collect();
        let g_bnd_norm = Buf::zeros(d_byte);
        let g_w_bnd_q = Buf::zeros(w_bnd_q.len());
        let g_w_bnd_k = Buf::zeros(w_bnd_k.len());
        let g_w_up = Buf::zeros(w_up.len());
        let g_w_down = Buf::zeros(w_down.len());
        let g_coarse_scale = Buf::zeros(d_byte);
        let g_engram_tables = engram_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_norm_f = Buf::zeros(d_byte);

        let nm = cfg.use_normuon;
        let opt_emb = Opt1D::new(tok_emb.len());
        let opt_enc = enc_blocks.iter().map(|b| ByteOpt::new(b, nm)).collect();
        let opt_trunk = trunk_blocks.iter().map(|b| TrunkOpt::new(b, nm)).collect();
        let opt_dec = dec_blocks.iter().map(|b| ByteOpt::new(b, nm)).collect();
        let opt_bnd_norm = Opt1D::new(d_byte);
        let opt_w_bnd_q = Opt2D::new(BND_DIM, d_byte, nm);
        let opt_w_bnd_k = Opt2D::new(BND_DIM, d_byte, nm);
        let opt_w_up = Opt2D::new(d_trunk, d_byte, nm);
        let opt_w_down = Opt2D::new(d_byte, d_trunk, nm);
        let opt_coarse_scale = Opt1D::new(d_byte);
        let opt_engram_tables = engram_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let opt_norm_f = Opt1D::new(d_byte);

        Self {
            cfg, d_byte, d_trunk, tok_emb, enc_blocks, trunk_blocks, dec_blocks,
            bnd_norm, w_bnd_q, w_bnd_k, w_up, w_down, coarse_scale, tau_ema: 0.6,
            engram_tables, engram_n_slots, engram_hd, norm_f,
            g_emb, g_enc, g_trunk, g_dec, g_bnd_norm, g_w_bnd_q, g_w_bnd_k, g_w_up, g_w_down, g_coarse_scale,
            g_engram_tables, g_norm_f,
            opt_emb, opt_enc, opt_trunk, opt_dec, opt_bnd_norm, opt_w_bnd_q, opt_w_bnd_k,
            opt_w_up, opt_w_down, opt_coarse_scale, opt_engram_tables, opt_norm_f,
            step_count: 0,
        }
    }

    pub fn num_params(&self) -> usize {
        self.tok_emb.len() + self.norm_f.len()
            + self.bnd_norm.len() + self.w_bnd_q.len() + self.w_bnd_k.len()
            + self.w_up.len() + self.w_down.len() + self.coarse_scale.len()
            + self.enc_blocks.iter().map(|b| b.num_params()).sum::<usize>()
            + self.trunk_blocks.iter().map(|b| b.num_params()).sum::<usize>()
            + self.dec_blocks.iter().map(|b| b.num_params()).sum::<usize>()
            + self.engram_tables.iter().map(|t| t.len()).sum::<usize>()
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_enc { g.zero_fill(); }
        for g in &mut self.g_trunk { g.zero_fill(); }
        for g in &mut self.g_dec { g.zero_fill(); }
        self.g_bnd_norm.zero_fill(); self.g_w_bnd_q.zero_fill(); self.g_w_bnd_k.zero_fill();
        self.g_w_up.zero_fill(); self.g_w_down.zero_fill(); self.g_coarse_scale.zero_fill();
        for t in &mut self.g_engram_tables { t.zero_fill(); }
        self.g_norm_f.zero_fill();
    }

    fn fwd_byte(b: &ByteBlock, eraw: &Buf, x: &Buf, batch: usize, seq_len: usize) -> (Buf, ByteTape) {
        let rows = batch * seq_len;
        let d = b.dim;
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, d);
        let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let mut k_rot = backend::rmsnorm(&k_raw, &b.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        backend::rope_inplace_batched(&mut q_rot, batch, seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_inplace_batched(&mut k_rot, batch, seq_len, b.n_heads, b.head_dim, 0, 10000.0);

        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_raw, batch, seq_len, b.n_heads, b.head_dim, Some(b.swa_window));
        let proj = backend::linear(&o_swa, &b.out_proj_w, rows, d, d);
        let x1 = backend::axpy(x, &proj, 1.0);

        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
        let act = backend::relu2(&u);
        let mlp = backend::linear(&act, &b.w2, rows, 2 * d, d);
        let x2_a = backend::axpy(&x1, &mlp, 1.0);
        let e_l = backend::linear(eraw, &b.engram_proj, rows, b.eg_in, d);
        let x2 = backend::ctx_gate_add_fwd(&x2_a, &h2, &e_l, &b.engram_gate, rows, d);

        let mut xc = Buf::uninit(x.len());
        xc.copy_range_from(0, x, 0, x.len());
        (x2, ByteTape { batch, seq_len, x: xc, h1, q_raw, k_raw, v_raw, q_rot, k_rot, o_swa, lse_swa, x1, h2, u, e_l })
    }

    fn bwd_byte(b: &ByteBlock, eraw: &Buf, t: &ByteTape, dx2: &Buf, g: &mut ByteGrads, d_eraw: &mut Buf) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let (dh2_eg, de_l) = backend::ctx_gate_bwd(&t.h2, &t.e_l, &b.engram_gate, dx2, &mut g.engram_gate, rows, d);
        let de_r = backend::linear_backward(&de_l, eraw, &b.engram_proj, &mut g.engram_proj, rows, b.eg_in, d);
        *d_eraw = backend::axpy(d_eraw, &de_r, 1.0);

        let act = backend::relu2(&t.u);
        let dact = backend::linear_backward(dx2, &act, &b.w2, &mut g.w2, rows, 2 * d, d);
        let du = backend::relu2_backward(&t.u, &dact);
        let dh2_ffn = backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 2 * d);
        let dh2 = backend::axpy(&dh2_ffn, &dh2_eg, 1.0);

        let dx1_norm = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dx2, &dx1_norm, 1.0);

        let do_swa = backend::linear_backward(&dx1, &t.o_swa, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);
        let (mut dq_rot, mut dk_rot, dv_raw) = backend::online_sdpa_backward_batched(
            &t.q_rot, &t.k_rot, &t.v_raw, &t.o_swa, &do_swa, &t.lse_swa,
            t.batch, t.seq_len, b.n_heads, b.head_dim, Some(b.swa_window),
        );
        backend::rope_backward_inplace_batched(&mut dq_rot, t.batch, t.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_backward_inplace_batched(&mut dk_rot, t.batch, t.seq_len, b.n_heads, b.head_dim, 0, 10000.0);

        let dq_raw = backend::rmsnorm_backward(&t.q_raw, &b.q_norm, &dq_rot, &mut g.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&t.k_raw, &b.k_norm, &dk_rot, &mut g.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
        let dh1 = backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
        let dx_norm = backend::rmsnorm_backward(&t.x, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }

    fn fwd_trunk(b: &TrunkBlock, x: &Buf, batch: usize, m_max: usize, v_first: Option<&Buf>) -> (Buf, TrunkTape, Buf) {
        let rows = batch * m_max;
        let d = b.dim;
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
        let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let mut k_rot = backend::rmsnorm(&k_raw, &b.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        backend::rope_inplace_batched(&mut q_rot, batch, m_max, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_inplace_batched(&mut k_rot, batch, m_max, b.n_heads, b.head_dim, 0, 10000.0);

        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, m_max, b.n_heads, b.head_dim, Some(b.swa_window));
        let (kb, vb, o_lm, lse_lm) = backend::landmark_attn_fwd(&q_rot, &k_rot, &v_eff, batch, m_max, b.n_heads, b.head_dim, b.blk_sz);
        let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
        let gglb = backend::linear(&h1, &b.gate_glb_w, rows, d, b.n_heads);
        let g_swa = backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
        let g_lm = backend::head_gate_fwd(&o_lm, &gglb, rows, b.n_heads, b.head_dim);
        let attn_out = backend::axpy(&g_swa, &g_lm, 1.0);
        let proj = backend::linear(&attn_out, &b.out_proj_w, rows, d, d);
        let x1 = backend::axpy(x, &proj, 1.0);

        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
        let act = backend::relu2(&u);
        let mlp = backend::linear(&act, &b.w2, rows, 2 * d, d);
        let x2 = backend::axpy(&x1, &mlp, 1.0);

        let mut xc = Buf::uninit(x.len());
        xc.copy_range_from(0, x, 0, x.len());
        (x2, TrunkTape {
            batch, m_max, x: xc, h1, q_raw, k_raw, v_raw, v_eff, q_rot, k_rot,
            o_swa, lse_swa, kb, vb, o_lm, lse_lm, gloc, gglb, attn_out, x1, h2, u,
        }, vr_ret)
    }

    #[allow(clippy::too_many_arguments)]
    fn bwd_trunk(
        b: &TrunkBlock, t: &TrunkTape, dx2: &Buf, g: &mut TrunkGrads,
        v_first: Option<&Buf>, mut dv_acc: Option<&mut Buf>, dv_in: Option<&Buf>,
    ) -> Buf {
        let rows = t.batch * t.m_max;
        let d = b.dim;
        let act = backend::relu2(&t.u);
        let dact = backend::linear_backward(dx2, &act, &b.w2, &mut g.w2, rows, 2 * d, d);
        let du = backend::relu2_backward(&t.u, &dact);
        let dh2 = backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 2 * d);
        let dx1_norm = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dx2, &dx1_norm, 1.0);

        let d_attn_out = backend::linear_backward(&dx1, &t.attn_out, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);
        let (do_swa, dgloc) = backend::head_gate_bwd(&t.o_swa, &t.gloc, &d_attn_out, rows, b.n_heads, b.head_dim);
        let (do_lm, dgglb) = backend::head_gate_bwd(&t.o_lm, &t.gglb, &d_attn_out, rows, b.n_heads, b.head_dim);
        let dh1_loc = backend::linear_backward(&dgloc, &t.h1, &b.gate_loc_w, &mut g.gate_loc_w, rows, d, b.n_heads);
        let dh1_glb = backend::linear_backward(&dgglb, &t.h1, &b.gate_glb_w, &mut g.gate_glb_w, rows, d, b.n_heads);

        let (dq_swa, mut dk_swa, mut dv_swa) = backend::online_sdpa_backward_batched(
            &t.q_rot, &t.k_rot, &t.v_eff, &t.o_swa, &do_swa, &t.lse_swa,
            t.batch, t.m_max, b.n_heads, b.head_dim, Some(b.swa_window),
        );
        let dq_lm = backend::landmark_attn_bwd(
            &t.q_rot, &t.kb, &t.vb, &t.o_lm, &do_lm, &t.lse_lm,
            &mut dk_swa, &mut dv_swa, t.batch, t.m_max, b.n_heads, b.head_dim, b.blk_sz,
        );
        let mut dq_rot = backend::axpy(&dq_swa, &dq_lm, 1.0);
        backend::rope_backward_inplace_batched(&mut dq_rot, t.batch, t.m_max, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_backward_inplace_batched(&mut dk_swa, t.batch, t.m_max, b.n_heads, b.head_dim, 0, 10000.0);

        let dq_raw = backend::rmsnorm_backward(&t.q_raw, &b.q_norm, &dq_rot, &mut g.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&t.k_raw, &b.k_norm, &dk_swa, &mut g.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let mut dv_raw = if let Some(v1) = v_first {
            let dv1 = backend::scaled_diff_backward(v1, &t.v_raw, &b.v_res_alpha, &dv_swa, &mut g.v_res_alpha, rows, d);
            if let Some(acc) = dv_acc.as_deref_mut() { *acc = backend::axpy(acc, &dv1, 1.0); }
            backend::axpy(&dv_swa, &dv1, -1.0)
        } else { dv_swa };
        if let Some(dvi) = dv_in { dv_raw = backend::axpy(&dv_raw, dvi, 1.0); }

        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
        let mut dh1 = backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
        dh1 = backend::axpy(&dh1, &dh1_loc, 1.0);
        dh1 = backend::axpy(&dh1, &dh1_glb, 1.0);
        let dx_norm = backend::rmsnorm_backward(&t.x, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }

    fn build_packed_chunks(
        p_cpu: &[f32], batch: usize, seq_len: usize, m_max: usize, tau: f32,
    ) -> (Vec<i32>, Vec<f32>, Vec<i32>, Vec<i32>, Vec<usize>) {
        let total_slots = batch * m_max;
        let mut sel_idx = vec![0i32; total_slots];
        let mut p_sel = vec![0.0f32; total_slots];
        let mut chunk_of_tok = vec![0i32; batch * seq_len];
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut m_counts = Vec::with_capacity(batch);
        seq_offs.push(0i32);

        for bi in 0..batch {
            let base = bi * seq_len;
            let slot_base = bi * m_max;
            let mut m = 0usize;
            for t in 0..seq_len {
                let idx = base + t;
                if t == 0 || (p_cpu[idx] > tau && m < m_max) {
                    sel_idx[slot_base + m] = idx as i32;
                    p_sel[slot_base + m] = p_cpu[idx];
                    m += 1;
                }
                chunk_of_tok[idx] = (slot_base + m - 1) as i32;
            }
            m_counts.push(m);
            // Pad unused trailing slots with valid index (zero-gradient because causal & never gathered!)
            for pad in m..m_max {
                sel_idx[slot_base + pad] = (base + seq_len - 1) as i32;
                p_sel[slot_base + pad] = 0.0;
            }
            seq_offs.push(((bi + 1) * m_max) as i32);
        }
        (sel_idx, p_sel, chunk_of_tok, seq_offs, m_counts)
    }

    pub fn forward_backward_batched_accum(
        &mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let db = self.d_byte;
        let dt = self.d_trunk;
        let m_max = (seq_len / CHUNK_RATIO).max(32);
        let total_slots = batch * m_max;

        let mut x = backend::embed_lookup(&self.tok_emb, tokens, db);
        let eg_ids = hash_byte_engram(tokens, batch, seq_len, self.engram_n_slots);
        let eraw = gather_engram(&self.engram_tables, &eg_ids, rows, self.engram_hd);

        // 1. Byte Encoder (2 layers, d_byte)
        let mut enc_tapes = Vec::with_capacity(self.enc_blocks.len());
        for b in &self.enc_blocks {
            let (nx, tape) = Self::fwd_byte(b, &eraw, &x, batch, seq_len);
            x = nx;
            enc_tapes.push(tape);
        }
        let x_enc = x;

        // 2. Cosine Boundary Detector (4:1 strictly causal!)
        let h_bnd = backend::rmsnorm(&x_enc, &self.bnd_norm, rows, db, 1e-6);
        let q_b = backend::linear(&h_bnd, &self.w_bnd_q, rows, db, BND_DIM);
        let k_b = backend::linear(&h_bnd, &self.w_bnd_k, rows, db, BND_DIM);
        let p_buf = backend::cos_boundary_fwd(&q_b, &k_b, batch, seq_len, BND_DIM);
        let p_cpu = p_buf.to_vec();

        let (sel_idx, p_sel, chunk_of_tok, seq_offs, m_counts) =
            Self::build_packed_chunks(&p_cpu, batch, seq_len, m_max, self.tau_ema);

        // Update tau_ema targeting ~92% of M_max (e.g. ~940 chunks per 4096 bytes)
        {
            let mut sorted = p_cpu.clone();
            let target_frac = (1.0 - 0.92 / (CHUNK_RATIO as f64)).clamp(0.5, 0.95);
            let q_idx = ((target_frac * sorted.len() as f64) as usize).min(sorted.len().saturating_sub(1));
            sorted.select_nth_unstable_by(q_idx, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            self.tau_ema = 0.95 * self.tau_ema + 0.05 * sorted[q_idx];
        }

        // 3. Fixed-Shape Packed Chunk Trunk [batch, m_max, d_trunk] -> ZERO fragmentation!
        let c_byte = backend::gather_rows(&x_enc, &sel_idx, db);
        let mut c = backend::linear(&c_byte, &self.w_up, total_slots, db, dt);
        let mut trunk_tapes = Vec::with_capacity(self.trunk_blocks.len());
        let mut v_first: Option<Buf> = None;
        for (i, b) in self.trunk_blocks.iter().enumerate() {
            let (nc, tape, vr) = Self::fwd_trunk(b, &c, batch, m_max, if i > 0 { v_first.as_ref() } else { None });
            c = nc;
            trunk_tapes.push(tape);
            if i == 0 { v_first = Some(vr); }
        }
        let c_out = c;

        // 4. H-Net Causal EMA De-Chunker + Down-Proj + Broadcast + Fine Skip
        let p_sel_buf = Buf::from_slice(&p_sel);
        let c_bar = backend::hnet_ema_fwd(&c_out, &p_sel_buf, &seq_offs, batch, dt);
        let c_bar_b = backend::linear(&c_bar, &self.w_down, total_slots, dt, db);
        let c_full = backend::gather_rows(&c_bar_b, &chunk_of_tok, db);
        let mut x_dec = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, rows, db);

        // 5. Byte Decoder (2 layers, d_byte) + 256-way Byte LM Head!
        let mut dec_tapes = Vec::with_capacity(self.dec_blocks.len());
        for b in &self.dec_blocks {
            let (nx, tape) = Self::fwd_byte(b, &eraw, &x_dec, batch, seq_len);
            x_dec = nx;
            dec_tapes.push(tape);
        }
        let h_f = backend::rmsnorm(&x_dec, &self.norm_f, rows, db, 1e-6);
        let (loss, dh_f) = backend::lm_head_cross_entropy_backward_accum(
            &h_f, &self.tok_emb, targets, &mut self.g_emb, rows, db, self.cfg.vocab_size, loss_scale,
        );

        // === Backward ===
        let mut dx = backend::rmsnorm_backward(&x_dec, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, db, 1e-6);
        let mut d_eraw = Buf::zeros(rows * self.engram_tables.len() * self.engram_hd);

        // Byte Decoder backward
        for i in (0..self.dec_blocks.len()).rev() {
            dx = Self::bwd_byte(&self.dec_blocks[i], &eraw, &dec_tapes[i], &dx, &mut self.g_dec[i], &mut d_eraw);
        }

        // De-chunker + Down-Proj + Fine Skip backward
        let dc_full = backend::vec_scale_bwd(&c_full, &self.coarse_scale, &dx, &mut self.g_coarse_scale, rows, db);
        let mut d_cbar_b = Buf::zeros(total_slots * db);
        backend::scatter_add_rows(&dc_full, &chunk_of_tok, &mut d_cbar_b, db);
        let d_cbar = backend::linear_backward(&d_cbar_b, &c_bar, &self.w_down, &mut self.g_w_down, total_slots, dt, db);
        let (mut dc, dp_sel_buf) = backend::hnet_ema_bwd(&c_out, &c_bar, &p_sel_buf, &seq_offs, &d_cbar, batch, total_slots, dt);

        // Chunk Trunk backward (trailing padded slots have dc=0 -> zero contribution!)
        let mut dv_first_acc = Buf::zeros(total_slots * dt);
        for i in (0..self.trunk_blocks.len()).rev() {
            dc = if i > 0 {
                Self::bwd_trunk(&self.trunk_blocks[i], &trunk_tapes[i], &dc, &mut self.g_trunk[i], v_first.as_ref(), Some(&mut dv_first_acc), None)
            } else {
                Self::bwd_trunk(&self.trunk_blocks[i], &trunk_tapes[i], &dc, &mut self.g_trunk[i], None, None, Some(&dv_first_acc))
            };
        }

        // Up-Proj backward + Scatter into Fine Skip grad
        let dc_byte = backend::linear_backward(&dc, &c_byte, &self.w_up, &mut self.g_w_up, total_slots, db, dt);
        let mut dx_enc = dx;
        backend::scatter_add_rows(&dc_byte, &sel_idx, &mut dx_enc, db);

        // Boundary Detector backward (exact EMA grad + gentle ratio centering)
        let dp_sel_cpu = dp_sel_buf.to_vec();
        let mut dp_full_cpu = vec![0.0f32; rows];
        for bi in 0..batch {
            let slot_base = bi * m_max;
            let m_valid = m_counts[bi];
            for m in 1..m_valid {
                let tok_pos = sel_idx[slot_base + m] as usize;
                dp_full_cpu[tok_pos] += dp_sel_cpu[slot_base + m];
            }
        }
        let dp_full = Buf::from_slice(&dp_full_cpu);
        let (dq_b, dk_b) = backend::cos_boundary_bwd(&q_b, &k_b, &dp_full, batch, seq_len, BND_DIM);
        let dh_bq = backend::linear_backward(&dq_b, &h_bnd, &self.w_bnd_q, &mut self.g_w_bnd_q, rows, db, BND_DIM);
        let dh_bk = backend::linear_backward(&dk_b, &h_bnd, &self.w_bnd_k, &mut self.g_w_bnd_k, rows, db, BND_DIM);
        let dh_b = backend::axpy(&dh_bq, &dh_bk, 1.0);
        let dx_bnd = backend::rmsnorm_backward(&x_enc, &self.bnd_norm, &dh_b, &mut self.g_bnd_norm, rows, db, 1e-6);
        let mut dx_e = backend::axpy(&dx_enc, &dx_bnd, 1.0);

        // Byte Encoder backward
        for i in (0..self.enc_blocks.len()).rev() {
            dx_e = Self::bwd_byte(&self.enc_blocks[i], &eraw, &enc_tapes[i], &dx_e, &mut self.g_enc[i], &mut d_eraw);
        }
        scatter_engram(&mut self.g_engram_tables, &eg_ids, &d_eraw, rows, self.engram_hd);
        backend::embed_backward(&dx_e, tokens, &mut self.g_emb, db);
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let mut refs: Vec<&Buf> = vec![
            &self.g_emb, &self.g_norm_f, &self.g_bnd_norm, &self.g_w_bnd_q, &self.g_w_bnd_k,
            &self.g_w_up, &self.g_w_down, &self.g_coarse_scale,
        ];
        for t in &self.g_engram_tables { refs.push(t); }
        for g in self.g_enc.iter().chain(self.g_dec.iter()) {
            refs.push(&g.norm1); refs.push(&g.qkv_w); refs.push(&g.q_norm); refs.push(&g.k_norm);
            refs.push(&g.out_proj_w); refs.push(&g.norm2); refs.push(&g.w1); refs.push(&g.w2);
            refs.push(&g.engram_proj); refs.push(&g.engram_gate);
        }
        for g in &self.g_trunk {
            refs.push(&g.norm1); refs.push(&g.qkv_w); refs.push(&g.q_norm); refs.push(&g.k_norm);
            refs.push(&g.v_res_alpha); refs.push(&g.gate_loc_w); refs.push(&g.gate_glb_w);
            refs.push(&g.out_proj_w); refs.push(&g.norm2); refs.push(&g.w1); refs.push(&g.w2);
        }
        let gnorm = if max_grad_norm > 0.0 { backend::global_grad_norm(&refs, grad_scale) } else { 0.0 };
        let eff = if max_grad_norm > 0.0 && gnorm > max_grad_norm { grad_scale * (max_grad_norm / (gnorm + 1e-6)) } else { grad_scale };
        self.step_count += 1;
        let s = self.step_count;
        self.opt_emb.step(&mut self.tok_emb, &self.g_emb, lr, wd, s, eff);
        self.opt_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        self.opt_bnd_norm.step(&mut self.bnd_norm, &self.g_bnd_norm, lr, 0.0, s, eff);
        self.opt_w_bnd_q.step(&mut self.w_bnd_q, &self.g_w_bnd_q, lr, wd, s, eff);
        self.opt_w_bnd_k.step(&mut self.w_bnd_k, &self.g_w_bnd_k, lr, wd, s, eff);
        self.opt_w_up.step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
        self.opt_w_down.step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
        self.opt_coarse_scale.step(&mut self.coarse_scale, &self.g_coarse_scale, lr, 0.0, s, eff);
        for ((o, t), g) in self.opt_engram_tables.iter_mut().zip(self.engram_tables.iter_mut()).zip(self.g_engram_tables.iter()) {
            o.step(t, g, lr * 4.0, 0.0, s, eff);
        }
        for ((o, b), g) in self.opt_enc.iter_mut().zip(self.enc_blocks.iter_mut()).zip(self.g_enc.iter()) { o.step(b, g, lr, wd, s, eff); }
        for ((o, b), g) in self.opt_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) { o.step(b, g, lr, wd, s, eff); }
        for ((o, b), g) in self.opt_dec.iter_mut().zip(self.dec_blocks.iter_mut()).zip(self.g_dec.iter()) { o.step(b, g, lr, wd, s, eff); }
        gnorm
    }

    pub fn eval_loss(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let db = self.d_byte;
        let dt = self.d_trunk;
        let m_max = (l / CHUNK_RATIO).max(32);

        let mut x = backend::embed_lookup(&self.tok_emb, tokens, db);
        let eg_ids = hash_byte_engram(tokens, 1, l, self.engram_n_slots);
        let eraw = gather_engram(&self.engram_tables, &eg_ids, l, self.engram_hd);
        for b in &self.enc_blocks {
            let (nx, _) = Self::fwd_byte(b, &eraw, &x, 1, l);
            x = nx;
        }
        let h_bnd = backend::rmsnorm(&x, &self.bnd_norm, l, db, 1e-6);
        let q_b = backend::linear(&h_bnd, &self.w_bnd_q, l, db, BND_DIM);
        let k_b = backend::linear(&h_bnd, &self.w_bnd_k, l, db, BND_DIM);
        let p_cpu = backend::cos_boundary_fwd(&q_b, &k_b, 1, l, BND_DIM).to_vec();
        let (sel_idx, p_sel, chunk_of_tok, seq_offs, _) =
            Self::build_packed_chunks(&p_cpu, 1, l, m_max, self.tau_ema);

        let c_byte = backend::gather_rows(&x, &sel_idx, db);
        let mut c = backend::linear(&c_byte, &self.w_up, m_max, db, dt);
        let mut v_first: Option<Buf> = None;
        for (i, b) in self.trunk_blocks.iter().enumerate() {
            let (nc, _, vr) = Self::fwd_trunk(b, &c, 1, m_max, if i > 0 { v_first.as_ref() } else { None });
            c = nc;
            if i == 0 { v_first = Some(vr); }
        }
        let p_sel_buf = Buf::from_slice(&p_sel);
        let c_bar = backend::hnet_ema_fwd(&c, &p_sel_buf, &seq_offs, 1, dt);
        let c_bar_b = backend::linear(&c_bar, &self.w_down, m_max, dt, db);
        let c_full = backend::gather_rows(&c_bar_b, &chunk_of_tok, db);
        let mut xr = backend::vec_scale_add_fwd(&x, &c_full, &self.coarse_scale, l, db);
        for b in &self.dec_blocks {
            let (nx, _) = Self::fwd_byte(b, &eraw, &xr, 1, l);
            xr = nx;
        }
        let h_f = backend::rmsnorm(&xr, &self.norm_f, l, db, 1e-6);
        let logits = backend::linear(&h_f, &self.tok_emb, l, db, self.cfg.vocab_size);
        backend::cross_entropy(&logits, targets, l, self.cfg.vocab_size).0
    }

    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut r: Vec<&Buf> = vec![
            &self.tok_emb, &self.norm_f, &self.bnd_norm, &self.w_bnd_q, &self.w_bnd_k,
            &self.w_up, &self.w_down, &self.coarse_scale,
        ];
        self.opt_emb.push_refs(&mut r); self.opt_norm_f.push_refs(&mut r);
        self.opt_bnd_norm.push_refs(&mut r); self.opt_w_bnd_q.push_refs(&mut r); self.opt_w_bnd_k.push_refs(&mut r);
        self.opt_w_up.push_refs(&mut r); self.opt_w_down.push_refs(&mut r); self.opt_coarse_scale.push_refs(&mut r);
        for (t, o) in self.engram_tables.iter().zip(self.opt_engram_tables.iter()) { r.push(t); o.push_refs(&mut r); }
        for (bs, os) in [(&self.enc_blocks, &self.opt_enc), (&self.dec_blocks, &self.opt_dec)] {
            for (b, o) in bs.iter().zip(os.iter()) {
                r.push(&b.norm1); r.push(&b.qkv_w); r.push(&b.q_norm); r.push(&b.k_norm);
                r.push(&b.out_proj_w); r.push(&b.norm2); r.push(&b.w1); r.push(&b.w2);
                r.push(&b.engram_proj); r.push(&b.engram_gate);
                o.norm1.push_refs(&mut r); o.qkv_w.push_refs(&mut r); o.q_norm.push_refs(&mut r); o.k_norm.push_refs(&mut r);
                o.out_proj_w.push_refs(&mut r); o.norm2.push_refs(&mut r); o.w1.push_refs(&mut r); o.w2.push_refs(&mut r);
                o.engram_proj.push_refs(&mut r); o.engram_gate.push_refs(&mut r);
            }
        }
        for (b, o) in self.trunk_blocks.iter().zip(self.opt_trunk.iter()) {
            r.push(&b.norm1); r.push(&b.qkv_w); r.push(&b.q_norm); r.push(&b.k_norm); r.push(&b.v_res_alpha);
            r.push(&b.gate_loc_w); r.push(&b.gate_glb_w); r.push(&b.out_proj_w); r.push(&b.norm2);
            r.push(&b.w1); r.push(&b.w2);
            o.norm1.push_refs(&mut r); o.qkv_w.push_refs(&mut r); o.q_norm.push_refs(&mut r); o.k_norm.push_refs(&mut r);
            o.v_res_alpha.push_refs(&mut r); o.gate_loc_w.push_refs(&mut r); o.gate_glb_w.push_refs(&mut r);
            o.out_proj_w.push_refs(&mut r); o.norm2.push_refs(&mut r); o.w1.push_refs(&mut r); o.w2.push_refs(&mut r);
        }
        r
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut r: Vec<&mut Buf> = vec![
            &mut self.tok_emb, &mut self.norm_f, &mut self.bnd_norm, &mut self.w_bnd_q, &mut self.w_bnd_k,
            &mut self.w_up, &mut self.w_down, &mut self.coarse_scale,
        ];
        self.opt_emb.push_mut(&mut r); self.opt_norm_f.push_mut(&mut r);
        self.opt_bnd_norm.push_mut(&mut r); self.opt_w_bnd_q.push_mut(&mut r); self.opt_w_bnd_k.push_mut(&mut r);
        self.opt_w_up.push_mut(&mut r); self.opt_w_down.push_mut(&mut r); self.opt_coarse_scale.push_mut(&mut r);
        for (t, o) in self.engram_tables.iter_mut().zip(self.opt_engram_tables.iter_mut()) { r.push(t); o.push_mut(&mut r); }
        for (bs, os) in [(&mut self.enc_blocks, &mut self.opt_enc), (&mut self.dec_blocks, &mut self.opt_dec)] {
            for (b, o) in bs.iter_mut().zip(os.iter_mut()) {
                r.push(&mut b.norm1); r.push(&mut b.qkv_w); r.push(&mut b.q_norm); r.push(&mut b.k_norm);
                r.push(&mut b.out_proj_w); r.push(&mut b.norm2); r.push(&mut b.w1); r.push(&mut b.w2);
                r.push(&mut b.engram_proj); r.push(&mut b.engram_gate);
                o.norm1.push_mut(&mut r); o.qkv_w.push_mut(&mut r); o.q_norm.push_mut(&mut r); o.k_norm.push_mut(&mut r);
                o.out_proj_w.push_mut(&mut r); o.norm2.push_mut(&mut r); o.w1.push_mut(&mut r); o.w2.push_mut(&mut r);
                o.engram_proj.push_mut(&mut r); o.engram_gate.push_mut(&mut r);
            }
        }
        for (b, o) in self.trunk_blocks.iter_mut().zip(self.opt_trunk.iter_mut()) {
            r.push(&mut b.norm1); r.push(&mut b.qkv_w); r.push(&mut b.q_norm); r.push(&mut b.k_norm); r.push(&mut b.v_res_alpha);
            r.push(&mut b.gate_loc_w); r.push(&mut b.gate_glb_w); r.push(&mut b.out_proj_w); r.push(&mut b.norm2);
            r.push(&mut b.w1); r.push(&mut b.w2);
            o.norm1.push_mut(&mut r); o.qkv_w.push_mut(&mut r); o.q_norm.push_mut(&mut r); o.k_norm.push_mut(&mut r);
            o.v_res_alpha.push_mut(&mut r); o.gate_loc_w.push_mut(&mut r); o.gate_glb_w.push_mut(&mut r);
            o.out_proj_w.push_mut(&mut r); o.norm2.push_mut(&mut r); o.w1.push_mut(&mut r); o.w2.push_mut(&mut r);
        }
        r
    }
}
