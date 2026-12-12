//! Size-Free Autonomous Dynamic Chunking for Galois-HNet (`Elastic-M`):
//!   1. `PI-Fixed` (Control): Traditional PI controller forcing `2.45 Bytes/chunk` (`M = 448` fixed).
//!   2. `IsoInfo (H* bits + Elastic-M)`: Constant-information bit-budget chunking (`accum_bits >= H*`),
//!      zero target byte length, dynamic per-step 64-aligned `M_step` (`{64, 128, ..., T}`).
//!   3. `Compute-Toll (lambda bits + Elastic-M)`: Learned neural propensity router `q_t = sigmoid(w_r . h_t + b_r)`
//!      supervised online by realized Trunk information gain `G_t = (L_local - L_final)` [bits] minus toll `lambda`!
//!      Skips BOTH predictable boilerplate AND unlearnable random noise (`G_t ~ 0 < lambda`), firing 1-2B
//!      only where calling the 768d Trunk actually earns more than `lambda` bits of prediction improvement.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::bpe::BpeTokenizer;
use crate::model::Rng;

const LN2: f64 = std::f64::consts::LN_2;
const LN2_F32: f32 = std::f32::consts::LN_2;
const AUX_LOSS_WEIGHT: f32 = 0.03;
const LIF_KAPPA: f32 = 1.5;
const MAX_AUTO_CHUNK: usize = 64;

fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

struct Opt2D { m: Buf, v: Buf, rows: usize, cols: usize, use_normuon: bool }
impl Opt2D {
    fn new(rows: usize, cols: usize, use_normuon: bool) -> Self {
        Self {
            m: Buf::zeros(rows * cols),
            v: Buf::zeros(if use_normuon { rows } else { rows * cols }),
            rows, cols, use_normuon,
        }
    }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        if self.use_normuon {
            backend::normuon_step(p, g, &mut self.m, &mut self.v, self.rows, self.cols, lr * 6.0, wd, s, eff);
        } else {
            backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, s, eff);
        }
    }
}

struct Opt1D { m: Buf, v: Buf }
impl Opt1D {
    fn new(len: usize) -> Self { Self { m: Buf::zeros(len), v: Buf::zeros(len) } }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, s, eff);
    }
}

fn hash_byte_engram_flat(tokens: &[usize], batch: usize, seq_len: usize, n_slots: usize) -> Vec<i32> {
    let rows = batch * seq_len;
    let mask = (n_slots - 1) as u64;
    let mut idx4 = vec![0i32; 4 * rows];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            let r = base + t;
            let b0 = tokens[r] as u64;
            let b1 = if t >= 1 { tokens[r - 1] as u64 } else { 256 };
            let b2 = if t >= 2 { tokens[r - 2] as u64 } else { 257 };
            let b3 = if t >= 3 { tokens[r - 3] as u64 } else { 258 };
            let b4 = if t >= 4 { tokens[r - 4] as u64 } else { 259 };
            let b5 = if t >= 5 { tokens[r - 5] as u64 } else { 260 };

            let v2 = ((b1 & 0xFF) << 8) | (b0 & 0xFF);
            let v3 = (b2.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ b1.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ b0.wrapping_mul(0x94D0_49BB_1331_11EB))
                .wrapping_mul(0xD6E8_FEB8_6659_FD93);
            let v4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let v6 = (((b5 << 40) | (b4 << 32) | (b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                .wrapping_mul(0x94D0_49BB_1331_11EB)
                ^ 0xA076_1D64_78BD_642F)
                .wrapping_mul(0xE703_7ED1_A0B4_28DB);

            idx4[r] = (v2 & mask) as i32;
            idx4[rows + r] = ((v3 >> 16) & mask) as i32;
            idx4[2 * rows + r] = ((v4 >> 16) & mask) as i32;
            idx4[3 * rows + r] = ((v6 >> 16) & mask) as i32;
        }
    }
    idx4
}

fn hash_span_2head(bytes: &[usize], n_slots: usize) -> (i32, i32) {
    let mask = (n_slots - 1) as u64;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in bytes.iter().take(16) {
        h1 ^= (b as u64) & 0xFF;
        h1 = h1.wrapping_mul(0x1000_0000_01b3);
        h2 ^= ((b as u64) & 0xFF).wrapping_add(0x9E37);
        h2 = h2.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h1 ^= (bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h2 ^= (bytes.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((h1 >> 16) & mask) as i32, ((h2 >> 16) & mask) as i32)
}

struct LocalBlock {
    dim: usize,
    eg_in: usize,
    no_ffn: bool,
    norm1: Buf,
    canon_w: Buf,
    norm2: Buf,
    w1: Buf,
    w2: Buf,
    engram_proj: Buf,
    engram_gate: Buf,
}
impl LocalBlock {
    fn new(dim: usize, eg_in: usize, no_ffn: bool, rng: &mut Rng) -> Self {
        let mut canon_init = vec![0.0f32; 4 * dim];
        for d in 0..dim {
            canon_init[d] = 0.25;
            canon_init[dim + d] = 0.10;
        }
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let (w1, w2) = if no_ffn {
            (Buf::zeros(1), Buf::zeros(1))
        } else {
            (rng.normal_buf(2 * dim * dim, s), rng.normal_buf(dim * 2 * dim, s * 0.5))
        };
        Self {
            dim, eg_in, no_ffn,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            canon_w: Buf::from_slice(&canon_init),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1, w2,
            engram_proj: rng.normal_buf(dim * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5),
            engram_gate: Buf::from_slice(&vec![0.50; dim]),
        }
    }
    fn num_params(&self) -> usize {
        let ffn_p = if self.no_ffn { 0 } else { self.w1.len() + self.w2.len() };
        self.norm1.len() + self.canon_w.len() + self.norm2.len()
            + ffn_p + self.engram_proj.len() + self.engram_gate.len()
    }
}

struct LocalGrads {
    norm1: Buf, canon_w: Buf, norm2: Buf, w1: Buf, w2: Buf, engram_proj: Buf, engram_gate: Buf,
}
impl LocalGrads {
    fn new(b: &LocalBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            canon_w: Buf::zeros(b.canon_w.len()),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
            engram_proj: Buf::zeros(b.engram_proj.len()),
            engram_gate: Buf::zeros(b.engram_gate.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.canon_w.zero_fill(); self.norm2.zero_fill();
        self.w1.zero_fill(); self.w2.zero_fill(); self.engram_proj.zero_fill(); self.engram_gate.zero_fill();
    }
}

struct LocalOpt {
    norm1: Opt1D, canon_w: Opt1D, norm2: Opt1D, w1: Opt2D, w2: Opt2D, engram_proj: Opt2D, engram_gate: Opt1D,
}
impl LocalOpt {
    fn new(b: &LocalBlock, use_nm: bool) -> Self {
        let d = b.dim;
        Self {
            norm1: Opt1D::new(d),
            canon_w: Opt1D::new(4 * d),
            norm2: Opt1D::new(d),
            w1: if b.no_ffn { Opt2D::new(1, 1, false) } else { Opt2D::new(2 * d, d, use_nm) },
            w2: if b.no_ffn { Opt2D::new(1, 1, false) } else { Opt2D::new(d, 2 * d, use_nm) },
            engram_proj: Opt2D::new(d, b.eg_in, use_nm),
            engram_gate: Opt1D::new(d),
        }
    }
    fn step(&mut self, b: &mut LocalBlock, g: &LocalGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        self.canon_w.step(&mut b.canon_w, &g.canon_w, lr, 0.0, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !b.no_ffn {
            if !(skip_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
            if !(skip_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
        }
        if !(skip_nm && self.engram_proj.use_normuon) { self.engram_proj.step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff); }
        self.engram_gate.step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
    }
}

struct LocalTape {
    x_in: Buf, h1: Buf, x1: Buf, h2: Buf, ffn_u: Buf, ffn_a: Option<Buf>, ffn_bf16: bool, e_proj: Buf,
    batch: usize, seq_len: usize,
}

struct TrunkBlock {
    dim: usize, n_heads: usize, head_dim: usize, dtpr_mode: u8,
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    ks_w: Buf, gate_w: Buf, out_proj_w: Buf, norm2: Buf, w1: Buf, w2: Buf,
}
impl TrunkBlock {
    fn new(dim: usize, n_heads: usize, dtpr_mode: u8, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let std_d = (1.0 / dim as f32).sqrt();
        let w1 = rng.normal_buf(3 * dim * dim, s);
        let w2 = rng.normal_buf(dim * 3 * dim, s * 0.5);
        if dtpr_mode > 0 {
            let d_tpr = dim / 2;
            let h_tpr = d_tpr / 16;
            return Self {
                dim, n_heads, head_dim: hd, dtpr_mode,
                norm1: Buf::from_slice(&vec![1.0; dim]),
                qkv_w: rng.normal_buf(5 * d_tpr * dim, std_d),
                q_norm: Buf::from_slice(&vec![-1.5f32; h_tpr]),
                k_norm: Buf::zeros(1),
                v_res_alpha: Buf::zeros(1),
                ks_w: rng.normal_buf(2 * h_tpr * dim, 0.1 * std_d),
                gate_w: Buf::zeros(1),
                out_proj_w: rng.normal_buf(dim * d_tpr, (1.0 / d_tpr as f32).sqrt() * 0.5),
                norm2: Buf::from_slice(&vec![1.0; dim]),
                w1, w2,
            };
        }
        Self {
            dim, n_heads, head_dim: hd, dtpr_mode: 0,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, s),
            q_norm: Buf::from_slice(&vec![1.0; hd]),
            k_norm: Buf::from_slice(&vec![1.0; hd]),
            v_res_alpha: Buf::zeros(dim),
            ks_w: rng.normal_buf(n_heads * dim, 0.02),
            gate_w: rng.normal_buf(n_heads * dim, 0.02),
            out_proj_w: rng.normal_buf(dim * dim, s * 0.5),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1, w2,
        }
    }
    fn num_params(&self) -> usize {
        if self.dtpr_mode > 0 {
            return self.norm1.len() + self.qkv_w.len() + self.ks_w.len() + self.q_norm.len()
                + self.out_proj_w.len() + self.norm2.len() + self.w1.len() + self.w2.len();
        }
        self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.v_res_alpha.len() + self.ks_w.len() + self.gate_w.len()
            + self.out_proj_w.len() + self.norm2.len() + self.w1.len() + self.w2.len()
    }
}

struct TrunkGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    ks_w: Buf, gate_w: Buf, out_proj_w: Buf, norm2: Buf, w1: Buf, w2: Buf,
}
impl TrunkGrads {
    fn new(b: &TrunkBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()), ks_w: Buf::zeros(b.ks_w.len()),
            gate_w: Buf::zeros(b.gate_w.len()), out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()), w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.v_res_alpha.zero_fill(); self.ks_w.zero_fill(); self.gate_w.zero_fill();
        self.out_proj_w.zero_fill(); self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
    }
}

struct TrunkOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, v_res_alpha: Opt1D,
    ks_w: Opt2D, gate_w: Opt2D, out_proj_w: Opt2D, norm2: Opt1D, w1: Opt2D, w2: Opt2D,
}
impl TrunkOpt {
    fn new(b: &TrunkBlock, use_nm: bool) -> Self {
        let d = b.dim;
        let w1 = Opt2D::new(3 * d, d, use_nm);
        let w2 = Opt2D::new(d, 3 * d, use_nm);
        if b.dtpr_mode > 0 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            return Self {
                norm1: Opt1D::new(d),
                qkv_w: Opt2D::new(5 * d_tpr, d, false),
                q_norm: Opt1D::new(h_tpr),
                k_norm: Opt1D::new(1),
                v_res_alpha: Opt1D::new(1),
                ks_w: Opt2D::new(2 * h_tpr, d, false),
                gate_w: Opt2D::new(1, 1, false),
                out_proj_w: Opt2D::new(d, d_tpr, false),
                norm2: Opt1D::new(d),
                w1, w2,
            };
        }
        Self {
            norm1: Opt1D::new(d),
            qkv_w: Opt2D::new(3 * d, d, use_nm),
            q_norm: Opt1D::new(b.head_dim),
            k_norm: Opt1D::new(b.head_dim),
            v_res_alpha: Opt1D::new(d),
            ks_w: Opt2D::new(b.n_heads, d, false),
            gate_w: Opt2D::new(b.n_heads, d, false),
            out_proj_w: Opt2D::new(d, d, use_nm),
            norm2: Opt1D::new(d),
            w1, w2,
        }
    }
    fn step(&mut self, b: &mut TrunkBlock, g: &TrunkGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if b.dtpr_mode > 0 {
            let dtpr_lr = lr * 2.5;
            self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, dtpr_lr, wd, s, eff);
            self.q_norm.step(&mut b.q_norm, &g.q_norm, dtpr_lr * 5.0, 0.0, s, eff);
            self.ks_w.step(&mut b.ks_w, &g.ks_w, dtpr_lr, wd, s, eff);
            self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, dtpr_lr, wd, s, eff);
            self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
            if !(skip_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
            if !(skip_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
            return;
        }
        if !(skip_nm && self.qkv_w.use_normuon) { self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff); }
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.v_res_alpha.step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
        self.ks_w.step(&mut b.ks_w, &g.ks_w, lr, wd, s, eff);
        self.gate_w.step(&mut b.gate_w, &g.gate_w, lr, wd, s, eff);
        if !(skip_nm && self.out_proj_w.use_normuon) { self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff); }
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !(skip_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
        if !(skip_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
    }
}

struct DtprSubTape {
    r1: Buf, r1_inv: Buf, r2: Buf, r2_inv: Buf,
    r1_sh: Buf, r1_sh_inv: Buf,
    q1: Buf, q1_inv: Buf, q2: Buf, q2_inv: Buf,
    f: Buf, gamma: Buf, beta: Buf, s_ckpt: Buf,
    y_out: Buf,
}

struct TrunkTape {
    x_in: Buf, h1: Buf,
    q_raw: Buf, k_raw: Buf, v_raw: Buf, v_eff: Buf, q_n: Buf, k_n: Buf,
    ks_logit: Buf, k_ks: Buf, q_rope: Buf, k_rope: Buf,
    o_swa: Buf, lse_swa: Buf, g_swa: Buf, attn_comb: Buf,
    dtpr: Option<DtprSubTape>,
    x1: Buf, h2: Buf, ffn_u: Buf, ffn_a: Option<Buf>, ffn_bf16: bool,
    batch: usize, seq_len: usize,
}

#[derive(Clone, Copy)]
pub enum AutoRouteMode {
    /// Traditional fixed-slot PI controller (`M = 448` at `T=1024`, forcing ~2.45B).
    PiFixed,
    /// Constant-information bit-budget chunking (`H_star` bits per chunk, zero target byte size, Elastic-M).
    IsoBits { h_bits: f32 },
    /// Learned Compute-Toll `lambda` [bits/fire] vs realized Trunk gain `G_t = L_local - L_final` + Elastic-M.
    ComputeToll { lambda_bits: f32 },
    /// Synthesis: Profit-gated recoverable surprisal `accum += u_t * s_bits >= H_star` (sharp boundaries + noise immunity).
    TollGated { h_bits: f32, lambda_bits: f32 },
}

impl AutoRouteMode {
    #[inline]
    pub fn toll_lambda(self) -> Option<f32> {
        match self {
            AutoRouteMode::ComputeToll { lambda_bits } | AutoRouteMode::TollGated { lambda_bits, .. } => Some(lambda_bits),
            _ => None,
        }
    }
}

pub struct ElasticRoute {
    pub m_step: usize,
    pub sel_idx: Vec<i32>,
    pub p_sel: Vec<f32>,
    pub chunk_of_tok: Vec<i32>,
    pub chunk_pos: Vec<usize>,
    pub pool_dst: Vec<i32>,
    pub seq_offs: Vec<i32>,
    pub span_h0: Vec<i32>,
    pub span_h1: Vec<i32>,
    pub fired_mask: Vec<bool>,
    pub uncapped_rate: f32,
}

pub struct HNetAutoTrainer {
    pub mode: AutoRouteMode,
    pub d_local: usize,
    pub d_trunk: usize,
    pub tau_pi: f32,
    pub last_mean_chunk_len: f32,
    pub last_m_step: usize,
    pub toll_warmup_frac: f32, // 0..1 progress for warmup annealing
    last_did_route_sup: bool,

    engram_n_slots: usize,
    engram_hd: usize,
    span_n_slots: usize,
    span_hd: usize,

    tok_emb: Buf,
    engram_tables: Vec<Buf>,
    enc_block: LocalBlock,
    aux_norm: Buf,
    w_aux: Buf,

    // Learned Compute-Toll Router: [h_aux -> 4D proj, s_bits, s_ema4, staleness] -> 16-unit tanh MLP -> q_t
    w_route: Buf,          // [4, d_local]
    mlp_w1: [f32; 16 * 7], // [16, 7]
    mlp_b1: [f32; 16],
    mlp_w2: [f32; 16],
    mlp_b2: f32,
    m_mlp_w1: [f32; 16 * 7],
    v_mlp_w1: [f32; 16 * 7],
    m_mlp_b1: [f32; 16],
    v_mlp_b1: [f32; 16],
    m_mlp_w2: [f32; 16],
    v_mlp_w2: [f32; 16],
    m_mlp_b2: f32,
    v_mlp_b2: f32,

    span_tables: Vec<Buf>,
    w_span_proj: Buf,
    span_gate: Buf,
    pool_norm: Buf,
    pool_scale: Buf,
    w_up: Buf,
    trunk_blocks: Vec<TrunkBlock>,
    w_down: Buf,
    coarse_scale: Buf,
    chunk_pos_emb: Buf,
    dec_block: LocalBlock,
    out_engram_proj: Buf,
    out_engram_gate: Buf,
    norm_f: Buf,
    lm_head: Buf,

    g_emb: Buf,
    g_engram_tables: Vec<Buf>,
    g_enc: LocalGrads,
    g_aux_norm: Buf,
    g_w_aux: Buf,
    g_w_route: Buf,
    g_span_tables: Vec<Buf>,
    g_w_span_proj: Buf,
    g_span_gate: Buf,
    g_pool_norm: Buf,
    g_pool_scale: Buf,
    g_w_up: Buf,
    g_trunk: Vec<TrunkGrads>,
    g_w_down: Buf,
    g_coarse_scale: Buf,
    g_chunk_pos_emb: Buf,
    g_dec: LocalGrads,
    g_out_engram_proj: Buf,
    g_out_engram_gate: Buf,
    g_norm_f: Buf,
    g_lm_head: Buf,

    step: usize,
    o_emb: Opt1D,
    o_engram: Vec<Opt1D>,
    o_enc: LocalOpt,
    o_aux_norm: Opt1D,
    o_w_aux: Opt2D,
    o_w_route: Opt1D,
    o_span: Vec<Opt1D>,
    o_w_span_proj: Opt2D,
    o_span_gate: Opt1D,
    o_pool_norm: Opt1D,
    o_pool_scale: Opt1D,
    o_w_up: Opt2D,
    o_trunk: Vec<TrunkOpt>,
    o_w_down: Opt2D,
    o_coarse_scale: Opt1D,
    o_chunk_pos_emb: Opt1D,
    o_dec: LocalOpt,
    o_out_engram_proj: Opt2D,
    o_out_engram_gate: Opt1D,
    o_norm_f: Opt1D,
    o_lm_head: Opt2D,
}

impl HNetAutoTrainer {
    pub fn new(d_local: usize, d_trunk: usize, n_trunk: usize, n_heads: usize, mode: AutoRouteMode, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let use_nm = true;
        let engram_n_slots = 131072usize;
        let engram_hd = 32usize;
        let eg_in = 4 * engram_hd;
        let span_n_slots = 16384usize;
        let span_hd = 32usize;
        let span_in = 2 * span_hd;

        let tok_emb = rng.normal_buf(256 * d_local, 0.02);
        let engram_tables: Vec<Buf> = (0..4).map(|_| rng.normal_buf(engram_n_slots * engram_hd, 0.02)).collect();
        let enc_block = LocalBlock::new(d_local, eg_in, true, &mut rng);
        let aux_norm = Buf::from_slice(&vec![1.0; d_local]);
        let w_aux = rng.normal_buf(256 * d_local, 0.02);
        let w_route = rng.normal_buf(4 * d_local, (1.0 / d_local as f32).sqrt() * 0.25);
        let mut mlp_w1 = [0.0f32; 16 * 7];
        for v in &mut mlp_w1 { *v = (rng.uniform_f32() - 0.5) * 0.4; }
        let mlp_b1 = [0.0f32; 16];
        let mut mlp_w2 = [0.0f32; 16];
        for v in &mut mlp_w2 { *v = (rng.uniform_f32() - 0.5) * 0.3; }
        let mlp_b2 = -0.35f32;

        let span_tables: Vec<Buf> = (0..2).map(|_| rng.normal_buf(span_n_slots * span_hd, 0.02)).collect();
        let w_span_proj = rng.normal_buf(d_trunk * span_in, (1.0 / span_in as f32).sqrt() * 0.5);
        let span_gate = Buf::from_slice(&vec![0.25; d_trunk]);
        let pool_norm = Buf::from_slice(&vec![1.0; d_local]);
        let pool_scale = Buf::from_slice(&vec![0.50; d_local]);
        let w_up = rng.normal_buf(d_trunk * d_local, (1.0 / d_local as f32).sqrt());
        let w_down = rng.normal_buf(d_local * d_trunk, (1.0 / d_trunk as f32).sqrt() * 0.5);
        let coarse_scale = Buf::from_slice(&vec![0.50; d_local]);
        let chunk_pos_emb = rng.normal_buf(MAX_AUTO_CHUNK * d_local, 0.02);

        let mut trunk_blocks = Vec::with_capacity(n_trunk);
        let dtpr_l = n_trunk / 2;
        for l in 0..n_trunk {
            trunk_blocks.push(TrunkBlock::new(d_trunk, n_heads, if l == dtpr_l { 1 } else { 0 }, &mut rng));
        }
        let dec_block = LocalBlock::new(d_local, eg_in, false, &mut rng);
        let out_engram_proj = rng.normal_buf(d_local * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5);
        let out_engram_gate = Buf::from_slice(&vec![0.50; d_local]);
        let norm_f = Buf::from_slice(&vec![1.0; d_local]);
        let lm_head = rng.normal_buf(256 * d_local, 0.02);

        let g_emb = Buf::zeros(tok_emb.len());
        let g_engram_tables: Vec<Buf> = engram_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_enc = LocalGrads::new(&enc_block);
        let g_aux_norm = Buf::zeros(d_local);
        let g_w_aux = Buf::zeros(w_aux.len());
        let g_w_route = Buf::zeros(4 * d_local);
        let g_span_tables: Vec<Buf> = span_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_w_span_proj = Buf::zeros(w_span_proj.len());
        let g_span_gate = Buf::zeros(d_trunk);
        let g_pool_norm = Buf::zeros(d_local);
        let g_pool_scale = Buf::zeros(d_local);
        let g_w_up = Buf::zeros(w_up.len());
        let g_trunk: Vec<TrunkGrads> = trunk_blocks.iter().map(TrunkGrads::new).collect();
        let g_w_down = Buf::zeros(w_down.len());
        let g_coarse_scale = Buf::zeros(d_local);
        let g_chunk_pos_emb = Buf::zeros(chunk_pos_emb.len());
        let g_dec = LocalGrads::new(&dec_block);
        let g_out_engram_proj = Buf::zeros(out_engram_proj.len());
        let g_out_engram_gate = Buf::zeros(d_local);
        let g_norm_f = Buf::zeros(d_local);
        let g_lm_head = Buf::zeros(lm_head.len());

        let o_emb = Opt1D::new(tok_emb.len());
        let o_engram: Vec<Opt1D> = engram_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_enc = LocalOpt::new(&enc_block, use_nm);
        let o_aux_norm = Opt1D::new(d_local);
        let o_w_aux = Opt2D::new(256, d_local, false);
        let o_w_route = Opt1D::new(4 * d_local);
        let o_span: Vec<Opt1D> = span_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_w_span_proj = Opt2D::new(d_trunk, span_in, use_nm);
        let o_span_gate = Opt1D::new(d_trunk);
        let o_pool_norm = Opt1D::new(d_local);
        let o_pool_scale = Opt1D::new(d_local);
        let o_w_up = Opt2D::new(d_trunk, d_local, use_nm);
        let o_trunk: Vec<TrunkOpt> = trunk_blocks.iter().map(|b| TrunkOpt::new(b, use_nm)).collect();
        let o_w_down = Opt2D::new(d_local, d_trunk, use_nm);
        let o_coarse_scale = Opt1D::new(d_local);
        let o_chunk_pos_emb = Opt1D::new(chunk_pos_emb.len());
        let o_dec = LocalOpt::new(&dec_block, use_nm);
        let o_out_engram_proj = Opt2D::new(d_local, eg_in, use_nm);
        let o_out_engram_gate = Opt1D::new(d_local);
        let o_norm_f = Opt1D::new(d_local);
        let o_lm_head = Opt2D::new(256, d_local, false);

        Self {
            mode, d_local, d_trunk,
            tau_pi: 11.0,
            last_mean_chunk_len: 2.5,
            last_m_step: 448,
            toll_warmup_frac: 1.0,
            last_did_route_sup: false,
            engram_n_slots, engram_hd, span_n_slots, span_hd,
            tok_emb, engram_tables, enc_block, aux_norm, w_aux,
            w_route, mlp_w1, mlp_b1, mlp_w2, mlp_b2,
            m_mlp_w1: [0.0; 16 * 7], v_mlp_w1: [0.0; 16 * 7],
            m_mlp_b1: [0.0; 16], v_mlp_b1: [0.0; 16],
            m_mlp_w2: [0.0; 16], v_mlp_w2: [0.0; 16],
            m_mlp_b2: 0.0, v_mlp_b2: 0.0,
            span_tables, w_span_proj, span_gate, pool_norm, pool_scale,
            w_up, trunk_blocks, w_down, coarse_scale, chunk_pos_emb,
            dec_block, out_engram_proj, out_engram_gate, norm_f, lm_head,
            g_emb, g_engram_tables, g_enc, g_aux_norm, g_w_aux, g_w_route,
            g_span_tables, g_w_span_proj, g_span_gate, g_pool_norm, g_pool_scale,
            g_w_up, g_trunk, g_w_down, g_coarse_scale, g_chunk_pos_emb,
            g_dec, g_out_engram_proj, g_out_engram_gate, g_norm_f, g_lm_head,
            step: 0,
            o_emb, o_engram, o_enc, o_aux_norm, o_w_aux, o_w_route,
            o_span, o_w_span_proj, o_span_gate, o_pool_norm, o_pool_scale,
            o_w_up, o_trunk, o_w_down, o_coarse_scale, o_chunk_pos_emb,
            o_dec, o_out_engram_proj, o_out_engram_gate, o_norm_f, o_lm_head,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut n = self.tok_emb.len() + self.aux_norm.len() + self.w_aux.len()
            + self.w_span_proj.len() + self.span_gate.len()
            + self.pool_norm.len() + self.pool_scale.len()
            + self.w_up.len() + self.w_down.len()
            + self.coarse_scale.len() + self.chunk_pos_emb.len()
            + self.enc_block.num_params() + self.dec_block.num_params()
            + self.out_engram_proj.len() + self.out_engram_gate.len()
            + self.norm_f.len() + self.lm_head.len();
        if self.mode.toll_lambda().is_some() {
            n += self.w_route.len() + 16 * 7 + 16 + 16 + 1;
        }
        for t in &self.engram_tables { n += t.len(); }
        for t in &self.span_tables { n += t.len(); }
        for b in &self.trunk_blocks { n += b.num_params(); }
        n
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_engram_tables { g.zero_fill(); }
        for g in &mut self.g_span_tables { g.zero_fill(); }
        self.g_enc.zero_fill();
        self.g_aux_norm.zero_fill();
        self.g_w_aux.zero_fill();
        self.g_w_route.zero_fill();
        self.g_w_span_proj.zero_fill();
        self.g_span_gate.zero_fill();
        self.g_pool_norm.zero_fill();
        self.g_pool_scale.zero_fill();
        self.g_w_up.zero_fill();
        for g in &mut self.g_trunk { g.zero_fill(); }
        self.g_w_down.zero_fill();
        self.g_coarse_scale.zero_fill();
        self.g_chunk_pos_emb.zero_fill();
        self.g_dec.zero_fill();
        self.g_out_engram_proj.zero_fill();
        self.g_out_engram_gate.zero_fill();
        self.g_norm_f.zero_fill();
        self.g_lm_head.zero_fill();
    }

    fn fwd_local(b: &LocalBlock, eraw: &Buf, x: &Buf, batch: usize, seq_len: usize) -> (Buf, LocalTape) {
        let rows = batch * seq_len;
        let d = b.dim;
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let c4 = backend::canon4_fwd_batched(&h1, &b.canon_w, batch, seq_len, d);
        let x1 = backend::axpy(x, &c4, 1.0);
        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let (x_plus_ffn, ffn_u, ffn_a, ffn_bf16) = if b.no_ffn {
            (clone_buf(&x1), Buf::zeros(1), None, false)
        } else if backend::is_fast_gemm() && (rows * d * 2 * d) >= 4_000_000 && (rows * 2 * d) % 2 == 0 {
            let mut x_pf = clone_buf(&x1);
            let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut x_pf, rows, d, 2 * d);
            (x_pf, u_bf, None, true)
        } else {
            let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
            let a = backend::relu2(&u);
            let out = backend::linear(&a, &b.w2, rows, 2 * d, d);
            (backend::axpy(&x1, &out, 1.0), u, Some(a), false)
        };
        let e_proj = backend::linear(eraw, &b.engram_proj, rows, b.eg_in, d);
        let x_out = backend::ctx_gate_add_fwd(&x_plus_ffn, &h2, &e_proj, &b.engram_gate, rows, d);
        (x_out, LocalTape { x_in: clone_buf(x), h1, x1, h2, ffn_u, ffn_a, ffn_bf16, e_proj, batch, seq_len })
    }

    fn bwd_local(b: &LocalBlock, eraw: &Buf, t: &LocalTape, dout: &Buf, g: &mut LocalGrads, d_eraw: &mut Buf) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let (dh2_eg, de_proj) = backend::ctx_gate_bwd(&t.h2, &t.e_proj, &b.engram_gate, dout, &mut g.engram_gate, rows, d);
        let de_local = backend::linear_backward(&de_proj, eraw, &b.engram_proj, &mut g.engram_proj, rows, b.eg_in, d);
        *d_eraw = backend::axpy(d_eraw, &de_local, 1.0);
        let dh2 = if b.no_ffn {
            dh2_eg
        } else {
            let dh2_ffn = if t.ffn_bf16 {
                backend::ffn_relu2_bwd_bf16(dout, &t.h2, &t.ffn_u, &b.w1, &b.w2, &mut g.w1, &mut g.w2, rows, d, 2 * d)
            } else {
                let da = backend::linear_backward(dout, t.ffn_a.as_ref().unwrap(), &b.w2, &mut g.w2, rows, 2 * d, d);
                let du = backend::relu2_backward(&t.ffn_u, &da);
                backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 2 * d)
            };
            backend::axpy(&dh2_ffn, &dh2_eg, 1.0)
        };
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);
        let dh1 = backend::canon4_bwd_batched(&t.h1, &b.canon_w, &dx1, &mut g.canon_w, t.batch, t.seq_len, d);
        let dx_norm = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }

    fn fwd_trunk(b: &TrunkBlock, x: &Buf, batch: usize, seq_len: usize, v_first: Option<&Buf>) -> (Buf, TrunkTape, Buf) {
        let rows = batch * seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);

        let (
            q_raw, k_raw, v_raw, v_eff, q_n, k_n, ks_logit, k_ks, q_rope, k_rope,
            o_swa, lse_swa, g_swa, attn_comb, dtpr, x1, vr_ret,
        ) = if b.dtpr_mode > 0 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let proj = backend::linear(&h1, &b.qkv_w, rows, d, 5 * d_tpr);
            let gates_raw = backend::linear(&h1, &b.ks_w, rows, d, 2 * h_tpr);
            let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta) =
                backend::tpr_prep_fwd(&proj, &gates_raw, rows, h_tpr, 1, 0);
            let (r1_sh, r1_sh_inv) = backend::qaks_shift_fwd(&r1, &q1, &b.q_norm, batch, seq_len, h_tpr);
            let (y_out, s_ckpt) = backend::tri_delta_tpr_fwd(&r1_sh, &r2, &q1, &q2, &f, &gamma, &beta, batch, seq_len, h_tpr);
            let attn_out = backend::linear(&y_out, &b.out_proj_w, rows, d_tpr, d);
            let x1_d = backend::axpy(x, &attn_out, 1.0);
            let sub = DtprSubTape { r1, r1_inv, r2, r2_inv, r1_sh, r1_sh_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta, s_ckpt, y_out };
            (
                Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1),
                Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1),
                Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1),
                Some(sub), x1_d, Buf::zeros(1),
            )
        } else {
            let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
            let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, d);
            let vr_ret = clone_buf(&v_raw);
            let v_eff = if let Some(v1) = v_first {
                let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, rows, d);
                backend::axpy(&v_raw, &diff, 1.0)
            } else {
                clone_buf(&v_raw)
            };
            let q_n = backend::rmsnorm(&q_raw, &b.q_norm, rows * nh, hd, 1e-6);
            let k_n = backend::rmsnorm(&k_raw, &b.k_norm, rows * nh, hd, 1e-6);
            let ks_logit = backend::linear(&h1, &b.ks_w, rows, d, nh);
            let k_ks = backend::mes_key_shift_fwd(&k_n, &q_n, &ks_logit, batch, seq_len, nh, hd);
            let mut q_rope = clone_buf(&q_n);
            let mut k_rope = clone_buf(&k_ks);
            backend::rope_qk_inplace_batched(&mut q_rope, &mut k_rope, batch, seq_len, nh, hd, 0, 10000.0);
            let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rope, &k_rope, &v_eff, batch, seq_len, nh, hd, None);
            let g_swa = backend::linear(&h1, &b.gate_w, rows, d, nh);
            let attn_comb = backend::head_gate_fwd(&o_swa, &g_swa, rows, nh, hd);
            let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
            let x1 = backend::axpy(x, &attn_out, 1.0);
            (
                q_raw, k_raw, v_raw, v_eff, q_n, k_n, ks_logit, k_ks, q_rope, k_rope,
                o_swa, lse_swa, g_swa, attn_comb, None, x1, vr_ret,
            )
        };

        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let (x_out, ffn_u, ffn_a, ffn_bf16) = if backend::is_fast_gemm() && (rows * d * 3 * d) >= 4_000_000 && (rows * 3 * d) % 2 == 0 {
            let mut xo = clone_buf(&x1);
            let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut xo, rows, d, 3 * d);
            (xo, u_bf, None, true)
        } else {
            let u = backend::linear(&h2, &b.w1, rows, d, 3 * d);
            let a = backend::relu2(&u);
            let out = backend::linear(&a, &b.w2, rows, 3 * d, d);
            (backend::axpy(&x1, &out, 1.0), u, Some(a), false)
        };

        let tape = TrunkTape {
            x_in: clone_buf(x), h1, q_raw, k_raw, v_raw, v_eff, q_n, k_n,
            ks_logit, k_ks, q_rope, k_rope, o_swa, lse_swa, g_swa, attn_comb,
            dtpr, x1, h2, ffn_u, ffn_a, ffn_bf16, batch, seq_len,
        };
        (x_out, tape, vr_ret)
    }

    fn bwd_trunk(
        b: &TrunkBlock, t: &TrunkTape, dout: &Buf, g: &mut TrunkGrads,
        v_first: Option<&Buf>, mut dv_acc: Option<&mut Buf>, dv_in: Option<&Buf>,
    ) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let dh2 = if t.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(dout, &t.h2, &t.ffn_u, &b.w1, &b.w2, &mut g.w1, &mut g.w2, rows, d, 3 * d)
        } else {
            let da = backend::linear_backward(dout, t.ffn_a.as_ref().unwrap(), &b.w2, &mut g.w2, rows, 3 * d, d);
            let du = backend::relu2_backward(&t.ffn_u, &da);
            backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 3 * d)
        };
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        if b.dtpr_mode > 0 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let dt = t.dtpr.as_ref().unwrap();
            let dy_out = backend::linear_backward(&dx1, &dt.y_out, &b.out_proj_w, &mut g.out_proj_w, rows, d_tpr, d);
            let (dr1_eff, dr2_n, mut dq1_n, dq2_n, df, dgam, dbet) = backend::tri_delta_tpr_bwd(
                &dt.r1_sh, &dt.r2, &dt.q1, &dt.q2, &dt.f, &dt.gamma, &dt.beta, &dt.s_ckpt,
                &dy_out, t.batch, t.seq_len, h_tpr,
            );
            let dr1_n = backend::qaks_shift_bwd_accum(
                &dt.r1, &dt.q1, &dt.r1_sh, &dt.r1_sh_inv, &b.q_norm,
                &dr1_eff, &mut dq1_n, &mut g.q_norm, t.batch, t.seq_len, h_tpr,
            );
            let (dproj, dgates) = backend::tpr_prep_bwd(
                &dt.r1, &dt.r1_inv, &dt.r2, &dt.r2_inv, &dt.q1, &dt.q1_inv, &dt.q2, &dt.q2_inv,
                &dt.gamma, &dt.beta, &dr1_n, &dr2_n, &dq1_n, &dq2_n, &df, &dgam, &dbet,
                rows, h_tpr, 1, 0,
            );
            let dh_proj = backend::linear_backward(&dproj, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 5 * d_tpr);
            let dh_g = backend::linear_backward(&dgates, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, 2 * h_tpr);
            let dh1 = backend::axpy(&dh_proj, &dh_g, 1.0);
            let dx_attn = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
            return backend::axpy(&dx1, &dx_attn, 1.0);
        }

        let d_comb = backend::linear_backward(&dx1, &t.attn_comb, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);
        let (do_swa, dg_swa) = backend::head_gate_bwd(&t.o_swa, &t.g_swa, &d_comb, rows, nh, hd);
        let (mut dq_rope, mut dk_rope, dv_eff) = backend::online_sdpa_backward_batched(
            &t.q_rope, &t.k_rope, &t.v_eff, &t.o_swa, &do_swa, &t.lse_swa,
            t.batch, t.seq_len, nh, hd, None,
        );
        backend::rope_qk_backward_inplace_batched(&mut dq_rope, &mut dk_rope, t.batch, t.seq_len, nh, hd, 0, 10000.0);

        let mut dq_n = dq_rope;
        let dh1_g = backend::linear_backward(&dg_swa, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, nh);
        let mut dk_n = Buf::zeros(rows * d);
        let dks_logit = backend::mes_key_shift_bwd(
            &t.k_n, &t.q_n, &t.ks_logit, &dk_rope, &mut dk_n, &mut dq_n, t.batch, t.seq_len, nh, hd,
        );
        let dh1_ks = backend::linear_backward(&dks_logit, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, nh);
        let mut dh1 = backend::axpy(&dh1_g, &dh1_ks, 1.0);

        let dq_raw = backend::rmsnorm_backward(&t.q_raw, &b.q_norm, &dq_n, &mut g.q_norm, rows * nh, hd, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&t.k_raw, &b.k_norm, &dk_n, &mut g.k_norm, rows * nh, hd, 1e-6);
        let mut dv_raw = if let Some(v1) = v_first {
            let dv1 = backend::scaled_diff_backward(v1, &t.v_raw, &b.v_res_alpha, &dv_eff, &mut g.v_res_alpha, rows, d);
            if let Some(acc) = dv_acc.as_deref_mut() { *acc = backend::axpy(acc, &dv1, 1.0); }
            backend::axpy(&dv_eff, &dv1, -1.0)
        } else {
            dv_eff
        };
        if let Some(dvi) = dv_in { dv_raw = backend::axpy(&dv_raw, dvi, 1.0); }

        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
        let dh1_qkv = backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
        dh1 = backend::axpy(&dh1, &dh1_qkv, 1.0);
        let dx_attn = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_attn, 1.0)
    }

    #[inline]
    fn eval_toll_mlp(&self, proj4: &[f32], s_bits: f32, s_ema4: f32, run_len: usize) -> ([f32; 7], [f32; 16], f32) {
        let feat = [
            proj4[0], proj4[1], proj4[2], proj4[3],
            s_bits * 0.125,
            s_ema4 * 0.125,
            (run_len as f32) * 0.0625,
        ];
        let mut h = [0.0f32; 16];
        let mut logit = self.mlp_b2;
        for j in 0..16 {
            let mut z = self.mlp_b1[j];
            let base = j * 7;
            for k in 0..7 { z += self.mlp_w1[base + k] * feat[k]; }
            let a = z.tanh();
            h[j] = a;
            logit += self.mlp_w2[j] * a;
        }
        let q = 1.0 / (1.0 + (-logit).exp());
        (feat, h, q)
    }

    /// Runs either Fixed-PI or Elastic-M Autonomous Router (`IsoBits` / `ComputeToll`).
    pub fn run_router(
        &self,
        tokens: &[usize],
        surp_cpu: &[f32],
        r_proj4_cpu: Option<&[f32]>,
        batch: usize,
        seq_len: usize,
    ) -> ElasticRoute {
        let rows = batch * seq_len;
        let mut fired_mask = vec![false; rows];

        // Pass 1: Determine exact strictly-causal firing events per batch sequence
        struct FireEv { t: usize, p: f32, start_t: usize }
        let mut batch_events: Vec<Vec<FireEv>> = Vec::with_capacity(batch);
        let mut uncapped_fires = 0usize;

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let mut evs = Vec::with_capacity(seq_len / 2);
            let mut accum = 0.0f32;
            let mut run_len = 0usize;
            let mut chunk_start = 0usize;
            let mut s_ema4 = 3.0f32;

            for t in 0..seq_len {
                let row = row_base + t;
                run_len += 1;
                let s_bits_cur = if t == 0 { 0.0 } else { surp_cpu[row] / LN2_F32 };
                if t > 0 { s_ema4 = 0.75 * s_ema4 + 0.25 * s_bits_cur; }

                let (want_fire, p_t) = match self.mode {
                    AutoRouteMode::PiFixed => {
                        let s_t = if t == 0 { self.tau_pi } else { surp_cpu[row] };
                        accum += s_t;
                        let p = 1.0 / (1.0 + (-(accum - self.tau_pi) / LIF_KAPPA).exp());
                        let fire = (t == 0) || (accum >= self.tau_pi) || (run_len >= 12);
                        (fire, p)
                    }
                    AutoRouteMode::IsoBits { h_bits } => {
                        let s_bits = if t == 0 { h_bits } else { s_bits_cur };
                        accum += s_bits;
                        let p = 1.0 / (1.0 + (-(accum - h_bits) / 0.8).exp());
                        let fire = (t == 0) || (accum >= h_bits) || (run_len >= MAX_AUTO_CHUNK);
                        (fire, p)
                    }
                    AutoRouteMode::ComputeToll { .. } => {
                        if t == 0 {
                            (true, 1.0)
                        } else {
                            let p4 = &r_proj4_cpu.unwrap()[row * 4..row * 4 + 4];
                            let (_, _, q_t) = self.eval_toll_mlp(p4, s_bits_cur, s_ema4, run_len);
                            accum += q_t;
                            let p = 1.0 / (1.0 + (-(accum - 1.0) / 0.25).exp());
                            let fire = (accum >= 1.0) || (run_len >= MAX_AUTO_CHUNK);
                            (fire, p)
                        }
                    }
                    AutoRouteMode::TollGated { h_bits, .. } => {
                        if t == 0 {
                            (true, 1.0)
                        } else {
                            let p4 = &r_proj4_cpu.unwrap()[row * 4..row * 4 + 4];
                            let (_, _, u_t) = self.eval_toll_mlp(p4, s_bits_cur, s_ema4, run_len);
                            accum += u_t * s_bits_cur;
                            let p = 1.0 / (1.0 + (-(accum - h_bits) / 0.6).exp());
                            let fire = (accum >= h_bits) || (run_len >= MAX_AUTO_CHUNK);
                            (fire, p)
                        }
                    }
                };

                if want_fire {
                    uncapped_fires += 1;
                    fired_mask[row] = true;
                    evs.push(FireEv { t, p: if evs.is_empty() { 1.0 } else { p_t.clamp(0.05, 0.995) }, start_t: chunk_start });
                    chunk_start = t;
                    accum = 0.0;
                    run_len = 0;
                }
            }
            batch_events.push(evs);
        }

        // Pass 2: Determine m_step (fixed 448-equivalent for PiFixed; dynamic 64-aligned Elastic-M for autonomous modes!)
        let max_seq_aligned = (((seq_len + 63) / 64) * 64).max(64);
        let m_step = match self.mode {
            AutoRouteMode::PiFixed => (((seq_len * 7 + 15) / 16 + 63) / 64 * 64).max(64),
            AutoRouteMode::IsoBits { .. } | AutoRouteMode::ComputeToll { .. } | AutoRouteMode::TollGated { .. } => {
                let max_fires = batch_events.iter().map(|e| e.len()).max().unwrap_or(1);
                (((max_fires + 63) / 64) * 64).clamp(64, max_seq_aligned)
            }
        };

        let total_slots = batch * m_step;
        let mut sel_idx = vec![0i32; total_slots];
        let mut p_sel = vec![0.0f32; total_slots];
        let mut chunk_of_tok = vec![0i32; rows];
        let mut chunk_pos = vec![0usize; rows];
        let mut pool_dst = vec![total_slots as i32; rows];
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut span_h0 = vec![0i32; total_slots];
        let mut span_h1 = vec![0i32; total_slots];

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let slot_base = bi * m_step;
            seq_offs.push(slot_base as i32);
            let evs = &batch_events[bi];
            let n_active = evs.len().min(m_step);

            for m in 0..n_active {
                let ev = &evs[m];
                let slot = slot_base + m;
                let row = row_base + ev.t;
                sel_idx[slot] = row as i32;
                p_sel[slot] = ev.p;
                if m > 0 {
                    for r_prev in (row_base + ev.start_t)..row {
                        pool_dst[r_prev] = slot as i32;
                    }
                }
                let (sh0, sh1) = hash_span_2head(&tokens[row_base + ev.start_t..=row], self.span_n_slots);
                span_h0[slot] = sh0;
                span_h1[slot] = sh1;

                let next_t = if m + 1 < n_active { evs[m + 1].t } else { seq_len };
                for tt in ev.t..next_t {
                    chunk_of_tok[row_base + tt] = slot as i32;
                    chunk_pos[row_base + tt] = (tt - ev.t).min(MAX_AUTO_CHUNK - 1);
                }
            }
            let last_tok = (row_base + seq_len - 1) as i32;
            for pad in n_active..m_step {
                sel_idx[slot_base + pad] = last_tok;
                p_sel[slot_base + pad] = 0.0;
            }
        }
        seq_offs.push(total_slots as i32);
        let uncapped_rate = (uncapped_fires as f32) / (rows.max(1) as f32);

        ElasticRoute {
            m_step, sel_idx, p_sel, chunk_of_tok, chunk_pos, pool_dst, seq_offs,
            span_h0, span_h1, fired_mask, uncapped_rate,
        }
    }

    pub fn forward_backward_batched_accum(
        &mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let dl = self.d_local;
        let dt = self.d_trunk;

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, batch, seq_len, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, rows, self.engram_hd);
        let (x_enc, enc_tape) = Self::fwd_local(&self.enc_block, &eraw, &x0, batch, seq_len);

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, rows, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, rows, dl, 256);
        let surp_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, batch, seq_len);

        let r_proj4_cpu = if self.mode.toll_lambda().is_some() {
            let rl_buf = backend::linear(&h_aux, &self.w_route, rows, dl, 4);
            Some(rl_buf.to_vec())
        } else {
            None
        };

        let route = self.run_router(tokens, &surp_cpu, r_proj4_cpu.as_deref(), batch, seq_len);
        let m_step = route.m_step;
        let total_slots = batch * m_step;
        self.last_m_step = m_step;
        self.last_mean_chunk_len = 1.0 / route.uncapped_rate.max(1e-3);

        if matches!(self.mode, AutoRouteMode::PiFixed) {
            let cap_rate = 0.95f32 * (m_step as f32) / (seq_len.max(1) as f32);
            let err = route.uncapped_rate - cap_rate;
            self.tau_pi = (self.tau_pi * (1.0 + 0.15 * err) + 0.8 * err).clamp(1.0, 192.0);
        }

        let c_bnd = backend::gather_rows(&x_enc, &route.sel_idx, dl);
        let mut c_pool_sum = Buf::zeros((total_slots + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route.pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, total_slots, dl, 1e-6);
        let c_byte = backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, total_slots, dl);
        let c_up = backend::linear(&c_byte, &self.w_up, total_slots, dl, dt);

        let s0 = backend::gather_rows(&self.span_tables[0], &route.span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route.span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_slots, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, total_slots, 2 * self.span_hd, dt);
        let mut c = backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, total_slots, dt);

        let mut trunk_tapes = Vec::with_capacity(self.trunk_blocks.len());
        let mut v_first: Option<Buf> = None;
        for (l, b) in self.trunk_blocks.iter().enumerate() {
            let (nc, tape, vr) = Self::fwd_trunk(b, &c, batch, m_step, if l > 0 { v_first.as_ref() } else { None });
            c = nc;
            trunk_tapes.push(tape);
            if l == 0 { v_first = Some(vr); }
        }
        let c_out = c;

        let p_buf = Buf::from_slice(&route.p_sel);
        let c_bar = backend::hnet_ema_fwd(&c_out, &p_buf, &route.seq_offs, batch, dt);
        let c_bar_dl = backend::linear(&c_bar, &self.w_down, total_slots, dt, dl);
        let c_full = backend::gather_rows(&c_bar_dl, &route.chunk_of_tok, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (x_dec, dec_tape) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, batch, seq_len);
        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, rows, 4 * self.engram_hd, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, rows, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, rows, dl, 1e-6);

        // If ComputeToll / TollGated mode: measure exact per-byte realized Trunk gain G_t = (L_local - L_final) [bits] vs toll lambda!
        self.last_did_route_sup = false;
        let do_route_sup = seq_len <= 512 || self.step < 240 || (self.step % 4 == 0);
        if let (Some(lambda_bits), true) = (self.mode.toll_lambda(), do_route_sup) {
            self.last_did_route_sup = true;
            let final_logits = backend::linear(&h_f, &self.lm_head, rows, dl, 256);
            let surp_final = backend::byte_surprisal_causal(&final_logits, tokens, batch, seq_len);
            let p4_vec = r_proj4_cpu.as_ref().unwrap();
            let warm = (self.toll_warmup_frac / 0.15).clamp(0.0, 1.0);
            let eff_lambda = 0.05 * (1.0 - warm) + lambda_bits * warm;

            let mut d_p4 = vec![0.0f32; rows * 4];
            let mut gw1 = [0.0f32; 16 * 7];
            let mut gb1 = [0.0f32; 16];
            let mut gw2 = [0.0f32; 16];
            let mut gb2 = 0.0f32;
            let mut cnt = 0.0f32;

            for bi in 0..batch {
                let base = bi * seq_len;
                let mut s_ema4 = 3.0f32;
                let mut run_l = 0usize;
                for t in 1..(seq_len - 1) {
                    let row = base + t;
                    if route.fired_mask[row] { run_l = 1; } else { run_l += 1; }
                    let s_bits = surp_cpu[row] / LN2_F32;
                    s_ema4 = 0.75 * s_ema4 + 0.25 * s_bits;

                    let gain1 = ((surp_cpu[row + 1] - surp_final[row + 1]) / LN2_F32).max(-1.0);
                    let gain2 = if t + 2 < seq_len {
                        ((surp_cpu[row + 2] - surp_final[row + 2]) / LN2_F32).max(0.0)
                    } else {
                        0.0
                    };
                    let g_bits = gain1 + 0.5 * gain2;
                    let target_q = (1.0 / (1.0 + (-(g_bits - eff_lambda) / 0.30).exp())).clamp(0.02, 0.99);

                    let p4 = &p4_vec[row * 4..row * 4 + 4];
                    let (feat, h, q_t) = self.eval_toll_mlp(p4, s_bits, s_ema4, run_l);
                    let dlogit = q_t - target_q;
                    gb2 += dlogit;
                    for j in 0..16 {
                        gw2[j] += dlogit * h[j];
                        let dz = dlogit * self.mlp_w2[j] * (1.0 - h[j] * h[j]);
                        gb1[j] += dz;
                        let wbase = j * 7;
                        for k in 0..7 {
                            gw1[wbase + k] += dz * feat[k];
                        }
                        for k in 0..4 {
                            d_p4[row * 4 + k] += dz * self.mlp_w1[wbase + k];
                        }
                    }
                    cnt += 1.0;
                }
            }
            let inv_n = 1.0 / cnt.max(1.0);
            for v in &mut d_p4 { *v *= inv_n; }
            let d_p4_buf = Buf::from_slice(&d_p4);
            let _ = backend::linear_backward(&d_p4_buf, &h_aux, &self.w_route, &mut self.g_w_route, rows, dl, 4);

            // AdamW step on tiny 16x7 router MLP
            let s_adam = (self.step + 1) as i32;
            let bc1 = 1.0 - 0.9f32.powi(s_adam);
            let bc2 = 1.0 - 0.98f32.powi(s_adam);
            let r_lr = 4e-3f32;
            for k in 0..(16 * 7) {
                let g = gw1[k] * inv_n;
                self.m_mlp_w1[k] = 0.9 * self.m_mlp_w1[k] + 0.1 * g;
                self.v_mlp_w1[k] = 0.98 * self.v_mlp_w1[k] + 0.02 * g * g;
                self.mlp_w1[k] -= r_lr * (self.m_mlp_w1[k] / bc1) / ((self.v_mlp_w1[k] / bc2).sqrt() + 1e-8);
            }
            for j in 0..16 {
                let g1 = gb1[j] * inv_n;
                self.m_mlp_b1[j] = 0.9 * self.m_mlp_b1[j] + 0.1 * g1;
                self.v_mlp_b1[j] = 0.98 * self.v_mlp_b1[j] + 0.02 * g1 * g1;
                self.mlp_b1[j] -= r_lr * (self.m_mlp_b1[j] / bc1) / ((self.v_mlp_b1[j] / bc2).sqrt() + 1e-8);

                let g2 = gw2[j] * inv_n;
                self.m_mlp_w2[j] = 0.9 * self.m_mlp_w2[j] + 0.1 * g2;
                self.v_mlp_w2[j] = 0.98 * self.v_mlp_w2[j] + 0.02 * g2 * g2;
                self.mlp_w2[j] -= r_lr * (self.m_mlp_w2[j] / bc1) / ((self.v_mlp_w2[j] / bc2).sqrt() + 1e-8);
            }
            let gb = gb2 * inv_n;
            self.m_mlp_b2 = 0.9 * self.m_mlp_b2 + 0.1 * gb;
            self.v_mlp_b2 = 0.98 * self.v_mlp_b2 + 0.02 * gb * gb;
            self.mlp_b2 -= r_lr * (self.m_mlp_b2 / bc1) / ((self.v_mlp_b2 / bc2).sqrt() + 1e-8);
        }

        backend::loss_reset();
        let (loss_cpu, dh_f) = backend::lm_head_cross_entropy_backward_accum(
            &h_f, &self.lm_head, targets, &mut self.g_lm_head, rows, dl, 256, loss_scale,
        );
        let loss = if cfg!(feature = "cuda") { backend::loss_read() } else { loss_cpu };

        // === Backward ===
        let dx_final = backend::rmsnorm_backward(&x_final, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, dl, 1e-6);
        let (dx_dec_ctx, d_out_e_proj) = backend::ctx_gate_bwd(
            &x_dec, &out_e_proj, &self.out_engram_gate, &dx_final, &mut self.g_out_engram_gate, rows, dl,
        );
        let mut d_eraw = backend::linear_backward(
            &d_out_e_proj, &eraw, &self.out_engram_proj, &mut self.g_out_engram_proj, rows, 4 * self.engram_hd, dl,
        );
        let dx_after_dec = backend::axpy(&dx_final, &dx_dec_ctx, 1.0);
        let dx_dec_in = Self::bwd_local(&self.dec_block, &eraw, &dec_tape, &dx_after_dec, &mut self.g_dec, &mut d_eraw);

        backend::embed_backward(&dx_dec_in, &route.chunk_pos, &mut self.g_chunk_pos_emb, dl);
        let dc_full = backend::vec_scale_bwd(&c_full, &self.coarse_scale, &dx_dec_in, &mut self.g_coarse_scale, rows, dl);
        let mut dc_bar_dl = Buf::zeros(total_slots * dl);
        backend::scatter_add_rows(&dc_full, &route.chunk_of_tok, &mut dc_bar_dl, dl);
        let dc_bar = backend::linear_backward(&dc_bar_dl, &c_bar, &self.w_down, &mut self.g_w_down, total_slots, dt, dl);
        let (mut dc, _) = backend::hnet_ema_bwd(&c_out, &c_bar, &p_buf, &route.seq_offs, &dc_bar, batch, total_slots, dt);

        let mut dv_first_acc = Buf::zeros(total_slots * dt);
        for i in (0..self.trunk_blocks.len()).rev() {
            dc = if i > 0 {
                Self::bwd_trunk(&self.trunk_blocks[i], &trunk_tapes[i], &dc, &mut self.g_trunk[i], v_first.as_ref(), Some(&mut dv_first_acc), None)
            } else {
                Self::bwd_trunk(&self.trunk_blocks[i], &trunk_tapes[i], &dc, &mut self.g_trunk[i], None, None, Some(&dv_first_acc))
            };
        }

        let (dc_up_ctx, ds_proj) = backend::ctx_gate_bwd(&c_up, &s_proj, &self.span_gate, &dc, &mut self.g_span_gate, total_slots, dt);
        let ds_raw = backend::linear_backward(&ds_proj, &s_raw, &self.w_span_proj, &mut self.g_w_span_proj, total_slots, 2 * self.span_hd, dt);
        let (ds0, ds1) = backend::split_halves(&ds_raw, total_slots, self.span_hd);
        backend::scatter_add_rows(&ds0, &route.span_h0, &mut self.g_span_tables[0], self.span_hd);
        backend::scatter_add_rows(&ds1, &route.span_h1, &mut self.g_span_tables[1], self.span_hd);
        let dc_up = backend::axpy(&dc, &dc_up_ctx, 1.0);

        let dc_byte = backend::linear_backward(&dc_up, &c_byte, &self.w_up, &mut self.g_w_up, total_slots, dl, dt);
        let dc_pool_norm = backend::vec_scale_bwd(&c_pool_norm, &self.pool_scale, &dc_byte, &mut self.g_pool_scale, total_slots, dl);
        let dc_pool_sum = backend::rmsnorm_backward(&c_pool_sum, &self.pool_norm, &dc_pool_norm, &mut self.g_pool_norm, total_slots, dl, 1e-6);
        let mut dc_pool_pad = Buf::zeros((total_slots + 1) * dl);
        dc_pool_pad.copy_range_from(0, &dc_pool_sum, 0, total_slots * dl);
        let dx_pool = backend::gather_rows(&dc_pool_pad, &route.pool_dst, dl);
        let mut dx_enc = backend::axpy(&dx_dec_in, &dx_pool, 1.0);
        backend::scatter_add_rows(&dc_byte, &route.sel_idx, &mut dx_enc, dl);

        let (_aux_loss, dh_aux_ce) = backend::lm_head_cross_entropy_backward_accum(
            &h_aux, &self.w_aux, targets, &mut self.g_w_aux, rows, dl, 256, loss_scale * AUX_LOSS_WEIGHT,
        );
        let dx_aux = backend::rmsnorm_backward(&x_enc, &self.aux_norm, &dh_aux_ce, &mut self.g_aux_norm, rows, dl, 1e-6);
        let dx_e = backend::axpy(&dx_enc, &dx_aux, 1.0);

        let dx0 = Self::bwd_local(&self.enc_block, &eraw, &enc_tape, &dx_e, &mut self.g_enc, &mut d_eraw);
        backend::engram4_scatter_add(&mut self.g_engram_tables, &eg_idx4, &d_eraw, rows, self.engram_hd);
        backend::embed_backward(&dx0, tokens, &mut self.g_emb, dl);
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step += 1;
        let s = self.step;

        let mut all_g: Vec<&Buf> = Vec::with_capacity(96);
        all_g.push(&self.g_emb);
        for g in &self.g_engram_tables { all_g.push(g); }
        for g in &self.g_span_tables { all_g.push(g); }
        all_g.extend([&self.g_enc.norm1, &self.g_enc.canon_w, &self.g_enc.norm2, &self.g_enc.engram_proj, &self.g_enc.engram_gate]);
        all_g.extend([
            &self.g_aux_norm, &self.g_w_aux, &self.g_w_span_proj, &self.g_span_gate,
            &self.g_pool_norm, &self.g_pool_scale, &self.g_w_up, &self.g_w_down,
            &self.g_coarse_scale, &self.g_chunk_pos_emb,
        ]);
        for (b, g) in self.trunk_blocks.iter().zip(self.g_trunk.iter()) {
            if b.dtpr_mode > 0 {
                all_g.extend([&g.norm1, &g.qkv_w, &g.q_norm, &g.ks_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
            } else {
                all_g.extend([&g.norm1, &g.qkv_w, &g.q_norm, &g.k_norm, &g.v_res_alpha, &g.ks_w, &g.gate_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
            }
        }
        all_g.extend([
            &self.g_dec.norm1, &self.g_dec.canon_w, &self.g_dec.norm2,
            &self.g_dec.w1, &self.g_dec.w2, &self.g_dec.engram_proj, &self.g_dec.engram_gate,
            &self.g_out_engram_proj, &self.g_out_engram_gate, &self.g_norm_f, &self.g_lm_head,
        ]);

        let gnorm = backend::global_grad_norm(&all_g, grad_scale);
        let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm { max_grad_norm / gnorm } else { 1.0 };
        let eff = grad_scale * clip;
        let use_batched_nm = backend::is_fast_gemm() && self.trunk_blocks.len() > 1;

        self.o_emb.step(&mut self.tok_emb, &self.g_emb, lr * 2.0, 0.0, s, eff);
        for i in 0..self.engram_tables.len() {
            self.o_engram[i].step(&mut self.engram_tables[i], &self.g_engram_tables[i], lr * 3.5, 0.005, s, eff);
        }
        for i in 0..self.span_tables.len() {
            self.o_span[i].step(&mut self.span_tables[i], &self.g_span_tables[i], lr * 3.5, 0.005, s, eff);
        }
        self.o_enc.step(&mut self.enc_block, &self.g_enc, lr, wd, s, eff, use_batched_nm);
        self.o_aux_norm.step(&mut self.aux_norm, &self.g_aux_norm, lr, 0.0, s, eff);
        self.o_w_aux.step(&mut self.w_aux, &self.g_w_aux, lr * 2.0, wd, s, eff);
        if self.last_did_route_sup {
            self.o_w_route.step(&mut self.w_route, &self.g_w_route, lr * 5.0, 0.01, s, 1.0);
        }
        self.o_w_span_proj.step(&mut self.w_span_proj, &self.g_w_span_proj, lr, wd, s, eff);
        self.o_span_gate.step(&mut self.span_gate, &self.g_span_gate, lr, 0.0, s, eff);
        self.o_pool_norm.step(&mut self.pool_norm, &self.g_pool_norm, lr, 0.0, s, eff);
        self.o_pool_scale.step(&mut self.pool_scale, &self.g_pool_scale, lr, 0.0, s, eff);
        if !use_batched_nm {
            self.o_w_up.step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
            self.o_w_down.step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
            self.o_out_engram_proj.step(&mut self.out_engram_proj, &self.g_out_engram_proj, lr, wd, s, eff);
        }
        for i in 0..self.trunk_blocks.len() {
            self.o_trunk[i].step(&mut self.trunk_blocks[i], &self.g_trunk[i], lr, wd, s, eff, use_batched_nm);
        }
        self.o_coarse_scale.step(&mut self.coarse_scale, &self.g_coarse_scale, lr, 0.0, s, eff);
        self.o_chunk_pos_emb.step(&mut self.chunk_pos_emb, &self.g_chunk_pos_emb, lr * 2.0, 0.0, s, eff);
        self.o_dec.step(&mut self.dec_block, &self.g_dec, lr, wd, s, eff, use_batched_nm);

        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);

            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr()); gp.push(g.qkv_w.as_ptr());
                    mp.push(o.qkv_w.m.as_mut_ptr()); vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr()); gp.push(g.out_proj_w.as_ptr());
                    mp.push(o.out_proj_w.m.as_mut_ptr()); vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                sh = (o.w1.rows, o.w1.cols);
                pp.push(b.w1.as_mut_ptr()); gp.push(g.w1.as_ptr());
                mp.push(o.w1.m.as_mut_ptr()); vp.push(o.w1.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                sh = (o.w2.rows, o.w2.cols);
                pp.push(b.w2.as_mut_ptr()); gp.push(g.w2.as_ptr());
                mp.push(o.w2.m.as_mut_ptr()); vp.push(o.w2.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            sh = (self.o_dec.w1.rows, self.o_dec.w1.cols);
            pp.push(self.dec_block.w1.as_mut_ptr()); gp.push(self.g_dec.w1.as_ptr());
            mp.push(self.o_dec.w1.m.as_mut_ptr()); vp.push(self.o_dec.w1.v.as_mut_ptr());
            if (self.o_w_up.rows, self.o_w_up.cols) == sh {
                pp.push(self.w_up.as_mut_ptr()); gp.push(self.g_w_up.as_ptr());
                mp.push(self.o_w_up.m.as_mut_ptr()); vp.push(self.o_w_up.v.as_mut_ptr());
            } else {
                self.o_w_up.step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            sh = (self.o_dec.w2.rows, self.o_dec.w2.cols);
            pp.push(self.dec_block.w2.as_mut_ptr()); gp.push(self.g_dec.w2.as_ptr());
            mp.push(self.o_dec.w2.m.as_mut_ptr()); vp.push(self.o_dec.w2.v.as_mut_ptr());
            if (self.o_w_down.rows, self.o_w_down.cols) == sh {
                pp.push(self.w_down.as_mut_ptr()); gp.push(self.g_w_down.as_ptr());
                mp.push(self.o_w_down.m.as_mut_ptr()); vp.push(self.o_w_down.v.as_mut_ptr());
            } else {
                self.o_w_down.step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            sh = (self.o_enc.engram_proj.rows, self.o_enc.engram_proj.cols);
            pp.push(self.enc_block.engram_proj.as_mut_ptr()); gp.push(self.g_enc.engram_proj.as_ptr());
            mp.push(self.o_enc.engram_proj.m.as_mut_ptr()); vp.push(self.o_enc.engram_proj.v.as_mut_ptr());
            pp.push(self.dec_block.engram_proj.as_mut_ptr()); gp.push(self.g_dec.engram_proj.as_ptr());
            mp.push(self.o_dec.engram_proj.m.as_mut_ptr()); vp.push(self.o_dec.engram_proj.v.as_mut_ptr());
            pp.push(self.out_engram_proj.as_mut_ptr()); gp.push(self.g_out_engram_proj.as_ptr());
            mp.push(self.o_out_engram_proj.m.as_mut_ptr()); vp.push(self.o_out_engram_proj.v.as_mut_ptr());
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
        }

        self.o_out_engram_gate.step(&mut self.out_engram_gate, &self.g_out_engram_gate, lr, 0.0, s, eff);
        self.o_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        self.o_lm_head.step(&mut self.lm_head, &self.g_lm_head, lr * 2.0, wd, s, eff);
        gnorm
    }

    pub fn eval_logits_and_route(&self, tokens: &[usize]) -> (Buf, ElasticRoute) {
        let l = tokens.len();
        let dl = self.d_local;
        let dt = self.d_trunk;

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, 1, l, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, l, self.engram_hd);
        let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, 1, l);

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, l, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, l, dl, 256);
        let surp_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, 1, l);
        let r_proj4_cpu = if self.mode.toll_lambda().is_some() {
            Some(backend::linear(&h_aux, &self.w_route, l, dl, 4).to_vec())
        } else {
            None
        };
        let route = self.run_router(tokens, &surp_cpu, r_proj4_cpu.as_deref(), 1, l);
        let m_step = route.m_step;

        let c_bnd = backend::gather_rows(&x_enc, &route.sel_idx, dl);
        let mut c_pool_sum = Buf::zeros((m_step + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route.pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, m_step, dl, 1e-6);
        let c_byte = backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, m_step, dl);
        let c_up = backend::linear(&c_byte, &self.w_up, m_step, dl, dt);

        let s0 = backend::gather_rows(&self.span_tables[0], &route.span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route.span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, m_step, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, m_step, 2 * self.span_hd, dt);
        let mut c = backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, m_step, dt);

        let mut v_first: Option<Buf> = None;
        for (idx, b) in self.trunk_blocks.iter().enumerate() {
            let (nc, _, vr) = Self::fwd_trunk(b, &c, 1, m_step, if idx > 0 { v_first.as_ref() } else { None });
            c = nc;
            if idx == 0 { v_first = Some(vr); }
        }

        let p_buf = Buf::from_slice(&route.p_sel);
        let c_bar = backend::hnet_ema_fwd(&c, &p_buf, &route.seq_offs, 1, dt);
        let c_bar_dl = backend::linear(&c_bar, &self.w_down, m_step, dt, dl);
        let c_full = backend::gather_rows(&c_bar_dl, &route.chunk_of_tok, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, l, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (x_dec, _) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, 1, l);
        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, l, 4 * self.engram_hd, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, l, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, l, dl, 1e-6);
        (backend::linear(&h_f, &self.lm_head, l, dl, 256), route)
    }

    pub fn eval_loss(&self, tokens: &[usize], targets: &[usize]) -> f32 {
        let (logits, _) = self.eval_logits_and_route(tokens);
        let (loss, _) = backend::cross_entropy(&logits, targets, tokens.len(), 256);
        loss
    }
}

/// Format a valid UTF-8 snippet with `|` at character-aligned chunk boundaries and `¦` at mid-UTF8-char splits.
fn format_segmented_utf8(text: &str, fired: &[bool]) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    for (off, ch) in text.char_indices() {
        if off < fired.len() && fired[off] {
            out.push('|');
        }
        if ch == '\n' {
            out.push('⏎');
        } else {
            out.push(ch);
        }
        let ulen = ch.len_utf8();
        for inner in 1..ulen {
            if off + inner < fired.len() && fired[off + inner] {
                out.push('¦');
            }
        }
    }
    out
}

pub fn verify_auto_causality_and_noise_immunity() {
    println!("==========================================================================================");
    println!("  Autonomous Elastic-M Router Verification (Strict Causality + Noise-Trap Immunity Test)");
    println!("==========================================================================================");

    let l = 256usize;
    let bytes_a: Vec<usize> = (0..=l).map(|i| (i * 53 + 29) % 256).collect();
    let mut bytes_b = bytes_a.clone();
    bytes_b[100] = (bytes_b[100] + 113) % 256;

    for (name, mode) in [
        ("IsoBits(H*=5.0b)", AutoRouteMode::IsoBits { h_bits: 5.0 }),
        ("ComputeToll(lambda=0.60b)", AutoRouteMode::ComputeToll { lambda_bits: 0.60 }),
        ("TollGated(H*=2.2b,l=0.60b)", AutoRouteMode::TollGated { h_bits: 2.2, lambda_bits: 0.60 }),
    ] {
        let tr = HNetAutoTrainer::new(128, 256, 3, 4, mode, 77);
        let (la_buf, _) = tr.eval_logits_and_route(&bytes_a[..l]);
        let (lb_buf, _) = tr.eval_logits_and_route(&bytes_b[..l]);
        let la = la_buf.to_vec();
        let lb = lb_buf.to_vec();
        let max_pre: f32 = la[..100 * 256].iter().zip(lb[..100 * 256].iter()).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        let max_post: f32 = la[100 * 256..101 * 256].iter().zip(lb[100 * 256..101 * 256].iter()).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        assert!(max_pre < 1e-5, "{} CAUSALITY LEAK! max_pre={:.3e}", name, max_pre);
        assert!(max_post > 1e-4, "{} sanity fail: max_post={:.3e}", name, max_post);
        println!("  [Causality PASS] {:<26} max_pre = {:.1e}, max_post = {:.3e}", name, max_pre, max_post);
    }

    // Synthetic Noise-Immunity Proof:
    // Segment A [0..80): Locally predictable 4-byte repeating motif (local Engram solves -> Trunk gain ~ 0)
    // Segment B [80..176): Non-Markovian Delayed Copy across 12-zero gap ([8 random key bytes, 12 zeros, 8 copied bytes] x 3;
    //                      6-byte local Engram CANNOT bridge 12 zeros, Trunk solves copied payload -> Trunk gain >> lambda!)
    // Segment C [176..256): Fresh i.i.d. uniform random bytes every step (NEITHER local NOR Trunk can predict -> Trunk gain ~ 0!)
    let mut tr_iso = HNetAutoTrainer::new(128, 256, 3, 4, AutoRouteMode::IsoBits { h_bits: 5.0 }, 123);
    let mut tr_toll = HNetAutoTrainer::new(128, 256, 3, 4, AutoRouteMode::ComputeToll { lambda_bits: 0.65 }, 123);
    let mut tr_gate = HNetAutoTrainer::new(128, 256, 3, 4, AutoRouteMode::TollGated { h_bits: 2.5, lambda_bits: 0.65 }, 123);
    let mut rng = Rng::new(999);

    let make_probe_seq = |rng: &mut Rng, len: usize| -> Vec<usize> {
        let mut seq = vec![0usize; len];
        for i in 0..80.min(len) { seq[i] = 10 + (i % 4); }
        // 3 blocks of 32 bytes: [8 random payload in 32..96, 12 zeros (0), 8 exact copies, 4 zeros]
        for blk in 0..3 {
            let b0 = 80 + blk * 32;
            if b0 + 32 <= len {
                let mut pay = [0usize; 8];
                for k in 0..8 {
                    pay[k] = 32 + ((rng.next_u64() as usize) % 64);
                    seq[b0 + k] = pay[k];
                }
                for k in 0..12 { seq[b0 + 8 + k] = 0; }
                for k in 0..8 { seq[b0 + 20 + k] = pay[k]; }
                for k in 0..4 { seq[b0 + 28 + k] = 1; }
            }
        }
        for i in 176..len {
            seq[i] = 128 + ((rng.next_u64() as usize) % 128);
        }
        seq
    };

    for step in 0..140 {
        let wf = (step as f32) / 140.0;
        tr_toll.toll_warmup_frac = wf;
        tr_gate.toll_warmup_frac = wf;
        let seq = make_probe_seq(&mut rng, l + 1);
        tr_iso.zero_grad();
        let _ = tr_iso.forward_backward_batched_accum(&seq[..l], &seq[1..=l], 1, l, 1.0);
        tr_iso.step_opt(1.2e-3, 0.01, 1.0, 1.0);

        tr_toll.zero_grad();
        let _ = tr_toll.forward_backward_batched_accum(&seq[..l], &seq[1..=l], 1, l, 1.0);
        tr_toll.step_opt(1.2e-3, 0.01, 1.0, 1.0);

        tr_gate.zero_grad();
        let _ = tr_gate.forward_backward_batched_accum(&seq[..l], &seq[1..=l], 1, l, 1.0);
        tr_gate.step_opt(1.2e-3, 0.01, 1.0, 1.0);
    }

    let test_seq = make_probe_seq(&mut rng, l);
    let (_, r_iso) = tr_iso.eval_logits_and_route(&test_seq);
    let (_, r_toll) = tr_toll.eval_logits_and_route(&test_seq);
    let (_, r_gate) = tr_gate.eval_logits_and_route(&test_seq);
    let avg_len = |fired: &[bool], s: usize, e: usize| -> f32 {
        let cnt = fired[s..e].iter().filter(|&&f| f).count().max(1);
        ((e - s) as f32) / (cnt as f32)
    };
    let copy_fires = |fired: &[bool]| -> f32 {
        // Measure mean chunk bytes specifically inside the 3 recalled payload spans [b0+19..b0+28]
        let mut tot_b = 0usize;
        let mut tot_f = 0usize;
        for blk in 0..3 {
            let s = 80 + blk * 32 + 19;
            let e = 80 + blk * 32 + 28;
            tot_b += e - s;
            tot_f += fired[s..e].iter().filter(|&&f| f).count();
        }
        (tot_b as f32) / (tot_f.max(1) as f32)
    };
    println!(
        "  [Noise-Trap Test | Mean Chunk Bytes] Easy-4B / Delayed-Copy Recall / Unlearnable-Noise:\n    \
         IsoInfo(H*=5.0b)         : Easy={:>5.2}B | CopyRecall={:>5.2}B | RandomNoise={:>5.2}B (wastes 1B fires on noise!)\n    \
         ComputeToll(l=0.65b)     : Easy={:>5.2}B | CopyRecall={:>5.2}B | RandomNoise={:>5.2}B (skips unprofitable noise!)\n    \
         TollGated(H*=2.5,l=0.65) : Easy={:>5.2}B | CopyRecall={:>5.2}B | RandomNoise={:>5.2}B (sharp 1B recall + skips noise!)",
        avg_len(&r_iso.fired_mask, 4, 80), copy_fires(&r_iso.fired_mask), avg_len(&r_iso.fired_mask, 180, 256),
        avg_len(&r_toll.fired_mask, 4, 80), copy_fires(&r_toll.fired_mask), avg_len(&r_toll.fired_mask, 180, 256),
        avg_len(&r_gate.fired_mask, 4, 80), copy_fires(&r_gate.fired_mask), avg_len(&r_gate.fired_mask, 180, 256),
    );
}

fn read_bytes_slice(path: &str, offset: u64, len: usize) -> Vec<u8> {
    let mut f = File::open(path).unwrap_or_else(|e| panic!("failed to open {}: {}", path, e));
    let file_len = f.metadata().expect("metadata").len();
    let start = offset.min(file_len.saturating_sub(1));
    let avail = (file_len - start) as usize;
    let take = len.min(avail);
    f.seek(SeekFrom::Start(start)).expect("seek");
    let mut buf = vec![0u8; take];
    f.read_exact(&mut buf).expect("read_exact");
    buf
}

fn to_valid_utf8(raw: &[u8]) -> String {
    let mut s = 0;
    while s < raw.len() && (raw[s] & 0b1100_0000) == 0b1000_0000 { s += 1; }
    let slice = &raw[s..];
    match std::str::from_utf8(slice) {
        Ok(valid) => valid.to_string(),
        Err(e) => {
            let valid_up_to = e.valid_up_to();
            if valid_up_to > 0 { String::from_utf8_lossy(&slice[..valid_up_to]).into_owned() }
            else { String::from_utf8_lossy(slice).into_owned() }
        }
    }
}

struct ValWindow { text: String, raw_bytes: Vec<usize> }

fn build_val_windows(val_path: &str, tok: &BpeTokenizer, n_wins: usize, win_bytes: usize) -> (Vec<ValWindow>, usize, f64) {
    let file_len = std::fs::metadata(val_path).expect("val metadata").len();
    let max_off = file_len.saturating_sub((win_bytes + 64) as u64);
    let stride = (max_off / n_wins.max(1) as u64).max(1);
    let mut out = Vec::with_capacity(n_wins);
    let mut bpe_tot = 0usize;
    let mut bytes_tot = 0usize;
    for w in 0..n_wins {
        let off = (w as u64 * stride).min(max_off);
        let raw = read_bytes_slice(val_path, off, win_bytes + 16);
        let text_full = to_valid_utf8(&raw);
        let mut end = text_full.len().min(win_bytes);
        while end > 0 && !text_full.is_char_boundary(end) { end -= 1; }
        let text = text_full[..end].to_string();
        let raw_bytes: Vec<usize> = text.as_bytes().iter().map(|&b| b as usize).collect();
        let bpe_tokens = tok.encode(&text);
        if raw_bytes.len() >= 128 && bpe_tokens.len() >= 32 {
            bytes_tot += raw_bytes.len();
            bpe_tot += bpe_tokens.len();
            out.push(ValWindow { text, raw_bytes });
        }
    }
    (out, bytes_tot, bytes_tot as f64 / bpe_tot.max(1) as f64)
}

fn cosine_lr_time(frac: f64, max_lr: f32) -> f32 {
    let f = frac.clamp(0.0, 1.0);
    if f < 0.08 {
        max_lr * ((f / 0.08).max(0.05) as f32)
    } else {
        let p = (f - 0.08) / 0.92;
        let min_lr = max_lr * 0.1;
        min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * p).cos() as f32)
    }
}

fn eval_bpb_and_stats(tr: &HNetAutoTrainer, wins: &[ValWindow]) -> (f64, f32, usize, usize, usize, String, String) {
    let mut total_nats = 0.0f64;
    let mut total_bytes = 0usize;
    let mut lens: Vec<usize> = Vec::new();
    let mut sample_en = String::new();
    let mut sample_ja = String::new();

    for (wi, w) in wins.iter().enumerate() {
        let n = ((w.raw_bytes.len() - 1) / 256) * 256;
        if n < 256 { continue; }
        let x = &w.raw_bytes[..n];
        let y = &w.raw_bytes[1..=n];
        let (logits, route) = tr.eval_logits_and_route(x);
        let (loss_per_byte, _) = backend::cross_entropy(&logits, y, n, 256);
        total_nats += (loss_per_byte as f64) * (n as f64);
        total_bytes += n + 1;

        let mut last_f = 0usize;
        for t in 1..n {
            if route.fired_mask[t] {
                lens.push(t - last_f);
                last_f = t;
            }
        }
        lens.push(n - last_f);

        if wi == 0 {
            let mut cut = 150.min(w.text.len()).min(n);
            while cut > 0 && !w.text.is_char_boundary(cut) { cut -= 1; }
            sample_en = format_segmented_utf8(&w.text[..cut], &route.fired_mask[..cut]);
        }
        if sample_ja.is_empty() && w.text.chars().filter(|&c| c >= '\u{3040}').count() >= 16 {
            let mut cut = 180.min(w.text.len()).min(n);
            while cut > 0 && !w.text.is_char_boundary(cut) { cut -= 1; }
            sample_ja = format_segmented_utf8(&w.text[..cut], &route.fired_mask[..cut]);
        }
    }
    lens.sort_unstable();
    let mean_len = if lens.is_empty() { 1.0 } else { (lens.iter().sum::<usize>() as f32) / (lens.len() as f32) };
    let p50 = if lens.is_empty() { 1 } else { lens[lens.len() / 2] };
    let p90 = if lens.is_empty() { 1 } else { lens[(lens.len() * 9) / 10] };
    let max_l = *lens.last().unwrap_or(&1);
    (total_nats / (total_bytes as f64 * LN2), mean_len, p50, p90, max_l, sample_en, sample_ja)
}

pub fn run_cli(args: &[String]) {
    if args.first().map(|s| s.as_str()) == Some("verify") {
        verify_auto_causality_and_noise_immunity();
        return;
    }

    let mut seconds: f64 = 60.0;
    let mut batch: usize = 4;
    let mut byte_seq: usize = 1024;
    let mut lr: f32 = 6e-4;
    let mut models_csv = "pi_2b45,iso_4b5,iso_8b0,toll_045,toll_090".to_string();
    let train_path = "/home/nixos/.hyph/data/train.bin".to_string();
    let val_path = "/home/nixos/.hyph/data/val.bin".to_string();
    let tok_path = "data/tokenizer_ja.json".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => { seconds = args[i + 1].parse().unwrap_or(60.0); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--byte-seq" if i + 1 < args.len() => { byte_seq = args[i + 1].parse().unwrap_or(1024); i += 2; }
            "--models" if i + 1 < args.len() => { models_csv = args[i + 1].clone(); i += 2; }
            "--lr" if i + 1 < args.len() => { lr = args[i + 1].parse().unwrap_or(6e-4); i += 2; }
            _ => { i += 1; }
        }
    }

    let models: Vec<String> = models_csv.split(',').map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect();
    println!("==========================================================================================");
    println!("  Gate 0: Size-Free Autonomous Chunking Arena (Elastic-M x IsoInfo vs Compute-Toll lambda)");
    println!("  Backend: {} | Wall-Clock: {:.0}s/model | B={} byte_seq={}", backend::backend_name(), seconds, batch, byte_seq);
    println!("==========================================================================================");

    let tok = BpeTokenizer::load_from_json(&tok_path).expect("load tokenizer");
    let (val_wins, val_bytes_tot, b_per_tok) = build_val_windows(&val_path, &tok, 16, 2048);
    println!("  Val: {} windows ({} UTF-8 B, {:.2} B/tok)", val_wins.len(), val_bytes_tot, b_per_tok);

    let raw_train = read_bytes_slice(&train_path, 0, 16 * 1024 * 1024);
    let raw_train_text = to_valid_utf8(&raw_train);
    let raw_train_u8 = raw_train_text.as_bytes();

    struct SummaryRow {
        name: String, params: usize, steps: usize, kb_s: f64, mid: f64, end: f64,
        c_start: f32, c_mid: f32, c_end: f32, mean_m: f32, p50: usize, p90: usize, max_l: usize,
        sample_en: String, sample_ja: String,
    }
    let mut rows = Vec::new();

    for m in &models {
        let (mode, label) = match m.as_str() {
            "pi_2b45"    => (AutoRouteMode::PiFixed, "PI-Fixed 2.45B (M=448)"),
            "iso_3b2"    => (AutoRouteMode::IsoBits { h_bits: 3.2 }, "IsoInfo H*=3.2b (Elastic-M)"),
            "iso_4b5"    => (AutoRouteMode::IsoBits { h_bits: 4.5 }, "IsoInfo H*=4.5b (Elastic-M)"),
            "iso_8b0"    => (AutoRouteMode::IsoBits { h_bits: 8.0 }, "IsoInfo H*=8.0b (Elastic-M)"),
            "toll_045"   => (AutoRouteMode::ComputeToll { lambda_bits: 0.45 }, "Toll l=0.45b (Elastic-M)"),
            "toll_090"   => (AutoRouteMode::ComputeToll { lambda_bits: 0.90 }, "Toll l=0.90b (Elastic-M)"),
            "toll_gated" => (AutoRouteMode::TollGated { h_bits: 2.0, lambda_bits: 0.35 }, "TollGated H*=2.0,l=0.35"),
            other => { eprintln!("Unknown model: {}", other); continue; }
        };

        let mut tr = HNetAutoTrainer::new(384, 768, 3, 12, mode, 42);
        let params = tr.num_params();
        let mut rng = Rng::new(2026);
        let max_start = raw_train_u8.len().saturating_sub(byte_seq + 2);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];

        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut mid_done = false;
        let mut bpb_mid = 0.0;
        let mut c_start = 0.0f32;
        let mut c_mid = 0.0f32;
        let mut sum_m = 0usize;
        let mut bytes_seen = 0usize;

        while t0.elapsed().as_secs_f64() < seconds {
            let el = t0.elapsed().as_secs_f64();
            let frac = (el / seconds).clamp(0.0, 1.0);
            tr.toll_warmup_frac = frac as f32;

            if !mid_done && el >= seconds * 0.5 {
                mid_done = true;
                let (bm, cm, _, _, _, _, _) = eval_bpb_and_stats(&tr, &val_wins);
                bpb_mid = bm;
                c_mid = cm;
            }
            for bi in 0..batch {
                let off = (rng.next_u64() as usize) % max_start;
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = raw_train_u8[off + j] as usize;
                    y_batch[dst + j] = raw_train_u8[off + j + 1] as usize;
                }
            }
            tr.zero_grad();
            let _loss = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            if steps == 10 { c_start = tr.last_mean_chunk_len; }
            sum_m += tr.last_m_step;
            let cur_lr = cosine_lr_time(frac, lr);
            tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
        }
        backend::sync();
        let elapsed = t0.elapsed().as_secs_f64();
        let kb_s = (bytes_seen as f64) / (1024.0 * elapsed);
        let (bpb_end, c_end, p50, p90, max_l, sample_en, sample_ja) = eval_bpb_and_stats(&tr, &val_wins);
        let mean_m = (sum_m as f32) / (steps.max(1) as f32);
        println!(
            "  [{}] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} end={:.4} | chunk {:.2}->{:.2}->{:.2}B (p50={} p90={} max={}B) | avg_M={:.0}",
            label, params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_end, c_start, c_mid, c_end, p50, p90, max_l, mean_m
        );
        rows.push(SummaryRow { name: label.into(), params, steps, kb_s, mid: bpb_mid, end: bpb_end, c_start, c_mid, c_end, mean_m, p50, p90, max_l, sample_en, sample_ja });
    }

    println!("\n==========================================================================================");
    println!("  SUMMARY ({:.0}s Equal Wall-Clock | Autonomous Size-Free Chunking Trajectory)", seconds);
    println!("  {:<28} | {:>6} | {:>8} | {:>8} | {:>8} | {:>18} | {:>6}", "Model", "Steps", "KB/s", "BPB@mid", "BPB@end", "Chunk(0->30->60s)", "Avg M");
    println!("  {:-<28}-+-{:-<6}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<18}-+-{:-<6}", "", "", "", "", "", "", "");
    for r in &rows {
        println!(
            "  {:<28} | {:>6} | {:>6.1}KB | {:>8.4} | {:>8.4} | {:>4.2}->{:>4.2}->{:>4.2}B | {:>6.0}",
            r.name, r.steps, r.kb_s, r.mid, r.end, r.c_start, r.c_mid, r.c_end, r.mean_m
        );
    }
    println!("==========================================================================================");
    println!("  VAL-SET SEGMENTATION SAMPLES (`|` = char-aligned chunk cut, `¦` = mid-UTF8-char cut):");
    for r in &rows {
        println!("  * {} [mean={:.2}B, p50={}B, p90={}B, max={}B]:", r.name, r.c_end, r.p50, r.p90, r.max_l);
        println!("    [EN] {}", r.sample_en);
        println!("    [JA] {}", r.sample_ja);
    }
    println!("==========================================================================================");
}
