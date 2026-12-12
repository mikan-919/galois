//! Size-Free 2-Stage Autonomous Dynamic Chunking Cascade (`Double Elastic-M`: `T -> M1 -> M2`)
//! Across Multilingual & Mixed Byte Streams (`English` + `Japanese UTF-8` + `Rust Code` + `Binary Noise`):
//!
//!   1. `Auto-1Stage TollGated` (1-Stage Reference + `LocalSWA64`): `T -> M1` (`H1*=2.0b, l1=0.35b`).
//!   2. `PI-2Stage Fixed (1 -> 3.0B -> 10.5B)`: Fixed-slot 2-Stage PI control (`M1=384, M2=128` at `T=1024`).
//!   3. `Auto-2Stage IsoInfo (H1*=3.5b, H2*=9.5b)`: Size-free 2-stage constant-information cascade:
//!      - Stage 1 (`384d MicroEnc`) cuts bytes into morphemes (`|`) when cumulative byte surprisal `>= H1*`.
//!      - Stage 1 `Trunk L0 (768d FC)` contextualizes all `M1` morphemes and predicts the next morpheme's
//!        256-way Span ID (`w_aux2`), yielding genuine causal morpheme-transition surprisal `s_m^(2)` [bits].
//!      - Stage 2 cuts morphemes into phrases/clauses (`‖`) when `sum s_m^(2) >= H2*`, running Deep Trunk
//!        `L1 (768d DTPR-H) + L2 (768d FC)` only on dynamic `M2` slots before fusing back into `M1 -> T`.
//!   4. `Auto-2Stage TollGated (H1*=2.0b/l1=0.35, H2*=4.8b/l2=0.25)`: Size-free 2-stage recoverable-surprisal
//!      cascade (`u_t^(1) * s_t^(1) >= H1*` and `u_m^(2) * s_m^(2) >= H2*`), combining razor-sharp multi-level
//!      morphological/clause cuts on EN/JA/Code with automatic coarsening on incompressible binary noise.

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
const MAX_S1_CHUNK: usize = 64;
const MAX_M1_PER_S2: usize = 32;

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

#[derive(Clone)]
struct TollMlp {
    w1: [f32; 16 * 7],
    b1: [f32; 16],
    w2: [f32; 16],
    b2: f32,
    m_w1: [f32; 16 * 7],
    v_w1: [f32; 16 * 7],
    m_b1: [f32; 16],
    v_b1: [f32; 16],
    m_w2: [f32; 16],
    v_w2: [f32; 16],
    m_b2: f32,
    v_b2: f32,
}

impl TollMlp {
    fn new(rng: &mut Rng) -> Self {
        let mut w1 = [0.0f32; 16 * 7];
        for v in &mut w1 { *v = (rng.uniform_f32() - 0.5) * 0.4; }
        let mut w2 = [0.0f32; 16];
        for v in &mut w2 { *v = (rng.uniform_f32() - 0.5) * 0.3; }
        Self {
            w1, b1: [0.0; 16], w2, b2: -0.25,
            m_w1: [0.0; 16 * 7], v_w1: [0.0; 16 * 7],
            m_b1: [0.0; 16], v_b1: [0.0; 16],
            m_w2: [0.0; 16], v_w2: [0.0; 16],
            m_b2: 0.0, v_b2: 0.0,
        }
    }

    #[inline]
    fn num_params() -> usize { 16 * 7 + 16 + 16 + 1 }

    #[inline]
    fn eval(&self, proj4: &[f32], s_bits: f32, s_ema4: f32, staleness_norm: f32) -> ([f32; 7], [f32; 16], f32) {
        let feat = [
            proj4[0], proj4[1], proj4[2], proj4[3],
            s_bits * 0.125,
            s_ema4 * 0.125,
            staleness_norm,
        ];
        let mut h = [0.0f32; 16];
        let mut logit = self.b2;
        for j in 0..16 {
            let mut z = self.b1[j];
            let base = j * 7;
            for k in 0..7 { z += self.w1[base + k] * feat[k]; }
            let a = z.tanh();
            h[j] = a;
            logit += self.w2[j] * a;
        }
        let u = 1.0 / (1.0 + (-logit).exp());
        (feat, h, u)
    }

    fn adam_step(&mut self, gw1: &[f32; 16 * 7], gb1: &[f32; 16], gw2: &[f32; 16], gb2: f32, inv_n: f32, step: usize) {
        let s_adam = (step + 1) as i32;
        let bc1 = 1.0 - 0.9f32.powi(s_adam);
        let bc2 = 1.0 - 0.98f32.powi(s_adam);
        let r_lr = 4e-3f32;
        for k in 0..(16 * 7) {
            let g = gw1[k] * inv_n;
            self.m_w1[k] = 0.9 * self.m_w1[k] + 0.1 * g;
            self.v_w1[k] = 0.98 * self.v_w1[k] + 0.02 * g * g;
            self.w1[k] -= r_lr * (self.m_w1[k] / bc1) / ((self.v_w1[k] / bc2).sqrt() + 1e-8);
        }
        for j in 0..16 {
            let g1 = gb1[j] * inv_n;
            self.m_b1[j] = 0.9 * self.m_b1[j] + 0.1 * g1;
            self.v_b1[j] = 0.98 * self.v_b1[j] + 0.02 * g1 * g1;
            self.b1[j] -= r_lr * (self.m_b1[j] / bc1) / ((self.v_b1[j] / bc2).sqrt() + 1e-8);

            let g2 = gw2[j] * inv_n;
            self.m_w2[j] = 0.9 * self.m_w2[j] + 0.1 * g2;
            self.v_w2[j] = 0.98 * self.v_w2[j] + 0.02 * g2 * g2;
            self.w2[j] -= r_lr * (self.m_w2[j] / bc1) / ((self.v_w2[j] / bc2).sqrt() + 1e-8);
        }
        let gb = gb2 * inv_n;
        self.m_b2 = 0.9 * self.m_b2 + 0.1 * gb;
        self.v_b2 = 0.98 * self.v_b2 + 0.02 * gb * gb;
        self.b2 -= r_lr * (self.m_b2 / bc1) / ((self.v_b2 / bc2).sqrt() + 1e-8);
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

// =============================================================================
// Local Byte Block (Optional AdamW SWA(64)+KS+HeadGate + Canon-4 + 2d FFN + Engram)
// =============================================================================

struct LocalBlock {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    swa_window: usize,
    eg_in: usize,
    no_ffn: bool,
    norm1: Buf,
    qkv_w: Buf,
    q_norm: Buf,
    k_norm: Buf,
    ks_w: Buf,
    gate_w: Buf,
    out_proj_w: Buf,
    canon_w: Buf,
    norm2: Buf,
    w1: Buf,
    w2: Buf,
    engram_proj: Buf,
    engram_gate: Buf,
}

impl LocalBlock {
    fn new(dim: usize, n_heads: usize, swa_window: usize, eg_in: usize, no_ffn: bool, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let use_swa = swa_window > 0;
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
            dim, n_heads, head_dim: hd, swa_window, eg_in, no_ffn,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: if use_swa { rng.normal_buf(3 * dim * dim, s) } else { Buf::zeros(1) },
            q_norm: if use_swa { Buf::from_slice(&vec![1.0; hd]) } else { Buf::zeros(1) },
            k_norm: if use_swa { Buf::from_slice(&vec![1.0; hd]) } else { Buf::zeros(1) },
            ks_w: if use_swa { rng.normal_buf(n_heads * dim, 0.02) } else { Buf::zeros(1) },
            gate_w: if use_swa { rng.normal_buf(n_heads * dim, 0.02) } else { Buf::zeros(1) },
            out_proj_w: if use_swa { rng.normal_buf(dim * dim, s * 0.5) } else { Buf::zeros(1) },
            canon_w: Buf::from_slice(&canon_init),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1, w2,
            engram_proj: rng.normal_buf(dim * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5),
            engram_gate: Buf::from_slice(&vec![0.50; dim]),
        }
    }
    fn num_params(&self) -> usize {
        let swa_p = if self.swa_window > 0 {
            self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
                + self.ks_w.len() + self.gate_w.len() + self.out_proj_w.len()
        } else { 0 };
        let ffn_p = if self.no_ffn { 0 } else { self.w1.len() + self.w2.len() };
        self.norm1.len() + swa_p + self.canon_w.len() + self.norm2.len()
            + ffn_p + self.engram_proj.len() + self.engram_gate.len()
    }
}

struct LocalGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, ks_w: Buf, gate_w: Buf, out_proj_w: Buf,
    canon_w: Buf, norm2: Buf, w1: Buf, w2: Buf, engram_proj: Buf, engram_gate: Buf,
}
impl LocalGrads {
    fn new(b: &LocalBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()),
            k_norm: Buf::zeros(b.k_norm.len()),
            ks_w: Buf::zeros(b.ks_w.len()),
            gate_w: Buf::zeros(b.gate_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            canon_w: Buf::zeros(b.canon_w.len()),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
            engram_proj: Buf::zeros(b.engram_proj.len()),
            engram_gate: Buf::zeros(b.engram_gate.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.ks_w.zero_fill(); self.gate_w.zero_fill(); self.out_proj_w.zero_fill();
        self.canon_w.zero_fill(); self.norm2.zero_fill();
        self.w1.zero_fill(); self.w2.zero_fill(); self.engram_proj.zero_fill(); self.engram_gate.zero_fill();
    }
}

struct LocalOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, ks_w: Opt2D, gate_w: Opt2D, out_proj_w: Opt2D,
    canon_w: Opt1D, norm2: Opt1D, w1: Opt2D, w2: Opt2D, engram_proj: Opt2D, engram_gate: Opt1D,
}
impl LocalOpt {
    fn new(b: &LocalBlock, use_nm: bool) -> Self {
        let d = b.dim;
        let use_swa = b.swa_window > 0;
        Self {
            norm1: Opt1D::new(d),
            qkv_w: if use_swa { Opt2D::new(3 * d, d, false) } else { Opt2D::new(1, 1, false) },
            q_norm: Opt1D::new(if use_swa { b.head_dim } else { 1 }),
            k_norm: Opt1D::new(if use_swa { b.head_dim } else { 1 }),
            ks_w: if use_swa { Opt2D::new(b.n_heads, d, false) } else { Opt2D::new(1, 1, false) },
            gate_w: if use_swa { Opt2D::new(b.n_heads, d, false) } else { Opt2D::new(1, 1, false) },
            out_proj_w: if use_swa { Opt2D::new(d, d, false) } else { Opt2D::new(1, 1, false) },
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
        if b.swa_window > 0 {
            let swa_lr = lr * 2.0;
            self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, swa_lr, wd, s, eff);
            self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
            self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
            self.ks_w.step(&mut b.ks_w, &g.ks_w, swa_lr, wd, s, eff);
            self.gate_w.step(&mut b.gate_w, &g.gate_w, swa_lr, wd, s, eff);
            self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, swa_lr, wd, s, eff);
        }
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

struct LocalSwaSubTape {
    q_raw: Buf, k_raw: Buf, v: Buf, q_n: Buf, k_n: Buf,
    ks_logit: Buf, k_ks: Buf, q_rope: Buf, k_rope: Buf,
    o_swa: Buf, lse_swa: Buf, g_swa: Buf, attn_comb: Buf,
}

struct LocalTape {
    x_in: Buf, h1: Buf, swa: Option<LocalSwaSubTape>,
    x1: Buf, h2: Buf, ffn_u: Buf, ffn_a: Option<Buf>, ffn_bf16: bool, e_proj: Buf,
    batch: usize, seq_len: usize,
}

// =============================================================================
// Trunk Block (FullCausal+KS+HeadGate or DTPR-H Static QAKS + 3d ReLU^2 FFN)
// =============================================================================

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
            norm1: Buf::zeros(b.norm1.len()),
            qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()),
            k_norm: Buf::zeros(b.k_norm.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
            ks_w: Buf::zeros(b.ks_w.len()),
            gate_w: Buf::zeros(b.gate_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill();
        self.k_norm.zero_fill(); self.v_res_alpha.zero_fill();
        self.ks_w.zero_fill(); self.gate_w.zero_fill(); self.out_proj_w.zero_fill();
        self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
    }
}

struct TrunkOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, v_res_alpha: Opt1D,
    ks_w: Opt2D, gate_w: Opt2D, out_proj_w: Opt2D, norm2: Opt1D, w1: Opt2D, w2: Opt2D,
}
impl TrunkOpt {
    fn new(b: &TrunkBlock, use_nm: bool) -> Self {
        let d = b.dim;
        if b.dtpr_mode > 0 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            return Self {
                norm1: Opt1D::new(d),
                qkv_w: Opt2D::new(5 * d_tpr, d, use_nm),
                q_norm: Opt1D::new(h_tpr),
                k_norm: Opt1D::new(1),
                v_res_alpha: Opt1D::new(1),
                ks_w: Opt2D::new(2 * h_tpr, d, false),
                gate_w: Opt2D::new(1, 1, false),
                out_proj_w: Opt2D::new(d, d_tpr, use_nm),
                norm2: Opt1D::new(d),
                w1: Opt2D::new(3 * d, d, use_nm),
                w2: Opt2D::new(d, 3 * d, use_nm),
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
            w1: Opt2D::new(3 * d, d, use_nm),
            w2: Opt2D::new(d, 3 * d, use_nm),
        }
    }
    fn step(&mut self, b: &mut TrunkBlock, g: &TrunkGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if !(skip_nm && self.qkv_w.use_normuon) { self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff); }
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.ks_w.step(&mut b.ks_w, &g.ks_w, lr, wd, s, eff);
        if b.dtpr_mode == 0 {
            self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
            self.v_res_alpha.step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
            self.gate_w.step(&mut b.gate_w, &g.gate_w, lr, wd, s, eff);
        }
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
    f: Buf, gamma: Buf, beta: Buf, s_ckpt: Buf, y_out: Buf,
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

// =============================================================================
// 2-Stage Routing Modes & Route Structures
// =============================================================================

#[derive(Clone, Copy)]
pub enum CascadeMode {
    /// 1-Stage Autonomous IsoInfo (`T -> M1`, zero target size, all 3 `768d` layers run at `M1`, + `LocalSWA64`).
    Auto1StageIso { h1_bits: f32 },
    /// 1-Stage Autonomous TollGated (`T -> M1`, all 3 `768d` layers run at `M1`, + `LocalSWA64`).
    Auto1StageToll { h1_bits: f32, l1_bits: f32 },
    /// Fixed-Target 2-Stage PI Controller (`1 -> target1_b -> target2_b`, fixed `M1` & `M2`).
    Pi2Stage { target1_b: f32, target2_b: f32 },
    /// Size-Free 2-Stage Constant-Information Cascade (`Double Elastic-M`: `H1*` byte bits -> `H2*` morpheme bits).
    Auto2StageIso { h1_bits: f32, h2_bits: f32 },
    /// Size-Free 2-Stage Profit-Gated Cascade (`Double Elastic-M`: `u1*s1 >= H1*` -> `u2*s2 >= H2*`).
    Auto2StageToll { h1_bits: f32, l1_bits: f32, h2_bits: f32, l2_bits: f32 },
}

impl CascadeMode {
    #[inline]
    pub fn is_two_stage(self) -> bool {
        !matches!(self, CascadeMode::Auto1StageIso { .. } | CascadeMode::Auto1StageToll { .. })
    }
    #[inline]
    pub fn toll1(self) -> Option<f32> {
        match self {
            CascadeMode::Auto1StageToll { l1_bits, .. } | CascadeMode::Auto2StageToll { l1_bits, .. } => Some(l1_bits),
            _ => None,
        }
    }
    #[inline]
    pub fn toll2(self) -> Option<f32> {
        match self {
            CascadeMode::Auto2StageToll { l2_bits, .. } => Some(l2_bits),
            _ => None,
        }
    }
}

pub struct Stage1Route {
    pub m1_step: usize,
    pub n_active: Vec<usize>,
    pub fire_times: Vec<Vec<usize>>, // [batch][n_active] exact byte index `t` of each Stage-1 fire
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

pub struct Stage2Route {
    pub m2_step: usize,
    pub sel_idx: Vec<i32>,     // [batch * m2_step] indices into `c_after_0` (`[batch * m1_step]`)
    pub p_sel: Vec<f32>,       // [batch * m2_step]
    pub s2_of_s1: Vec<i32>,    // [batch * m1_step] maps active s1 slot -> s2 slot; padding s1 slot -> `batch * m2_step` sentinel!
    pub pos_in_s2: Vec<usize>, // [batch * m1_step] relative morpheme index within clause (`0..MAX_M1_PER_S2`)
    pub pool_dst: Vec<i32>,    // [batch * m1_step] pools previous s1 slots into next s2 slot (`batch * m2_step` sentinel)
    pub seq_offs: Vec<i32>,    // [batch + 1]
    pub fired_s1_mask: Vec<bool>, // [batch * m1_step]
    pub fired_byte_mask: Vec<bool>, // [batch * seq_len] exact byte positions where Stage-2 fired (`‖`)!
    pub uncapped_byte_rate: f32, // Stage-2 fires per byte
}

pub struct HNetAuto2Trainer {
    pub mode: CascadeMode,
    pub d_local: usize,
    pub d_trunk: usize,
    pub tau_pi1: f32,
    pub tau_pi2: f32,
    pub last_c1_bytes: f32,
    pub last_c2_bytes: f32,
    pub last_m1_step: usize,
    pub last_m2_step: usize,
    pub toll_warmup_frac: f32,
    pub utf8_dfa: bool,
    last_did_route1_sup: bool,
    last_did_route2_sup: bool,

    engram_n_slots: usize,
    engram_hd: usize,
    span_n_slots: usize,
    span_hd: usize,

    tok_emb: Buf,
    engram_tables: Vec<Buf>,
    enc_block: LocalBlock,
    aux_norm: Buf,
    w_aux: Buf,

    // Stage-1 Toll Router
    w_route1: Buf,
    mlp1: TollMlp,

    // Stage-1 Entry
    span_tables: Vec<Buf>,
    w_span_proj: Buf,
    span_gate: Buf,
    pool_norm: Buf,
    pool_scale: Buf,
    w_up: Buf,

    // Trunk Blocks: L0 (FC), L1 (DTPR-H), L2 (FC)
    trunk_blocks: Vec<TrunkBlock>,

    // Stage-2 Morpheme Surprisal & Entry/Exit (`M1 -> M2 -> M1`)
    s2_norm: Buf,
    w_aux2: Buf,       // [256, dt] causal next-morpheme 256-way Span-ID head
    w_aux_b1: Buf,     // [256, dt] Stage-1-only next-byte probe for exact Deep-Trunk gain supervision
    w_route2: Buf,     // [4, dt]
    mlp2: TollMlp,
    pool_norm2: Buf,
    pool_scale2: Buf,
    coarse_scale2: Buf,
    s2_pos_emb: Buf,   // [MAX_M1_PER_S2, dt]

    // Stage-1 Exit -> Byte Decoder
    w_down: Buf,
    coarse_scale: Buf,
    chunk_pos_emb: Buf,
    dec_block: LocalBlock,
    out_engram_proj: Buf,
    out_engram_gate: Buf,
    norm_f: Buf,
    lm_head: Buf,

    // Gradients
    g_emb: Buf,
    g_engram_tables: Vec<Buf>,
    g_enc: LocalGrads,
    g_aux_norm: Buf,
    g_w_aux: Buf,
    g_w_route1: Buf,
    g_span_tables: Vec<Buf>,
    g_w_span_proj: Buf,
    g_span_gate: Buf,
    g_pool_norm: Buf,
    g_pool_scale: Buf,
    g_w_up: Buf,
    g_trunk: Vec<TrunkGrads>,
    g_s2_norm: Buf,
    g_w_aux2: Buf,
    g_w_aux_b1: Buf,
    g_w_route2: Buf,
    g_pool_norm2: Buf,
    g_pool_scale2: Buf,
    g_coarse_scale2: Buf,
    g_s2_pos_emb: Buf,
    g_w_down: Buf,
    g_coarse_scale: Buf,
    g_chunk_pos_emb: Buf,
    g_dec: LocalGrads,
    g_out_engram_proj: Buf,
    g_out_engram_gate: Buf,
    g_norm_f: Buf,
    g_lm_head: Buf,

    // Optimizers
    step: usize,
    o_emb: Opt1D,
    o_engram: Vec<Opt1D>,
    o_enc: LocalOpt,
    o_aux_norm: Opt1D,
    o_w_aux: Opt2D,
    o_w_route1: Opt1D,
    o_span: Vec<Opt1D>,
    o_w_span_proj: Opt2D,
    o_span_gate: Opt1D,
    o_pool_norm: Opt1D,
    o_pool_scale: Opt1D,
    o_w_up: Opt2D,
    o_trunk: Vec<TrunkOpt>,
    o_s2_norm: Opt1D,
    o_w_aux2: Opt2D,
    o_w_aux_b1: Opt2D,
    o_w_route2: Opt1D,
    o_pool_norm2: Opt1D,
    o_pool_scale2: Opt1D,
    o_coarse_scale2: Opt1D,
    o_s2_pos_emb: Opt1D,
    o_w_down: Opt2D,
    o_coarse_scale: Opt1D,
    o_chunk_pos_emb: Opt1D,
    o_dec: LocalOpt,
    o_out_engram_proj: Opt2D,
    o_out_engram_gate: Opt1D,
    o_norm_f: Opt1D,
    o_lm_head: Opt2D,
}

impl HNetAuto2Trainer {
    pub fn new(d_local: usize, d_trunk: usize, n_heads: usize, dec_swa: usize, mode: CascadeMode, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let use_nm = true;
        let engram_n_slots = 131072usize;
        let engram_hd = 32usize;
        let eg_in = 4 * engram_hd;
        let span_n_slots = 16384usize;
        let span_hd = 32usize;
        let span_in = 2 * span_hd;
        let local_heads = (d_local / 64).max(2);

        let tok_emb = rng.normal_buf(256 * d_local, 0.02);
        let engram_tables: Vec<Buf> = (0..4).map(|_| rng.normal_buf(engram_n_slots * engram_hd, 0.02)).collect();
        let enc_block = LocalBlock::new(d_local, local_heads, 0, eg_in, true, &mut rng);
        let aux_norm = Buf::from_slice(&vec![1.0; d_local]);
        let w_aux = rng.normal_buf(256 * d_local, 0.02);
        let w_route1 = rng.normal_buf(4 * d_local, (1.0 / d_local as f32).sqrt() * 0.25);
        let mlp1 = TollMlp::new(&mut rng);

        let span_tables: Vec<Buf> = (0..2).map(|_| rng.normal_buf(span_n_slots * span_hd, 0.02)).collect();
        let w_span_proj = rng.normal_buf(d_trunk * span_in, (1.0 / span_in as f32).sqrt() * 0.5);
        let span_gate = Buf::from_slice(&vec![0.25; d_trunk]);
        let pool_norm = Buf::from_slice(&vec![1.0; d_local]);
        let pool_scale = Buf::from_slice(&vec![0.50; d_local]);
        let w_up = rng.normal_buf(d_trunk * d_local, (1.0 / d_local as f32).sqrt());

        let trunk_blocks = vec![
            TrunkBlock::new(d_trunk, n_heads, 0, &mut rng), // L0: FC (at M1)
            TrunkBlock::new(d_trunk, n_heads, 1, &mut rng), // L1: DTPR-H (at M2 in 2-stage, M1 in 1-stage)
            TrunkBlock::new(d_trunk, n_heads, 0, &mut rng), // L2: FC (at M2 in 2-stage, M1 in 1-stage)
        ];

        let s2_norm = Buf::from_slice(&vec![1.0; d_trunk]);
        let w_aux2 = rng.normal_buf(256 * d_trunk, 0.02);
        let w_aux_b1 = rng.normal_buf(256 * d_trunk, 0.02);
        let w_route2 = rng.normal_buf(4 * d_trunk, (1.0 / d_trunk as f32).sqrt() * 0.25);
        let mlp2 = TollMlp::new(&mut rng);
        let pool_norm2 = Buf::from_slice(&vec![1.0; d_trunk]);
        let pool_scale2 = Buf::from_slice(&vec![0.50; d_trunk]);
        let coarse_scale2 = Buf::from_slice(&vec![0.50; d_trunk]);
        let s2_pos_emb = rng.normal_buf(MAX_M1_PER_S2 * d_trunk, 0.02);

        let w_down = rng.normal_buf(d_local * d_trunk, (1.0 / d_trunk as f32).sqrt() * 0.5);
        let coarse_scale = Buf::from_slice(&vec![0.50; d_local]);
        let chunk_pos_emb = rng.normal_buf(MAX_S1_CHUNK * d_local, 0.02);
        let dec_block = LocalBlock::new(d_local, local_heads, dec_swa, eg_in, false, &mut rng);
        let out_engram_proj = rng.normal_buf(d_local * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5);
        let out_engram_gate = Buf::from_slice(&vec![0.50; d_local]);
        let norm_f = Buf::from_slice(&vec![1.0; d_local]);
        let lm_head = rng.normal_buf(256 * d_local, 0.02);

        let g_emb = Buf::zeros(tok_emb.len());
        let g_engram_tables: Vec<Buf> = engram_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_enc = LocalGrads::new(&enc_block);
        let g_aux_norm = Buf::zeros(d_local);
        let g_w_aux = Buf::zeros(w_aux.len());
        let g_w_route1 = Buf::zeros(4 * d_local);
        let g_span_tables: Vec<Buf> = span_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_w_span_proj = Buf::zeros(w_span_proj.len());
        let g_span_gate = Buf::zeros(d_trunk);
        let g_pool_norm = Buf::zeros(d_local);
        let g_pool_scale = Buf::zeros(d_local);
        let g_w_up = Buf::zeros(w_up.len());
        let g_trunk: Vec<TrunkGrads> = trunk_blocks.iter().map(TrunkGrads::new).collect();
        let g_s2_norm = Buf::zeros(d_trunk);
        let g_w_aux2 = Buf::zeros(w_aux2.len());
        let g_w_aux_b1 = Buf::zeros(w_aux_b1.len());
        let g_w_route2 = Buf::zeros(4 * d_trunk);
        let g_pool_norm2 = Buf::zeros(d_trunk);
        let g_pool_scale2 = Buf::zeros(d_trunk);
        let g_coarse_scale2 = Buf::zeros(d_trunk);
        let g_s2_pos_emb = Buf::zeros(s2_pos_emb.len());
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
        let o_w_route1 = Opt1D::new(4 * d_local);
        let o_span: Vec<Opt1D> = span_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_w_span_proj = Opt2D::new(d_trunk, span_in, use_nm);
        let o_span_gate = Opt1D::new(d_trunk);
        let o_pool_norm = Opt1D::new(d_local);
        let o_pool_scale = Opt1D::new(d_local);
        let o_w_up = Opt2D::new(d_trunk, d_local, use_nm);
        let o_trunk: Vec<TrunkOpt> = trunk_blocks.iter().map(|b| TrunkOpt::new(b, use_nm)).collect();
        let o_s2_norm = Opt1D::new(d_trunk);
        let o_w_aux2 = Opt2D::new(256, d_trunk, false);
        let o_w_aux_b1 = Opt2D::new(256, d_trunk, false);
        let o_w_route2 = Opt1D::new(4 * d_trunk);
        let o_pool_norm2 = Opt1D::new(d_trunk);
        let o_pool_scale2 = Opt1D::new(d_trunk);
        let o_coarse_scale2 = Opt1D::new(d_trunk);
        let o_s2_pos_emb = Opt1D::new(s2_pos_emb.len());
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
            tau_pi1: 10.0,
            tau_pi2: 14.0,
            last_c1_bytes: 3.0,
            last_c2_bytes: 10.0,
            last_m1_step: 384,
            last_m2_step: 128,
            toll_warmup_frac: 1.0,
            utf8_dfa: false,
            last_did_route1_sup: false,
            last_did_route2_sup: false,
            engram_n_slots, engram_hd, span_n_slots, span_hd,
            tok_emb, engram_tables, enc_block, aux_norm, w_aux,
            w_route1, mlp1,
            span_tables, w_span_proj, span_gate, pool_norm, pool_scale, w_up,
            trunk_blocks,
            s2_norm, w_aux2, w_aux_b1, w_route2, mlp2, pool_norm2, pool_scale2, coarse_scale2, s2_pos_emb,
            w_down, coarse_scale, chunk_pos_emb, dec_block, out_engram_proj, out_engram_gate, norm_f, lm_head,
            g_emb, g_engram_tables, g_enc, g_aux_norm, g_w_aux, g_w_route1,
            g_span_tables, g_w_span_proj, g_span_gate, g_pool_norm, g_pool_scale, g_w_up,
            g_trunk,
            g_s2_norm, g_w_aux2, g_w_aux_b1, g_w_route2, g_pool_norm2, g_pool_scale2, g_coarse_scale2, g_s2_pos_emb,
            g_w_down, g_coarse_scale, g_chunk_pos_emb, g_dec, g_out_engram_proj, g_out_engram_gate, g_norm_f, g_lm_head,
            step: 0,
            o_emb, o_engram, o_enc, o_aux_norm, o_w_aux, o_w_route1,
            o_span, o_w_span_proj, o_span_gate, o_pool_norm, o_pool_scale, o_w_up,
            o_trunk,
            o_s2_norm, o_w_aux2, o_w_aux_b1, o_w_route2, o_pool_norm2, o_pool_scale2, o_coarse_scale2, o_s2_pos_emb,
            o_w_down, o_coarse_scale, o_chunk_pos_emb, o_dec, o_out_engram_proj, o_out_engram_gate, o_norm_f, o_lm_head,
        }
    }

    pub fn with_utf8_dfa(mut self, enabled: bool) -> Self {
        self.utf8_dfa = enabled;
        self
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
        if self.mode.toll1().is_some() {
            n += self.w_route1.len() + TollMlp::num_params();
        }
        if self.mode.is_two_stage() {
            n += self.s2_norm.len() + self.w_aux2.len()
                + self.pool_norm2.len() + self.pool_scale2.len()
                + self.coarse_scale2.len() + self.s2_pos_emb.len();
        }
        if self.mode.toll2().is_some() {
            n += self.w_aux_b1.len() + self.w_route2.len() + TollMlp::num_params();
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
        self.g_w_route1.zero_fill();
        self.g_w_span_proj.zero_fill();
        self.g_span_gate.zero_fill();
        self.g_pool_norm.zero_fill();
        self.g_pool_scale.zero_fill();
        self.g_w_up.zero_fill();
        for g in &mut self.g_trunk { g.zero_fill(); }
        self.g_s2_norm.zero_fill();
        self.g_w_aux2.zero_fill();
        self.g_w_aux_b1.zero_fill();
        self.g_w_route2.zero_fill();
        self.g_pool_norm2.zero_fill();
        self.g_pool_scale2.zero_fill();
        self.g_coarse_scale2.zero_fill();
        self.g_s2_pos_emb.zero_fill();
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
        let nh = b.n_heads;
        let hd = b.head_dim;

        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let c4 = backend::canon4_fwd_batched(&h1, &b.canon_w, batch, seq_len, d);
        let (swa, x1) = if b.swa_window > 0 {
            let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
            let (q_raw, k_raw, v) = backend::qkv_split(&qkv, rows, d);
            let q_n = backend::rmsnorm(&q_raw, &b.q_norm, rows * nh, hd, 1e-6);
            let k_n = backend::rmsnorm(&k_raw, &b.k_norm, rows * nh, hd, 1e-6);
            let ks_logit = backend::linear(&h1, &b.ks_w, rows, d, nh);
            let k_ks = backend::mes_key_shift_fwd(&k_n, &q_n, &ks_logit, batch, seq_len, nh, hd);
            let mut q_rope = clone_buf(&q_n);
            let mut k_rope = clone_buf(&k_ks);
            backend::rope_qk_inplace_batched(&mut q_rope, &mut k_rope, batch, seq_len, nh, hd, 0, 10000.0);
            let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rope, &k_rope, &v, batch, seq_len, nh, hd, Some(b.swa_window));
            let g_swa = backend::linear(&h1, &b.gate_w, rows, d, nh);
            let attn_comb = backend::head_gate_fwd(&o_swa, &g_swa, rows, nh, hd);
            let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
            let x1_a = backend::axpy(x, &attn_out, 1.0);
            (
                Some(LocalSwaSubTape { q_raw, k_raw, v, q_n, k_n, ks_logit, k_ks, q_rope, k_rope, o_swa, lse_swa, g_swa, attn_comb }),
                backend::axpy(&x1_a, &c4, 1.0),
            )
        } else {
            (None, backend::axpy(x, &c4, 1.0))
        };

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
        (x_out, LocalTape { x_in: clone_buf(x), h1, swa, x1, h2, ffn_u, ffn_a, ffn_bf16, e_proj, batch, seq_len })
    }

    fn bwd_local(b: &LocalBlock, eraw: &Buf, t: &LocalTape, dout: &Buf, g: &mut LocalGrads, d_eraw: &mut Buf) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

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

        let dh1_c4 = backend::canon4_bwd_batched(&t.h1, &b.canon_w, &dx1, &mut g.canon_w, t.batch, t.seq_len, d);
        let dh1 = if let Some(ref sw) = t.swa {
            let d_comb = backend::linear_backward(&dx1, &sw.attn_comb, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);
            let (do_swa, dg_swa) = backend::head_gate_bwd(&sw.o_swa, &sw.g_swa, &d_comb, rows, nh, hd);
            let dh1_g = backend::linear_backward(&dg_swa, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, nh);
            let (mut dq_rope, mut dk_rope, dv) = backend::online_sdpa_backward_batched(
                &sw.q_rope, &sw.k_rope, &sw.v, &sw.o_swa, &do_swa, &sw.lse_swa,
                t.batch, t.seq_len, nh, hd, Some(b.swa_window),
            );
            backend::rope_qk_backward_inplace_batched(&mut dq_rope, &mut dk_rope, t.batch, t.seq_len, nh, hd, 0, 10000.0);
            let mut dq_n = dq_rope;
            let mut dk_n = Buf::zeros(rows * d);
            let dks_logit = backend::mes_key_shift_bwd(
                &sw.k_n, &sw.q_n, &sw.ks_logit, &dk_rope, &mut dk_n, &mut dq_n, t.batch, t.seq_len, nh, hd,
            );
            let dh1_ks = backend::linear_backward(&dks_logit, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, nh);
            let dq_raw = backend::rmsnorm_backward(&sw.q_raw, &b.q_norm, &dq_n, &mut g.q_norm, rows * nh, hd, 1e-6);
            let dk_raw = backend::rmsnorm_backward(&sw.k_raw, &b.k_norm, &dk_n, &mut g.k_norm, rows * nh, hd, 1e-6);
            let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv, rows, d);
            let dh1_qkv = backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
            let mut s1 = backend::axpy(&dh1_c4, &dh1_qkv, 1.0);
            s1 = backend::axpy(&s1, &dh1_g, 1.0);
            backend::axpy(&s1, &dh1_ks, 1.0)
        } else {
            dh1_c4
        };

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

    // =========================================================================
    // Stage-1 Router (`T -> M1`): Strictly Causal
    // =========================================================================
    pub fn run_router1(
        &self,
        tokens: &[usize],
        surp1_cpu: &[f32],
        r1_proj4: Option<&[f32]>,
        batch: usize,
        seq_len: usize,
    ) -> Stage1Route {
        let rows = batch * seq_len;
        let mut fired_mask = vec![false; rows];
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
            let mut utf8_rem = 0u8;

            for t in 0..seq_len {
                let row = row_base + t;
                run_len += 1;
                let b_u8 = (tokens[row] & 0xFF) as u8;
                utf8_rem = if utf8_rem > 0 && (b_u8 & 0b1100_0000) == 0b1000_0000 {
                    utf8_rem - 1
                } else if b_u8 < 0x80 {
                    0
                } else if (b_u8 & 0b1110_0000) == 0b1100_0000 {
                    1
                } else if (b_u8 & 0b1111_0000) == 0b1110_0000 {
                    2
                } else if (b_u8 & 0b1111_1000) == 0b1111_0000 {
                    3
                } else {
                    0
                };
                let char_ready = !self.utf8_dfa || (utf8_rem == 0);

                let s_bits_cur = if t == 0 { 0.0 } else { surp1_cpu[row] / LN2_F32 };
                if t > 0 { s_ema4 = 0.75 * s_ema4 + 0.25 * s_bits_cur; }

                let (want_fire, p_t) = match self.mode {
                    CascadeMode::Pi2Stage { .. } => {
                        let s_t = if t == 0 { self.tau_pi1 } else { surp1_cpu[row] };
                        accum += s_t;
                        let p = 1.0 / (1.0 + (-(accum - self.tau_pi1) / LIF_KAPPA).exp());
                        let fire = (t == 0) || (char_ready && accum >= self.tau_pi1) || (char_ready && run_len >= 15) || (run_len >= 18);
                        (fire, p)
                    }
                    CascadeMode::Auto1StageIso { h1_bits } | CascadeMode::Auto2StageIso { h1_bits, .. } => {
                        let s_b = if t == 0 { h1_bits } else { s_bits_cur };
                        accum += s_b;
                        let p = 1.0 / (1.0 + (-(accum - h1_bits) / 0.8).exp());
                        let fire = (t == 0) || (char_ready && accum >= h1_bits) || (char_ready && run_len >= MAX_S1_CHUNK - 3) || (run_len >= MAX_S1_CHUNK);
                        (fire, p)
                    }
                    CascadeMode::Auto1StageToll { h1_bits, .. } | CascadeMode::Auto2StageToll { h1_bits, .. } => {
                        if t == 0 {
                            (true, 1.0)
                        } else {
                            let p4 = &r1_proj4.unwrap()[row * 4..row * 4 + 4];
                            let (_, _, u_t) = self.mlp1.eval(p4, s_bits_cur, s_ema4, (run_len as f32) * 0.0625);
                            accum += u_t * s_bits_cur;
                            let p = 1.0 / (1.0 + (-(accum - h1_bits) / 0.6).exp());
                            let fire = (char_ready && accum >= h1_bits) || (char_ready && run_len >= MAX_S1_CHUNK - 3) || (run_len >= MAX_S1_CHUNK);
                            (fire, p)
                        }
                    }
                };

                if want_fire {
                    uncapped_fires += 1;
                    fired_mask[row] = true;
                    evs.push(FireEv { t, p: if evs.is_empty() { 1.0 } else { p_t.clamp(0.05, 0.995) }, start_t: chunk_start });
                    chunk_start = if t == 0 { 0 } else { (t + 1).min(seq_len - 1) };
                    accum = 0.0;
                    run_len = 0;
                }
            }
            batch_events.push(evs);
        }

        let max_seq_aligned = (((seq_len + 63) / 64) * 64).max(64);
        let m1_step = match self.mode {
            CascadeMode::Pi2Stage { target1_b, .. } => {
                let raw = ((seq_len as f32) / target1_b).ceil() as usize;
                (((raw + 63) / 64) * 64).clamp(64, max_seq_aligned)
            }
            _ => {
                let max_f = batch_events.iter().map(|e| e.len()).max().unwrap_or(1);
                (((max_f + 63) / 64) * 64).clamp(64, max_seq_aligned)
            }
        };

        let total_m1 = batch * m1_step;
        let mut n_active_vec = Vec::with_capacity(batch);
        let mut fire_times_vec = Vec::with_capacity(batch);
        let mut sel_idx = vec![0i32; total_m1];
        let mut p_sel = vec![0.0f32; total_m1];
        let mut chunk_of_tok = vec![0i32; rows];
        let mut chunk_pos = vec![0usize; rows];
        let mut pool_dst = vec![total_m1 as i32; rows];
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut span_h0 = vec![0i32; total_m1];
        let mut span_h1 = vec![0i32; total_m1];

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let slot_base = bi * m1_step;
            seq_offs.push(slot_base as i32);
            let evs = &batch_events[bi];
            let n_act = evs.len().min(m1_step);
            n_active_vec.push(n_act);
            let mut ftimes = Vec::with_capacity(n_act);

            for m in 0..n_act {
                let ev = &evs[m];
                ftimes.push(ev.t);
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

                let next_t = if m + 1 < n_act { evs[m + 1].t } else { seq_len };
                for tt in ev.t..next_t {
                    chunk_of_tok[row_base + tt] = slot as i32;
                    chunk_pos[row_base + tt] = (tt - ev.t).min(MAX_S1_CHUNK - 1);
                }
            }
            fire_times_vec.push(ftimes);

            let last_tok = (row_base + seq_len - 1) as i32;
            let last_sh0 = if n_act > 0 { span_h0[slot_base + n_act - 1] } else { 0 };
            let last_sh1 = if n_act > 0 { span_h1[slot_base + n_act - 1] } else { 0 };
            for pad in n_act..m1_step {
                sel_idx[slot_base + pad] = last_tok;
                p_sel[slot_base + pad] = 0.0;
                span_h0[slot_base + pad] = last_sh0;
                span_h1[slot_base + pad] = last_sh1;
            }
        }
        seq_offs.push(total_m1 as i32);
        let uncapped_rate = (uncapped_fires as f32) / (rows.max(1) as f32);

        Stage1Route {
            m1_step, n_active: n_active_vec, fire_times: fire_times_vec,
            sel_idx, p_sel, chunk_of_tok, chunk_pos, pool_dst, seq_offs,
            span_h0, span_h1, fired_mask, uncapped_rate,
        }
    }

    // =========================================================================
    // Stage-2 Router (`M1 -> M2`): Strictly Causal over Active Stage-1 Slots!
    // =========================================================================
    pub fn run_router2(
        &self,
        r1: &Stage1Route,
        surp2_cpu: &[f32],
        r2_proj4: Option<&[f32]>,
        batch: usize,
        seq_len: usize,
    ) -> Stage2Route {
        let m1_step = r1.m1_step;
        let total_m1 = batch * m1_step;
        let rows = batch * seq_len;
        let mut fired_s1_mask = vec![false; total_m1];
        let mut fired_byte_mask = vec![false; rows];

        struct FireEv2 { m: usize, byte_t: usize, p: f32, start_m: usize }
        let mut batch_ev2: Vec<Vec<FireEv2>> = Vec::with_capacity(batch);
        let mut uncapped_fires2 = 0usize;

        for bi in 0..batch {
            let s1_base = bi * m1_step;
            let byte_base = bi * seq_len;
            let n_act1 = r1.n_active[bi];
            let ftimes = &r1.fire_times[bi];
            let mut evs2 = Vec::with_capacity(n_act1 / 2 + 1);
            let mut accum2 = 0.0f32;
            let mut run_m = 0usize;
            let mut start_m = 0usize;
            let mut last_fire_byte = 0usize;
            let mut s2_ema4 = 4.0f32;

            for m in 0..n_act1 {
                let s1_slot = s1_base + m;
                let byte_t = ftimes[m];
                run_m += 1;
                let s2_bits_cur = if m == 0 { 0.0 } else { surp2_cpu[s1_slot] / LN2_F32 };
                if m > 0 { s2_ema4 = 0.75 * s2_ema4 + 0.25 * s2_bits_cur; }
                let byte_span = byte_t.saturating_sub(last_fire_byte);

                let (want_fire, p_m) = match self.mode {
                    CascadeMode::Pi2Stage { .. } => {
                        let s_val = if m == 0 { self.tau_pi2 } else { surp2_cpu[s1_slot] };
                        accum2 += s_val;
                        let p = 1.0 / (1.0 + (-(accum2 - self.tau_pi2) / LIF_KAPPA).exp());
                        let fire = (m == 0) || (accum2 >= self.tau_pi2) || (run_m >= 12);
                        (fire, p)
                    }
                    CascadeMode::Auto2StageIso { h2_bits, .. } => {
                        let sb = if m == 0 { h2_bits } else { s2_bits_cur };
                        accum2 += sb;
                        let p = 1.0 / (1.0 + (-(accum2 - h2_bits) / 1.0).exp());
                        let fire = (m == 0) || (accum2 >= h2_bits) || (run_m >= MAX_M1_PER_S2);
                        (fire, p)
                    }
                    CascadeMode::Auto2StageToll { h2_bits, .. } => {
                        if m == 0 {
                            (true, 1.0)
                        } else {
                            let p4 = &r2_proj4.unwrap()[s1_slot * 4..s1_slot * 4 + 4];
                            let (_, _, u_m) = self.mlp2.eval(p4, s2_bits_cur, s2_ema4, (byte_span as f32) * 0.03125);
                            accum2 += u_m * s2_bits_cur;
                            let p = 1.0 / (1.0 + (-(accum2 - h2_bits) / 0.8).exp());
                            let fire = (accum2 >= h2_bits) || (run_m >= MAX_M1_PER_S2);
                            (fire, p)
                        }
                    }
                    CascadeMode::Auto1StageIso { .. } | CascadeMode::Auto1StageToll { .. } => unreachable!(),
                };

                if want_fire {
                    uncapped_fires2 += 1;
                    fired_s1_mask[s1_slot] = true;
                    fired_byte_mask[byte_base + byte_t] = true;
                    evs2.push(FireEv2 {
                        m, byte_t,
                        p: if evs2.is_empty() { 1.0 } else { p_m.clamp(0.05, 0.995) },
                        start_m,
                    });
                    start_m = m;
                    last_fire_byte = byte_t;
                    accum2 = 0.0;
                    run_m = 0;
                }
            }
            batch_ev2.push(evs2);
        }

        let m2_step = match self.mode {
            CascadeMode::Pi2Stage { target2_b, .. } => {
                let raw = ((seq_len as f32) / target2_b).ceil() as usize;
                (((raw + 63) / 64) * 64).clamp(64, m1_step)
            }
            _ => {
                let max_f2 = batch_ev2.iter().map(|e| e.len()).max().unwrap_or(1);
                (((max_f2 + 63) / 64) * 64).clamp(64, m1_step)
            }
        };

        let total_m2 = batch * m2_step;
        let mut sel_idx = vec![0i32; total_m2];
        let mut p_sel = vec![0.0f32; total_m2];
        // Padding Stage-1 slots map to sentinel `total_m2` (zero row in `c2_bar_pad`)!
        let mut s2_of_s1 = vec![total_m2 as i32; total_m1];
        let mut pos_in_s2 = vec![0usize; total_m1];
        let mut pool_dst = vec![total_m2 as i32; total_m1];
        let mut seq_offs = Vec::with_capacity(batch + 1);

        for bi in 0..batch {
            let s1_base = bi * m1_step;
            let s2_base = bi * m2_step;
            let n_act1 = r1.n_active[bi];
            seq_offs.push(s2_base as i32);
            let evs2 = &batch_ev2[bi];
            let n_act2 = evs2.len().min(m2_step);

            for k in 0..n_act2 {
                let ev = &evs2[k];
                let slot2 = s2_base + k;
                let slot1 = s1_base + ev.m;
                sel_idx[slot2] = slot1 as i32;
                p_sel[slot2] = ev.p;
                if k > 0 {
                    for m_prev in (s1_base + ev.start_m)..slot1 {
                        pool_dst[m_prev] = slot2 as i32;
                    }
                }
                let next_m = if k + 1 < n_act2 { evs2[k + 1].m } else { n_act1 };
                for mm in ev.m..next_m {
                    s2_of_s1[s1_base + mm] = slot2 as i32;
                    pos_in_s2[s1_base + mm] = (mm - ev.m).min(MAX_M1_PER_S2 - 1);
                }
            }
            let last_act_s1 = (s1_base + n_act1.saturating_sub(1)) as i32;
            for pad2 in n_act2..m2_step {
                sel_idx[s2_base + pad2] = last_act_s1;
                p_sel[s2_base + pad2] = 0.0;
            }
        }
        seq_offs.push(total_m2 as i32);
        let uncapped_byte_rate = (uncapped_fires2 as f32) / (rows.max(1) as f32);

        Stage2Route {
            m2_step, sel_idx, p_sel, s2_of_s1, pos_in_s2, pool_dst, seq_offs,
            fired_s1_mask, fired_byte_mask, uncapped_byte_rate,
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
        let surp1_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, batch, seq_len);

        let r1_proj4 = if self.mode.toll1().is_some() {
            Some(backend::linear(&h_aux, &self.w_route1, rows, dl, 4).to_vec())
        } else {
            None
        };

        let route1 = self.run_router1(tokens, &surp1_cpu, r1_proj4.as_deref(), batch, seq_len);
        let m1_step = route1.m1_step;
        let total_m1 = batch * m1_step;
        self.last_m1_step = m1_step;
        self.last_c1_bytes = 1.0 / route1.uncapped_rate.max(1e-3);

        if let CascadeMode::Pi2Stage { target1_b, .. } = self.mode {
            let cap_rate = 0.95f32 * (m1_step as f32) / (seq_len.max(1) as f32);
            let tgt_rate = (1.0f32 / target1_b).min(cap_rate);
            let err = route1.uncapped_rate - tgt_rate;
            self.tau_pi1 = (self.tau_pi1 * (1.0 + 0.15 * err) + 0.8 * err).clamp(1.0, 192.0);
        }

        // Stage-1 Entry Pool (`T -> M1`)
        let c1_bnd = backend::gather_rows(&x_enc, &route1.sel_idx, dl);
        let mut c1_pool_sum = Buf::zeros((total_m1 + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route1.pool_dst, &mut c1_pool_sum, dl);
        let c1_pool_norm = backend::rmsnorm(&c1_pool_sum, &self.pool_norm, total_m1, dl, 1e-6);
        let c1_byte = backend::vec_scale_add_fwd(&c1_bnd, &c1_pool_norm, &self.pool_scale, total_m1, dl);
        let c1_up = backend::linear(&c1_byte, &self.w_up, total_m1, dl, dt);

        let s0 = backend::gather_rows(&self.span_tables[0], &route1.span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route1.span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_m1, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, total_m1, 2 * self.span_hd, dt);
        let c1_in = backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &self.span_gate, total_m1, dt);

        // Trunk L0 (`FC` at `M1`)
        let (c_after_0, tape_l0, v0) = Self::fwd_trunk(&self.trunk_blocks[0], &c1_in, batch, m1_step, None);

        struct TwoStageTape {
            route2: Stage2Route,
            h_s2: Buf,
            s1_span_tgt: Vec<usize>,
            r2_proj4: Option<Vec<f32>>,
            c2_pool_sum: Buf,
            c2_pool_norm: Buf,
            tape_l1: TrunkTape,
            tape_l2: TrunkTape,
            c2_out: Buf,
            p2_buf: Buf,
            c2_bar: Buf,
            c2_full: Buf,
        }

        let mut tapes_1stage: Option<(TrunkTape, TrunkTape)> = None;
        let mut tape_2stage: Option<TwoStageTape> = None;

        let c1_out = if !self.mode.is_two_stage() {
            self.last_m2_step = m1_step;
            self.last_c2_bytes = self.last_c1_bytes;
            let (c_l1, t1, _) = Self::fwd_trunk(&self.trunk_blocks[1], &c_after_0, batch, m1_step, None);
            let (c_l2, t2, _) = Self::fwd_trunk(&self.trunk_blocks[2], &c_l1, batch, m1_step, Some(&v0));
            tapes_1stage = Some((t1, t2));
            c_l2
        } else {
            let h_s2 = backend::rmsnorm(&c_after_0, &self.s2_norm, total_m1, dt, 1e-6);
            let s2_logits = backend::linear(&h_s2, &self.w_aux2, total_m1, dt, 256);
            let s1_span_tok: Vec<usize> = route1.span_h0.iter().map(|&h| (h & 255) as usize).collect();
            let surp2_cpu = backend::byte_surprisal_causal(&s2_logits, &s1_span_tok, batch, m1_step);

            let mut s1_span_tgt = vec![0usize; total_m1];
            for bi in 0..batch {
                let base = bi * m1_step;
                let n_act = route1.n_active[bi];
                for m in 0..m1_step {
                    s1_span_tgt[base + m] = if m + 1 < n_act {
                        s1_span_tok[base + m + 1]
                    } else {
                        s1_span_tok[base + n_act.saturating_sub(1)]
                    };
                }
            }

            let r2_proj4 = if self.mode.toll2().is_some() {
                Some(backend::linear(&h_s2, &self.w_route2, total_m1, dt, 4).to_vec())
            } else {
                None
            };

            let route2 = self.run_router2(&route1, &surp2_cpu, r2_proj4.as_deref(), batch, seq_len);
            let m2_step = route2.m2_step;
            let total_m2 = batch * m2_step;
            self.last_m2_step = m2_step;
            self.last_c2_bytes = 1.0 / route2.uncapped_byte_rate.max(1e-4);

            if let CascadeMode::Pi2Stage { target2_b, .. } = self.mode {
                let cap_rate2 = 0.95f32 * (m2_step as f32) / (seq_len.max(1) as f32);
                let tgt_rate2 = (1.0f32 / target2_b).min(cap_rate2);
                let err2 = route2.uncapped_byte_rate - tgt_rate2;
                self.tau_pi2 = (self.tau_pi2 * (1.0 + 0.15 * err2) + 0.8 * err2).clamp(1.0, 192.0);
            }

            // Stage-2 Pool (`M1 -> M2`)
            let c2_bnd = backend::gather_rows(&c_after_0, &route2.sel_idx, dt);
            let mut c2_pool_sum = Buf::zeros((total_m2 + 1) * dt);
            backend::scatter_add_rows(&c_after_0, &route2.pool_dst, &mut c2_pool_sum, dt);
            let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &self.pool_norm2, total_m2, dt, 1e-6);
            let c2_in = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, &self.pool_scale2, total_m2, dt);

            // Deep Trunk L1 (`DTPR-H`) + L2 (`FC`) at `M2`!
            let (c2_l1, tape_l1, _) = Self::fwd_trunk(&self.trunk_blocks[1], &c2_in, batch, m2_step, None);
            let (c2_out, tape_l2, _) = Self::fwd_trunk(&self.trunk_blocks[2], &c2_l1, batch, m2_step, None);

            let p2_buf = Buf::from_slice(&route2.p_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2_out, &p2_buf, &route2.seq_offs, batch, dt);

            // Padded gather (`total_m2` sentinel row = zeros for inactive Stage-1 slots)
            let mut c2_bar_pad = Buf::zeros((total_m2 + 1) * dt);
            c2_bar_pad.copy_range_from(0, &c2_bar, 0, total_m2 * dt);
            let c2_full = backend::gather_rows(&c2_bar_pad, &route2.s2_of_s1, dt);

            let c1_merged0 = backend::vec_scale_add_fwd(&c_after_0, &c2_full, &self.coarse_scale2, total_m1, dt);
            let s2_pos = backend::embed_lookup(&self.s2_pos_emb, &route2.pos_in_s2, dt);
            let c1_merged = backend::axpy(&c1_merged0, &s2_pos, 1.0);

            tape_2stage = Some(TwoStageTape {
                route2, h_s2, s1_span_tgt, r2_proj4,
                c2_pool_sum, c2_pool_norm, tape_l1, tape_l2,
                c2_out, p2_buf, c2_bar, c2_full,
            });
            c1_merged
        };

        // Stage-1 Exit -> Byte Decoder (`M1 -> T`)
        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, batch, dt);
        let c1_bar_dl = backend::linear(&c1_bar, &self.w_down, total_m1, dt, dl);
        let c1_full = backend::gather_rows(&c1_bar_dl, &route1.chunk_of_tok, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (x_dec, dec_tape) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, batch, seq_len);
        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, rows, 4 * self.engram_hd, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, rows, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, rows, dl, 1e-6);

        // Online Profit-vs-Toll Supervision for Stage-1 and Stage-2 Toll Routers
        self.last_did_route1_sup = false;
        self.last_did_route2_sup = false;
        let do_route_sup = seq_len <= 512 || self.step < 240 || (self.step % 4 == 0);
        let mut d_h_s2_from_route2: Option<Buf> = None;

        if do_route_sup && (self.mode.toll1().is_some() || self.mode.toll2().is_some()) {
            let final_logits = backend::linear(&h_f, &self.lm_head, rows, dl, 256);
            let surp_final = backend::byte_surprisal_causal(&final_logits, tokens, batch, seq_len);
            let warm = (self.toll_warmup_frac / 0.15).clamp(0.0, 1.0);

            if let Some(l1_bits) = self.mode.toll1() {
                self.last_did_route1_sup = true;
                let eff_l1 = 0.05 * (1.0 - warm) + l1_bits * warm;
                let p4_vec = r1_proj4.as_ref().unwrap();
                let mut d_p4 = vec![0.0f32; rows * 4];
                let (mut gw1, mut gb1, mut gw2, mut gb2) = ([0.0f32; 16 * 7], [0.0f32; 16], [0.0f32; 16], 0.0f32);
                let mut cnt = 0.0f32;

                for bi in 0..batch {
                    let base = bi * seq_len;
                    let mut s_ema4 = 3.0f32;
                    let mut run_l = 0usize;
                    for t in 1..(seq_len - 1) {
                        let row = base + t;
                        if route1.fired_mask[row] { run_l = 1; } else { run_l += 1; }
                        let s_bits = surp1_cpu[row] / LN2_F32;
                        s_ema4 = 0.75 * s_ema4 + 0.25 * s_bits;

                        let gain1 = ((surp1_cpu[row + 1] - surp_final[row + 1]) / LN2_F32).max(-1.0);
                        let gain2 = if t + 2 < seq_len {
                            ((surp1_cpu[row + 2] - surp_final[row + 2]) / LN2_F32).max(0.0)
                        } else { 0.0 };
                        let g_bits = gain1 + 0.5 * gain2;
                        let target_u = (1.0 / (1.0 + (-(g_bits - eff_l1) / 0.14).exp())).clamp(0.02, 0.99);

                        let p4 = &p4_vec[row * 4..row * 4 + 4];
                        let (feat, h, u_t) = self.mlp1.eval(p4, s_bits, s_ema4, (run_l as f32) * 0.0625);
                        let dlogit = u_t - target_u;
                        gb2 += dlogit;
                        for j in 0..16 {
                            gw2[j] += dlogit * h[j];
                            let dz = dlogit * self.mlp1.w2[j] * (1.0 - h[j] * h[j]);
                            gb1[j] += dz;
                            let wbase = j * 7;
                            for k in 0..7 { gw1[wbase + k] += dz * feat[k]; }
                            for k in 0..4 { d_p4[row * 4 + k] += dz * self.mlp1.w1[wbase + k]; }
                        }
                        cnt += 1.0;
                    }
                }
                let inv_n = 1.0 / cnt.max(1.0);
                for v in &mut d_p4 { *v *= inv_n; }
                let d_p4_buf = Buf::from_slice(&d_p4);
                let _ = backend::linear_backward(&d_p4_buf, &h_aux, &self.w_route1, &mut self.g_w_route1, rows, dl, 4);
                self.mlp1.adam_step(&gw1, &gb1, &gw2, gb2, inv_n, self.step);
            }

            if let (Some(l2_bits), Some(ref ts2)) = (self.mode.toll2(), &tape_2stage) {
                self.last_did_route2_sup = true;
                let eff_l2 = 0.04 * (1.0 - warm) + l2_bits * warm;
                // Stage-1-only next-byte probe at morpheme boundary bytes `t_m`
                let b1_logits = backend::linear(&ts2.h_s2, &self.w_aux_b1, total_m1, dt, 256);
                let b1_vec = b1_logits.to_vec();
                let s1_span_tok: Vec<usize> = route1.span_h0.iter().map(|&h| (h & 255) as usize).collect();
                let s2_logits_tmp = backend::linear(&ts2.h_s2, &self.w_aux2, total_m1, dt, 256);
                let surp2_tmp = backend::byte_surprisal_causal(&s2_logits_tmp, &s1_span_tok, batch, m1_step);

                let p4_2 = ts2.r2_proj4.as_ref().unwrap();
                let mut d_p4_2 = vec![0.0f32; total_m1 * 4];
                let (mut gw1, mut gb1, mut gw2, mut gb2) = ([0.0f32; 16 * 7], [0.0f32; 16], [0.0f32; 16], 0.0f32);
                let mut cnt2 = 0.0f32;

                for bi in 0..batch {
                    let s1_base = bi * m1_step;
                    let byte_base = bi * seq_len;
                    let n_act1 = route1.n_active[bi];
                    let ftimes = &route1.fire_times[bi];
                    let mut s2_ema4 = 4.0f32;
                    let mut last_fb = 0usize;

                    for m in 1..n_act1 {
                        let slot = s1_base + m;
                        let bt = ftimes[m];
                        if ts2.route2.fired_s1_mask[slot] { last_fb = bt; }
                        let bspan = bt.saturating_sub(last_fb);
                        let s2_b = surp2_tmp[slot] / LN2_F32;
                        s2_ema4 = 0.75 * s2_ema4 + 0.25 * s2_b;

                        if bt + 1 < seq_len {
                            // Exact NLL of `tokens[bt + 1]` under Stage-1-only `b1_logits[slot]` vs full `surp_final[bt + 1]`!
                            let tgt_b = tokens[byte_base + bt + 1];
                            let row_lg = &b1_vec[slot * 256..(slot + 1) * 256];
                            let mut mx = f32::NEG_INFINITY;
                            for &v in row_lg { if v > mx { mx = v; } }
                            let mut se = 0.0f32;
                            for &v in row_lg { se += (v - mx).exp(); }
                            let nll_s1 = (mx + se.ln()) - row_lg[tgt_b];
                            let g2_bits = ((nll_s1 - surp_final[byte_base + bt + 1]) / LN2_F32).clamp(-1.0, 6.0);
                            let target_u2 = (1.0 / (1.0 + (-(g2_bits - eff_l2) / 0.14).exp())).clamp(0.02, 0.99);

                            let p4 = &p4_2[slot * 4..slot * 4 + 4];
                            let (feat, h, u2) = self.mlp2.eval(p4, s2_b, s2_ema4, (bspan as f32) * 0.03125);
                            let dlogit = u2 - target_u2;
                            gb2 += dlogit;
                            for j in 0..16 {
                                gw2[j] += dlogit * h[j];
                                let dz = dlogit * self.mlp2.w2[j] * (1.0 - h[j] * h[j]);
                                gb1[j] += dz;
                                let wbase = j * 7;
                                for k in 0..7 { gw1[wbase + k] += dz * feat[k]; }
                                for k in 0..4 { d_p4_2[slot * 4 + k] += dz * self.mlp2.w1[wbase + k]; }
                            }
                            cnt2 += 1.0;
                        }
                    }
                }
                let inv_n2 = 1.0 / cnt2.max(1.0);
                for v in &mut d_p4_2 { *v *= inv_n2; }
                let d_p4_2_buf = Buf::from_slice(&d_p4_2);
                let dh_r2 = backend::linear_backward(&d_p4_2_buf, &ts2.h_s2, &self.w_route2, &mut self.g_w_route2, total_m1, dt, 4);
                d_h_s2_from_route2 = Some(dh_r2);
                self.mlp2.adam_step(&gw1, &gb1, &gw2, gb2, inv_n2, self.step);
            }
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

        backend::embed_backward(&dx_dec_in, &route1.chunk_pos, &mut self.g_chunk_pos_emb, dl);
        let dc1_full = backend::vec_scale_bwd(&c1_full, &self.coarse_scale, &dx_dec_in, &mut self.g_coarse_scale, rows, dl);
        let mut dc1_bar_dl = Buf::zeros(total_m1 * dl);
        backend::scatter_add_rows(&dc1_full, &route1.chunk_of_tok, &mut dc1_bar_dl, dl);
        let dc1_bar = backend::linear_backward(&dc1_bar_dl, &c1_bar, &self.w_down, &mut self.g_w_down, total_m1, dt, dl);
        let (dc1_out, _) = backend::hnet_ema_bwd(&c1_out, &c1_bar, &p1_buf, &route1.seq_offs, &dc1_bar, batch, total_m1, dt);

        let dc1_in = if let Some((t1, t2)) = tapes_1stage {
            let mut dv0_acc = Buf::zeros(total_m1 * dt);
            let dc_l1 = Self::bwd_trunk(&self.trunk_blocks[2], &t2, &dc1_out, &mut self.g_trunk[2], Some(&v0), Some(&mut dv0_acc), None);
            let dc_after_0 = Self::bwd_trunk(&self.trunk_blocks[1], &t1, &dc_l1, &mut self.g_trunk[1], None, None, None);
            Self::bwd_trunk(&self.trunk_blocks[0], &tape_l0, &dc_after_0, &mut self.g_trunk[0], None, None, Some(&dv0_acc))
        } else {
            let ts2 = tape_2stage.unwrap();
            let total_m2 = batch * ts2.route2.m2_step;

            backend::embed_backward(&dc1_out, &ts2.route2.pos_in_s2, &mut self.g_s2_pos_emb, dt);
            let dc2_full = backend::vec_scale_bwd(&ts2.c2_full, &self.coarse_scale2, &dc1_out, &mut self.g_coarse_scale2, total_m1, dt);
            let mut dc_after_0 = clone_buf(&dc1_out);

            let mut dc2_bar_pad = Buf::zeros((total_m2 + 1) * dt);
            backend::scatter_add_rows(&dc2_full, &ts2.route2.s2_of_s1, &mut dc2_bar_pad, dt);
            let mut dc2_bar = Buf::uninit(total_m2 * dt);
            dc2_bar.copy_range_from(0, &dc2_bar_pad, 0, total_m2 * dt);

            let (dc2_out, _) = backend::hnet_ema_bwd(
                &ts2.c2_out, &ts2.c2_bar, &ts2.p2_buf, &ts2.route2.seq_offs, &dc2_bar, batch, total_m2, dt,
            );
            let dc2_l1 = Self::bwd_trunk(&self.trunk_blocks[2], &ts2.tape_l2, &dc2_out, &mut self.g_trunk[2], None, None, None);
            let dc2_in = Self::bwd_trunk(&self.trunk_blocks[1], &ts2.tape_l1, &dc2_l1, &mut self.g_trunk[1], None, None, None);

            let dc2_pool_norm = backend::vec_scale_bwd(&ts2.c2_pool_norm, &self.pool_scale2, &dc2_in, &mut self.g_pool_scale2, total_m2, dt);
            let dc2_pool_sum = backend::rmsnorm_backward(&ts2.c2_pool_sum, &self.pool_norm2, &dc2_pool_norm, &mut self.g_pool_norm2, total_m2, dt, 1e-6);
            let mut dc2_pool_pad = Buf::zeros((total_m2 + 1) * dt);
            dc2_pool_pad.copy_range_from(0, &dc2_pool_sum, 0, total_m2 * dt);
            let dc_pool2 = backend::gather_rows(&dc2_pool_pad, &ts2.route2.pool_dst, dt);
            dc_after_0 = backend::axpy(&dc_after_0, &dc_pool2, 1.0);
            backend::scatter_add_rows(&dc2_in, &ts2.route2.sel_idx, &mut dc_after_0, dt);

            // Auxiliary next-morpheme CE backward (+ optional Stage-1-only next-byte probe CE backward)
            let (_, mut dh_s2) = backend::lm_head_cross_entropy_backward_accum(
                &ts2.h_s2, &self.w_aux2, &ts2.s1_span_tgt, &mut self.g_w_aux2, total_m1, dt, 256, loss_scale * AUX_LOSS_WEIGHT,
            );
            if self.mode.toll2().is_some() {
                let s1_tgt_b: Vec<usize> = route1.sel_idx.iter().map(|&idx| targets[idx as usize]).collect();
                let (_, dh_b1) = backend::lm_head_cross_entropy_backward_accum(
                    &ts2.h_s2, &self.w_aux_b1, &s1_tgt_b, &mut self.g_w_aux_b1, total_m1, dt, 256, loss_scale * 0.02,
                );
                dh_s2 = backend::axpy(&dh_s2, &dh_b1, 1.0);
            }
            if let Some(ref dhr2) = d_h_s2_from_route2 {
                dh_s2 = backend::axpy(&dh_s2, dhr2, 0.05);
            }
            let dc_aux2 = backend::rmsnorm_backward(&c_after_0, &self.s2_norm, &dh_s2, &mut self.g_s2_norm, total_m1, dt, 1e-6);
            dc_after_0 = backend::axpy(&dc_after_0, &dc_aux2, 1.0);

            Self::bwd_trunk(&self.trunk_blocks[0], &tape_l0, &dc_after_0, &mut self.g_trunk[0], None, None, None)
        };

        let (dc1_up_ctx, ds_proj) = backend::ctx_gate_bwd(&c1_up, &s_proj, &self.span_gate, &dc1_in, &mut self.g_span_gate, total_m1, dt);
        let ds_raw = backend::linear_backward(&ds_proj, &s_raw, &self.w_span_proj, &mut self.g_w_span_proj, total_m1, 2 * self.span_hd, dt);
        let (ds0, ds1) = backend::split_halves(&ds_raw, total_m1, self.span_hd);
        backend::scatter_add_rows(&ds0, &route1.span_h0, &mut self.g_span_tables[0], self.span_hd);
        backend::scatter_add_rows(&ds1, &route1.span_h1, &mut self.g_span_tables[1], self.span_hd);
        let dc1_up = backend::axpy(&dc1_in, &dc1_up_ctx, 1.0);

        let dc1_byte = backend::linear_backward(&dc1_up, &c1_byte, &self.w_up, &mut self.g_w_up, total_m1, dl, dt);
        let dc1_pool_norm = backend::vec_scale_bwd(&c1_pool_norm, &self.pool_scale, &dc1_byte, &mut self.g_pool_scale, total_m1, dl);
        let dc1_pool_sum = backend::rmsnorm_backward(&c1_pool_sum, &self.pool_norm, &dc1_pool_norm, &mut self.g_pool_norm, total_m1, dl, 1e-6);
        let mut dc1_pool_pad = Buf::zeros((total_m1 + 1) * dl);
        dc1_pool_pad.copy_range_from(0, &dc1_pool_sum, 0, total_m1 * dl);
        let dx_pool = backend::gather_rows(&dc1_pool_pad, &route1.pool_dst, dl);
        let mut dx_enc = backend::axpy(&dx_dec_in, &dx_pool, 1.0);
        backend::scatter_add_rows(&dc1_byte, &route1.sel_idx, &mut dx_enc, dl);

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

        let mut all_g: Vec<&Buf> = Vec::with_capacity(112);
        all_g.push(&self.g_emb);
        for g in &self.g_engram_tables { all_g.push(g); }
        for g in &self.g_span_tables { all_g.push(g); }
        all_g.extend([&self.g_enc.norm1, &self.g_enc.canon_w, &self.g_enc.norm2, &self.g_enc.engram_proj, &self.g_enc.engram_gate]);
        all_g.extend([
            &self.g_aux_norm, &self.g_w_aux, &self.g_w_span_proj, &self.g_span_gate,
            &self.g_pool_norm, &self.g_pool_scale, &self.g_w_up, &self.g_w_down,
            &self.g_coarse_scale, &self.g_chunk_pos_emb,
        ]);
        if self.mode.is_two_stage() {
            all_g.extend([
                &self.g_s2_norm, &self.g_w_aux2, &self.g_pool_norm2,
                &self.g_pool_scale2, &self.g_coarse_scale2, &self.g_s2_pos_emb,
            ]);
            if self.mode.toll2().is_some() { all_g.push(&self.g_w_aux_b1); }
        }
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
        if self.dec_block.swa_window > 0 {
            all_g.extend([
                &self.g_dec.qkv_w, &self.g_dec.q_norm, &self.g_dec.k_norm,
                &self.g_dec.ks_w, &self.g_dec.gate_w, &self.g_dec.out_proj_w,
            ]);
        }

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
        if self.last_did_route1_sup {
            self.o_w_route1.step(&mut self.w_route1, &self.g_w_route1, lr * 5.0, 0.01, s, 1.0);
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
        if self.mode.is_two_stage() {
            self.o_s2_norm.step(&mut self.s2_norm, &self.g_s2_norm, lr, 0.0, s, eff);
            self.o_w_aux2.step(&mut self.w_aux2, &self.g_w_aux2, lr * 2.0, wd, s, eff);
            if self.mode.toll2().is_some() {
                self.o_w_aux_b1.step(&mut self.w_aux_b1, &self.g_w_aux_b1, lr * 2.0, wd, s, eff);
            }
            if self.last_did_route2_sup {
                self.o_w_route2.step(&mut self.w_route2, &self.g_w_route2, lr * 5.0, 0.01, s, 1.0);
            }
            self.o_pool_norm2.step(&mut self.pool_norm2, &self.g_pool_norm2, lr, 0.0, s, eff);
            self.o_pool_scale2.step(&mut self.pool_scale2, &self.g_pool_scale2, lr, 0.0, s, eff);
            self.o_coarse_scale2.step(&mut self.coarse_scale2, &self.g_coarse_scale2, lr, 0.0, s, eff);
            self.o_s2_pos_emb.step(&mut self.s2_pos_emb, &self.g_s2_pos_emb, lr * 2.0, 0.0, s, eff);
        }
        self.o_coarse_scale.step(&mut self.coarse_scale, &self.g_coarse_scale, lr, 0.0, s, eff);
        self.o_chunk_pos_emb.step(&mut self.chunk_pos_emb, &self.g_chunk_pos_emb, lr * 2.0, 0.0, s, eff);
        self.o_dec.step(&mut self.dec_block, &self.g_dec, lr, wd, s, eff, use_batched_nm);

        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);

            // L0 and L2 share FC qkv_w / out_proj_w shapes; L1 has DTPR shapes
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if b.dtpr_mode == 0 && o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr()); gp.push(g.qkv_w.as_ptr());
                    mp.push(o.qkv_w.m.as_mut_ptr()); vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if b.dtpr_mode == 0 && o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr()); gp.push(g.out_proj_w.as_ptr());
                    mp.push(o.out_proj_w.m.as_mut_ptr()); vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            // Step DTPR L1 qkv_w and out_proj_w individually!
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if b.dtpr_mode > 0 {
                    o.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
                    o.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
                }
            }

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

    pub fn eval_logits_and_routes(&self, tokens: &[usize]) -> (Buf, Stage1Route, Option<Stage2Route>) {
        let l = tokens.len();
        let dl = self.d_local;
        let dt = self.d_trunk;

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, 1, l, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, l, self.engram_hd);
        let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, 1, l);

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, l, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, l, dl, 256);
        let surp1_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, 1, l);
        let r1_proj4 = if self.mode.toll1().is_some() {
            Some(backend::linear(&h_aux, &self.w_route1, l, dl, 4).to_vec())
        } else {
            None
        };
        let route1 = self.run_router1(tokens, &surp1_cpu, r1_proj4.as_deref(), 1, l);
        let m1_step = route1.m1_step;

        let c1_bnd = backend::gather_rows(&x_enc, &route1.sel_idx, dl);
        let mut c1_pool_sum = Buf::zeros((m1_step + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route1.pool_dst, &mut c1_pool_sum, dl);
        let c1_pool_norm = backend::rmsnorm(&c1_pool_sum, &self.pool_norm, m1_step, dl, 1e-6);
        let c1_byte = backend::vec_scale_add_fwd(&c1_bnd, &c1_pool_norm, &self.pool_scale, m1_step, dl);
        let c1_up = backend::linear(&c1_byte, &self.w_up, m1_step, dl, dt);

        let s0 = backend::gather_rows(&self.span_tables[0], &route1.span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route1.span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, m1_step, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, m1_step, 2 * self.span_hd, dt);
        let c1_in = backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &self.span_gate, m1_step, dt);

        let (c_after_0, _, v0) = Self::fwd_trunk(&self.trunk_blocks[0], &c1_in, 1, m1_step, None);

        let (c1_out, route2_opt) = if !self.mode.is_two_stage() {
            let (c_l1, _, _) = Self::fwd_trunk(&self.trunk_blocks[1], &c_after_0, 1, m1_step, None);
            let (c_l2, _, _) = Self::fwd_trunk(&self.trunk_blocks[2], &c_l1, 1, m1_step, Some(&v0));
            (c_l2, None)
        } else {
            let h_s2 = backend::rmsnorm(&c_after_0, &self.s2_norm, m1_step, dt, 1e-6);
            let s2_logits = backend::linear(&h_s2, &self.w_aux2, m1_step, dt, 256);
            let s1_span_tok: Vec<usize> = route1.span_h0.iter().map(|&h| (h & 255) as usize).collect();
            let surp2_cpu = backend::byte_surprisal_causal(&s2_logits, &s1_span_tok, 1, m1_step);
            let r2_proj4 = if self.mode.toll2().is_some() {
                Some(backend::linear(&h_s2, &self.w_route2, m1_step, dt, 4).to_vec())
            } else {
                None
            };
            let route2 = self.run_router2(&route1, &surp2_cpu, r2_proj4.as_deref(), 1, l);
            let m2_step = route2.m2_step;

            let c2_bnd = backend::gather_rows(&c_after_0, &route2.sel_idx, dt);
            let mut c2_pool_sum = Buf::zeros((m2_step + 1) * dt);
            backend::scatter_add_rows(&c_after_0, &route2.pool_dst, &mut c2_pool_sum, dt);
            let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &self.pool_norm2, m2_step, dt, 1e-6);
            let c2_in = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, &self.pool_scale2, m2_step, dt);

            let (c2_l1, _, _) = Self::fwd_trunk(&self.trunk_blocks[1], &c2_in, 1, m2_step, None);
            let (c2_out, _, _) = Self::fwd_trunk(&self.trunk_blocks[2], &c2_l1, 1, m2_step, None);

            let p2_buf = Buf::from_slice(&route2.p_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2_out, &p2_buf, &route2.seq_offs, 1, dt);
            let mut c2_bar_pad = Buf::zeros((m2_step + 1) * dt);
            c2_bar_pad.copy_range_from(0, &c2_bar, 0, m2_step * dt);
            let c2_full = backend::gather_rows(&c2_bar_pad, &route2.s2_of_s1, dt);

            let c1_merged0 = backend::vec_scale_add_fwd(&c_after_0, &c2_full, &self.coarse_scale2, m1_step, dt);
            let s2_pos = backend::embed_lookup(&self.s2_pos_emb, &route2.pos_in_s2, dt);
            (backend::axpy(&c1_merged0, &s2_pos, 1.0), Some(route2))
        };

        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, 1, dt);
        let c1_bar_dl = backend::linear(&c1_bar, &self.w_down, m1_step, dt, dl);
        let c1_full = backend::gather_rows(&c1_bar_dl, &route1.chunk_of_tok, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, l, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (x_dec, _) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, 1, l);
        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, l, 4 * self.engram_hd, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, l, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, l, dl, 1e-6);
        (backend::linear(&h_f, &self.lm_head, l, dl, 256), route1, route2_opt)
    }
}

/// Format UTF-8 with exact causal 2-level boundaries (firing at byte `t` closes the chunk after `t`, before `t+1`):
///   `‖` = Stage-2 Phrase/Clause boundary (between completed characters),
///   `|` = Stage-1 Morpheme/Word boundary (between completed characters),
///   `¦` / `‡` = True mid-UTF8-character byte fracture (`!text.is_char_boundary(t + 1)`).
fn format_2stage_utf8(text: &str, fired1: &[bool], fired2: Option<&[bool]>) -> (String, usize) {
    let mut out = String::with_capacity(text.len() * 2);
    let mut mid_utf8_cuts = 0usize;
    if !fired1.is_empty() && fired1[0] {
        let f2_0 = fired2.map(|m| !m.is_empty() && m[0]).unwrap_or(false);
        out.push(if f2_0 { '‖' } else { '|' });
    }
    for (off, ch) in text.char_indices() {
        let ulen = ch.len_utf8();
        // Any fire at `idx > 0` strictly BEFORE the character's final byte `off + ulen - 1` is a true mid-UTF8 fracture!
        for inner in 0..ulen.saturating_sub(1) {
            let idx = off + inner;
            if idx > 0 && idx < fired1.len() && fired1[idx] {
                mid_utf8_cuts += 1;
                let inner_f2 = fired2.map(|m| idx < m.len() && m[idx]).unwrap_or(false);
                out.push(if inner_f2 { '‡' } else { '¦' });
            }
        }
        if ch == '\n' {
            out.push('⏎');
        } else {
            out.push(ch);
        }
        let end_idx = off + ulen - 1;
        if end_idx > 0 && end_idx < fired1.len() && fired1[end_idx] {
            let end_f2 = fired2.map(|m| end_idx < m.len() && m[end_idx]).unwrap_or(false);
            out.push(if end_f2 { '‖' } else { '|' });
        }
    }
    (out, mid_utf8_cuts)
}

pub fn verify_2stage_causality_and_gradients() {
    println!("==========================================================================================");
    println!("  2-Stage Double-Elastic-M + UTF8-DFA Verification (Causality + Zero-Fracture + FD Grad)");
    println!("==========================================================================================");

    let l = 256usize;
    let bytes_a: Vec<usize> = (0..=l).map(|i| (i * 53 + 29) % 256).collect();
    let mut bytes_b = bytes_a.clone();
    bytes_b[100] = (bytes_b[100] + 113) % 256;

    for (name, mode, dfa) in [
        ("PI-2Stage(3.0->10.5B)", CascadeMode::Pi2Stage { target1_b: 3.0, target2_b: 10.5 }, false),
        ("Auto-2Stage-Iso+DFA", CascadeMode::Auto2StageIso { h1_bits: 3.5, h2_bits: 9.5 }, true),
        ("Auto-2Stage-Toll+DFA", CascadeMode::Auto2StageToll { h1_bits: 1.65, l1_bits: 0.35, h2_bits: 4.0, l2_bits: 0.25 }, true),
    ] {
        let tr = HNetAuto2Trainer::new(128, 256, 4, 64, mode, 77).with_utf8_dfa(dfa);
        let (la_buf, _, _) = tr.eval_logits_and_routes(&bytes_a[..l]);
        let (lb_buf, _, _) = tr.eval_logits_and_routes(&bytes_b[..l]);
        let la = la_buf.to_vec();
        let lb = lb_buf.to_vec();
        let max_pre: f32 = la[..100 * 256].iter().zip(lb[..100 * 256].iter()).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        let max_post: f32 = la[100 * 256..101 * 256].iter().zip(lb[100 * 256..101 * 256].iter()).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        assert!(max_pre < 1e-5, "{} CAUSALITY LEAK! max_pre={:.3e}", name, max_pre);
        assert!(max_post > 1e-4, "{} sanity fail: max_post={:.3e}", name, max_post);
        println!("  [Causality PASS] {:<28} max_pre = {:.1e}, max_post = {:.3e}", name, max_pre, max_post);
    }

    // Zero-Fracture UTF-8 DFA Proof on Japanese + 4-byte Emoji + Rust Code (even at Step 0 when every char wants to fire!)
    let ja_sample = "日本の歴史において、江戸時代は約260年間続いた🚀！pub fn eval(&self) -> f32 { 0.0 } — 完全に文字境界のみで発火することを検証します。";
    let mut ja_bytes: Vec<usize> = ja_sample.as_bytes().iter().map(|&b| b as usize).collect();
    while ja_bytes.len() < 256 { ja_bytes.push(b' ' as usize); }
    let tr_raw = HNetAuto2Trainer::new(128, 256, 4, 64, CascadeMode::Auto2StageToll { h1_bits: 0.5, l1_bits: 0.35, h2_bits: 2.0, l2_bits: 0.25 }, 77).with_utf8_dfa(false);
    let tr_dfa = HNetAuto2Trainer::new(128, 256, 4, 64, CascadeMode::Auto2StageToll { h1_bits: 0.5, l1_bits: 0.35, h2_bits: 2.0, l2_bits: 0.25 }, 77).with_utf8_dfa(true);
    let (_, r1_raw, r2_raw) = tr_raw.eval_logits_and_routes(&ja_bytes[..256]);
    let (_, r1_dfa, r2_dfa) = tr_dfa.eval_logits_and_routes(&ja_bytes[..256]);
    let slen = ja_sample.len();
    let (_, frac_raw) = format_2stage_utf8(ja_sample, &r1_raw.fired_mask[..slen], r2_raw.as_ref().map(|r| &r.fired_byte_mask[..slen]));
    let (seg_dfa, frac_dfa) = format_2stage_utf8(ja_sample, &r1_dfa.fired_mask[..slen], r2_dfa.as_ref().map(|r| &r.fired_byte_mask[..slen]));
    println!("  [UTF8-DFA Proof] Raw-Byte mid-UTF8 fractures = {} -> With UTF8-DFA fractures = {} (ZERO!)", frac_raw, frac_dfa);
    println!("    Sample @ Step0: {}", seg_dfa);
    assert_eq!(frac_dfa, 0, "UTF8-DFA produced a mid-UTF8 fracture!");

    // Finite-difference check on Stage-2 bridge parameter `coarse_scale2` in exact IEEE FP32 (`set_tf32(false)`)
    backend::set_tf32(false);
    let mut tr_fd = HNetAuto2Trainer::new(128, 128, 2, 0, CascadeMode::Auto2StageIso { h1_bits: 4.0, h2_bits: 8.0 }, 55);
    let x_fd = &bytes_a[..64];
    let y_fd = &bytes_a[1..=64];
    tr_fd.zero_grad();
    let _ = tr_fd.forward_backward_batched_accum(x_fd, y_fd, 1, 64, 1.0);
    let g_vec = tr_fd.g_coarse_scale2.to_vec();
    let orig = tr_fd.coarse_scale2.to_vec();
    let eps = 5e-3f32;
    let eval_total_loss_f64 = |tr: &HNetAuto2Trainer| -> f64 {
        let (lg_buf, _, _) = tr.eval_logits_and_routes(x_fd);
        let lg = lg_buf.to_vec();
        let mut sum = 0.0f64;
        for t in 0..64 {
            let row = &lg[t * 256..(t + 1) * 256];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = mx + row.iter().map(|&v| ((v as f64) - mx).exp()).sum::<f64>().ln();
            sum += lse - (row[y_fd[t]] as f64);
        }
        sum / 64.0
    };
    let mut max_abs_err = 0.0f32;
    for &idx in &[0usize, 7, 31] {
        let mut p_plus = orig.clone(); p_plus[idx] += eps;
        tr_fd.coarse_scale2 = Buf::from_slice(&p_plus);
        let l_plus = eval_total_loss_f64(&tr_fd);
        let mut p_minus = orig.clone(); p_minus[idx] -= eps;
        tr_fd.coarse_scale2 = Buf::from_slice(&p_minus);
        let l_minus = eval_total_loss_f64(&tr_fd);
        let g_fd = ((l_plus - l_minus) / (2.0 * eps as f64)) as f32;
        let abs_err = (g_vec[idx] - g_fd).abs();
        if abs_err > max_abs_err { max_abs_err = abs_err; }
        println!("  [Stage-2 Bridge FD idx={:<2}] analytic={:+.6e}, fd={:+.6e}, abs_err={:.2e}", idx, g_vec[idx], g_fd, abs_err);
        assert!(abs_err < 1e-3, "Stage-2 backward gradient mismatch at {}! abs_err={:.3e}", idx, abs_err);
    }
    tr_fd.coarse_scale2 = Buf::from_slice(&orig);
    backend::set_tf32(true);
    let mut tr_step = HNetAuto2Trainer::new(128, 256, 4, 64, CascadeMode::Auto2StageToll { h1_bits: 2.0, l1_bits: 0.35, h2_bits: 4.8, l2_bits: 0.25 }, 91);
    for _ in 0..3 {
        tr_step.zero_grad();
        let ls = tr_step.forward_backward_batched_accum(&bytes_a[..l], &bytes_a[1..=l], 1, l, 1.0);
        let gn = tr_step.step_opt(6e-4, 0.05, 1.0, 1.0);
        assert!(ls.is_finite() && gn.is_finite(), "Auto2StageToll NaN/Inf in step_opt!");
    }
    println!("  [2-Stage Grad & Optimizer Step PASS] max_abs_err = {:.2e}", max_abs_err);
}

// =============================================================================
// 4-Domain Corpus Builder (`EN` + `JA UTF-8` + `Rust Code` + `Binary Noise`)
// =============================================================================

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

fn load_ja_utf8_split(ja_shard_path: &str, tok: &BpeTokenizer) -> (String, String) {
    let raw = std::fs::read(ja_shard_path).expect("read data/val_ja.bin");
    let n_toks = raw.len() / 2;
    let mut ids = Vec::with_capacity(n_toks);
    for i in 0..n_toks {
        let id = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as usize;
        if id != 0 { ids.push(id); }
    }
    let split = (ids.len() * 80) / 100;
    let ja_train = tok.decode(&ids[..split]);
    let ja_val = tok.decode(&ids[split..]);
    (ja_train, ja_val)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DomainTag { En, Ja, Code }

struct DomainWindow {
    domain: DomainTag,
    text: String,
    raw_bytes: Vec<usize>,
}

fn slice_strided_windows(text: &str, domain: DomainTag, n_wins: usize, win_bytes: usize) -> Vec<DomainWindow> {
    let bytes = text.as_bytes();
    let max_off = bytes.len().saturating_sub(win_bytes + 32);
    let stride = (max_off / n_wins.max(1)).max(1);
    let mut out = Vec::with_capacity(n_wins);
    for w in 0..n_wins {
        let mut s = (w * stride).min(max_off);
        while s < text.len() && !text.is_char_boundary(s) { s += 1; }
        let mut e = (s + win_bytes).min(text.len());
        while e > s && !text.is_char_boundary(e) { e -= 1; }
        if e - s >= 512 {
            let sub = text[s..e].to_string();
            let raw_bytes: Vec<usize> = sub.as_bytes().iter().map(|&b| b as usize).collect();
            out.push(DomainWindow { domain, text: sub, raw_bytes });
        }
    }
    out
}

struct EvalReport {
    bpb_all: f64,
    bpb_en: f64,
    bpb_ja: f64,
    bpb_code: f64,
    c1_en: f32, c2_en: f32,
    c1_ja: f32, c2_ja: f32, ja_mid_utf8: usize,
    c1_code: f32, c2_code: f32,
    c1_bin: f32, c2_bin: f32,
    seg_en: String,
    seg_ja: String,
    seg_code: String,
}

fn eval_mixed_domains(tr: &HNetAuto2Trainer, wins: &[DomainWindow], bin_probe: &[usize]) -> EvalReport {
    let (mut nats_en, mut b_en, mut f1_en, mut f2_en) = (0.0f64, 0usize, 0usize, 0usize);
    let (mut nats_ja, mut b_ja, mut f1_ja, mut f2_ja, mut ja_fractures) = (0.0f64, 0usize, 0usize, 0usize, 0usize);
    let (mut nats_cd, mut b_cd, mut f1_cd, mut f2_cd) = (0.0f64, 0usize, 0usize, 0usize);
    let (mut seg_en, mut seg_ja, mut seg_code) = (String::new(), String::new(), String::new());

    for w in wins {
        let n = ((w.raw_bytes.len() - 1) / 256) * 256;
        if n < 256 { continue; }
        let x = &w.raw_bytes[..n];
        let y = &w.raw_bytes[1..=n];
        let (logits, r1, r2_opt) = tr.eval_logits_and_routes(x);
        let (loss_per_b, _) = backend::cross_entropy(&logits, y, n, 256);
        let nats = (loss_per_b as f64) * (n as f64);
        let c1_fires = r1.fired_mask[..n].iter().filter(|&&f| f).count().max(1);
        let c2_fires = r2_opt.as_ref()
            .map(|r2| r2.fired_byte_mask[..n].iter().filter(|&&f| f).count().max(1))
            .unwrap_or(c1_fires);

        match w.domain {
            DomainTag::En => {
                nats_en += nats; b_en += n + 1; f1_en += c1_fires; f2_en += c2_fires;
                if seg_en.is_empty() {
                    let mut cut = 155.min(w.text.len()).min(n);
                    while cut > 0 && !w.text.is_char_boundary(cut) { cut -= 1; }
                    let (s, _) = format_2stage_utf8(&w.text[..cut], &r1.fired_mask[..cut], r2_opt.as_ref().map(|r| &r.fired_byte_mask[..cut]));
                    seg_en = s;
                }
            }
            DomainTag::Ja => {
                nats_ja += nats; b_ja += n + 1; f1_ja += c1_fires; f2_ja += c2_fires;
                let mut full_cut = n.min(w.text.len());
                while full_cut > 0 && !w.text.is_char_boundary(full_cut) { full_cut -= 1; }
                let (_, frac_cnt) = format_2stage_utf8(&w.text[..full_cut], &r1.fired_mask[..full_cut], r2_opt.as_ref().map(|r| &r.fired_byte_mask[..full_cut]));
                ja_fractures += frac_cnt;
                if seg_ja.is_empty() {
                    let mut cut = 185.min(w.text.len()).min(n);
                    while cut > 0 && !w.text.is_char_boundary(cut) { cut -= 1; }
                    let (s, _) = format_2stage_utf8(&w.text[..cut], &r1.fired_mask[..cut], r2_opt.as_ref().map(|r| &r.fired_byte_mask[..cut]));
                    seg_ja = s;
                }
            }
            DomainTag::Code => {
                nats_cd += nats; b_cd += n + 1; f1_cd += c1_fires; f2_cd += c2_fires;
                if seg_code.is_empty() && (w.text.contains("pub fn ") || w.text.contains("    let ")) {
                    let st = w.text.find("pub fn ").or_else(|| w.text.find("fn ")).unwrap_or(0);
                    if st + 120 < n {
                        let mut cut = (st + 165).min(w.text.len()).min(n);
                        while cut > st && !w.text.is_char_boundary(cut) { cut -= 1; }
                        let (s, _) = format_2stage_utf8(&w.text[st..cut], &r1.fired_mask[st..cut], r2_opt.as_ref().map(|r| &r.fired_byte_mask[st..cut]));
                        seg_code = s;
                    }
                }
            }
        }
    }

    // Binary / Random Noise Probe (measure chunk elasticity after 16-byte header)
    let (_, r1_bin, r2_bin) = tr.eval_logits_and_routes(bin_probe);
    let bin_len = bin_probe.len().saturating_sub(16);
    let f1_bin = r1_bin.fired_mask[16..].iter().filter(|&&f| f).count().max(1);
    let f2_bin = r2_bin.as_ref()
        .map(|r2| r2.fired_byte_mask[16..].iter().filter(|&&f| f).count().max(1))
        .unwrap_or(f1_bin);

    let nats_all = nats_en + nats_ja + nats_cd;
    let b_all = (b_en + b_ja + b_cd).max(1);

    EvalReport {
        bpb_all: nats_all / (b_all as f64 * LN2),
        bpb_en: nats_en / (b_en.max(1) as f64 * LN2),
        bpb_ja: nats_ja / (b_ja.max(1) as f64 * LN2),
        bpb_code: nats_cd / (b_cd.max(1) as f64 * LN2),
        c1_en: (b_en as f32) / (f1_en.max(1) as f32),
        c2_en: (b_en as f32) / (f2_en.max(1) as f32),
        c1_ja: (b_ja as f32) / (f1_ja.max(1) as f32),
        c2_ja: (b_ja as f32) / (f2_ja.max(1) as f32),
        ja_mid_utf8: ja_fractures,
        c1_code: (b_cd as f32) / (f1_cd.max(1) as f32),
        c2_code: (b_cd as f32) / (f2_cd.max(1) as f32),
        c1_bin: (bin_len as f32) / (f1_bin as f32),
        c2_bin: (bin_len as f32) / (f2_bin as f32),
        seg_en, seg_ja, seg_code,
    }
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

pub fn run_cli(args: &[String]) {
    if args.first().map(|s| s.as_str()) == Some("verify") {
        verify_2stage_causality_and_gradients();
        return;
    }
    if args.first().map(|s| s.as_str()) == Some("bpe") {
        run_bpe_shootout_cli(&args[1..]);
        return;
    }

    let mut seconds: f64 = 60.0;
    let mut batch: usize = 4;
    let mut byte_seq: usize = 1024;
    let mut lr: f32 = 6e-4;
    let mut models_csv = "pi2_fixed,auto2_toll_raw,auto2_iso_dfa,auto2_toll_dfa".to_string();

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
    println!("  Size-Free 2-Stage Autonomous Cascade (Double Elastic-M) x Multilingual/Code/Binary Arena");
    println!("  Backend: {} | Wall-Clock: {:.0}s/model | B={} byte_seq={}", backend::backend_name(), seconds, batch, byte_seq);
    println!("==========================================================================================");

    let tok = BpeTokenizer::load_from_json("data/tokenizer_ja.json").expect("load tokenizer_ja.json");
    let en_train_text = to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/train.bin", 0, 12 * 1024 * 1024));
    let en_val_text = to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/val.bin", 0, 1024 * 1024));
    let (ja_train_text, ja_val_text) = load_ja_utf8_split("data/val_ja.bin", &tok);

    let mut code_train_text = String::new();
    for p in ["src/galois_hnet.rs", "src/mes_moe.rs", "src/deltastream_v11.rs", "src/omni_hnet.rs"] {
        if let Ok(s) = std::fs::read_to_string(p) {
            code_train_text.push_str(&s);
            code_train_text.push('\n');
        }
    }
    let mut code_val_text = String::new();
    for p in ["src/bpe.rs", "src/hnet_arena.rs"] {
        if let Ok(s) = std::fs::read_to_string(p) {
            code_val_text.push_str(&s);
            code_val_text.push('\n');
        }
    }

    let en_tr = en_train_text.as_bytes();
    let ja_tr = ja_train_text.as_bytes();
    let cd_tr = code_train_text.as_bytes();

    let mut val_wins = Vec::new();
    val_wins.extend(slice_strided_windows(&en_val_text, DomainTag::En, 8, 2048));
    val_wins.extend(slice_strided_windows(&ja_val_text, DomainTag::Ja, 6, 2048));
    val_wins.extend(slice_strided_windows(&code_val_text, DomainTag::Code, 4, 2048));

    let mut probe_rng = Rng::new(77777);
    let mut bin_probe = vec![0usize; 1024];
    bin_probe[0] = 0xFE; bin_probe[1] = 0xCA; bin_probe[2] = 0xFE; bin_probe[3] = 0x00;
    for t in 4..1024 { bin_probe[t] = (probe_rng.next_u64() as usize) & 0xFF; }

    println!(
        "  Mixed Corpus Ready (excluded from GPU timer): EN={:.1}MB, JA={:.2}MB, RustCode={:.2}MB | Val={} wins (8 EN, 6 JA, 4 Code)",
        en_tr.len() as f64 / 1e6, ja_tr.len() as f64 / 1e6, cd_tr.len() as f64 / 1e6, val_wins.len()
    );

    struct RowOut {
        name: String, params: usize, steps: usize, kb_s: f64, bpb_mid: f64,
        c1_0: f32, c2_0: f32, avg_m1: f32, avg_m2: f32, rep: EvalReport,
    }
    let mut rows = Vec::new();

    for m in &models {
        let (mode, dfa, label) = match m.as_str() {
            "auto1_toll"     => (CascadeMode::Auto1StageToll { h1_bits: 1.65, l1_bits: 0.35 }, true, "Auto-1Stage Toll+DFA"),
            "pi2_fixed"      => (CascadeMode::Pi2Stage { target1_b: 3.0, target2_b: 10.5 }, false, "PI-2Stage Fixed (No DFA)"),
            "auto2_toll_raw" => (CascadeMode::Auto2StageToll { h1_bits: 1.65, l1_bits: 0.35, h2_bits: 4.0, l2_bits: 0.25 }, false, "Auto-2Stage Toll (Raw Byte)"),
            "auto2_iso_dfa"  => (CascadeMode::Auto2StageIso { h1_bits: 3.5, h2_bits: 9.5 }, true, "Auto-2Stage IsoInfo+DFA"),
            "auto2_toll_dfa" => (CascadeMode::Auto2StageToll { h1_bits: 1.65, l1_bits: 0.35, h2_bits: 4.0, l2_bits: 0.25 }, true, "Auto-2Stage Toll+DFA (完全体)"),
            other => { eprintln!("Unknown model: {}", other); continue; }
        };

        let mut tr = HNetAuto2Trainer::new(384, 768, 12, 64, mode, 42).with_utf8_dfa(dfa);
        let params = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];

        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut mid_done = false;
        let mut bpb_mid = 0.0;
        let (mut c1_0, mut c2_0) = (0.0f32, 0.0f32);
        let (mut sum_m1, mut sum_m2) = (0usize, 0usize);
        let mut bytes_seen = 0usize;

        while t0.elapsed().as_secs_f64() < seconds {
            let el = t0.elapsed().as_secs_f64();
            let frac = (el / seconds).clamp(0.0, 1.0);
            tr.toll_warmup_frac = frac as f32;

            if !mid_done && el >= seconds * 0.5 {
                mid_done = true;
                let rmid = eval_mixed_domains(&tr, &val_wins, &bin_probe);
                bpb_mid = rmid.bpb_all;
            }

            // Deterministic mixed-stream batch sampling: 50% EN, 30% JA UTF-8, 20% Rust Code (+ 12% spliced binary packet!)
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
                let max_st = src.len().saturating_sub(byte_seq + 2);
                let off = (rng.next_u64() as usize) % max_st;
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = src[off + j] as usize;
                    y_batch[dst + j] = src[off + j + 1] as usize;
                }
                if (rng.next_u64() % 100) < 12 && byte_seq >= 256 {
                    let p_off = 64 + ((rng.next_u64() as usize) % (byte_seq - 200));
                    let p_len = 128usize;
                    let mut pkt = [0usize; 129];
                    pkt[0] = 0xFE; pkt[1] = 0xCA; pkt[2] = 0xFE; pkt[3] = 0x00;
                    for k in 4..=p_len { pkt[k] = (rng.next_u64() as usize) & 0xFF; }
                    for k in 0..p_len {
                        x_batch[dst + p_off + k] = pkt[k];
                        y_batch[dst + p_off + k] = pkt[k + 1];
                    }
                }
            }

            tr.zero_grad();
            let _loss = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            if steps == 8 {
                c1_0 = tr.last_c1_bytes;
                c2_0 = tr.last_c2_bytes;
            }
            sum_m1 += tr.last_m1_step;
            sum_m2 += tr.last_m2_step;
            let cur_lr = cosine_lr_time(frac, lr);
            tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
        }
        backend::sync();
        let elapsed = t0.elapsed().as_secs_f64();
        let kb_s = (bytes_seen as f64) / (1024.0 * elapsed);
        let rep = eval_mixed_domains(&tr, &val_wins, &bin_probe);
        let avg_m1 = (sum_m1 as f32) / (steps.max(1) as f32);
        let avg_m2 = (sum_m2 as f32) / (steps.max(1) as f32);

        println!(
            "  [{}] {:.2}M | {} st | {:.1} KB/s | BPB all={:.4} (EN={:.4} JA={:.4} Code={:.4}) | start {:.2}->{:.2}B | avg M1={:.0} M2={:.0}",
            label, params as f64 / 1e6, steps, kb_s, rep.bpb_all, rep.bpb_en, rep.bpb_ja, rep.bpb_code,
            c1_0, c2_0, avg_m1, avg_m2
        );
        rows.push(RowOut { name: label.into(), params, steps, kb_s, bpb_mid, c1_0, c2_0, avg_m1, avg_m2, rep });
    }

    println!("\n==========================================================================================");
    println!("  1. OVERALL & PER-DOMAIN BPB ({:.0}s Equal Wall-Clock | ~37.7M Iso-Param + LocalSWA64)", seconds);
    println!("  {:<28} | {:>5} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>9}", "Model", "Steps", "KB/s", "BPB_All", "BPB_EN", "BPB_JA", "BPB_Cod", "Avg M1/M2");
    println!("  {:-<28}-+-{:-<5}-+-{:-<7}-+-{:-<7}-+-{:-<7}-+-{:-<7}-+-{:-<7}-+-{:-<9}", "", "", "", "", "", "", "", "");
    for r in &rows {
        println!(
            "  {:<28} | {:>5} | {:>5.1}KB | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>4.0}/{:<4.0}",
            r.name, r.steps, r.kb_s, r.rep.bpb_all, r.rep.bpb_en, r.rep.bpb_ja, r.rep.bpb_code, r.avg_m1, r.avg_m2
        );
    }

    println!("\n==========================================================================================");
    println!("  2. AUTONOMOUS 2-STAGE COMPRESSION BY STREAM TYPE (`Stage-1 -> Stage-2 Bytes/Chunk`)");
    println!("  {:<28} | {:>11} | {:>13} | {:>13} | {:>13} | {:>13}", "Model", "Step8 Init", "English (EN)", "Japanese (JA)", "Rust (CODE)", "Random (BIN)");
    println!("  {:-<28}-+-{:-<11}-+-{:-<13}-+-{:-<13}-+-{:-<13}-+-{:-<13}", "", "", "", "", "", "");
    for r in &rows {
        println!(
            "  {:<28} | {:>4.1}->{:<4.1}B | {:>5.2}->{:<5.2}B | {:>5.2}->{:<5.2}B | {:>5.2}->{:<5.2}B | {:>5.2}->{:<5.2}B (JA mid-UTF8={})",
            r.name, r.c1_0, r.c2_0,
            r.rep.c1_en, r.rep.c2_en,
            r.rep.c1_ja, r.rep.c2_ja,
            r.rep.c1_code, r.rep.c2_code,
            r.rep.c1_bin, r.rep.c2_bin,
            r.rep.ja_mid_utf8
        );
    }

    println!("\n==========================================================================================");
    println!("  3. MULTI-LEVEL SEGMENTATION (`|` = Stage-1 Morpheme, `‖` = Stage-2 Clause, `¦` = Mid-UTF8):");
    for r in &rows {
        println!("  * {}:", r.name);
        println!("    [JA]   {}", r.rep.seg_ja);
        println!("    [CODE] {}", r.rep.seg_code);
        println!("    [EN]   {}", r.rep.seg_en);
    }
    println!("==========================================================================================");
}

// =============================================================================
// Direct Head-to-Head Shootout: BPE-32K vs 1-Stage & 2-Stage IsoInfo+UTF8-DFA
// =============================================================================

struct BpeFcDtprTrainer {
    vocab: usize,
    dim: usize,
    tok_emb: Buf, // [vocab, dim] tied embedding + LM head
    blocks: Vec<TrunkBlock>,
    norm_f: Buf,
    g_emb: Buf,
    g_blocks: Vec<TrunkGrads>,
    g_norm_f: Buf,
    o_emb: Opt1D,
    o_blocks: Vec<TrunkOpt>,
    o_norm_f: Opt1D,
    step: usize,
}

impl BpeFcDtprTrainer {
    fn new(vocab: usize, dim: usize, n_heads: usize, n_layers: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let tok_emb = rng.normal_buf(vocab * dim, 0.02);
        let dtpr_l = n_layers / 2;
        let blocks: Vec<TrunkBlock> = (0..n_layers)
            .map(|l| TrunkBlock::new(dim, n_heads, if l == dtpr_l { 1 } else { 0 }, &mut rng))
            .collect();
        let norm_f = Buf::from_slice(&vec![1.0; dim]);

        let g_emb = Buf::zeros(tok_emb.len());
        let g_blocks: Vec<TrunkGrads> = blocks.iter().map(TrunkGrads::new).collect();
        let g_norm_f = Buf::zeros(dim);

        let o_emb = Opt1D::new(tok_emb.len());
        let o_blocks: Vec<TrunkOpt> = blocks.iter().map(|b| TrunkOpt::new(b, true)).collect();
        let o_norm_f = Opt1D::new(dim);

        Self {
            vocab, dim, tok_emb, blocks, norm_f,
            g_emb, g_blocks, g_norm_f,
            o_emb, o_blocks, o_norm_f, step: 0,
        }
    }

    fn num_params(&self) -> usize {
        self.tok_emb.len() + self.norm_f.len() + self.blocks.iter().map(|b| b.num_params()).sum::<usize>()
    }

    fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_blocks { g.zero_fill(); }
        self.g_norm_f.zero_fill();
    }

    fn forward_backward_batched_accum(&mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32) -> f32 {
        let rows = batch * seq_len;
        let d = self.dim;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        let mut tapes = Vec::with_capacity(self.blocks.len());
        let mut v_first: Option<Buf> = None;
        for (l, b) in self.blocks.iter().enumerate() {
            let vf = if l > 0 && b.dtpr_mode == 0 { v_first.as_ref() } else { None };
            let (nx, tape, vr) = HNetAuto2Trainer::fwd_trunk(b, &x, batch, seq_len, vf);
            x = nx;
            tapes.push(tape);
            if l == 0 { v_first = Some(vr); }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);

        backend::loss_reset();
        let (loss_cpu, dh_f) = backend::lm_head_cross_entropy_backward_accum(
            &h_f, &self.tok_emb, targets, &mut self.g_emb, rows, d, self.vocab, loss_scale,
        );
        let loss = if cfg!(feature = "cuda") { backend::loss_read() } else { loss_cpu };

        let mut dx = backend::rmsnorm_backward(&x, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        let mut dv0_acc = Buf::zeros(rows * d);
        for l in (0..self.blocks.len()).rev() {
            let b = &self.blocks[l];
            dx = if l > 0 && b.dtpr_mode == 0 {
                HNetAuto2Trainer::bwd_trunk(b, &tapes[l], &dx, &mut self.g_blocks[l], v_first.as_ref(), Some(&mut dv0_acc), None)
            } else if l > 0 {
                HNetAuto2Trainer::bwd_trunk(b, &tapes[l], &dx, &mut self.g_blocks[l], None, None, None)
            } else {
                HNetAuto2Trainer::bwd_trunk(b, &tapes[l], &dx, &mut self.g_blocks[l], None, None, Some(&dv0_acc))
            };
        }
        backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        loss
    }

    fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step += 1;
        let s = self.step;
        let mut all_g: Vec<&Buf> = Vec::with_capacity(96);
        all_g.push(&self.g_emb);
        all_g.push(&self.g_norm_f);
        for (b, g) in self.blocks.iter().zip(self.g_blocks.iter()) {
            if b.dtpr_mode > 0 {
                all_g.extend([&g.norm1, &g.qkv_w, &g.q_norm, &g.ks_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
            } else {
                all_g.extend([&g.norm1, &g.qkv_w, &g.q_norm, &g.k_norm, &g.v_res_alpha, &g.ks_w, &g.gate_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
            }
        }
        let gnorm = backend::global_grad_norm(&all_g, grad_scale);
        let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm { max_grad_norm / gnorm } else { 1.0 };
        let eff = grad_scale * clip;
        let use_batched_nm = backend::is_fast_gemm();

        self.o_emb.step(&mut self.tok_emb, &self.g_emb, lr * 1.5, 0.01, s, eff);
        self.o_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        for i in 0..self.blocks.len() {
            self.o_blocks[i].step(&mut self.blocks[i], &self.g_blocks[i], lr, wd, s, eff, use_batched_nm);
        }

        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);

            for ((o, b), g) in self.o_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
                if b.dtpr_mode == 0 && o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr()); gp.push(g.qkv_w.as_ptr());
                    mp.push(o.qkv_w.m.as_mut_ptr()); vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
                if b.dtpr_mode == 0 && o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr()); gp.push(g.out_proj_w.as_ptr());
                    mp.push(o.out_proj_w.m.as_mut_ptr()); vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            for ((o, b), g) in self.o_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
                if b.dtpr_mode > 0 {
                    o.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
                    o.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
                }
            }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
                sh = (o.w1.rows, o.w1.cols);
                pp.push(b.w1.as_mut_ptr()); gp.push(g.w1.as_ptr());
                mp.push(o.w1.m.as_mut_ptr()); vp.push(o.w1.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
                sh = (o.w2.rows, o.w2.cols);
                pp.push(b.w2.as_mut_ptr()); gp.push(g.w2.as_ptr());
                mp.push(o.w2.m.as_mut_ptr()); vp.push(o.w2.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
        }
        gnorm
    }

    fn eval_window_nll_nats(&self, bpe_tokens: &[usize]) -> f64 {
        let n = bpe_tokens.len().saturating_sub(1);
        if n == 0 { return 0.0; }
        let m64 = (((n + 63) / 64) * 64).max(64);
        let mut x_pad = vec![bpe_tokens[n]; m64];
        x_pad[..n].copy_from_slice(&bpe_tokens[..n]);

        let mut x = backend::embed_lookup(&self.tok_emb, &x_pad, self.dim);
        let mut v_first: Option<Buf> = None;
        for (l, b) in self.blocks.iter().enumerate() {
            let vf = if l > 0 && b.dtpr_mode == 0 { v_first.as_ref() } else { None };
            let (nx, _, vr) = HNetAuto2Trainer::fwd_trunk(b, &x, 1, m64, vf);
            x = nx;
            if l == 0 { v_first = Some(vr); }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, m64, self.dim, 1e-6);
        let mut h_valid = Buf::uninit(n * self.dim);
        h_valid.copy_range_from(0, &h_f, 0, n * self.dim);
        let logits = backend::linear(&h_valid, &self.tok_emb, n, self.dim, self.vocab);
        let (ce_per_tok, _) = backend::cross_entropy(&logits, &bpe_tokens[1..=n], n, self.vocab);
        (ce_per_tok as f64) * (n as f64)
    }
}

fn inject_realistic_typos(text: &str, rng: &mut Rng) -> String {
    let mut chars: Vec<char> = text.chars().collect();
    let mut i = 2usize;
    while i + 2 < chars.len() {
        if (rng.next_u64() % 1000) < 35 {
            let c = chars[i];
            let next_c = chars[i + 1];
            if c.is_ascii_alphabetic() && next_c.is_ascii_alphabetic() {
                chars.swap(i, i + 1);
                i += 4;
                continue;
            } else if ('\u{3041}'..='\u{3093}').contains(&c) {
                let off = ((c as u32) - 0x3041 + 3) % 75;
                if let Some(nc) = char::from_u32(0x3041 + off) {
                    chars[i] = nc;
                    i += 3;
                    continue;
                }
            }
        }
        i += 1;
    }
    chars.into_iter().collect()
}

fn format_bpe_segmented(text: &str, tok: &BpeTokenizer) -> String {
    let ids = tok.encode(text);
    let mut out = String::with_capacity(text.len() * 2);
    out.push('|');
    for id in ids {
        let piece = tok.decode(&[id]);
        for ch in piece.chars() {
            if ch == '\n' { out.push('⏎'); } else { out.push(ch); }
        }
        out.push('|');
    }
    out
}

struct BpeValWin {
    domain: DomainTag,
    text: String,
    raw_bytes: Vec<usize>,
    bpe_tokens: Vec<usize>,
    first_tok_bytes: usize,
}

fn make_bpe_val_win(w: &DomainWindow, tok: &BpeTokenizer) -> BpeValWin {
    let bpe_tokens = tok.encode(&w.text);
    let first_tok_bytes = if !bpe_tokens.is_empty() { tok.token_bytes(bpe_tokens[0]).len() } else { 1 };
    BpeValWin {
        domain: w.domain,
        text: w.text.clone(),
        raw_bytes: w.raw_bytes.clone(),
        bpe_tokens,
        first_tok_bytes,
    }
}

pub fn run_bpe_shootout_cli(args: &[String]) {
    let mut seconds: f64 = 60.0;
    let mut batch: usize = 4;
    let mut byte_seq: usize = 1024;
    let mut lr: f32 = 6e-4;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => { seconds = args[i + 1].parse().unwrap_or(60.0); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--byte-seq" if i + 1 < args.len() => { byte_seq = args[i + 1].parse().unwrap_or(1024); i += 2; }
            "--lr" if i + 1 < args.len() => { lr = args[i + 1].parse().unwrap_or(6e-4); i += 2; }
            _ => { i += 1; }
        }
    }

    println!("==========================================================================================");
    println!("  Direct Shootout: BPE-32K vs 1-Stage & 2-Stage IsoInfo+UTF8-DFA (Exact BPB x Iso-Param)");
    println!("  Backend: {} | Wall-Clock: {:.0}s/model | B={} byte_seq={}", backend::backend_name(), seconds, batch, byte_seq);
    println!("==========================================================================================");

    let tok = BpeTokenizer::load_from_json("data/tokenizer_ja.json").expect("load tokenizer_ja.json");
    let vocab_bpe = tok.vocab_size();

    let en_train_text = to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/train.bin", 0, 8 * 1024 * 1024));
    let en_val_text = to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/val.bin", 0, 1024 * 1024));
    let (ja_train_text, ja_val_text) = load_ja_utf8_split("data/val_ja.bin", &tok);

    let mut code_train_text = String::new();
    for p in ["src/galois_hnet.rs", "src/mes_moe.rs", "src/deltastream_v11.rs", "src/omni_hnet.rs"] {
        if let Ok(s) = std::fs::read_to_string(p) { code_train_text.push_str(&s); code_train_text.push('\n'); }
    }
    let mut code_val_text = String::new();
    for p in ["src/bpe.rs", "src/hnet_arena.rs"] {
        if let Ok(s) = std::fs::read_to_string(p) { code_val_text.push_str(&s); code_val_text.push('\n'); }
    }

    // Pre-tokenize all 3 training domains BEFORE GPU wall-clock timer (zero CPU BPE penalty!)
    let t_pre = Instant::now();
    let en_bpe = tok.encode(&en_train_text);
    let ja_bpe = tok.encode(&ja_train_text);
    let cd_bpe = tok.encode(&code_train_text);
    let en_bpt = en_train_text.len() as f64 / en_bpe.len().max(1) as f64;
    let ja_bpt = ja_train_text.len() as f64 / ja_bpe.len().max(1) as f64;
    let cd_bpt = code_train_text.len() as f64 / cd_bpe.len().max(1) as f64;
    let mean_bpt = 0.50 * en_bpt + 0.30 * ja_bpt + 0.20 * cd_bpt;
    let bpe_seq = ((((byte_seq as f64) / mean_bpt).round() as usize + 31) / 64 * 64).max(128);

    println!(
        "  Pre-tokenized in {:.2}s (excluded from timer) | BPE Bytes/Tok: EN={:.2}B, JA={:.2}B, Rust={:.2}B (mean={:.2}B -> bpe_seq={})",
        t_pre.elapsed().as_secs_f64(), en_bpt, ja_bpt, cd_bpt, mean_bpt, bpe_seq
    );

    let mut raw_wins = Vec::new();
    raw_wins.extend(slice_strided_windows(&en_val_text, DomainTag::En, 8, 1792));
    raw_wins.extend(slice_strided_windows(&ja_val_text, DomainTag::Ja, 6, 1792));
    raw_wins.extend(slice_strided_windows(&code_val_text, DomainTag::Code, 4, 1792));
    let clean_wins: Vec<BpeValWin> = raw_wins.iter().map(|w| make_bpe_val_win(w, &tok)).collect();

    let mut typo_rng = Rng::new(314159);
    let mut typo_wins: Vec<BpeValWin> = Vec::new();
    for idx in [0usize, 1, 8, 9, 14, 15] {
        if idx < raw_wins.len() {
            let p_txt = inject_realistic_typos(&raw_wins[idx].text, &mut typo_rng);
            let p_raw: Vec<usize> = p_txt.as_bytes().iter().map(|&b| b as usize).collect();
            let dw = DomainWindow { domain: raw_wins[idx].domain, text: p_txt, raw_bytes: p_raw };
            typo_wins.push(make_bpe_val_win(&dw, &tok));
        }
    }

    struct ShootoutRow {
        name: String, params: usize, steps: usize, kb_s: f64,
        bpb_all: f64, bpb_en: f64, bpb_ja: f64, bpb_code: f64, bpb_typo: f64, delta_typo: f64,
        gran_en: String, gran_ja: String, gran_code: String,
        seg_ja: String, seg_code: String, seg_en: String,
    }
    let mut out_rows: Vec<ShootoutRow> = Vec::new();

    // 1. Run BPE-32K (512d 8L FC+DTPR, Tied 32,768 Vocab = 37.25M params)
    {
        let label = "BPE-32K (512d 8L FC+DTPR)";
        let mut tr = BpeFcDtprTrainer::new(vocab_bpe, 512, 8, 8, 42);
        let params = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];

        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut bytes_equiv = 0.0f64;
        while t0.elapsed().as_secs_f64() < seconds {
            let frac = (t0.elapsed().as_secs_f64() / seconds).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let (src_ids, bpt) = if pick < 50 {
                    (&en_bpe, en_bpt)
                } else if pick < 80 {
                    (&ja_bpe, ja_bpt)
                } else {
                    (&cd_bpe, cd_bpt)
                };
                let max_st = src_ids.len().saturating_sub(bpe_seq + 2);
                let off = (rng.next_u64() as usize) % max_st;
                let dst = bi * bpe_seq;
                x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
                bytes_equiv += (bpe_seq as f64) * bpt;
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
            let cur_lr = cosine_lr_time(frac, lr);
            tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
            steps += 1;
        }
        backend::sync();
        let kb_s = bytes_equiv / (1024.0 * t0.elapsed().as_secs_f64());

        let (mut n_en, mut b_en, mut n_ja, mut b_ja, mut n_cd, mut b_cd) = (0.0, 0usize, 0.0, 0usize, 0.0, 0usize);
        let (mut seg_en, mut seg_ja, mut seg_code) = (String::new(), String::new(), String::new());
        for w in &clean_wins {
            let nats = tr.eval_window_nll_nats(&w.bpe_tokens);
            let pred_b = w.text.len().saturating_sub(w.first_tok_bytes).max(1);
            match w.domain {
                DomainTag::En => {
                    n_en += nats; b_en += pred_b;
                    if seg_en.is_empty() {
                        let mut cut = 155.min(w.text.len());
                        while cut > 0 && !w.text.is_char_boundary(cut) { cut -= 1; }
                        seg_en = format_bpe_segmented(&w.text[..cut], &tok);
                    }
                }
                DomainTag::Ja => {
                    n_ja += nats; b_ja += pred_b;
                    if seg_ja.is_empty() {
                        let mut cut = 185.min(w.text.len());
                        while cut > 0 && !w.text.is_char_boundary(cut) { cut -= 1; }
                        seg_ja = format_bpe_segmented(&w.text[..cut], &tok);
                    }
                }
                DomainTag::Code => {
                    n_cd += nats; b_cd += pred_b;
                    if seg_code.is_empty() && (w.text.contains("pub fn ") || w.text.contains("fn ")) {
                        let st = w.text.find("pub fn ").or_else(|| w.text.find("fn ")).unwrap_or(0);
                        let mut cut = (st + 165).min(w.text.len());
                        while cut > st && !w.text.is_char_boundary(cut) { cut -= 1; }
                        seg_code = format_bpe_segmented(&w.text[st..cut], &tok);
                    }
                }
            }
        }
        let (mut n_ty, mut b_ty, mut n_ty_clean, mut b_ty_clean) = (0.0, 0usize, 0.0, 0usize);
        for (k, &orig_idx) in [0usize, 1, 8, 9, 14, 15].iter().enumerate() {
            if k < typo_wins.len() && orig_idx < clean_wins.len() {
                let tw = &typo_wins[k];
                let cw = &clean_wins[orig_idx];
                n_ty += tr.eval_window_nll_nats(&tw.bpe_tokens);
                b_ty += tw.text.len().saturating_sub(tw.first_tok_bytes).max(1);
                n_ty_clean += tr.eval_window_nll_nats(&cw.bpe_tokens);
                b_ty_clean += cw.text.len().saturating_sub(cw.first_tok_bytes).max(1);
            }
        }
        let bpb_all = (n_en + n_ja + n_cd) / ((b_en + b_ja + b_cd) as f64 * LN2);
        let bpb_en = n_en / (b_en as f64 * LN2);
        let bpb_ja = n_ja / (b_ja as f64 * LN2);
        let bpb_code = n_cd / (b_cd as f64 * LN2);
        let bpb_typo = n_ty / (b_ty as f64 * LN2);
        let bpb_sub_clean = n_ty_clean / (b_ty_clean as f64 * LN2);
        println!(
            "  [{}] {:.2}M | {} st | {:.1} KB/s | BPB all={:.4} (EN={:.4} JA={:.4} Code={:.4} | Typo={:.4} [+{:.4}])",
            label, params as f64 / 1e6, steps, kb_s, bpb_all, bpb_en, bpb_ja, bpb_code, bpb_typo, bpb_typo - bpb_sub_clean
        );
        out_rows.push(ShootoutRow {
            name: label.into(), params, steps, kb_s,
            bpb_all, bpb_en, bpb_ja, bpb_code, bpb_typo, delta_typo: bpb_typo - bpb_sub_clean,
            gran_en: format!("{:.2}B (static)", en_bpt),
            gran_ja: format!("{:.2}B (static)", ja_bpt),
            gran_code: format!("{:.2}B (static)", cd_bpt),
            seg_ja, seg_code, seg_en,
        });
    }

    // 2. Run 1-Stage IsoInfo+DFA (`37.31M`) & 2-Stage IsoInfo+DFA (`37.53M`) on EXACT SAME clean 50/30/20 stream!
    let en_tr = en_train_text.as_bytes();
    let ja_tr = ja_train_text.as_bytes();
    let cd_tr = code_train_text.as_bytes();

    for (mode, label) in [
        (CascadeMode::Auto1StageIso { h1_bits: 3.2 }, "Auto-1Stage Iso+DFA (3.2b)"),
        (CascadeMode::Auto2StageIso { h1_bits: 3.5, h2_bits: 9.5 }, "Auto-2Stage Iso+DFA (3.5/9.5)"),
    ] {
        let mut tr = HNetAuto2Trainer::new(384, 768, 12, 64, mode, 42).with_utf8_dfa(true);
        let params = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];

        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;
        while t0.elapsed().as_secs_f64() < seconds {
            let frac = (t0.elapsed().as_secs_f64() / seconds).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
                let max_st = src.len().saturating_sub(byte_seq + 2);
                let off = (rng.next_u64() as usize) % max_st;
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = src[off + j] as usize;
                    y_batch[dst + j] = src[off + j + 1] as usize;
                }
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            let cur_lr = cosine_lr_time(frac, lr);
            tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
        }
        backend::sync();
        let kb_s = (bytes_seen as f64) / (1024.0 * t0.elapsed().as_secs_f64());

        let eval_hnet_win = |tr: &HNetAuto2Trainer, w: &BpeValWin| -> (f64, usize, Stage1Route, Option<Stage2Route>) {
            let nb = w.raw_bytes.len().saturating_sub(1);
            let m64 = (((nb + 63) / 64) * 64).max(64);
            let mut x_pad = vec![w.raw_bytes[nb]; m64];
            x_pad[..nb].copy_from_slice(&w.raw_bytes[..nb]);
            let (lg_full, r1, r2_opt) = tr.eval_logits_and_routes(&x_pad);
            let mut lg_valid = Buf::uninit(nb * 256);
            lg_valid.copy_range_from(0, &lg_full, 0, nb * 256);
            let (ce_b, _) = backend::cross_entropy(&lg_valid, &w.raw_bytes[1..=nb], nb, 256);
            ((ce_b as f64) * (nb as f64), nb, r1, r2_opt)
        };

        let (mut n_en, mut b_en, mut f1_en, mut f2_en) = (0.0, 0usize, 0usize, 0usize);
        let (mut n_ja, mut b_ja, mut f1_ja, mut f2_ja) = (0.0, 0usize, 0usize, 0usize);
        let (mut n_cd, mut b_cd, mut f1_cd, mut f2_cd) = (0.0, 0usize, 0usize, 0usize);
        let (mut seg_en, mut seg_ja, mut seg_code) = (String::new(), String::new(), String::new());

        for w in &clean_wins {
            let (nats, nb, r1, r2_opt) = eval_hnet_win(&tr, w);
            let c1f = r1.fired_mask[..nb].iter().filter(|&&f| f).count().max(1);
            let c2f = r2_opt.as_ref().map(|r| r.fired_byte_mask[..nb].iter().filter(|&&f| f).count().max(1)).unwrap_or(c1f);
            match w.domain {
                DomainTag::En => {
                    n_en += nats; b_en += nb; f1_en += c1f; f2_en += c2f;
                    if seg_en.is_empty() {
                        let mut cut = 155.min(w.text.len()).min(nb);
                        while cut > 0 && !w.text.is_char_boundary(cut) { cut -= 1; }
                        let (s, _) = format_2stage_utf8(&w.text[..cut], &r1.fired_mask[..cut], r2_opt.as_ref().map(|r| &r.fired_byte_mask[..cut]));
                        seg_en = s;
                    }
                }
                DomainTag::Ja => {
                    n_ja += nats; b_ja += nb; f1_ja += c1f; f2_ja += c2f;
                    if seg_ja.is_empty() {
                        let mut cut = 185.min(w.text.len()).min(nb);
                        while cut > 0 && !w.text.is_char_boundary(cut) { cut -= 1; }
                        let (s, _) = format_2stage_utf8(&w.text[..cut], &r1.fired_mask[..cut], r2_opt.as_ref().map(|r| &r.fired_byte_mask[..cut]));
                        seg_ja = s;
                    }
                }
                DomainTag::Code => {
                    n_cd += nats; b_cd += nb; f1_cd += c1f; f2_cd += c2f;
                    if seg_code.is_empty() && (w.text.contains("pub fn ") || w.text.contains("fn ")) {
                        let st = w.text.find("pub fn ").or_else(|| w.text.find("fn ")).unwrap_or(0);
                        let mut cut = (st + 165).min(w.text.len()).min(nb);
                        while cut > st && !w.text.is_char_boundary(cut) { cut -= 1; }
                        let (s, _) = format_2stage_utf8(&w.text[st..cut], &r1.fired_mask[st..cut], r2_opt.as_ref().map(|r| &r.fired_byte_mask[st..cut]));
                        seg_code = s;
                    }
                }
            }
        }

        let (mut n_ty, mut b_ty, mut n_ty_clean, mut b_ty_clean) = (0.0, 0usize, 0.0, 0usize);
        for (k, &orig_idx) in [0usize, 1, 8, 9, 14, 15].iter().enumerate() {
            if k < typo_wins.len() && orig_idx < clean_wins.len() {
                let (nt, bt, _, _) = eval_hnet_win(&tr, &typo_wins[k]);
                let (nc, bc, _, _) = eval_hnet_win(&tr, &clean_wins[orig_idx]);
                n_ty += nt; b_ty += bt;
                n_ty_clean += nc; b_ty_clean += bc;
            }
        }

        let bpb_all = (n_en + n_ja + n_cd) / ((b_en + b_ja + b_cd) as f64 * LN2);
        let bpb_en = n_en / (b_en as f64 * LN2);
        let bpb_ja = n_ja / (b_ja as f64 * LN2);
        let bpb_code = n_cd / (b_cd as f64 * LN2);
        let bpb_typo = n_ty / (b_ty as f64 * LN2);
        let bpb_sub_clean = n_ty_clean / (b_ty_clean as f64 * LN2);
        let fmt_g = |b: usize, f1: usize, f2: usize, two: bool| -> String {
            if two { format!("{:.2}->{:.2}B", b as f32 / f1 as f32, b as f32 / f2 as f32) }
            else { format!("{:.2}B (auto)", b as f32 / f1 as f32) }
        };
        println!(
            "  [{}] {:.2}M | {} st | {:.1} KB/s | BPB all={:.4} (EN={:.4} JA={:.4} Code={:.4} | Typo={:.4} [+{:.4}])",
            label, params as f64 / 1e6, steps, kb_s, bpb_all, bpb_en, bpb_ja, bpb_code, bpb_typo, bpb_typo - bpb_sub_clean
        );
        out_rows.push(ShootoutRow {
            name: label.into(), params, steps, kb_s,
            bpb_all, bpb_en, bpb_ja, bpb_code, bpb_typo, delta_typo: bpb_typo - bpb_sub_clean,
            gran_en: fmt_g(b_en, f1_en, f2_en, mode.is_two_stage()),
            gran_ja: fmt_g(b_ja, f1_ja, f2_ja, mode.is_two_stage()),
            gran_code: fmt_g(b_cd, f1_cd, f2_cd, mode.is_two_stage()),
            seg_ja, seg_code, seg_en,
        });
    }

    println!("\n==========================================================================================");
    println!("  BPE-32K vs TOKENIZER-FREE ELASTIC-HNET ({:.0}s Equal Wall-Clock | ~37.3M Iso-Param)", seconds);
    println!("  {:<28} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>14}",
             "Model", "Params", "KB/s", "BPB_All", "BPB_EN", "BPB_JA", "BPB_Cod", "3.5%-Typo(+d)");
    println!("  {:-<28}-+-{:-<6}-+-{:-<7}-+-{:-<7}-+-{:-<7}-+-{:-<7}-+-{:-<7}-+-{:-<14}", "", "", "", "", "", "", "", "");
    for r in &out_rows {
        println!(
            "  {:<28} | {:>5.2}M | {:>5.1}KB | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>6.4} ({:+.3})",
            r.name, r.params as f64 / 1e6, r.kb_s, r.bpb_all, r.bpb_en, r.bpb_ja, r.bpb_code, r.bpb_typo, r.delta_typo
        );
    }
    println!("\n  GRANULARITY (Static BPE Vocab vs Learned Zero-Target Autonomous Chunks):");
    for r in &out_rows {
        println!("  * {:<28}: EN={} | JA={} | Rust={}", r.name, r.gran_en, r.gran_ja, r.gran_code);
    }
    println!("\n  SIDE-BY-SIDE TOKENIZATION / SEGMENTATION ON IDENTICAL HELD-OUT TEXT:");
    for r in &out_rows {
        println!("  * {}:", r.name);
        println!("    [JA]   {}", r.seg_ja);
        println!("    [CODE] {}", r.seg_code);
        println!("    [EN]   {}", r.seg_en);
    }
    println!("==========================================================================================");
}
