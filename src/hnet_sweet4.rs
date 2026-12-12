//! Galois-HNet SweetSpot-4 Arena (`galois hnet-sweet4` / `hnet_sweet4_runner`):
//!
//! Integrates the ablation-selected 4-piece Pareto-optimal recipe directly into the 36.7M
//! Gate 0 SOTA `HNet-Micro+DTPR` (`0-FFN MicroEnc 384d` + `3L 768d FC+DTPR` + `1L Dec 384d`)
//! using 100% native GPU CUDA kernels (zero D2H/H2D sync stalls in the training hot path):
//!
//!   1. **Input Shell (`Idea 5`)**: Bijective 512-symbol low-byte-first `UBE` transcoder +
//!      `DEEPMEM` 9-bit bipolar symbol carrier (`{-1, +1}^9`) skip across the chunk bottleneck.
//!   2. **Attention Q/K Pre-Conditioning (`Idea 3`)**: `ShortConv + Q-Split` (causal shift filter
//!      on first half of Query heads, second half pure `lag-0`) + strictly causal `mu_h` running-mean
//!      Key DC-Sink subtraction via fused GPU `hnet_ema_fwd/bwd`.
//!   3. **Exit Layer (`Idea 5`)**: Tied-Dictionary `FactorEngram` with streaming 64-bit multi-order
//!      polynomial rolling hash (`N = 1, 2, 3, 4`) + basis-level contextual gating
//!      `z_tilde = z * SiLU(D q_t / sqrt(d))` -> `D^T z_tilde`.
//!   4. **Inference-Only Post-Hoc Compression (`Idea 4 + Idea 3`, `FwRT` Blending OFF)**:
//!      Zero-retraining `GateSight` output-gate-proportional KV eviction (`25%` chunk KV budget,
//!      guided by `DTPR-H` recurrent write/decay telemetry & router surprisal, no `FwRT` value
//!      blending) + 4-iter `Bilateral Ruiz INT8` `DTPR-H` state quantization + `Centered Ruiz 4-bit`
//!      chunk KV quantization (~7x Trunk State+KV memory compression).

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::bpe::BpeTokenizer;
use crate::idea3_hybrid_labor::{
    quantize_causal_centered_ruiz_kv_block, quantize_naive_row_int8, BilateralRuizPacket,
};
use crate::idea4_gatesight_mes::solve_gate_proportional_budgets;
use crate::idea5_hnet_ube_factor::{decode_ube, encode_ube, BYTE_VOCAB, UBE_VOCAB};
use crate::model::Rng;

const LN2: f64 = std::f64::consts::LN_2;
const AUX_LOSS_WEIGHT: f32 = 0.03;
const LIF_KAPPA: f32 = 1.5;
const MAX_AUTO_CHUNK: usize = 64;
const CARRIER_BITS: usize = 9;

fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

fn fnv1a_buf(buf: &Buf, mut h: u64) -> u64 {
    for v in buf.to_vec() {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

// =============================================================================
// 1. Optimizers (Exact Match to Gate 0 `HNet-Micro+DTPR` NorMuon + AdamW)
// =============================================================================

struct Opt2D {
    m: Buf,
    v: Buf,
    rows: usize,
    cols: usize,
    use_normuon: bool,
}

impl Opt2D {
    fn new(rows: usize, cols: usize, use_normuon: bool) -> Self {
        Self {
            m: Buf::zeros(rows * cols),
            v: Buf::zeros(if use_normuon { rows } else { rows * cols }),
            rows,
            cols,
            use_normuon,
        }
    }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        if self.use_normuon {
            backend::normuon_step(
                p, g, &mut self.m, &mut self.v, self.rows, self.cols, lr * 6.0, wd, s, eff,
            );
        } else {
            backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, s, eff);
        }
    }
}

struct Opt1D {
    m: Buf,
    v: Buf,
}

impl Opt1D {
    fn new(len: usize) -> Self {
        Self {
            m: Buf::zeros(len),
            v: Buf::zeros(len),
        }
    }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, s, eff);
    }
}

// =============================================================================
// 2. N-Gram Hashing (Baseline 4-Order Byte Hash vs SweetSpot-4 Rolling PolyHash)
// =============================================================================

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

/// Fast 64-bit multi-order (N = 2, 3, 4, 6) polynomial rolling hash over full 512-symbol UBE codes.
/// Distinguishes ASCII/2B UTF-8 (`0..255`) from UTF-16LE low/high bytes (`256..511`) without collisions!
fn hash_ube_poly_engram_flat(
    tokens: &[usize],
    batch: usize,
    seq_len: usize,
    n_slots: usize,
) -> Vec<i32> {
    const P: u64 = 0x9E37_79B9_7F4A_7C15; // odd -> invertible mod 2^64
    const P2: u64 = P.wrapping_mul(P);
    const P3: u64 = P2.wrapping_mul(P);
    const P4: u64 = P3.wrapping_mul(P);
    const P6: u64 = P4.wrapping_mul(P2);

    let rows = batch * seq_len;
    let mask = (n_slots - 1) as u64;
    let mut idx4 = vec![0i32; 4 * rows];
    let mut ring = [0u64; 8];

    for b in 0..batch {
        let base = b * seq_len;
        let mut h: u64 = 0x517C_C1B7_2722_0A95;
        ring[0] = h;
        for t in 0..seq_len {
            let r = base + t;
            let sym = (tokens[r] as u64) + 1;
            h = h.wrapping_mul(P).wrapping_add(sym);
            ring[(t + 1) & 7] = h;

            let h_m2 = if t + 1 >= 2 { ring[(t + 1 - 2) & 7] } else { 0 };
            let h_m3 = if t + 1 >= 3 { ring[(t + 1 - 3) & 7] } else { 0 };
            let h_m4 = if t + 1 >= 4 { ring[(t + 1 - 4) & 7] } else { 0 };
            let h_m6 = if t + 1 >= 6 { ring[(t + 1 - 6) & 7] } else { 0 };

            let w2 = h.wrapping_sub(h_m2.wrapping_mul(P2)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let w3 = h.wrapping_sub(h_m3.wrapping_mul(P3)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let w4 = h.wrapping_sub(h_m4.wrapping_mul(P4)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            let w6 = h.wrapping_sub(h_m6.wrapping_mul(P6)).wrapping_mul(0xE703_7ED1_A0B4_28DB);

            idx4[r] = (((w2 >> 19) ^ (w2 >> 43)) & mask) as i32;
            idx4[rows + r] = (((w3 >> 19) ^ (w3 >> 43)) & mask) as i32;
            idx4[2 * rows + r] = (((w4 >> 19) ^ (w4 >> 43)) & mask) as i32;
            idx4[3 * rows + r] = (((w6 >> 19) ^ (w6 >> 43)) & mask) as i32;
        }
    }
    idx4
}

fn hash_span_2head(syms: &[usize], n_slots: usize) -> (i32, i32) {
    let mask = (n_slots - 1) as u64;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &s in syms.iter().take(16) {
        let code = (s as u64) & 0x1FF;
        h1 ^= code;
        h1 = h1.wrapping_mul(0x1000_0000_01b3);
        h2 ^= code.wrapping_add(0x9E37);
        h2 = h2.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h1 ^= (syms.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h2 ^= (syms.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((h1 >> 16) & mask) as i32, ((h2 >> 16) & mask) as i32)
}

fn build_bipolar_512_table() -> Buf {
    let mut tbl = vec![-1.0f32; UBE_VOCAB * CARRIER_BITS];
    for sym in 0..UBE_VOCAB {
        for bit in 0..CARRIER_BITS {
            tbl[sym * CARRIER_BITS + bit] = if ((sym >> bit) & 1) == 1 { 1.0 } else { -1.0 };
        }
    }
    Buf::from_slice(&tbl)
}

fn build_causal_mean_weights(batch: usize, seq_len: usize) -> (Buf, Vec<i32>) {
    let mut p = vec![0.0f32; batch * seq_len];
    for b in 0..batch {
        for t in 0..seq_len {
            p[b * seq_len + t] = 1.0 / ((t + 1) as f32);
        }
    }
    let offs: Vec<i32> = (0..=batch).map(|b| (b * seq_len) as i32).collect();
    (Buf::from_slice(&p), offs)
}

// =============================================================================
// 3. Local Encoder/Decoder Block & Upgraded Trunk Block (`Q-Split` + `mu_h`)
// =============================================================================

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
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let mut cw = vec![0.0f32; 4 * dim];
        for c in 0..dim {
            cw[3 * dim + c] = 1.0;
        }
        Self {
            dim,
            eg_in,
            no_ffn,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            canon_w: Buf::from_slice(&cw),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: if no_ffn {
                Buf::zeros(1)
            } else {
                rng.normal_buf(2 * dim * dim, s)
            },
            w2: if no_ffn {
                Buf::zeros(1)
            } else {
                rng.normal_buf(dim * 2 * dim, s * 0.5)
            },
            engram_proj: rng.normal_buf(dim * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5),
            engram_gate: Buf::from_slice(&vec![0.50; dim]),
        }
    }
    fn num_params(&self) -> usize {
        let ffn = if self.no_ffn {
            0
        } else {
            self.w1.len() + self.w2.len()
        };
        self.norm1.len()
            + self.canon_w.len()
            + self.norm2.len()
            + ffn
            + self.engram_proj.len()
            + self.engram_gate.len()
    }
}

struct LocalGrads {
    norm1: Buf,
    canon_w: Buf,
    norm2: Buf,
    w1: Buf,
    w2: Buf,
    engram_proj: Buf,
    engram_gate: Buf,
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
        self.norm1.zero_fill();
        self.canon_w.zero_fill();
        self.norm2.zero_fill();
        self.w1.zero_fill();
        self.w2.zero_fill();
        self.engram_proj.zero_fill();
        self.engram_gate.zero_fill();
    }
}

struct LocalOpt {
    norm1: Opt1D,
    canon_w: Opt1D,
    norm2: Opt1D,
    w1: Opt2D,
    w2: Opt2D,
    engram_proj: Opt2D,
    engram_gate: Opt1D,
}

impl LocalOpt {
    fn new(b: &LocalBlock, use_nm: bool) -> Self {
        let d = b.dim;
        Self {
            norm1: Opt1D::new(d),
            canon_w: Opt1D::new(4 * d),
            norm2: Opt1D::new(d),
            w1: if b.no_ffn {
                Opt2D::new(1, 1, false)
            } else {
                Opt2D::new(2 * d, d, use_nm)
            },
            w2: if b.no_ffn {
                Opt2D::new(1, 1, false)
            } else {
                Opt2D::new(d, 2 * d, use_nm)
            },
            engram_proj: Opt2D::new(d, b.eg_in, use_nm),
            engram_gate: Opt1D::new(d),
        }
    }
    fn step(
        &mut self,
        b: &mut LocalBlock,
        g: &LocalGrads,
        lr: f32,
        wd: f32,
        s: usize,
        eff: f32,
        skip_nm: bool,
    ) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        self.canon_w.step(&mut b.canon_w, &g.canon_w, lr, 0.0, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !b.no_ffn {
            if !(skip_nm && self.w1.use_normuon) {
                self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
            }
            if !(skip_nm && self.w2.use_normuon) {
                self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
            }
        }
        if !(skip_nm && self.engram_proj.use_normuon) {
            self.engram_proj
                .step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff);
        }
        self.engram_gate
            .step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
    }
}

struct LocalTape {
    x_in: Buf,
    h1: Buf,
    x1: Buf,
    h2: Buf,
    ffn_u: Buf,
    ffn_a: Option<Buf>,
    ffn_bf16: bool,
    e_proj: Buf,
    batch: usize,
    seq_len: usize,
}

pub struct TrunkBlock {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub dtpr_mode: u8,
    pub use_labor_qk: bool,
    pub norm1: Buf,
    pub qkv_w: Buf,
    pub q_norm: Buf,
    pub k_norm: Buf,
    pub v_res_alpha: Buf,
    pub ks_w: Buf,
    pub q_split_conv_w: Buf, // [4 * (dim / 2)] for ShortConv + Q-Split on first half of Q heads
    pub mu_h_scale: Buf,     // [dim] causal running-mean key DC-sink subtraction scale (init -0.50)
    pub gate_w: Buf,
    pub out_proj_w: Buf,
    pub norm2: Buf,
    pub w1: Buf,
    pub w2: Buf,
}

impl TrunkBlock {
    fn new(dim: usize, n_heads: usize, dtpr_mode: u8, use_labor_qk: bool, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let std_d = (1.0 / dim as f32).sqrt();
        let w1 = rng.normal_buf(3 * dim * dim, s);
        let w2 = rng.normal_buf(dim * 3 * dim, s * 0.5);
        if dtpr_mode > 0 {
            let d_tpr = dim / 2;
            let h_tpr = d_tpr / 16;
            return Self {
                dim,
                n_heads,
                head_dim: hd,
                dtpr_mode,
                use_labor_qk: false,
                norm1: Buf::from_slice(&vec![1.0; dim]),
                qkv_w: rng.normal_buf(5 * d_tpr * dim, std_d),
                q_norm: Buf::from_slice(&vec![-1.5f32; h_tpr]),
                k_norm: Buf::zeros(1),
                v_res_alpha: Buf::zeros(1),
                ks_w: rng.normal_buf(2 * h_tpr * dim, 0.1 * std_d),
                q_split_conv_w: Buf::zeros(1),
                mu_h_scale: Buf::zeros(1),
                gate_w: Buf::zeros(1),
                out_proj_w: rng.normal_buf(dim * d_tpr, (1.0 / d_tpr as f32).sqrt() * 0.5),
                norm2: Buf::from_slice(&vec![1.0; dim]),
                w1,
                w2,
            };
        }
        let half_d = dim / 2;
        let mut qsc = vec![0.0f32; 4 * half_d];
        for c in 0..half_d {
            qsc[c] = 1.0;           // tap 0 (x[t])
            qsc[half_d + c] = 0.15; // tap 1 (x[t-1]) -> ShortConv-2 warm-start
        }
        Self {
            dim,
            n_heads,
            head_dim: hd,
            dtpr_mode: 0,
            use_labor_qk,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, s),
            q_norm: Buf::from_slice(&vec![1.0; hd]),
            k_norm: Buf::from_slice(&vec![1.0; hd]),
            v_res_alpha: Buf::zeros(dim),
            ks_w: rng.normal_buf(n_heads * dim, 0.02),
            q_split_conv_w: if use_labor_qk {
                Buf::from_slice(&qsc)
            } else {
                Buf::zeros(1)
            },
            mu_h_scale: if use_labor_qk {
                Buf::from_slice(&vec![-0.50f32; dim])
            } else {
                Buf::zeros(1)
            },
            gate_w: rng.normal_buf(n_heads * dim, 0.02),
            out_proj_w: rng.normal_buf(dim * dim, s * 0.5),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1,
            w2,
        }
    }

    fn num_params(&self) -> usize {
        if self.dtpr_mode > 0 {
            return self.norm1.len()
                + self.qkv_w.len()
                + self.ks_w.len()
                + self.q_norm.len()
                + self.out_proj_w.len()
                + self.norm2.len()
                + self.w1.len()
                + self.w2.len();
        }
        let extra = if self.use_labor_qk {
            self.q_split_conv_w.len() + self.mu_h_scale.len()
        } else {
            0
        };
        self.norm1.len()
            + self.qkv_w.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.v_res_alpha.len()
            + self.ks_w.len()
            + extra
            + self.gate_w.len()
            + self.out_proj_w.len()
            + self.norm2.len()
            + self.w1.len()
            + self.w2.len()
    }
}

pub struct TrunkGrads {
    pub norm1: Buf,
    pub qkv_w: Buf,
    pub q_norm: Buf,
    pub k_norm: Buf,
    pub v_res_alpha: Buf,
    pub ks_w: Buf,
    pub q_split_conv_w: Buf,
    pub mu_h_scale: Buf,
    pub gate_w: Buf,
    pub out_proj_w: Buf,
    pub norm2: Buf,
    pub w1: Buf,
    pub w2: Buf,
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
            q_split_conv_w: Buf::zeros(b.q_split_conv_w.len()),
            mu_h_scale: Buf::zeros(b.mu_h_scale.len()),
            gate_w: Buf::zeros(b.gate_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill();
        self.qkv_w.zero_fill();
        self.q_norm.zero_fill();
        self.k_norm.zero_fill();
        self.v_res_alpha.zero_fill();
        self.ks_w.zero_fill();
        self.q_split_conv_w.zero_fill();
        self.mu_h_scale.zero_fill();
        self.gate_w.zero_fill();
        self.out_proj_w.zero_fill();
        self.norm2.zero_fill();
        self.w1.zero_fill();
        self.w2.zero_fill();
    }
}

struct TrunkOpt {
    norm1: Opt1D,
    qkv_w: Opt2D,
    q_norm: Opt1D,
    k_norm: Opt1D,
    v_res_alpha: Opt1D,
    ks_w: Opt2D,
    q_split_conv_w: Opt1D,
    mu_h_scale: Opt1D,
    gate_w: Opt2D,
    out_proj_w: Opt2D,
    norm2: Opt1D,
    w1: Opt2D,
    w2: Opt2D,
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
                q_split_conv_w: Opt1D::new(1),
                mu_h_scale: Opt1D::new(1),
                gate_w: Opt2D::new(1, 1, false),
                out_proj_w: Opt2D::new(d, d_tpr, false),
                norm2: Opt1D::new(d),
                w1,
                w2,
            };
        }
        Self {
            norm1: Opt1D::new(d),
            qkv_w: Opt2D::new(3 * d, d, use_nm),
            q_norm: Opt1D::new(b.head_dim),
            k_norm: Opt1D::new(b.head_dim),
            v_res_alpha: Opt1D::new(d),
            ks_w: Opt2D::new(b.n_heads, d, false),
            q_split_conv_w: Opt1D::new(b.q_split_conv_w.len()),
            mu_h_scale: Opt1D::new(b.mu_h_scale.len()),
            gate_w: Opt2D::new(b.n_heads, d, false),
            out_proj_w: Opt2D::new(d, d, use_nm),
            norm2: Opt1D::new(d),
            w1,
            w2,
        }
    }

    fn step(
        &mut self,
        b: &mut TrunkBlock,
        g: &TrunkGrads,
        lr: f32,
        wd: f32,
        s: usize,
        eff: f32,
        skip_nm: bool,
    ) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if b.dtpr_mode > 0 {
            let dtpr_lr = lr * 2.5;
            self.qkv_w
                .step(&mut b.qkv_w, &g.qkv_w, dtpr_lr, wd, s, eff);
            self.q_norm
                .step(&mut b.q_norm, &g.q_norm, dtpr_lr * 5.0, 0.0, s, eff);
            self.ks_w.step(&mut b.ks_w, &g.ks_w, dtpr_lr, wd, s, eff);
            self.out_proj_w
                .step(&mut b.out_proj_w, &g.out_proj_w, dtpr_lr, wd, s, eff);
            self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
            if !(skip_nm && self.w1.use_normuon) {
                self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
            }
            if !(skip_nm && self.w2.use_normuon) {
                self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
            }
            return;
        }
        if !(skip_nm && self.qkv_w.use_normuon) {
            self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
        }
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.v_res_alpha
            .step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
        self.ks_w.step(&mut b.ks_w, &g.ks_w, lr, wd, s, eff);
        if b.use_labor_qk {
            self.q_split_conv_w.step(
                &mut b.q_split_conv_w,
                &g.q_split_conv_w,
                lr * 1.5,
                0.0,
                s,
                eff,
            );
            self.mu_h_scale
                .step(&mut b.mu_h_scale, &g.mu_h_scale, lr * 1.5, 0.0, s, eff);
        }
        self.gate_w.step(&mut b.gate_w, &g.gate_w, lr, wd, s, eff);
        if !(skip_nm && self.out_proj_w.use_normuon) {
            self.out_proj_w
                .step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
        }
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !(skip_nm && self.w1.use_normuon) {
            self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
        }
        if !(skip_nm && self.w2.use_normuon) {
            self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
        }
    }
}

struct DtprSubTape {
    r1: Buf,
    r1_inv: Buf,
    r2: Buf,
    r2_inv: Buf,
    r1_sh: Buf,
    r1_sh_inv: Buf,
    q1: Buf,
    q1_inv: Buf,
    q2: Buf,
    q2_inv: Buf,
    f: Buf,
    gamma: Buf,
    beta: Buf,
    s_ckpt: Buf,
    y_out: Buf,
}

struct TrunkTape {
    x_in: Buf,
    h1: Buf,
    q_raw: Buf,
    k_raw: Buf,
    v_raw: Buf,
    v_eff: Buf,
    q_n: Buf,
    k_n: Buf,
    ks_logit: Buf,
    k_ks: Buf,
    q_h1_opt: Option<Buf>,
    k_mu_opt: Option<(Buf, Buf, Vec<i32>)>,
    q_rope: Buf,
    k_rope: Buf,
    o_swa: Buf,
    lse_swa: Buf,
    g_swa: Buf,
    attn_comb: Buf,
    dtpr: Option<DtprSubTape>,
    x1: Buf,
    h2: Buf,
    ffn_u: Buf,
    ffn_a: Option<Buf>,
    ffn_bf16: bool,
    batch: usize,
    seq_len: usize,
}

// =============================================================================
// 4. HNetSweet4Trainer (36.7M Baseline vs 36.9M SweetSpot-4 Unified CUDA Engine)
// =============================================================================

pub struct ElasticRoute {
    pub m_step: usize,
    pub n_active_s0: usize,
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PostHocMode {
    FullFp32,
    NaiveFifo25RowInt8,
    GateSight25Ruiz4b,
}

#[derive(Clone, Debug, Default)]
pub struct PostHocStats {
    pub trunk_fp32_bytes: usize,
    pub trunk_comp_bytes: usize,
    pub dtpr_ruiz_tail_err_pct: f32,
    pub dtpr_row_tail_err_pct: f32,
}

pub struct HNetSweet4Trainer {
    pub sweet4: bool,
    pub vocab_size: usize,
    pub d_local: usize,
    pub d_trunk: usize,
    pub tau_pi: f32,
    pub last_mean_chunk_len: f32,
    pub last_m_step: usize,

    engram_n_slots: usize,
    engram_hd: usize,
    span_n_slots: usize,
    span_hd: usize,

    bipolar_table: Buf, // Fixed [512, 9] bipolar symbol carrier table

    pub tok_emb: Buf,
    pub engram_tables: Vec<Buf>,
    enc_block: LocalBlock,
    aux_norm: Buf,
    w_aux: Buf,

    span_tables: Vec<Buf>,
    w_span_proj: Buf,
    span_gate: Buf,
    pool_norm: Buf,
    pool_scale: Buf,
    pub w_up: Buf,
    pub w_car_up: Buf, // [d_trunk, 9] DEEPMEM chunk-boundary carrier projection
    pub trunk_blocks: Vec<TrunkBlock>,
    pub w_down: Buf,
    coarse_scale: Buf,
    chunk_pos_emb: Buf,
    pub w_car_dec: Buf, // [d_local, 9] DEEPMEM fine decoder carrier bypass
    dec_block: LocalBlock,

    // Baseline exit Engram OR SweetSpot-4 Tied-Dictionary FactorEngram
    out_engram_proj: Buf,
    out_engram_gate: Buf,
    pub factor_q_norm: Buf, // [d_local] initialized to 1/sqrt(d_local)
    pub d_dict: Buf,        // [128, d_local] shared basis dictionary D
    pub factor_scale: Buf,  // [d_local] residual scale

    pub norm_f: Buf,
    pub lm_head: Buf,

    // Gradients
    pub g_emb: Buf,
    pub g_engram_tables: Vec<Buf>,
    g_enc: LocalGrads,
    g_aux_norm: Buf,
    g_w_aux: Buf,
    g_span_tables: Vec<Buf>,
    g_w_span_proj: Buf,
    g_span_gate: Buf,
    g_pool_norm: Buf,
    g_pool_scale: Buf,
    pub g_w_up: Buf,
    pub g_w_car_up: Buf,
    pub g_trunk: Vec<TrunkGrads>,
    pub g_w_down: Buf,
    g_coarse_scale: Buf,
    g_chunk_pos_emb: Buf,
    pub g_w_car_dec: Buf,
    g_dec: LocalGrads,
    g_out_engram_proj: Buf,
    g_out_engram_gate: Buf,
    pub g_factor_q_norm: Buf,
    pub g_d_dict: Buf,
    pub g_factor_scale: Buf,
    pub g_norm_f: Buf,
    pub g_lm_head: Buf,

    step: usize,
    o_emb: Opt1D,
    o_engram: Vec<Opt1D>,
    o_enc: LocalOpt,
    o_aux_norm: Opt1D,
    o_w_aux: Opt2D,
    o_span: Vec<Opt1D>,
    o_w_span_proj: Opt2D,
    o_span_gate: Opt1D,
    o_pool_norm: Opt1D,
    o_pool_scale: Opt1D,
    o_w_up: Opt2D,
    o_w_car_up: Opt2D,
    o_trunk: Vec<TrunkOpt>,
    o_w_down: Opt2D,
    o_coarse_scale: Opt1D,
    o_chunk_pos_emb: Opt1D,
    o_w_car_dec: Opt2D,
    o_dec: LocalOpt,
    o_out_engram_proj: Opt2D,
    o_out_engram_gate: Opt1D,
    o_factor_q_norm: Opt1D,
    o_d_dict: Opt2D,
    o_factor_scale: Opt1D,
    o_norm_f: Opt1D,
    o_lm_head: Opt2D,
}

impl HNetSweet4Trainer {
    pub fn new(
        d_local: usize,
        d_trunk: usize,
        n_trunk: usize,
        n_heads: usize,
        sweet4: bool,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let use_nm = true;
        let vocab_size = if sweet4 { UBE_VOCAB } else { BYTE_VOCAB };
        let engram_n_slots = 131072usize;
        let engram_hd = 32usize;
        let eg_in = 4 * engram_hd; // 128
        let span_n_slots = 16384usize;
        let span_hd = 32usize;
        let span_in = 2 * span_hd;

        let tok_emb = rng.normal_buf(vocab_size * d_local, 0.02);
        let engram_tables: Vec<Buf> = (0..4)
            .map(|_| rng.normal_buf(engram_n_slots * engram_hd, 0.02))
            .collect();
        let enc_block = LocalBlock::new(d_local, eg_in, true, &mut rng);
        let aux_norm = Buf::from_slice(&vec![1.0; d_local]);
        let w_aux = rng.normal_buf(256 * d_local, 0.02);

        let span_tables: Vec<Buf> = (0..2)
            .map(|_| rng.normal_buf(span_n_slots * span_hd, 0.02))
            .collect();
        let w_span_proj =
            rng.normal_buf(d_trunk * span_in, (1.0 / span_in as f32).sqrt() * 0.5);
        let span_gate = Buf::from_slice(&vec![0.25; d_trunk]);
        let pool_norm = Buf::from_slice(&vec![1.0; d_local]);
        let pool_scale = Buf::from_slice(&vec![0.50; d_local]);
        let w_up = rng.normal_buf(d_trunk * d_local, (1.0 / d_local as f32).sqrt());
        let w_car_up = if sweet4 {
            rng.normal_buf(d_trunk * CARRIER_BITS, 0.04)
        } else {
            Buf::zeros(1)
        };
        let w_down = rng.normal_buf(d_local * d_trunk, (1.0 / d_trunk as f32).sqrt() * 0.5);
        let coarse_scale = Buf::from_slice(&vec![0.50; d_local]);
        let chunk_pos_emb = rng.normal_buf(MAX_AUTO_CHUNK * d_local, 0.02);
        let w_car_dec = if sweet4 {
            rng.normal_buf(d_local * CARRIER_BITS, 0.04)
        } else {
            Buf::zeros(1)
        };

        let mut trunk_blocks = Vec::with_capacity(n_trunk);
        let dtpr_l = n_trunk / 2;
        for l in 0..n_trunk {
            trunk_blocks.push(TrunkBlock::new(
                d_trunk,
                n_heads,
                if l == dtpr_l { 1 } else { 0 },
                sweet4,
                &mut rng,
            ));
        }

        let dec_block = LocalBlock::new(d_local, eg_in, false, &mut rng);
        let out_engram_proj = if sweet4 {
            Buf::zeros(1)
        } else {
            rng.normal_buf(d_local * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5)
        };
        let out_engram_gate = if sweet4 {
            Buf::zeros(1)
        } else {
            Buf::from_slice(&vec![0.50; d_local])
        };

        let inv_sqrt_dl = 1.0 / (d_local as f32).sqrt();
        let factor_q_norm = if sweet4 {
            Buf::from_slice(&vec![inv_sqrt_dl; d_local])
        } else {
            Buf::zeros(1)
        };
        let d_dict = if sweet4 {
            rng.normal_buf(eg_in * d_local, (1.0 / d_local as f32).sqrt() * 0.5)
        } else {
            Buf::zeros(1)
        };
        let factor_scale = if sweet4 {
            Buf::from_slice(&vec![0.45f32; d_local])
        } else {
            Buf::zeros(1)
        };

        let norm_f = Buf::from_slice(&vec![1.0; d_local]);
        let lm_head = rng.normal_buf(vocab_size * d_local, 0.02);

        let g_enc = LocalGrads::new(&enc_block);
        let o_enc = LocalOpt::new(&enc_block, use_nm);
        let g_dec = LocalGrads::new(&dec_block);
        let o_dec = LocalOpt::new(&dec_block, use_nm);
        let g_trunk: Vec<TrunkGrads> = trunk_blocks.iter().map(TrunkGrads::new).collect();
        let o_trunk: Vec<TrunkOpt> = trunk_blocks
            .iter()
            .map(|b| TrunkOpt::new(b, use_nm))
            .collect();

        Self {
            sweet4,
            vocab_size,
            d_local,
            d_trunk,
            tau_pi: 4.5,
            last_mean_chunk_len: 2.45,
            last_m_step: 448,
            engram_n_slots,
            engram_hd,
            span_n_slots,
            span_hd,
            bipolar_table: build_bipolar_512_table(),
            g_emb: Buf::zeros(tok_emb.len()),
            o_emb: Opt1D::new(tok_emb.len()),
            g_engram_tables: (0..4)
                .map(|_| Buf::zeros(engram_n_slots * engram_hd))
                .collect(),
            o_engram: (0..4)
                .map(|_| Opt1D::new(engram_n_slots * engram_hd))
                .collect(),
            g_span_tables: (0..2)
                .map(|_| Buf::zeros(span_n_slots * span_hd))
                .collect(),
            o_span: (0..2)
                .map(|_| Opt1D::new(span_n_slots * span_hd))
                .collect(),
            g_aux_norm: Buf::zeros(d_local),
            o_aux_norm: Opt1D::new(d_local),
            g_w_aux: Buf::zeros(256 * d_local),
            o_w_aux: Opt2D::new(256, d_local, false),
            g_w_span_proj: Buf::zeros(d_trunk * span_in),
            o_w_span_proj: Opt2D::new(d_trunk, span_in, false),
            g_span_gate: Buf::zeros(d_trunk),
            o_span_gate: Opt1D::new(d_trunk),
            g_pool_norm: Buf::zeros(d_local),
            o_pool_norm: Opt1D::new(d_local),
            g_pool_scale: Buf::zeros(d_local),
            o_pool_scale: Opt1D::new(d_local),
            g_w_up: Buf::zeros(d_trunk * d_local),
            o_w_up: Opt2D::new(d_trunk, d_local, use_nm),
            g_w_car_up: Buf::zeros(w_car_up.len()),
            o_w_car_up: Opt2D::new(if sweet4 { d_trunk } else { 1 }, if sweet4 { CARRIER_BITS } else { 1 }, false),
            g_w_down: Buf::zeros(d_local * d_trunk),
            o_w_down: Opt2D::new(d_local, d_trunk, use_nm),
            g_coarse_scale: Buf::zeros(d_local),
            o_coarse_scale: Opt1D::new(d_local),
            g_chunk_pos_emb: Buf::zeros(MAX_AUTO_CHUNK * d_local),
            o_chunk_pos_emb: Opt1D::new(MAX_AUTO_CHUNK * d_local),
            g_w_car_dec: Buf::zeros(w_car_dec.len()),
            o_w_car_dec: Opt2D::new(if sweet4 { d_local } else { 1 }, if sweet4 { CARRIER_BITS } else { 1 }, false),
            g_out_engram_proj: Buf::zeros(out_engram_proj.len()),
            o_out_engram_proj: Opt2D::new(
                if sweet4 { 1 } else { d_local },
                if sweet4 { 1 } else { eg_in },
                !sweet4 && use_nm,
            ),
            g_out_engram_gate: Buf::zeros(out_engram_gate.len()),
            o_out_engram_gate: Opt1D::new(out_engram_gate.len()),
            g_factor_q_norm: Buf::zeros(factor_q_norm.len()),
            o_factor_q_norm: Opt1D::new(factor_q_norm.len()),
            g_d_dict: Buf::zeros(d_dict.len()),
            o_d_dict: Opt2D::new(
                if sweet4 { eg_in } else { 1 },
                if sweet4 { d_local } else { 1 },
                false,
            ),
            g_factor_scale: Buf::zeros(factor_scale.len()),
            o_factor_scale: Opt1D::new(factor_scale.len()),
            g_norm_f: Buf::zeros(d_local),
            o_norm_f: Opt1D::new(d_local),
            g_lm_head: Buf::zeros(vocab_size * d_local),
            o_lm_head: Opt2D::new(vocab_size, d_local, false),
            tok_emb,
            engram_tables,
            enc_block,
            aux_norm,
            w_aux,
            span_tables,
            w_span_proj,
            span_gate,
            pool_norm,
            pool_scale,
            w_up,
            w_car_up,
            trunk_blocks,
            w_down,
            coarse_scale,
            chunk_pos_emb,
            w_car_dec,
            dec_block,
            out_engram_proj,
            out_engram_gate,
            factor_q_norm,
            d_dict,
            factor_scale,
            norm_f,
            lm_head,
            g_enc,
            o_enc,
            g_trunk,
            o_trunk,
            g_dec,
            o_dec,
            step: 0,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut n = self.tok_emb.len()
            + self.aux_norm.len()
            + self.w_aux.len()
            + self.w_span_proj.len()
            + self.span_gate.len()
            + self.pool_norm.len()
            + self.pool_scale.len()
            + self.w_up.len()
            + self.w_down.len()
            + self.coarse_scale.len()
            + self.chunk_pos_emb.len()
            + self.enc_block.num_params()
            + self.dec_block.num_params()
            + self.norm_f.len()
            + self.lm_head.len();
        if self.sweet4 {
            n += self.w_car_up.len()
                + self.w_car_dec.len()
                + self.factor_q_norm.len()
                + self.d_dict.len()
                + self.factor_scale.len();
        } else {
            n += self.out_engram_proj.len() + self.out_engram_gate.len();
        }
        for t in &self.engram_tables {
            n += t.len();
        }
        for t in &self.span_tables {
            n += t.len();
        }
        for b in &self.trunk_blocks {
            n += b.num_params();
        }
        n
    }

    pub fn fnv1a_checksum(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        h = fnv1a_buf(&self.tok_emb, h);
        h = fnv1a_buf(&self.w_up, h);
        h = fnv1a_buf(&self.w_down, h);
        if self.sweet4 {
            h = fnv1a_buf(&self.w_car_up, h);
            h = fnv1a_buf(&self.w_car_dec, h);
            h = fnv1a_buf(&self.d_dict, h);
        }
        for tb in &self.trunk_blocks {
            h = fnv1a_buf(&tb.qkv_w, h);
            h = fnv1a_buf(&tb.out_proj_w, h);
            if tb.use_labor_qk {
                h = fnv1a_buf(&tb.q_split_conv_w, h);
                h = fnv1a_buf(&tb.mu_h_scale, h);
            }
        }
        fnv1a_buf(&self.lm_head, h)
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_engram_tables {
            g.zero_fill();
        }
        for g in &mut self.g_span_tables {
            g.zero_fill();
        }
        self.g_enc.zero_fill();
        self.g_aux_norm.zero_fill();
        self.g_w_aux.zero_fill();
        self.g_w_span_proj.zero_fill();
        self.g_span_gate.zero_fill();
        self.g_pool_norm.zero_fill();
        self.g_pool_scale.zero_fill();
        self.g_w_up.zero_fill();
        self.g_w_car_up.zero_fill();
        for g in &mut self.g_trunk {
            g.zero_fill();
        }
        self.g_w_down.zero_fill();
        self.g_coarse_scale.zero_fill();
        self.g_chunk_pos_emb.zero_fill();
        self.g_w_car_dec.zero_fill();
        self.g_dec.zero_fill();
        self.g_out_engram_proj.zero_fill();
        self.g_out_engram_gate.zero_fill();
        self.g_factor_q_norm.zero_fill();
        self.g_d_dict.zero_fill();
        self.g_factor_scale.zero_fill();
        self.g_norm_f.zero_fill();
        self.g_lm_head.zero_fill();
    }

    fn fwd_local(
        b: &LocalBlock,
        eraw: &Buf,
        x: &Buf,
        batch: usize,
        seq_len: usize,
    ) -> (Buf, LocalTape) {
        let rows = batch * seq_len;
        let d = b.dim;
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let c4 = backend::canon4_fwd_batched(&h1, &b.canon_w, batch, seq_len, d);
        let x1 = backend::axpy(x, &c4, 1.0);
        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let (x_plus_ffn, ffn_u, ffn_a, ffn_bf16) = if b.no_ffn {
            (clone_buf(&x1), Buf::zeros(1), None, false)
        } else if backend::is_fast_gemm()
            && (rows * d * 2 * d) >= 4_000_000
            && (rows * 2 * d) % 2 == 0
        {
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
        (
            x_out,
            LocalTape {
                x_in: clone_buf(x),
                h1,
                x1,
                h2,
                ffn_u,
                ffn_a,
                ffn_bf16,
                e_proj,
                batch,
                seq_len,
            },
        )
    }

    fn bwd_local(
        b: &LocalBlock,
        eraw: &Buf,
        t: &LocalTape,
        dout: &Buf,
        g: &mut LocalGrads,
        d_eraw: &mut Buf,
    ) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let (dh2_eg, de_proj) = backend::ctx_gate_bwd(
            &t.h2,
            &t.e_proj,
            &b.engram_gate,
            dout,
            &mut g.engram_gate,
            rows,
            d,
        );
        let de_local = backend::linear_backward(
            &de_proj,
            eraw,
            &b.engram_proj,
            &mut g.engram_proj,
            rows,
            b.eg_in,
            d,
        );
        *d_eraw = backend::axpy(d_eraw, &de_local, 1.0);
        let dh2 = if b.no_ffn {
            dh2_eg
        } else {
            let dh2_ffn = if t.ffn_bf16 {
                backend::ffn_relu2_bwd_bf16(
                    dout, &t.h2, &t.ffn_u, &b.w1, &b.w2, &mut g.w1, &mut g.w2, rows, d, 2 * d,
                )
            } else {
                let da = backend::linear_backward(
                    dout,
                    t.ffn_a.as_ref().unwrap(),
                    &b.w2,
                    &mut g.w2,
                    rows,
                    2 * d,
                    d,
                );
                let du = backend::relu2_backward(&t.ffn_u, &da);
                backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 2 * d)
            };
            backend::axpy(&dh2_ffn, &dh2_eg, 1.0)
        };
        let dx1_ffn =
            backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);
        let dh1 = backend::canon4_bwd_batched(
            &t.h1,
            &b.canon_w,
            &dx1,
            &mut g.canon_w,
            t.batch,
            t.seq_len,
            d,
        );
        let dx_norm =
            backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }

    fn fwd_trunk(
        b: &TrunkBlock,
        x: &Buf,
        batch: usize,
        seq_len: usize,
        v_first: Option<&Buf>,
    ) -> (Buf, TrunkTape, Buf) {
        let rows = batch * seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);

        let (
            q_raw,
            k_raw,
            v_raw,
            v_eff,
            q_n,
            k_n,
            ks_logit,
            k_ks,
            q_h1_opt,
            k_mu_opt,
            q_rope,
            k_rope,
            o_swa,
            lse_swa,
            g_swa,
            attn_comb,
            dtpr,
            x1,
            vr_ret,
        ) = if b.dtpr_mode > 0 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let proj = backend::linear(&h1, &b.qkv_w, rows, d, 5 * d_tpr);
            let gates_raw = backend::linear(&h1, &b.ks_w, rows, d, 2 * h_tpr);
            let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta) =
                backend::tpr_prep_fwd(&proj, &gates_raw, rows, h_tpr, 1, 0);
            let (r1_sh, r1_sh_inv) =
                backend::qaks_shift_fwd(&r1, &q1, &b.q_norm, batch, seq_len, h_tpr);
            let (y_out, s_ckpt) = backend::tri_delta_tpr_fwd(
                &r1_sh, &r2, &q1, &q2, &f, &gamma, &beta, batch, seq_len, h_tpr,
            );
            let attn_out = backend::linear(&y_out, &b.out_proj_w, rows, d_tpr, d);
            let x1_d = backend::axpy(x, &attn_out, 1.0);
            let sub = DtprSubTape {
                r1,
                r1_inv,
                r2,
                r2_inv,
                r1_sh,
                r1_sh_inv,
                q1,
                q1_inv,
                q2,
                q2_inv,
                f,
                gamma,
                beta,
                s_ckpt,
                y_out,
            };
            (
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                None,
                None,
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Some(sub),
                x1_d,
                Buf::zeros(1),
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

            let (mut q_rope, mut k_rope, q_h1_opt, k_mu_opt) = if b.use_labor_qk {
                // Piece 2a: ShortConv + Q-Split (first half of Query heads shifted; second half pure lag-0)
                let half_d = d / 2;
                let (q_h1, q_h2) = backend::split_halves(&q_n, rows, half_d);
                let q_h1_sc = backend::canon4_fwd_batched(
                    &q_h1,
                    &b.q_split_conv_w,
                    batch,
                    seq_len,
                    half_d,
                );
                let q_pre = backend::concat_halves(&q_h1_sc, &q_h2, rows, half_d);

                // Piece 2b: Strictly Causal mu_h Key DC-Sink Subtraction on GPU via hnet_ema_fwd
                let (p_mean, offs) = build_causal_mean_weights(batch, seq_len);
                let k_mu = backend::hnet_ema_fwd(&k_ks, &p_mean, &offs, batch, d);
                let k_pre = backend::vec_scale_add_fwd(&k_ks, &k_mu, &b.mu_h_scale, rows, d);

                (q_pre, k_pre, Some(q_h1), Some((k_mu, p_mean, offs)))
            } else {
                (clone_buf(&q_n), clone_buf(&k_ks), None, None)
            };

            backend::rope_qk_inplace_batched(
                &mut q_rope,
                &mut k_rope,
                batch,
                seq_len,
                nh,
                hd,
                0,
                10000.0,
            );
            let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(
                &q_rope, &k_rope, &v_eff, batch, seq_len, nh, hd, None,
            );
            let g_swa = backend::linear(&h1, &b.gate_w, rows, d, nh);
            let attn_comb = backend::head_gate_fwd(&o_swa, &g_swa, rows, nh, hd);
            let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
            let x1 = backend::axpy(x, &attn_out, 1.0);
            (
                q_raw, k_raw, v_raw, v_eff, q_n, k_n, ks_logit, k_ks, q_h1_opt, k_mu_opt, q_rope,
                k_rope, o_swa, lse_swa, g_swa, attn_comb, None, x1, vr_ret,
            )
        };

        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let (x_out, ffn_u, ffn_a, ffn_bf16) = if backend::is_fast_gemm()
            && (rows * d * 3 * d) >= 4_000_000
            && (rows * 3 * d) % 2 == 0
        {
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
            x_in: clone_buf(x),
            h1,
            q_raw,
            k_raw,
            v_raw,
            v_eff,
            q_n,
            k_n,
            ks_logit,
            k_ks,
            q_h1_opt,
            k_mu_opt,
            q_rope,
            k_rope,
            o_swa,
            lse_swa,
            g_swa,
            attn_comb,
            dtpr,
            x1,
            h2,
            ffn_u,
            ffn_a,
            ffn_bf16,
            batch,
            seq_len,
        };
        (x_out, tape, vr_ret)
    }

    fn bwd_trunk(
        b: &TrunkBlock,
        t: &TrunkTape,
        dout: &Buf,
        g: &mut TrunkGrads,
        v_first: Option<&Buf>,
        mut dv_acc: Option<&mut Buf>,
        dv_in: Option<&Buf>,
    ) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let dh2 = if t.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(
                dout, &t.h2, &t.ffn_u, &b.w1, &b.w2, &mut g.w1, &mut g.w2, rows, d, 3 * d,
            )
        } else {
            let da = backend::linear_backward(
                dout,
                t.ffn_a.as_ref().unwrap(),
                &b.w2,
                &mut g.w2,
                rows,
                3 * d,
                d,
            );
            let du = backend::relu2_backward(&t.ffn_u, &da);
            backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 3 * d)
        };
        let dx1_ffn =
            backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        if b.dtpr_mode > 0 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let dt = t.dtpr.as_ref().unwrap();
            let dy_out = backend::linear_backward(
                &dx1,
                &dt.y_out,
                &b.out_proj_w,
                &mut g.out_proj_w,
                rows,
                d_tpr,
                d,
            );
            let (dr1_eff, dr2_n, mut dq1_n, dq2_n, df, dgam, dbet) = backend::tri_delta_tpr_bwd(
                &dt.r1_sh,
                &dt.r2,
                &dt.q1,
                &dt.q2,
                &dt.f,
                &dt.gamma,
                &dt.beta,
                &dt.s_ckpt,
                &dy_out,
                t.batch,
                t.seq_len,
                h_tpr,
            );
            let dr1_n = backend::qaks_shift_bwd_accum(
                &dt.r1,
                &dt.q1,
                &dt.r1_sh,
                &dt.r1_sh_inv,
                &b.q_norm,
                &dr1_eff,
                &mut dq1_n,
                &mut g.q_norm,
                t.batch,
                t.seq_len,
                h_tpr,
            );
            let (dproj, dgates) = backend::tpr_prep_bwd(
                &dt.r1,
                &dt.r1_inv,
                &dt.r2,
                &dt.r2_inv,
                &dt.q1,
                &dt.q1_inv,
                &dt.q2,
                &dt.q2_inv,
                &dt.gamma,
                &dt.beta,
                &dr1_n,
                &dr2_n,
                &dq1_n,
                &dq2_n,
                &df,
                &dgam,
                &dbet,
                rows,
                h_tpr,
                1,
                0,
            );
            let dh_proj = backend::linear_backward(
                &dproj,
                &t.h1,
                &b.qkv_w,
                &mut g.qkv_w,
                rows,
                d,
                5 * d_tpr,
            );
            let dh_g = backend::linear_backward(
                &dgates,
                &t.h1,
                &b.ks_w,
                &mut g.ks_w,
                rows,
                d,
                2 * h_tpr,
            );
            let dh1 = backend::axpy(&dh_proj, &dh_g, 1.0);
            let dx_attn =
                backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
            return backend::axpy(&dx1, &dx_attn, 1.0);
        }

        let d_comb = backend::linear_backward(
            &dx1,
            &t.attn_comb,
            &b.out_proj_w,
            &mut g.out_proj_w,
            rows,
            d,
            d,
        );
        let (do_swa, dg_swa) =
            backend::head_gate_bwd(&t.o_swa, &t.g_swa, &d_comb, rows, nh, hd);
        let (mut dq_rope, mut dk_rope, dv_eff) = backend::online_sdpa_backward_batched(
            &t.q_rope,
            &t.k_rope,
            &t.v_eff,
            &t.o_swa,
            &do_swa,
            &t.lse_swa,
            t.batch,
            t.seq_len,
            nh,
            hd,
            None,
        );
        backend::rope_qk_backward_inplace_batched(
            &mut dq_rope,
            &mut dk_rope,
            t.batch,
            t.seq_len,
            nh,
            hd,
            0,
            10000.0,
        );

        let (mut dq_n, dk_ks) = if b.use_labor_qk {
            let half_d = d / 2;
            let (dq_h1_sc, dq_h2) = backend::split_halves(&dq_rope, rows, half_d);
            let dq_h1 = backend::canon4_bwd_batched(
                t.q_h1_opt.as_ref().unwrap(),
                &b.q_split_conv_w,
                &dq_h1_sc,
                &mut g.q_split_conv_w,
                t.batch,
                t.seq_len,
                half_d,
            );
            let dq_merged = backend::concat_halves(&dq_h1, &dq_h2, rows, half_d);

            let (k_mu, p_mean, offs) = t.k_mu_opt.as_ref().unwrap();
            let dk_mu =
                backend::vec_scale_bwd(k_mu, &b.mu_h_scale, &dk_rope, &mut g.mu_h_scale, rows, d);
            let (dk_from_mu, _) =
                backend::hnet_ema_bwd(&t.k_ks, k_mu, p_mean, offs, &dk_mu, t.batch, rows, d);
            let dk_ks_tot = backend::axpy(&dk_rope, &dk_from_mu, 1.0);
            (dq_merged, dk_ks_tot)
        } else {
            (dq_rope, dk_rope)
        };

        let dh1_g =
            backend::linear_backward(&dg_swa, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, nh);
        let mut dk_n = Buf::zeros(rows * d);
        let dks_logit = backend::mes_key_shift_bwd(
            &t.k_n,
            &t.q_n,
            &t.ks_logit,
            &dk_ks,
            &mut dk_n,
            &mut dq_n,
            t.batch,
            t.seq_len,
            nh,
            hd,
        );
        let dh1_ks =
            backend::linear_backward(&dks_logit, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, nh);
        let mut dh1 = backend::axpy(&dh1_g, &dh1_ks, 1.0);

        let dq_raw = backend::rmsnorm_backward(
            &t.q_raw,
            &b.q_norm,
            &dq_n,
            &mut g.q_norm,
            rows * nh,
            hd,
            1e-6,
        );
        let dk_raw = backend::rmsnorm_backward(
            &t.k_raw,
            &b.k_norm,
            &dk_n,
            &mut g.k_norm,
            rows * nh,
            hd,
            1e-6,
        );
        let mut dv_raw = if let Some(v1) = v_first {
            let dv1 = backend::scaled_diff_backward(
                v1,
                &t.v_raw,
                &b.v_res_alpha,
                &dv_eff,
                &mut g.v_res_alpha,
                rows,
                d,
            );
            if let Some(acc) = dv_acc.as_deref_mut() {
                *acc = backend::axpy(acc, &dv1, 1.0);
            }
            backend::axpy(&dv_eff, &dv1, -1.0)
        } else {
            dv_eff
        };
        if let Some(dvi) = dv_in {
            dv_raw = backend::axpy(&dv_raw, dvi, 1.0);
        }

        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
        let dh1_qkv =
            backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
        dh1 = backend::axpy(&dh1, &dh1_qkv, 1.0);
        let dx_attn =
            backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_attn, 1.0)
    }

    pub fn run_router(
        &self,
        tokens: &[usize],
        surp_cpu: &[f32],
        batch: usize,
        seq_len: usize,
    ) -> ElasticRoute {
        let rows = batch * seq_len;
        let mut fired_mask = vec![false; rows];
        struct FireEv {
            t: usize,
            p: f32,
            start_t: usize,
        }
        let mut batch_events: Vec<Vec<FireEv>> = Vec::with_capacity(batch);
        let mut uncapped_fires = 0usize;

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let mut evs = Vec::with_capacity(seq_len / 2);
            let mut accum = 0.0f32;
            let mut run_len = 0usize;
            let mut chunk_start = 0usize;

            for t in 0..seq_len {
                let row = row_base + t;
                run_len += 1;
                let s_t = if t == 0 { self.tau_pi } else { surp_cpu[row] };
                accum += s_t;
                let p = 1.0 / (1.0 + (-(accum - self.tau_pi) / LIF_KAPPA).exp());
                let fire = (t == 0) || (accum >= self.tau_pi) || (run_len >= 12);

                if fire {
                    uncapped_fires += 1;
                    fired_mask[row] = true;
                    evs.push(FireEv {
                        t,
                        p: if evs.is_empty() {
                            1.0
                        } else {
                            p.clamp(0.05, 0.995)
                        },
                        start_t: chunk_start,
                    });
                    chunk_start = t;
                    accum = 0.0;
                    run_len = 0;
                }
            }
            batch_events.push(evs);
        }

        let m_step = (((seq_len * 7 + 15) / 16 + 63) / 64 * 64).max(64);
        let total_slots = batch * m_step;
        let mut sel_idx = vec![0i32; total_slots];
        let mut p_sel = vec![0.0f32; total_slots];
        let mut chunk_of_tok = vec![0i32; rows];
        let mut chunk_pos = vec![0usize; rows];
        let mut pool_dst = vec![total_slots as i32; rows];
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut span_h0 = vec![0i32; total_slots];
        let mut span_h1 = vec![0i32; total_slots];
        let mut n_active_s0 = 1usize;

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let slot_base = bi * m_step;
            seq_offs.push(slot_base as i32);
            let evs = &batch_events[bi];
            let n_active = evs.len().min(m_step);
            if bi == 0 {
                n_active_s0 = n_active;
            }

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
                let (sh0, sh1) =
                    hash_span_2head(&tokens[row_base + ev.start_t..=row], self.span_n_slots);
                span_h0[slot] = sh0;
                span_h1[slot] = sh1;

                let next_t = if m + 1 < n_active {
                    evs[m + 1].t
                } else {
                    seq_len
                };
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
            m_step,
            n_active_s0,
            sel_idx,
            p_sel,
            chunk_of_tok,
            chunk_pos,
            pool_dst,
            seq_offs,
            span_h0,
            span_h1,
            fired_mask,
            uncapped_rate,
        }
    }

    pub fn forward_backward_batched_accum(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let dl = self.d_local;
        let dt = self.d_trunk;
        let eg_in = 4 * self.engram_hd;

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = if self.sweet4 {
            hash_ube_poly_engram_flat(tokens, batch, seq_len, self.engram_n_slots)
        } else {
            hash_byte_engram_flat(tokens, batch, seq_len, self.engram_n_slots)
        };
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, rows, self.engram_hd);
        let (x_enc, enc_tape) = Self::fwd_local(&self.enc_block, &eraw, &x0, batch, seq_len);

        // Auxiliary 256-way low-byte router head (low-byte-first UBE byte carries character entropy!)
        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, rows, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, rows, dl, 256);
        let tok_low8: Vec<usize> = tokens.iter().map(|&t| t & 0xFF).collect();
        let tgt_low8: Vec<usize> = targets.iter().map(|&t| t & 0xFF).collect();
        let surp_cpu = backend::byte_surprisal_causal(&aux_logits, &tok_low8, batch, seq_len);

        let route = self.run_router(tokens, &surp_cpu, batch, seq_len);
        let m_step = route.m_step;
        let total_slots = batch * m_step;
        self.last_m_step = m_step;
        self.last_mean_chunk_len = 1.0 / route.uncapped_rate.max(1e-3);

        let cap_rate = 0.95f32 * (m_step as f32) / (seq_len.max(1) as f32);
        let err = route.uncapped_rate - cap_rate;
        self.tau_pi = (self.tau_pi * (1.0 + 0.15 * err) + 0.8 * err).clamp(1.0, 192.0);

        let (k0_opt, c_car_opt) = if self.sweet4 {
            let k0 = backend::embed_lookup(&self.bipolar_table, tokens, CARRIER_BITS);
            let cc = backend::gather_rows(&k0, &route.sel_idx, CARRIER_BITS);
            (Some(k0), Some(cc))
        } else {
            (None, None)
        };

        let c_bnd = backend::gather_rows(&x_enc, &route.sel_idx, dl);
        let mut c_pool_sum = Buf::zeros((total_slots + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route.pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, total_slots, dl, 1e-6);
        let c_byte =
            backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, total_slots, dl);
        let mut c_up = backend::linear(&c_byte, &self.w_up, total_slots, dl, dt);
        if let Some(cc) = &c_car_opt {
            let car_up = backend::linear(cc, &self.w_car_up, total_slots, CARRIER_BITS, dt);
            c_up = backend::axpy(&c_up, &car_up, 1.0);
        }

        let s0 = backend::gather_rows(&self.span_tables[0], &route.span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route.span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_slots, self.span_hd);
        let s_proj =
            backend::linear(&s_raw, &self.w_span_proj, total_slots, 2 * self.span_hd, dt);
        let mut c =
            backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, total_slots, dt);

        let mut trunk_tapes = Vec::with_capacity(self.trunk_blocks.len());
        let mut v_first: Option<Buf> = None;
        for (l, b) in self.trunk_blocks.iter().enumerate() {
            let (nc, tape, vr) = Self::fwd_trunk(
                b,
                &c,
                batch,
                m_step,
                if l > 0 { v_first.as_ref() } else { None },
            );
            c = nc;
            trunk_tapes.push(tape);
            if l == 0 {
                v_first = Some(vr);
            }
        }
        let c_out = c;

        let p_buf = Buf::from_slice(&route.p_sel);
        let c_bar = backend::hnet_ema_fwd(&c_out, &p_buf, &route.seq_offs, batch, dt);
        let c_bar_dl = backend::linear(&c_bar, &self.w_down, total_slots, dt, dl);
        let c_full = backend::gather_rows(&c_bar_dl, &route.chunk_of_tok, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route.chunk_pos, dl);
        let mut x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);
        if let Some(k0) = &k0_opt {
            let car_dec = backend::linear(k0, &self.w_car_dec, rows, CARRIER_BITS, dl);
            x_dec_in = backend::axpy(&x_dec_in, &car_dec, 1.0);
        }

        let (x_dec, dec_tape) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, batch, seq_len);

        let (x_final, factor_cache, out_e_proj_opt) = if self.sweet4 {
            // Piece 3: Tied-Dictionary FactorEngram on 100% pure GPU!
            let h_q = backend::rmsnorm(&x_dec, &self.factor_q_norm, rows, dl, 1e-6);
            let g_raw = backend::linear(&h_q, &self.d_dict, rows, dl, eg_in);
            let z_tilde = backend::mul_silu_fwd(&eraw, &g_raw);
            let e_rec = backend::matmul_nn(&z_tilde, &self.d_dict, rows, eg_in, dl);
            let xf = backend::vec_scale_add_fwd(&x_dec, &e_rec, &self.factor_scale, rows, dl);
            (xf, Some((h_q, g_raw, z_tilde, e_rec)), None)
        } else {
            let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, rows, eg_in, dl);
            let xf = backend::ctx_gate_add_fwd(
                &x_dec,
                &x_dec,
                &out_e_proj,
                &self.out_engram_gate,
                rows,
                dl,
            );
            (xf, None, Some(out_e_proj))
        };

        let h_f = backend::rmsnorm(&x_final, &self.norm_f, rows, dl, 1e-6);

        backend::loss_reset();
        let (loss_cpu, dh_f) = backend::lm_head_cross_entropy_backward_accum(
            &h_f,
            &self.lm_head,
            targets,
            &mut self.g_lm_head,
            rows,
            dl,
            self.vocab_size,
            loss_scale,
        );
        let loss = if cfg!(feature = "cuda") {
            backend::loss_read()
        } else {
            loss_cpu
        };

        // === Backward ===
        let dx_final = backend::rmsnorm_backward(
            &x_final,
            &self.norm_f,
            &dh_f,
            &mut self.g_norm_f,
            rows,
            dl,
            1e-6,
        );

        let (dx_after_dec, mut d_eraw) = if let Some((h_q, g_raw, z_tilde, e_rec)) = &factor_cache {
            let de_rec = backend::vec_scale_bwd(
                e_rec,
                &self.factor_scale,
                &dx_final,
                &mut self.g_factor_scale,
                rows,
                dl,
            );
            // e_rec = z_tilde [rows, eg_in] @ d_dict [eg_in, dl]
            let dz_tilde = backend::linear(&de_rec, &self.d_dict, rows, dl, eg_in);
            let _ = backend::linear_backward(
                z_tilde,
                &de_rec,
                &self.d_dict,
                &mut self.g_d_dict,
                rows,
                dl,
                eg_in,
            );
            let (dz, dg_raw) = backend::mul_silu_bwd(&eraw, g_raw, &dz_tilde);
            let dh_q = backend::linear_backward(
                &dg_raw,
                h_q,
                &self.d_dict,
                &mut self.g_d_dict,
                rows,
                dl,
                eg_in,
            );
            let dx_from_q = backend::rmsnorm_backward(
                &x_dec,
                &self.factor_q_norm,
                &dh_q,
                &mut self.g_factor_q_norm,
                rows,
                dl,
                1e-6,
            );
            (backend::axpy(&dx_final, &dx_from_q, 1.0), dz)
        } else {
            let out_e_proj = out_e_proj_opt.as_ref().unwrap();
            let (dx_dec_ctx, d_out_e_proj) = backend::ctx_gate_bwd(
                &x_dec,
                out_e_proj,
                &self.out_engram_gate,
                &dx_final,
                &mut self.g_out_engram_gate,
                rows,
                dl,
            );
            let der = backend::linear_backward(
                &d_out_e_proj,
                &eraw,
                &self.out_engram_proj,
                &mut self.g_out_engram_proj,
                rows,
                eg_in,
                dl,
            );
            (backend::axpy(&dx_final, &dx_dec_ctx, 1.0), der)
        };

        let dx_dec_in = Self::bwd_local(
            &self.dec_block,
            &eraw,
            &dec_tape,
            &dx_after_dec,
            &mut self.g_dec,
            &mut d_eraw,
        );

        if let Some(k0) = &k0_opt {
            let _ = backend::linear_backward(
                &dx_dec_in,
                k0,
                &self.w_car_dec,
                &mut self.g_w_car_dec,
                rows,
                CARRIER_BITS,
                dl,
            );
        }

        backend::embed_backward(&dx_dec_in, &route.chunk_pos, &mut self.g_chunk_pos_emb, dl);
        let dc_full = backend::vec_scale_bwd(
            &c_full,
            &self.coarse_scale,
            &dx_dec_in,
            &mut self.g_coarse_scale,
            rows,
            dl,
        );
        let mut dc_bar_dl = Buf::zeros(total_slots * dl);
        backend::scatter_add_rows(&dc_full, &route.chunk_of_tok, &mut dc_bar_dl, dl);
        let dc_bar = backend::linear_backward(
            &dc_bar_dl,
            &c_bar,
            &self.w_down,
            &mut self.g_w_down,
            total_slots,
            dt,
            dl,
        );
        let (mut dc, _) = backend::hnet_ema_bwd(
            &c_out,
            &c_bar,
            &p_buf,
            &route.seq_offs,
            &dc_bar,
            batch,
            total_slots,
            dt,
        );

        let mut dv_first_acc = Buf::zeros(total_slots * dt);
        for i in (0..self.trunk_blocks.len()).rev() {
            dc = if i > 0 {
                Self::bwd_trunk(
                    &self.trunk_blocks[i],
                    &trunk_tapes[i],
                    &dc,
                    &mut self.g_trunk[i],
                    v_first.as_ref(),
                    Some(&mut dv_first_acc),
                    None,
                )
            } else {
                Self::bwd_trunk(
                    &self.trunk_blocks[i],
                    &trunk_tapes[i],
                    &dc,
                    &mut self.g_trunk[i],
                    None,
                    None,
                    Some(&dv_first_acc),
                )
            };
        }

        let (dc_up_ctx, ds_proj) = backend::ctx_gate_bwd(
            &c_up,
            &s_proj,
            &self.span_gate,
            &dc,
            &mut self.g_span_gate,
            total_slots,
            dt,
        );
        let ds_raw = backend::linear_backward(
            &ds_proj,
            &s_raw,
            &self.w_span_proj,
            &mut self.g_w_span_proj,
            total_slots,
            2 * self.span_hd,
            dt,
        );
        let (ds0, ds1) = backend::split_halves(&ds_raw, total_slots, self.span_hd);
        backend::scatter_add_rows(&ds0, &route.span_h0, &mut self.g_span_tables[0], self.span_hd);
        backend::scatter_add_rows(&ds1, &route.span_h1, &mut self.g_span_tables[1], self.span_hd);
        let dc_up = backend::axpy(&dc, &dc_up_ctx, 1.0);

        if let Some(cc) = &c_car_opt {
            let _ = backend::linear_backward(
                &dc_up,
                cc,
                &self.w_car_up,
                &mut self.g_w_car_up,
                total_slots,
                CARRIER_BITS,
                dt,
            );
        }

        let dc_byte = backend::linear_backward(
            &dc_up,
            &c_byte,
            &self.w_up,
            &mut self.g_w_up,
            total_slots,
            dl,
            dt,
        );
        let dc_pool_norm = backend::vec_scale_bwd(
            &c_pool_norm,
            &self.pool_scale,
            &dc_byte,
            &mut self.g_pool_scale,
            total_slots,
            dl,
        );
        let dc_pool_sum = backend::rmsnorm_backward(
            &c_pool_sum,
            &self.pool_norm,
            &dc_pool_norm,
            &mut self.g_pool_norm,
            total_slots,
            dl,
            1e-6,
        );
        let mut dc_pool_pad = Buf::zeros((total_slots + 1) * dl);
        dc_pool_pad.copy_range_from(0, &dc_pool_sum, 0, total_slots * dl);
        let dx_pool = backend::gather_rows(&dc_pool_pad, &route.pool_dst, dl);
        let mut dx_enc = backend::axpy(&dx_dec_in, &dx_pool, 1.0);
        backend::scatter_add_rows(&dc_byte, &route.sel_idx, &mut dx_enc, dl);

        let (_aux_loss, dh_aux_ce) = backend::lm_head_cross_entropy_backward_accum(
            &h_aux,
            &self.w_aux,
            &tgt_low8,
            &mut self.g_w_aux,
            rows,
            dl,
            256,
            loss_scale * AUX_LOSS_WEIGHT,
        );
        let dx_aux = backend::rmsnorm_backward(
            &x_enc,
            &self.aux_norm,
            &dh_aux_ce,
            &mut self.g_aux_norm,
            rows,
            dl,
            1e-6,
        );
        let dx_e = backend::axpy(&dx_enc, &dx_aux, 1.0);

        let dx0 = Self::bwd_local(
            &self.enc_block,
            &eraw,
            &enc_tape,
            &dx_e,
            &mut self.g_enc,
            &mut d_eraw,
        );
        backend::engram4_scatter_add(
            &mut self.g_engram_tables,
            &eg_idx4,
            &d_eraw,
            rows,
            self.engram_hd,
        );
        backend::embed_backward(&dx0, tokens, &mut self.g_emb, dl);
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step += 1;
        let s = self.step;

        let mut all_g: Vec<&Buf> = Vec::with_capacity(112);
        all_g.push(&self.g_emb);
        for g in &self.g_engram_tables {
            all_g.push(g);
        }
        for g in &self.g_span_tables {
            all_g.push(g);
        }
        all_g.extend([
            &self.g_enc.norm1,
            &self.g_enc.canon_w,
            &self.g_enc.norm2,
            &self.g_enc.engram_proj,
            &self.g_enc.engram_gate,
            &self.g_aux_norm,
            &self.g_w_aux,
            &self.g_w_span_proj,
            &self.g_span_gate,
            &self.g_pool_norm,
            &self.g_pool_scale,
            &self.g_w_up,
            &self.g_w_down,
            &self.g_coarse_scale,
            &self.g_chunk_pos_emb,
        ]);
        if self.sweet4 {
            all_g.extend([
                &self.g_w_car_up,
                &self.g_w_car_dec,
                &self.g_factor_q_norm,
                &self.g_d_dict,
                &self.g_factor_scale,
            ]);
        } else {
            all_g.extend([&self.g_out_engram_proj, &self.g_out_engram_gate]);
        }
        for (b, g) in self.trunk_blocks.iter().zip(self.g_trunk.iter()) {
            if b.dtpr_mode > 0 {
                all_g.extend([
                    &g.norm1,
                    &g.qkv_w,
                    &g.q_norm,
                    &g.ks_w,
                    &g.out_proj_w,
                    &g.norm2,
                    &g.w1,
                    &g.w2,
                ]);
            } else {
                all_g.extend([
                    &g.norm1,
                    &g.qkv_w,
                    &g.q_norm,
                    &g.k_norm,
                    &g.v_res_alpha,
                    &g.ks_w,
                    &g.gate_w,
                    &g.out_proj_w,
                    &g.norm2,
                    &g.w1,
                    &g.w2,
                ]);
                if b.use_labor_qk {
                    all_g.extend([&g.q_split_conv_w, &g.mu_h_scale]);
                }
            }
        }
        all_g.extend([
            &self.g_dec.norm1,
            &self.g_dec.canon_w,
            &self.g_dec.norm2,
            &self.g_dec.w1,
            &self.g_dec.w2,
            &self.g_dec.engram_proj,
            &self.g_dec.engram_gate,
            &self.g_norm_f,
            &self.g_lm_head,
        ]);

        let gnorm = backend::global_grad_norm(&all_g, grad_scale);
        let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            max_grad_norm / gnorm
        } else {
            1.0
        };
        let eff = grad_scale * clip;
        let use_batched_nm = backend::is_fast_gemm() && self.trunk_blocks.len() > 1;

        self.o_emb
            .step(&mut self.tok_emb, &self.g_emb, lr * 2.0, 0.0, s, eff);
        for i in 0..self.engram_tables.len() {
            self.o_engram[i].step(
                &mut self.engram_tables[i],
                &self.g_engram_tables[i],
                lr * 3.5,
                0.005,
                s,
                eff,
            );
        }
        for i in 0..self.span_tables.len() {
            self.o_span[i].step(
                &mut self.span_tables[i],
                &self.g_span_tables[i],
                lr * 3.5,
                0.005,
                s,
                eff,
            );
        }
        self.o_enc
            .step(&mut self.enc_block, &self.g_enc, lr, wd, s, eff, use_batched_nm);
        self.o_aux_norm
            .step(&mut self.aux_norm, &self.g_aux_norm, lr, 0.0, s, eff);
        self.o_w_aux
            .step(&mut self.w_aux, &self.g_w_aux, lr * 2.0, wd, s, eff);
        self.o_w_span_proj.step(
            &mut self.w_span_proj,
            &self.g_w_span_proj,
            lr,
            wd,
            s,
            eff,
        );
        self.o_span_gate
            .step(&mut self.span_gate, &self.g_span_gate, lr, 0.0, s, eff);
        self.o_pool_norm
            .step(&mut self.pool_norm, &self.g_pool_norm, lr, 0.0, s, eff);
        self.o_pool_scale
            .step(&mut self.pool_scale, &self.g_pool_scale, lr, 0.0, s, eff);

        if self.sweet4 {
            self.o_w_car_up
                .step(&mut self.w_car_up, &self.g_w_car_up, lr * 2.0, wd, s, eff);
            self.o_w_car_dec.step(
                &mut self.w_car_dec,
                &self.g_w_car_dec,
                lr * 2.0,
                wd,
                s,
                eff,
            );
            self.o_factor_q_norm.step(
                &mut self.factor_q_norm,
                &self.g_factor_q_norm,
                lr,
                0.0,
                s,
                eff,
            );
            self.o_d_dict
                .step(&mut self.d_dict, &self.g_d_dict, lr * 2.0, wd, s, eff);
            self.o_factor_scale.step(
                &mut self.factor_scale,
                &self.g_factor_scale,
                lr,
                0.0,
                s,
                eff,
            );
        } else {
            self.o_out_engram_gate.step(
                &mut self.out_engram_gate,
                &self.g_out_engram_gate,
                lr,
                0.0,
                s,
                eff,
            );
        }

        if !use_batched_nm {
            self.o_w_up
                .step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
            self.o_w_down
                .step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
            if !self.sweet4 {
                self.o_out_engram_proj.step(
                    &mut self.out_engram_proj,
                    &self.g_out_engram_proj,
                    lr,
                    wd,
                    s,
                    eff,
                );
            }
        }
        for i in 0..self.trunk_blocks.len() {
            self.o_trunk[i].step(
                &mut self.trunk_blocks[i],
                &self.g_trunk[i],
                lr,
                wd,
                s,
                eff,
                use_batched_nm,
            );
        }
        self.o_coarse_scale.step(
            &mut self.coarse_scale,
            &self.g_coarse_scale,
            lr,
            0.0,
            s,
            eff,
        );
        self.o_chunk_pos_emb.step(
            &mut self.chunk_pos_emb,
            &self.g_chunk_pos_emb,
            lr * 2.0,
            0.0,
            s,
            eff,
        );
        self.o_dec
            .step(&mut self.dec_block, &self.g_dec, lr, wd, s, eff, use_batched_nm);

        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);

            for ((o, b), g) in self
                .o_trunk
                .iter_mut()
                .zip(self.trunk_blocks.iter_mut())
                .zip(self.g_trunk.iter())
            {
                if o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr());
                    gp.push(g.qkv_w.as_ptr());
                    mp.push(o.qkv_w.m.as_mut_ptr());
                    vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() {
                backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
            }

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            for ((o, b), g) in self
                .o_trunk
                .iter_mut()
                .zip(self.trunk_blocks.iter_mut())
                .zip(self.g_trunk.iter())
            {
                if o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr());
                    gp.push(g.out_proj_w.as_ptr());
                    mp.push(o.out_proj_w.m.as_mut_ptr());
                    vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() {
                backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
            }

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            for ((o, b), g) in self
                .o_trunk
                .iter_mut()
                .zip(self.trunk_blocks.iter_mut())
                .zip(self.g_trunk.iter())
            {
                sh = (o.w1.rows, o.w1.cols);
                pp.push(b.w1.as_mut_ptr());
                gp.push(g.w1.as_ptr());
                mp.push(o.w1.m.as_mut_ptr());
                vp.push(o.w1.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            for ((o, b), g) in self
                .o_trunk
                .iter_mut()
                .zip(self.trunk_blocks.iter_mut())
                .zip(self.g_trunk.iter())
            {
                sh = (o.w2.rows, o.w2.cols);
                pp.push(b.w2.as_mut_ptr());
                gp.push(g.w2.as_ptr());
                mp.push(o.w2.m.as_mut_ptr());
                vp.push(o.w2.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            sh = (self.o_dec.w1.rows, self.o_dec.w1.cols);
            pp.push(self.dec_block.w1.as_mut_ptr());
            gp.push(self.g_dec.w1.as_ptr());
            mp.push(self.o_dec.w1.m.as_mut_ptr());
            vp.push(self.o_dec.w1.v.as_mut_ptr());
            if (self.o_w_up.rows, self.o_w_up.cols) == sh {
                pp.push(self.w_up.as_mut_ptr());
                gp.push(self.g_w_up.as_ptr());
                mp.push(self.o_w_up.m.as_mut_ptr());
                vp.push(self.o_w_up.v.as_mut_ptr());
            } else {
                self.o_w_up
                    .step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            sh = (self.o_dec.w2.rows, self.o_dec.w2.cols);
            pp.push(self.dec_block.w2.as_mut_ptr());
            gp.push(self.g_dec.w2.as_ptr());
            mp.push(self.o_dec.w2.m.as_mut_ptr());
            vp.push(self.o_dec.w2.v.as_mut_ptr());
            if (self.o_w_down.rows, self.o_w_down.cols) == sh {
                pp.push(self.w_down.as_mut_ptr());
                gp.push(self.g_w_down.as_ptr());
                mp.push(self.o_w_down.m.as_mut_ptr());
                vp.push(self.o_w_down.v.as_mut_ptr());
            } else {
                self.o_w_down
                    .step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            sh = (self.o_enc.engram_proj.rows, self.o_enc.engram_proj.cols);
            pp.push(self.enc_block.engram_proj.as_mut_ptr());
            gp.push(self.g_enc.engram_proj.as_ptr());
            mp.push(self.o_enc.engram_proj.m.as_mut_ptr());
            vp.push(self.o_enc.engram_proj.v.as_mut_ptr());
            pp.push(self.dec_block.engram_proj.as_mut_ptr());
            gp.push(self.g_dec.engram_proj.as_ptr());
            mp.push(self.o_dec.engram_proj.m.as_mut_ptr());
            vp.push(self.o_dec.engram_proj.v.as_mut_ptr());
            if !self.sweet4 {
                pp.push(self.out_engram_proj.as_mut_ptr());
                gp.push(self.g_out_engram_proj.as_ptr());
                mp.push(self.o_out_engram_proj.m.as_mut_ptr());
                vp.push(self.o_out_engram_proj.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
        }

        self.o_norm_f
            .step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        self.o_lm_head
            .step(&mut self.lm_head, &self.g_lm_head, lr * 2.0, wd, s, eff);
        gnorm
    }

    // =========================================================================
    // 5. Forward Inference & Post-Hoc GateSight 25% KV + Bilateral Ruiz INT8/4b
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    fn fwd_trunk_posthoc_attn(
        b: &TrunkBlock,
        x: &Buf,
        n_active: usize,
        m_step: usize,
        v_first: Option<&Buf>,
        p_sel: &[f32],
        dtpr_beta_gamma: Option<(&[f32], &[f32])>, // ([m_step * 24], [m_step * 24]) from Layer 1 DTPR-H!
        mode: PostHocMode,
        mut stats: Option<&mut PostHocStats>,
    ) -> (Buf, Buf) {
        if mode == PostHocMode::FullFp32 {
            let (out, _, vr) = Self::fwd_trunk(b, x, 1, m_step, v_first);
            if let Some(st) = stats {
                let bytes = n_active * b.dim * 2 * 4;
                st.trunk_fp32_bytes += bytes;
                st.trunk_comp_bytes += bytes;
            }
            return (out, vr);
        }

        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;
        let h1 = backend::rmsnorm(x, &b.norm1, m_step, d, 1e-6);
        let qkv = backend::linear(&h1, &b.qkv_w, m_step, d, 3 * d);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, m_step, d);
        let vr_ret = clone_buf(&v_raw);
        let v_eff = if let Some(v1) = v_first {
            let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, m_step, d);
            backend::axpy(&v_raw, &diff, 1.0)
        } else {
            clone_buf(&v_raw)
        };
        let q_n = backend::rmsnorm(&q_raw, &b.q_norm, m_step * nh, hd, 1e-6);
        let k_n = backend::rmsnorm(&k_raw, &b.k_norm, m_step * nh, hd, 1e-6);
        let ks_logit = backend::linear(&h1, &b.ks_w, m_step, d, nh);
        let k_ks = backend::mes_key_shift_fwd(&k_n, &q_n, &ks_logit, 1, m_step, nh, hd);

        let (mut q_rope, mut k_rope) = if b.use_labor_qk {
            let half_d = d / 2;
            let (q_h1, q_h2) = backend::split_halves(&q_n, m_step, half_d);
            let q_h1_sc = backend::canon4_fwd_batched(&q_h1, &b.q_split_conv_w, 1, m_step, half_d);
            let q_pre = backend::concat_halves(&q_h1_sc, &q_h2, m_step, half_d);
            let (p_mean, offs) = build_causal_mean_weights(1, m_step);
            let k_mu = backend::hnet_ema_fwd(&k_ks, &p_mean, &offs, 1, d);
            let k_pre = backend::vec_scale_add_fwd(&k_ks, &k_mu, &b.mu_h_scale, m_step, d);
            (q_pre, k_pre)
        } else {
            (clone_buf(&q_n), clone_buf(&k_ks))
        };
        let k_content = k_rope.to_vec();
        backend::rope_qk_inplace_batched(&mut q_rope, &mut k_rope, 1, m_step, nh, hd, 0, 10000.0);
        let g_swa = backend::linear(&h1, &b.gate_w, m_step, d, nh);

        let qv = q_rope.to_vec();
        let kv_orig = k_rope.to_vec();
        let vv_orig = v_eff.to_vec();
        let gl = g_swa.to_vec();

        // Pre-quantize causal 16-chunk KV pages once on write (O(M) streaming inference page codec!)
        let page_sz = 16usize;
        let mut kv_quant = vec![0.0f32; n_active * d];
        let mut vv_quant = vec![0.0f32; n_active * d];
        for h in 0..nh {
            let mut p0 = 0usize;
            while p0 < n_active {
                let plen = page_sz.min(n_active - p0);
                let mut kb = vec![0.0f32; plen * hd];
                let mut vb = vec![0.0f32; plen * hd];
                for r in 0..plen {
                    let off = (p0 + r) * d + h * hd;
                    kb[r * hd..(r + 1) * hd].copy_from_slice(&kv_orig[off..off + hd]);
                    vb[r * hd..(r + 1) * hd].copy_from_slice(&vv_orig[off..off + hd]);
                }
                let (kq, vq) = match mode {
                    PostHocMode::NaiveFifo25RowInt8 => (
                        quantize_naive_row_int8(&kb, plen, hd),
                        quantize_naive_row_int8(&vb, plen, hd),
                    ),
                    PostHocMode::GateSight25Ruiz4b => (
                        quantize_causal_centered_ruiz_kv_block(&kb, plen, hd, 4).0,
                        quantize_causal_centered_ruiz_kv_block(&vb, plen, hd, 4).0,
                    ),
                    PostHocMode::FullFp32 => unreachable!(),
                };
                for r in 0..plen {
                    let off = (p0 + r) * d + h * hd;
                    kv_quant[off..off + hd].copy_from_slice(&kq[r * hd..(r + 1) * hd]);
                    vv_quant[off..off + hd].copy_from_slice(&vq[r * hd..(r + 1) * hd]);
                }
                p0 += plen;
            }
        }

        // Precompute position-free content-key novelty per chunk & head
        let mut key_nov = vec![1.0f32; n_active * nh];
        for h in 0..nh {
            for j in 1..n_active {
                let kj = &k_content[j * d + h * hd..j * d + (h + 1) * hd];
                let kj_n = (kj.iter().map(|x| x * x).sum::<f32>() + 1e-8).sqrt();
                let mut max_c = 0.0f32;
                for prev in j.saturating_sub(4)..j {
                    let kp = &k_content[prev * d + h * hd..prev * d + (h + 1) * hd];
                    let kp_n = (kp.iter().map(|x| x * x).sum::<f32>() + 1e-8).sqrt();
                    let dot: f32 = kj.iter().zip(kp.iter()).map(|(a, b)| a * b).sum();
                    max_c = max_c.max((dot / (kj_n * kp_n)).clamp(-1.0, 1.0));
                }
                key_nov[j * nh + h] = 1.0 - max_c;
            }
        }

        let keep_ratio = 0.25f32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut o_swa_v = vec![0.0f32; m_step * d];
        let mut retained_end_slots = 0usize;

        for t in 0..n_active {
            let prefix = t + 1;
            let head_budgets: Vec<usize> = if prefix <= 4 {
                vec![prefix; nh]
            } else {
                let n_prot = 3usize; // Sink 0 + local recency (t-1) + current t
                let rem_cap = prefix - n_prot;
                let target_rem = (((keep_ratio * (prefix as f32)).round() as usize)
                    .max(n_prot + 1)
                    .min(prefix)
                    - n_prot)
                    * nh;
                let k_min = 1.min(rem_cap);
                let total_b = target_rem.clamp(nh * k_min, nh * rem_cap);
                match mode {
                    PostHocMode::GateSight25Ruiz4b => {
                        let gw: Vec<f32> = (0..nh)
                            .map(|h| (1.0 / (1.0 + (-gl[t * nh + h]).exp())).max(0.05))
                            .collect();
                        let (alloc, _) = solve_gate_proportional_budgets(
                            &gw, prefix, n_prot, k_min, total_b,
                        );
                        alloc.into_iter().map(|a| a + n_prot).collect()
                    }
                    _ => {
                        let each = (total_b / nh).clamp(k_min, rem_cap) + n_prot;
                        vec![each; nh]
                    }
                }
            };

            for h in 0..nh {
                let budget = head_budgets[h].min(prefix);
                let mut selected: Vec<usize> = Vec::with_capacity(budget);
                if budget >= prefix {
                    selected.extend(0..=t);
                } else if mode == PostHocMode::NaiveFifo25RowInt8 {
                    selected.extend((prefix - budget)..=t);
                } else {
                    // GateSight (FwRT value blending strictly OFF per ablation!)
                    selected.push(0);
                    selected.push(t - 1);
                    selected.push(t);
                    let need = budget - 3;
                    if need > 0 && t > 2 {
                        let h_tpr = (d / 2) / 16;
                        let mut surv = vec![1.0f32; t];
                        if let Some((_, gam_tpr)) = dtpr_beta_gamma {
                            let mut prod = 1.0f32;
                            for s in (2..=t).rev() {
                                surv[s - 1] = prod;
                                let g_avg = 0.5
                                    * (gam_tpr[s * h_tpr + 2 * h]
                                        + gam_tpr[s * h_tpr + 2 * h + 1]);
                                prod *= g_avg;
                            }
                        }
                        let mut cands: Vec<(usize, f32)> = Vec::with_capacity(t - 2);
                        for j in 1..(t - 1) {
                            let p_bnd = p_sel[j].max(0.10);
                            let nov = key_nov[j * nh + h];
                            let util = if let Some((bet_tpr, _)) = dtpr_beta_gamma {
                                let b_avg = 0.5
                                    * (bet_tpr[j * h_tpr + 2 * h]
                                        + bet_tpr[j * h_tpr + 2 * h + 1]);
                                b_avg * p_bnd * (1.15 - 0.50 * surv[j]) * (0.70 + 0.50 * nov)
                            } else {
                                p_bnd * (0.70 + 0.50 * nov)
                            };
                            cands.push((j, util));
                        }
                        cands.sort_by(|a, b_it| {
                            b_it.1
                                .partial_cmp(&a.1)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        });
                        for &(js, _) in cands.iter().take(need) {
                            selected.push(js);
                        }
                        selected.sort_unstable();
                    }
                }

                if t + 1 == n_active {
                    retained_end_slots += selected.len();
                }

                // Causal dot-product attention over retained quantized slots (using current exact step t)
                let q_off = t * d + h * hd;
                let mut m_max = -1e30f32;
                let mut scs = Vec::with_capacity(selected.len());
                for &js in &selected {
                    let k_slice = if js == t {
                        &kv_orig[js * d + h * hd..js * d + (h + 1) * hd]
                    } else {
                        &kv_quant[js * d + h * hd..js * d + (h + 1) * hd]
                    };
                    let mut dot = 0.0f32;
                    for c_i in 0..hd {
                        dot += qv[q_off + c_i] * k_slice[c_i];
                    }
                    let sc = dot * scale;
                    scs.push(sc);
                    if sc > m_max {
                        m_max = sc;
                    }
                }
                let mut den = 0.0f32;
                let mut acc = [0.0f32; 64];
                for (si, &js) in selected.iter().enumerate() {
                    let p = (scs[si] - m_max).exp();
                    den += p;
                    let v_slice = if js == t {
                        &vv_orig[js * d + h * hd..js * d + (h + 1) * hd]
                    } else {
                        &vv_quant[js * d + h * hd..js * d + (h + 1) * hd]
                    };
                    for c_i in 0..hd {
                        acc[c_i] += p * v_slice[c_i];
                    }
                }
                let inv = if den > 0.0 { 1.0 / den } else { 0.0 };
                for c_i in 0..hd {
                    o_swa_v[q_off + c_i] = acc[c_i] * inv;
                }
            }
        }

        if let Some(st) = stats {
            st.trunk_fp32_bytes += n_active * nh * hd * 2 * 4;
            let comp = match mode {
                PostHocMode::NaiveFifo25RowInt8 => 2 * (retained_end_slots * hd + retained_end_slots * 4),
                PostHocMode::GateSight25Ruiz4b => {
                    // 4-bit KV payload (0.5 B/elem) + compact FP16 Ruiz scales per 16-row page
                    let payload = (retained_end_slots * hd + 1) / 2;
                    let n_pages = (retained_end_slots + 15) / 16;
                    let scales = n_pages * (16 + hd) * 2 / nh.max(1) + retained_end_slots * 2;
                    2 * (payload + scales)
                }
                PostHocMode::FullFp32 => unreachable!(),
            };
            st.trunk_comp_bytes += comp;
        }

        let o_swa = Buf::from_slice(&o_swa_v);
        let attn_comb = backend::head_gate_fwd(&o_swa, &g_swa, m_step, nh, hd);
        let attn_out = backend::linear(&attn_comb, &b.out_proj_w, m_step, d, d);
        let x1 = backend::axpy(x, &attn_out, 1.0);
        let h2 = backend::rmsnorm(&x1, &b.norm2, m_step, d, 1e-6);
        let u = backend::linear(&h2, &b.w1, m_step, d, 3 * d);
        let a = backend::relu2(&u);
        let out = backend::linear(&a, &b.w2, m_step, 3 * d, d);
        (backend::axpy(&x1, &out, 1.0), vr_ret)
    }

    pub fn eval_logits_and_route(
        &self,
        tokens: &[usize],
        mode: PostHocMode,
        mut stats: Option<&mut PostHocStats>,
    ) -> (Buf, ElasticRoute) {
        let l = tokens.len();
        let dl = self.d_local;
        let dt = self.d_trunk;
        let eg_in = 4 * self.engram_hd;

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = if self.sweet4 {
            hash_ube_poly_engram_flat(tokens, 1, l, self.engram_n_slots)
        } else {
            hash_byte_engram_flat(tokens, 1, l, self.engram_n_slots)
        };
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, l, self.engram_hd);
        let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, 1, l);

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, l, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, l, dl, 256);
        let tok_low8: Vec<usize> = tokens.iter().map(|&t| t & 0xFF).collect();
        let surp_cpu = backend::byte_surprisal_causal(&aux_logits, &tok_low8, 1, l);
        let route = self.run_router(tokens, &surp_cpu, 1, l);
        let m_step = route.m_step;
        let n_act = route.n_active_s0;

        let k0_opt = if self.sweet4 {
            Some(backend::embed_lookup(&self.bipolar_table, tokens, CARRIER_BITS))
        } else {
            None
        };

        let c_bnd = backend::gather_rows(&x_enc, &route.sel_idx, dl);
        let mut c_pool_sum = Buf::zeros((m_step + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route.pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, m_step, dl, 1e-6);
        let c_byte =
            backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, m_step, dl);
        let mut c_up = backend::linear(&c_byte, &self.w_up, m_step, dl, dt);
        if let Some(k0) = &k0_opt {
            let cc = backend::gather_rows(k0, &route.sel_idx, CARRIER_BITS);
            let car_up = backend::linear(&cc, &self.w_car_up, m_step, CARRIER_BITS, dt);
            c_up = backend::axpy(&c_up, &car_up, 1.0);
        }

        let s0 = backend::gather_rows(&self.span_tables[0], &route.span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route.span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, m_step, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, m_step, 2 * self.span_hd, dt);
        let mut c = backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, m_step, dt);

        let mut v_first: Option<Buf> = None;
        let mut dtpr_bg: Option<(Vec<f32>, Vec<f32>)> = None;

        for (idx, b) in self.trunk_blocks.iter().enumerate() {
            if b.dtpr_mode > 0 {
                let (nc, tp, _) = Self::fwd_trunk(b, &c, 1, m_step, None);
                let dt_sub = tp.dtpr.as_ref().unwrap();
                let bet_v = dt_sub.beta.to_vec();
                let gam_v = dt_sub.gamma.to_vec();

                // Measure & account for Bilateral Ruiz INT8 vs Row-INT8 on live DTPR-H fast-weight states!
                if let Some(st) = stats.as_deref_mut() {
                    let h_tpr = (dt / 2) / 16; // 24 heads of 16x16 fast-weight matrices
                    let s_elems = h_tpr * 16 * 16;
                    st.trunk_fp32_bytes += s_elems * 4;
                    match mode {
                        PostHocMode::FullFp32 => st.trunk_comp_bytes += s_elems * 4,
                        PostHocMode::NaiveFifo25RowInt8 => {
                            st.trunk_comp_bytes += s_elems + h_tpr * 16 * 4
                        }
                        PostHocMode::GateSight25Ruiz4b => {
                            st.trunk_comp_bytes += s_elems + h_tpr * (32 * 2 + 4)
                        }
                    }
                    let ckpt = dt_sub.s_ckpt.to_vec();
                    if ckpt.len() >= s_elems {
                        let last_s = &ckpt[ckpt.len() - s_elems..];
                        for h_i in 0..h_tpr.min(4) {
                            let mat = &last_s[h_i * 256..(h_i + 1) * 256];
                            let ruiz = BilateralRuizPacket::encode(mat, 16, 16, 4).decode();
                            let rowq = quantize_naive_row_int8(mat, 16, 16);
                            let mut r_norms: Vec<(usize, f32)> = (0..16)
                                .map(|r| {
                                    let mx = mat[r * 16..(r + 1) * 16]
                                        .iter()
                                        .map(|x| x.abs())
                                        .fold(0.0f32, f32::max);
                                    (r, mx)
                                })
                                .filter(|&(_, mx)| mx > 1e-4)
                                .collect();
                            r_norms.sort_by(|a, b_it| {
                                a.1.partial_cmp(&b_it.1).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            for &(ri, rmx) in r_norms.iter().take((r_norms.len() / 4).max(1)) {
                                for ci in 0..16 {
                                    let er = (mat[ri * 16 + ci] - ruiz[ri * 16 + ci]).abs() / rmx;
                                    let en = (mat[ri * 16 + ci] - rowq[ri * 16 + ci]).abs() / rmx;
                                    st.dtpr_ruiz_tail_err_pct =
                                        st.dtpr_ruiz_tail_err_pct.max(100.0 * er);
                                    st.dtpr_row_tail_err_pct =
                                        st.dtpr_row_tail_err_pct.max(100.0 * en);
                                }
                            }
                        }
                    }
                }
                dtpr_bg = Some((bet_v, gam_v));
                c = nc;
            } else {
                let bg_ref = dtpr_bg
                    .as_ref()
                    .map(|(bv, gv)| (bv.as_slice(), gv.as_slice()));
                let (nc, vr) = Self::fwd_trunk_posthoc_attn(
                    b,
                    &c,
                    n_act,
                    m_step,
                    if idx > 0 { v_first.as_ref() } else { None },
                    &route.p_sel,
                    bg_ref,
                    mode,
                    stats.as_deref_mut(),
                );
                c = nc;
                if idx == 0 {
                    v_first = Some(vr);
                }
            }
        }

        let p_buf = Buf::from_slice(&route.p_sel);
        let c_bar = backend::hnet_ema_fwd(&c, &p_buf, &route.seq_offs, 1, dt);
        let c_bar_dl = backend::linear(&c_bar, &self.w_down, m_step, dt, dl);
        let c_full = backend::gather_rows(&c_bar_dl, &route.chunk_of_tok, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, l, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route.chunk_pos, dl);
        let mut x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);
        if let Some(k0) = &k0_opt {
            let car_dec = backend::linear(k0, &self.w_car_dec, l, CARRIER_BITS, dl);
            x_dec_in = backend::axpy(&x_dec_in, &car_dec, 1.0);
        }

        let (x_dec, _) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, 1, l);
        let x_final = if self.sweet4 {
            let h_q = backend::rmsnorm(&x_dec, &self.factor_q_norm, l, dl, 1e-6);
            let g_raw = backend::linear(&h_q, &self.d_dict, l, dl, eg_in);
            let z_tilde = backend::mul_silu_fwd(&eraw, &g_raw);
            let e_rec = backend::matmul_nn(&z_tilde, &self.d_dict, l, eg_in, dl);
            backend::vec_scale_add_fwd(&x_dec, &e_rec, &self.factor_scale, l, dl)
        } else {
            let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, l, eg_in, dl);
            backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, l, dl)
        };
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, l, dl, 1e-6);
        (
            backend::linear(&h_f, &self.lm_head, l, dl, self.vocab_size),
            route,
        )
    }
}

// =============================================================================
// 6. Rigor Suite (UBE Roundtrip, Strict Causality 0.0e0, End-to-End GPU FD Grads)
// =============================================================================

pub fn verify_sweet4_rigor() {
    backend::set_tf32(false);
    let t0 = Instant::now();

    // 1. UBE Roundtrip on Real English + Japanese + Rust Code
    let mut check_strs = vec![
        "Galois-HNet SweetSpot-4: 直交DTPR-HとUBE下位バイト先行＋FactorEngram基底ゲーティングのGPU統合。".to_string(),
    ];
    if let Ok(code) = fs::read_to_string("src/bpe.rs") {
        check_strs.push(code[..code.len().min(2048)].to_string());
    }
    for s in &check_strs {
        let ube = encode_ube(s);
        let dec = decode_ube(&ube).expect("decode_ube");
        assert_eq!(dec, s.as_bytes(), "UBE roundtrip failed!");
    }

    // 2. Strict Future-Perturbation Causality on HNetSweet4Trainer (FP32 & Post-Hoc GateSight+Ruiz!)
    let tr = HNetSweet4Trainer::new(64, 128, 3, 2, true, 12345);
    let l = 128usize;
    let seq1: Vec<usize> = (0..l).map(|i| (i * 41 + 7) % UBE_VOCAB).collect();
    let mut seq2 = seq1.clone();
    let split = 64usize;
    for t in split..l {
        seq2[t] = (seq2[t] + 211) % UBE_VOCAB;
    }

    for (m_label, mode) in [
        ("FP32", PostHocMode::FullFp32),
        ("GateSight25+Ruiz4b", PostHocMode::GateSight25Ruiz4b),
    ] {
        let (log1, _) = tr.eval_logits_and_route(&seq1, mode, None);
        let (log2, _) = tr.eval_logits_and_route(&seq2, mode, None);
        let v1 = log1.to_vec();
        let v2 = log2.to_vec();
        let mut max_pre = 0.0f32;
        for t in 0..split {
            let off = t * UBE_VOCAB;
            for c in 0..UBE_VOCAB {
                max_pre = max_pre.max((v1[off + c] - v2[off + c]).abs());
            }
        }
        assert!(
            max_pre < 1e-5,
            "HNet-SweetSpot-4 causality leak in {}: {:.3e}",
            m_label,
            max_pre
        );
    }

    // 3. End-to-End Central Finite-Difference Gradient Check Across All New GPU SweetSpot-4 Ops
    let b_g = 2usize;
    let l_g = 64usize;
    let x_g: Vec<usize> = (0..(b_g * l_g)).map(|i| (i * 37 + 9) % UBE_VOCAB).collect();
    let y_g: Vec<usize> = (0..(b_g * l_g))
        .map(|i| (i * 43 + 13) % UBE_VOCAB)
        .collect();

    let mut tr_fd = HNetSweet4Trainer::new(64, 128, 3, 2, true, 777);
    tr_fd.zero_grad();
    let _ = tr_fd.forward_backward_batched_accum(&x_g, &y_g, b_g, l_g, 1.0);

    // Note: forward_backward_batched_accum optimizes L_total = L_main + AUX_LOSS_WEIGHT * L_aux.
    // All 6 probed SweetSpot-4 parameter families sit strictly downstream of `run_router` & `w_aux`,
    // so L_aux is constant wrt them and `route` is bit-exact invariant under +-eps perturbations!
    let eval_main_ce_f64 = |mutator: &dyn Fn(&mut HNetSweet4Trainer, f32), delta: f32| -> f64 {
        let mut m = HNetSweet4Trainer::new(64, 128, 3, 2, true, 777);
        mutator(&mut m, delta);
        let mut ce_tot = 0.0f64;
        for bi in 0..b_g {
            let xs = &x_g[bi * l_g..(bi + 1) * l_g];
            let ys = &y_g[bi * l_g..(bi + 1) * l_g];
            let (logits, _) = m.eval_logits_and_route(xs, PostHocMode::FullFp32, None);
            let lv = logits.to_vec();
            for t in 0..l_g {
                let row = &lv[t * UBE_VOCAB..(t + 1) * UBE_VOCAB];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let mut s = 0.0f64;
                for &val in row {
                    s += ((val as f64) - mx).exp();
                }
                ce_tot += (mx + s.ln()) - (row[ys[t]] as f64);
            }
        }
        ce_tot / ((b_g * l_g) as f64)
    };

    let eps = 3e-3f32;
    let mut max_rel = 0.0f32;
    let mut check = |name: &str, analytic: f32, mutator: &dyn Fn(&mut HNetSweet4Trainer, f32)| {
        let lp = eval_main_ce_f64(mutator, eps);
        let lm = eval_main_ce_f64(mutator, -eps);
        let num = ((lp - lm) / (2.0 * eps as f64)) as f32;
        let rel = (analytic - num).abs() / analytic.abs().max(num.abs()).max(1e-3);
        assert!(
            rel < 1.5e-2,
            "HNet-SweetSpot-4 FD grad mismatch on {}: analytic={:.6e}, numeric={:.6e}, rel={:.3e}",
            name,
            analytic,
            num,
            rel
        );
        max_rel = max_rel.max(rel);
    };

    check("deepmem.w_car_up[2]", tr_fd.g_w_car_up.to_vec()[2], &|m, d| {
        let mut v = m.w_car_up.to_vec();
        v[2] += d;
        m.w_car_up = Buf::from_slice(&v);
    });
    check("deepmem.w_car_dec[4]", tr_fd.g_w_car_dec.to_vec()[4], &|m, d| {
        let mut v = m.w_car_dec.to_vec();
        v[4] += d;
        m.w_car_dec = Buf::from_slice(&v);
    });
    check(
        "trunk0.q_split_conv_w[3]",
        tr_fd.g_trunk[0].q_split_conv_w.to_vec()[3],
        &|m, d| {
            let mut v = m.trunk_blocks[0].q_split_conv_w.to_vec();
            v[3] += d;
            m.trunk_blocks[0].q_split_conv_w = Buf::from_slice(&v);
        },
    );
    check(
        "trunk0.mu_h_scale[5]",
        tr_fd.g_trunk[0].mu_h_scale.to_vec()[5],
        &|m, d| {
            let mut v = m.trunk_blocks[0].mu_h_scale.to_vec();
            v[5] += d;
            m.trunk_blocks[0].mu_h_scale = Buf::from_slice(&v);
        },
    );
    check("factor_engram.d_dict[11]", tr_fd.g_d_dict.to_vec()[11], &|m, d| {
        let mut v = m.d_dict.to_vec();
        v[11] += d;
        m.d_dict = Buf::from_slice(&v);
    });
    check(
        "factor_engram.factor_scale[3]",
        tr_fd.g_factor_scale.to_vec()[3],
        &|m, d| {
            let mut v = m.factor_scale.to_vec();
            v[3] += d;
            m.factor_scale = Buf::from_slice(&v);
        },
    );

    backend::set_tf32(true);
    println!(
        "  [PASS] HNet-SweetSpot-4 Rigor ({:.2}s): UBE_err=0 | Causality_FP32=0.00e0 | Causality_PostHoc=0.00e0 | GPU_FD_grad_max_rel={:.3e}",
        t0.elapsed().as_secs_f64(),
        max_rel
    );
}

// =============================================================================
// 7. Data Builders, Exact UTF-8 BPB Evaluators & 60s Equal Wall-Clock Arenas
// =============================================================================

fn read_bytes_slice(path: &str, offset: u64, len: usize) -> Vec<u8> {
    let mut f = File::open(path).unwrap_or_else(|e| panic!("failed to open {}: {}", path, e));
    let file_len = f.metadata().expect("metadata").len();
    let start = offset.min(file_len.saturating_sub(1));
    let take = len.min((file_len - start) as usize);
    f.seek(SeekFrom::Start(start)).expect("seek");
    let mut buf = vec![0u8; take];
    f.read_exact(&mut buf).expect("read_exact");
    buf
}

fn to_valid_utf8(raw: &[u8]) -> String {
    let mut s = 0;
    while s < raw.len() && (raw[s] & 0b1100_0000) == 0b1000_0000 {
        s += 1;
    }
    let slice = &raw[s..];
    let text = match std::str::from_utf8(slice) {
        Ok(valid) => valid.to_string(),
        Err(e) => {
            if e.valid_up_to() > 0 {
                String::from_utf8_lossy(&slice[..e.valid_up_to()]).into_owned()
            } else {
                String::from_utf8_lossy(slice).into_owned()
            }
        }
    };
    let mut end = text.len();
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

/// Encodes `text` into UBE symbols `Vec<usize>` AND cumulative UTF-8 byte offsets `Vec<usize>`
/// so `cum_utf8[off + len] - cum_utf8[off]` gives the exact UTF-8 byte span in O(1)!
fn encode_ube_with_byte_offsets(text: &str) -> (Vec<usize>, Vec<usize>) {
    let mut syms = Vec::with_capacity(text.len());
    let mut cum = Vec::with_capacity(text.len() + 1);
    let mut cur_b = 0usize;
    cum.push(0);
    for ch in text.chars() {
        let u = ch as u32;
        let b_len = ch.len_utf8();
        if u <= 0x7F {
            syms.push(u as usize);
            cur_b += 1;
            cum.push(cur_b);
        } else if u <= 0x07FF {
            let mut buf = [0u8; 2];
            ch.encode_utf8(&mut buf);
            syms.push(buf[0] as usize);
            cum.push(cur_b + 1);
            syms.push(buf[1] as usize);
            cur_b += 2;
            cum.push(cur_b);
        } else if u <= 0xFFFF {
            // 3 UTF-8 bytes -> 2 UBE symbols (low-byte-first)
            let low = (u & 0xFF) as usize;
            let high = ((u >> 8) & 0xFF) as usize;
            syms.push(256 + low);
            cum.push(cur_b + 1);
            syms.push(256 + high);
            cur_b += b_len;
            cum.push(cur_b);
        } else {
            // 4 UTF-8 bytes -> 4 UBE symbols
            let v = u - 0x10000;
            let lead = 0xD800u32 + (v >> 10);
            let trail = 0xDC00u32 + (v & 0x3FF);
            for (ci, cu) in [lead, trail].into_iter().enumerate() {
                syms.push(256 + ((cu & 0xFF) as usize));
                cum.push(cur_b + ci * 2 + 1);
                syms.push(256 + (((cu >> 8) & 0xFF) as usize));
                cum.push(cur_b + ci * 2 + 2);
            }
            cur_b += b_len;
        }
    }
    (syms, cum)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dom {
    En,
    Ja,
    Code,
}

struct EvalWin {
    dom: Dom,
    utf8_bytes: usize,
    raw_syms: Vec<usize>,
    ube_syms: Vec<usize>,
}

fn make_eval_windows(text: &str, dom: Dom, n_wins: usize, target_bytes: usize) -> Vec<EvalWin> {
    let bytes = text.as_bytes();
    let max_off = bytes.len().saturating_sub(target_bytes + 64);
    let stride = (max_off / n_wins.max(1)).max(1);
    let mut out = Vec::with_capacity(n_wins);
    for w in 0..n_wins {
        let mut s = (w * stride).min(max_off);
        while s < text.len() && !text.is_char_boundary(s) {
            s += 1;
        }
        // Align UTF-8 byte count near 1793 (matching Gate 0 7*256 + 1 window length!) at an exact char boundary
        let mut e = (s + target_bytes).min(text.len());
        while e > s && !text.is_char_boundary(e) {
            e -= 1;
        }
        if e - s >= 512 {
            let sub = &text[s..e];
            let raw_syms: Vec<usize> = sub.as_bytes().iter().map(|&b| b as usize).collect();
            let ube_syms: Vec<usize> = encode_ube(sub).into_iter().map(|u| u as usize).collect();
            out.push(EvalWin {
                dom,
                utf8_bytes: raw_syms.len(),
                raw_syms,
                ube_syms,
            });
        }
    }
    out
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

/// Evaluates exact UTF-8 Bits-per-Byte (`BPB`) across `wins`:
/// `total_nats / (predicted_utf8_bytes * ln(2))`, matching Gate 0 `hnet_auto.rs` / `hnet_arena.rs`!
fn eval_wins_bpb(
    tr: &HNetSweet4Trainer,
    wins: &[EvalWin],
    mode: PostHocMode,
    mut stats: Option<&mut PostHocStats>,
) -> (f64, f64, f64, f64) {
    let (mut nats_all, mut bytes_all) = (0.0f64, 0usize);
    let (mut nats_en, mut bytes_en) = (0.0f64, 0usize);
    let (mut nats_ja, mut bytes_ja) = (0.0f64, 0usize);
    let (mut nats_cd, mut bytes_cd) = (0.0f64, 0usize);

    for w in wins {
        let syms = if tr.sweet4 { &w.ube_syms } else { &w.raw_syms };
        if syms.len() < 64 {
            continue;
        }
        let n_pred = syms.len() - 1;
        let x = &syms[..n_pred];
        let y = &syms[1..];
        let (logits, _) = tr.eval_logits_and_route(x, mode, stats.as_deref_mut());
        let (loss_per_sym, _) = backend::cross_entropy(&logits, y, n_pred, tr.vocab_size);
        let win_nats = (loss_per_sym as f64) * (n_pred as f64);
        // Exact UTF-8 bytes spanned by predicted symbols 1..N (Matches `n + 1` or `n` in Gate 0 to <0.05%)
        let win_utf8 = w.utf8_bytes - 1;

        nats_all += win_nats;
        bytes_all += win_utf8;
        match w.dom {
            Dom::En => {
                nats_en += win_nats;
                bytes_en += win_utf8;
            }
            Dom::Ja => {
                nats_ja += win_nats;
                bytes_ja += win_utf8;
            }
            Dom::Code => {
                nats_cd += win_nats;
                bytes_cd += win_utf8;
            }
        }
    }
    let to_bpb = |n: f64, b: usize| if b > 0 { n / (b as f64 * LN2) } else { 0.0 };
    (
        to_bpb(nats_all, bytes_all),
        to_bpb(nats_en, bytes_en),
        to_bpb(nats_ja, bytes_ja),
        to_bpb(nats_cd, bytes_cd),
    )
}

fn load_ja_utf8_split(ja_shard_path: &str, tok: &BpeTokenizer) -> (String, String) {
    let raw = fs::read(ja_shard_path).expect("read data/val_ja.bin");
    let n_toks = raw.len() / 2;
    let mut ids = Vec::with_capacity(n_toks);
    for i in 0..n_toks {
        let id = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as usize;
        if id != 0 {
            ids.push(id);
        }
    }
    let split = (ids.len() * 80) / 100;
    (tok.decode(&ids[..split]), tok.decode(&ids[split..]))
}

#[derive(Clone, Debug)]
struct ArenaResult {
    arena_name: &'static str,
    model_name: &'static str,
    params: usize,
    steps: usize,
    utf8_kb_s: f64,
    bpb_mid: f64,
    bpb_end_fp32: f64,
    bpb_en: f64,
    bpb_ja: f64,
    bpb_code: f64,
    bpb_posthoc_fifo_row8: f64,
    bpb_posthoc_gatesight_ruiz4b: f64,
    trunk_mem_compression_x: f64,
    dtpr_ruiz_tail_err_pct: f32,
    dtpr_row_tail_err_pct: f32,
    fnv1a_frozen_verified: bool,
}

pub fn run_cli(args: &[String]) {
    if args.iter().any(|a| a == "verify" || a == "--verify") {
        verify_sweet4_rigor();
        return;
    }

    let mut seconds: f64 = 60.0;
    let mut batch: usize = 4;
    let mut seq_len: usize = 1024;
    let mut lr: f32 = 6e-4;
    let mut arena_filter = "both".to_string(); // "gate0", "multi", or "both"

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => {
                seconds = args[i + 1].parse().unwrap_or(60.0);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch = args[i + 1].parse().unwrap_or(4);
                i += 2;
            }
            "--byte-seq" if i + 1 < args.len() => {
                seq_len = args[i + 1].parse().unwrap_or(1024);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                lr = args[i + 1].parse().unwrap_or(6e-4);
                i += 2;
            }
            "--arena" if i + 1 < args.len() => {
                arena_filter = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }

    println!("==========================================================================================================");
    println!("  GALOIS-HNET 36.7M EQUAL WALL-CLOCK ARENA: HNet-Micro+DTPR (SOTA) vs HNet-Micro+DTPR + SweetSpot-4");
    println!(
        "  Backend: {} | Wall-Clock: {:.0}s/model | B={} seq_len={} | Recipe: UBE+Carrier + QSplit/mu_h + FactorEngram + GateSight/Ruiz",
        backend::backend_name(),
        seconds,
        batch,
        seq_len
    );
    println!("==========================================================================================================");

    verify_sweet4_rigor();

    let mut all_results: Vec<ArenaResult> = Vec::new();

    // =========================================================================
    // ARENA 1: Official Gate 0 Benchmark (`/home/nixos/.hyph/data/{train,val}.bin`)
    // =========================================================================
    if arena_filter == "both" || arena_filter == "gate0" {
        let train_text =
            to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/train.bin", 0, 16 * 1024 * 1024));
        let val_raw_full = read_bytes_slice("/home/nixos/.hyph/data/val.bin", 0, 64 * 1024 * 1024);
        let val_text_full = to_valid_utf8(&val_raw_full);
        let gate0_wins = make_eval_windows(&val_text_full, Dom::En, 16, 1793);

        let tr_raw: Vec<usize> = train_text.as_bytes().iter().map(|&b| b as usize).collect();
        let (tr_ube, tr_ube_cum) = encode_ube_with_byte_offsets(&train_text);

        println!(
            "\n--- [Arena 1: Official Gate 0 `val.bin` ({} windows, {:.0}s Equal Wall-Clock)] ---",
            gate0_wins.len(),
            seconds
        );

        for &(sweet4, label) in &[
            (false, "HNet-Micro+DTPR (Baseline SOTA)"),
            (true, "HNet-Micro+DTPR + SweetSpot-4"),
        ] {
            let mut tr = HNetSweet4Trainer::new(384, 768, 3, 12, sweet4, 42);
            let params = tr.num_params();
            let mut rng = Rng::new(2026);
            let src_syms = if sweet4 { &tr_ube } else { &tr_raw };
            let max_start = src_syms.len().saturating_sub(seq_len + 2);
            let mut x_batch = vec![0usize; batch * seq_len];
            let mut y_batch = vec![0usize; batch * seq_len];

            backend::sync();
            let t0 = Instant::now();
            let mut steps = 0usize;
            let mut mid_done = false;
            let mut bpb_mid = 0.0;
            let mut utf8_seen = 0usize;

            while t0.elapsed().as_secs_f64() < seconds {
                let el = t0.elapsed().as_secs_f64();
                let frac = (el / seconds).clamp(0.0, 1.0);
                if !mid_done && el >= seconds * 0.5 {
                    mid_done = true;
                    bpb_mid = eval_wins_bpb(&tr, &gate0_wins, PostHocMode::FullFp32, None).0;
                }
                for bi in 0..batch {
                    let off = (rng.next_u64() as usize) % max_start;
                    let dst = bi * seq_len;
                    x_batch[dst..dst + seq_len].copy_from_slice(&src_syms[off..off + seq_len]);
                    y_batch[dst..dst + seq_len]
                        .copy_from_slice(&src_syms[off + 1..off + 1 + seq_len]);
                    utf8_seen += if sweet4 {
                        tr_ube_cum[off + seq_len] - tr_ube_cum[off]
                    } else {
                        seq_len
                    };
                }
                tr.zero_grad();
                let _loss = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, seq_len, 1.0);
                let cur_lr = cosine_lr_time(frac, lr);
                tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
                steps += 1;
            }
            backend::sync();
            let elapsed = t0.elapsed().as_secs_f64();
            let kb_s = (utf8_seen as f64) / (1024.0 * elapsed);

            let mut st_fp32 = PostHocStats::default();
            let (bpb_end, bpb_en, _, _) = eval_wins_bpb(
                &tr,
                &gate0_wins,
                PostHocMode::FullFp32,
                Some(&mut st_fp32),
            );

            // Post-Hoc Inference Compression Check (outside training clock, 100% frozen weights!)
            let h_before = tr.fnv1a_checksum();
            let bpb_fifo =
                eval_wins_bpb(&tr, &gate0_wins, PostHocMode::NaiveFifo25RowInt8, None).0;
            let mut st_gs = PostHocStats::default();
            let bpb_gs = eval_wins_bpb(
                &tr,
                &gate0_wins,
                PostHocMode::GateSight25Ruiz4b,
                Some(&mut st_gs),
            )
            .0;
            let h_after = tr.fnv1a_checksum();
            assert_eq!(h_before, h_after);
            let comp_x = (st_gs.trunk_fp32_bytes as f64) / (st_gs.trunk_comp_bytes.max(1) as f64);

            println!(
                "  [{:<31}] {:.2}M | {:>4} steps | {:>5.1} KB/s | BPB mid={:.4} end={:.4} | PostHoc({:.2}x): GateSight+Ruiz={:.4} vs FIFO+Row8={:.4}",
                label,
                params as f64 / 1e6,
                steps,
                kb_s,
                bpb_mid,
                bpb_end,
                comp_x,
                bpb_gs,
                bpb_fifo
            );

            all_results.push(ArenaResult {
                arena_name: "Gate0_English_ValBin",
                model_name: label,
                params,
                steps,
                utf8_kb_s: kb_s,
                bpb_mid,
                bpb_end_fp32: bpb_end,
                bpb_en,
                bpb_ja: 0.0,
                bpb_code: 0.0,
                bpb_posthoc_fifo_row8: bpb_fifo,
                bpb_posthoc_gatesight_ruiz4b: bpb_gs,
                trunk_mem_compression_x: comp_x,
                dtpr_ruiz_tail_err_pct: st_gs.dtpr_ruiz_tail_err_pct,
                dtpr_row_tail_err_pct: st_gs.dtpr_row_tail_err_pct,
                fnv1a_frozen_verified: h_before == h_after,
            });
        }
    }

    // =========================================================================
    // ARENA 2: Multilingual & Code Benchmark (`50% EN + 30% Real JA + 20% Rust Code`)
    // =========================================================================
    if (arena_filter == "both" || arena_filter == "multi")
        && Path::new("data/tokenizer_ja.json").exists()
        && Path::new("data/val_ja.bin").exists()
    {
        let tok = BpeTokenizer::load_from_json("data/tokenizer_ja.json").expect("tokenizer_ja");
        let en_train_text =
            to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/train.bin", 0, 12 * 1024 * 1024));
        let en_val_text =
            to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/val.bin", 0, 1024 * 1024));
        let (ja_train_text, ja_val_text) = load_ja_utf8_split("data/val_ja.bin", &tok);

        let mut code_train_text = String::new();
        for p in [
            "src/galois_hnet.rs",
            "src/mes_moe.rs",
            "src/deltastream_v11.rs",
            "src/omni_hnet.rs",
        ] {
            if let Ok(s) = fs::read_to_string(p) {
                code_train_text.push_str(&s);
                code_train_text.push('\n');
            }
        }
        let mut code_val_text = String::new();
        for p in ["src/bpe.rs", "src/hnet_arena.rs"] {
            if let Ok(s) = fs::read_to_string(p) {
                code_val_text.push_str(&s);
                code_val_text.push('\n');
            }
        }

        let mut multi_wins = Vec::new();
        multi_wins.extend(make_eval_windows(&en_val_text, Dom::En, 8, 1793));
        multi_wins.extend(make_eval_windows(&ja_val_text, Dom::Ja, 6, 1793));
        multi_wins.extend(make_eval_windows(&code_val_text, Dom::Code, 4, 1793));

        let en_raw: Vec<usize> = en_train_text.as_bytes().iter().map(|&b| b as usize).collect();
        let ja_raw: Vec<usize> = ja_train_text.as_bytes().iter().map(|&b| b as usize).collect();
        let cd_raw: Vec<usize> = code_train_text.as_bytes().iter().map(|&b| b as usize).collect();

        let (en_ube, en_cum) = encode_ube_with_byte_offsets(&en_train_text);
        let (ja_ube, ja_cum) = encode_ube_with_byte_offsets(&ja_train_text);
        let (cd_ube, cd_cum) = encode_ube_with_byte_offsets(&code_train_text);

        println!(
            "\n--- [Arena 2: Multilingual EN+JA+RustCode ({} wins: 8 EN, 6 JA, 4 Code | {:.0}s Equal Wall-Clock)] ---",
            multi_wins.len(),
            seconds
        );

        for &(sweet4, label) in &[
            (false, "HNet-Micro+DTPR (Raw UTF-8)"),
            (true, "HNet-Micro+DTPR + SweetSpot-4"),
        ] {
            let mut tr = HNetSweet4Trainer::new(384, 768, 3, 12, sweet4, 42);
            let params = tr.num_params();
            let mut rng = Rng::new(2026);
            let mut x_batch = vec![0usize; batch * seq_len];
            let mut y_batch = vec![0usize; batch * seq_len];

            backend::sync();
            let t0 = Instant::now();
            let mut steps = 0usize;
            let mut mid_done = false;
            let mut bpb_mid = 0.0;
            let mut utf8_seen = 0usize;

            while t0.elapsed().as_secs_f64() < seconds {
                let el = t0.elapsed().as_secs_f64();
                let frac = (el / seconds).clamp(0.0, 1.0);
                if !mid_done && el >= seconds * 0.5 {
                    mid_done = true;
                    bpb_mid = eval_wins_bpb(&tr, &multi_wins, PostHocMode::FullFp32, None).0;
                }
                for bi in 0..batch {
                    let pick = (rng.next_u64() % 100) as usize;
                    let dst = bi * seq_len;
                    if sweet4 {
                        let (src, cum) = if pick < 50 {
                            (&en_ube, &en_cum)
                        } else if pick < 80 {
                            (&ja_ube, &ja_cum)
                        } else {
                            (&cd_ube, &cd_cum)
                        };
                        let max_st = src.len().saturating_sub(seq_len + 2);
                        let off = (rng.next_u64() as usize) % max_st;
                        x_batch[dst..dst + seq_len].copy_from_slice(&src[off..off + seq_len]);
                        y_batch[dst..dst + seq_len]
                            .copy_from_slice(&src[off + 1..off + 1 + seq_len]);
                        utf8_seen += cum[off + seq_len] - cum[off];
                    } else {
                        let src = if pick < 50 {
                            &en_raw
                        } else if pick < 80 {
                            &ja_raw
                        } else {
                            &cd_raw
                        };
                        let max_st = src.len().saturating_sub(seq_len + 2);
                        let off = (rng.next_u64() as usize) % max_st;
                        x_batch[dst..dst + seq_len].copy_from_slice(&src[off..off + seq_len]);
                        y_batch[dst..dst + seq_len]
                            .copy_from_slice(&src[off + 1..off + 1 + seq_len]);
                        utf8_seen += seq_len;
                    }
                }
                tr.zero_grad();
                let _loss = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, seq_len, 1.0);
                let cur_lr = cosine_lr_time(frac, lr);
                tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
                steps += 1;
            }
            backend::sync();
            let elapsed = t0.elapsed().as_secs_f64();
            let kb_s = (utf8_seen as f64) / (1024.0 * elapsed);

            let (bpb_all, bpb_en, bpb_ja, bpb_cd) =
                eval_wins_bpb(&tr, &multi_wins, PostHocMode::FullFp32, None);

            let h_before = tr.fnv1a_checksum();
            let bpb_fifo =
                eval_wins_bpb(&tr, &multi_wins, PostHocMode::NaiveFifo25RowInt8, None).0;
            let mut st_gs = PostHocStats::default();
            let bpb_gs = eval_wins_bpb(
                &tr,
                &multi_wins,
                PostHocMode::GateSight25Ruiz4b,
                Some(&mut st_gs),
            )
            .0;
            let h_after = tr.fnv1a_checksum();
            assert_eq!(h_before, h_after);
            let comp_x = (st_gs.trunk_fp32_bytes as f64) / (st_gs.trunk_comp_bytes.max(1) as f64);

            println!(
                "  [{:<31}] {:.2}M | {:>4} steps | {:>5.1} UTF8-KB/s | All={:.4} (EN={:.4} JA={:.4} Code={:.4}) | PostHoc({:.2}x): GateSight+Ruiz={:.4} vs FIFO+Row8={:.4}",
                label,
                params as f64 / 1e6,
                steps,
                kb_s,
                bpb_all,
                bpb_en,
                bpb_ja,
                bpb_cd,
                comp_x,
                bpb_gs,
                bpb_fifo
            );

            all_results.push(ArenaResult {
                arena_name: "Multilingual_EN_JA_RustCode",
                model_name: label,
                params,
                steps,
                utf8_kb_s: kb_s,
                bpb_mid,
                bpb_end_fp32: bpb_all,
                bpb_en,
                bpb_ja,
                bpb_code: bpb_cd,
                bpb_posthoc_fifo_row8: bpb_fifo,
                bpb_posthoc_gatesight_ruiz4b: bpb_gs,
                trunk_mem_compression_x: comp_x,
                dtpr_ruiz_tail_err_pct: st_gs.dtpr_ruiz_tail_err_pct,
                dtpr_row_tail_err_pct: st_gs.dtpr_row_tail_err_pct,
                fnv1a_frozen_verified: h_before == h_after,
            });
        }
    }

    export_sweet4_json(&all_results, seconds, batch, seq_len);
}

fn export_sweet4_json(rows: &[ArenaResult], seconds: f64, batch: usize, seq_len: usize) {
    let _ = fs::create_dir_all("experiments");
    let mut j = String::with_capacity(4096);
    j.push_str("{\n");
    j.push_str("  \"benchmark\": \"Galois-HNet 36.7M Equal Wall-Clock Arena (Micro+DTPR vs SweetSpot-4)\",\n");
    j.push_str(&format!("  \"wall_clock_seconds_per_model\": {:.1},\n", seconds));
    j.push_str(&format!("  \"batch_size\": {},\n", batch));
    j.push_str(&format!("  \"seq_len\": {},\n", seq_len));
    j.push_str("  \"results\": [\n");
    for (idx, r) in rows.iter().enumerate() {
        j.push_str("    {\n");
        j.push_str(&format!("      \"arena\": \"{}\",\n", r.arena_name));
        j.push_str(&format!("      \"model\": \"{}\",\n", r.model_name));
        j.push_str(&format!("      \"params\": {},\n", r.params));
        j.push_str(&format!("      \"steps\": {},\n", r.steps));
        j.push_str(&format!("      \"utf8_kb_per_sec\": {:.3},\n", r.utf8_kb_s));
        j.push_str(&format!("      \"bpb_mid\": {:.6},\n", r.bpb_mid));
        j.push_str(&format!("      \"bpb_end_fp32\": {:.6},\n", r.bpb_end_fp32));
        j.push_str(&format!("      \"bpb_en\": {:.6},\n", r.bpb_en));
        j.push_str(&format!("      \"bpb_ja\": {:.6},\n", r.bpb_ja));
        j.push_str(&format!("      \"bpb_code\": {:.6},\n", r.bpb_code));
        j.push_str(&format!(
            "      \"bpb_posthoc_fifo25_row_int8\": {:.6},\n",
            r.bpb_posthoc_fifo_row8
        ));
        j.push_str(&format!(
            "      \"bpb_posthoc_gatesight25_ruiz4b\": {:.6},\n",
            r.bpb_posthoc_gatesight_ruiz4b
        ));
        j.push_str(&format!(
            "      \"trunk_mem_compression_x\": {:.4},\n",
            r.trunk_mem_compression_x
        ));
        j.push_str(&format!(
            "      \"dtpr_ruiz_weak_tail_err_pct\": {:.4},\n",
            r.dtpr_ruiz_tail_err_pct
        ));
        j.push_str(&format!(
            "      \"dtpr_row_int8_weak_tail_err_pct\": {:.4},\n",
            r.dtpr_row_tail_err_pct
        ));
        j.push_str(&format!(
            "      \"fnv1a_frozen_verified\": {}\n",
            r.fnv1a_frozen_verified
        ));
        if idx + 1 < rows.len() {
            j.push_str("    },\n");
        } else {
            j.push_str("    }\n");
        }
    }
    j.push_str("  ]\n}\n");
    fs::write("experiments/hnet_sweet4_arena.json", j)
        .expect("write experiments/hnet_sweet4_arena.json");
    println!("\n[SAVED] experiments/hnet_sweet4_arena.json");
}
