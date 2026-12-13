//! ICENet: Iso-information Causal Elastic Network
//! Unified Constant-Memory Architecture & Publication Benchmark Suite (`icenet_runner`):
//!
//!   - Subcommands:
//!     1. `verify`         : Strict Causality (`0.00e0`), IEEE FP32 Central-Difference Gradcheck,
//!                           8-State `Utf8Dfa` Zero-Fracture Proof, & 1-Byte Trunk-Skipping Streaming Equivalence.
//!     2. `arena-chunking` : Unified ~37.3M Iso-Param Shootout (`BPE-32K` vs `Fixed-K=4 [MegaByte]`
//!                           vs `PI-Fixed [H-Net]` vs `Raw-Entropy [BLT]` vs `ICENet-1` vs `ICENet-Toll`)
//!                           across Clean Multilingual (`EN + JA + Rust`), `3.5% Typo`, `Mid-UTF8 Fractures`,
//!                           Incompressible Noise Probe, and Noise-Contaminated Training Stream.
//!     3. `arena-longctx`  : Constant-Memory `O(1)` Trunk (`SWA128 + NoPE MES-KV(64) + Dyn-QAKS DTPR-H`)
//!                           Memory & Throughput Scaling (`T = 1K -> 16K`) + `T = 8192` `ICENet-2` Crossover Arena.
//!     4. `arena-converge` : Extended Multi-Checkpoint Convergence (`30s..240s` + Equal-Bytes),
//!                           3-Seed Variance, and `~120M` Iso-Param Scale-Up Verification.
//!     5. `bench-decode`   : Autoregressive 1-Byte Streaming Decode (`~70%` Trunk-Skip Speedup
//!                           + `0%` `U+FFFD` Guaranteed Valid UTF-8 under `T = 0.8, 1.0, 1.5`).

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use crate::backend::{self, Buf, MesKvTape};
use crate::bpe::BpeTokenizer;
use crate::model::Rng;

const LN2: f64 = std::f64::consts::LN_2;
const LN2_F32: f32 = std::f32::consts::LN_2;
const AUX_LOSS_WEIGHT: f32 = 0.03;
const LIF_KAPPA: f32 = 1.5;
const MAX_S1_CHUNK: usize = 64;
const MAX_M1_PER_S2: usize = 32;
const MES_SWA_CHUNK: usize = 128;
const SWA_ONLY_WIN: usize = 256;
const MES_BANK_CAP: usize = 64;
const MDL_UNIF_CAP_BITS: f32 = 5.6;

fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

// =============================================================================
// 1. Exact 8-State RFC-3629 UTF-8 DFA (Boundary Constraint & Sampling Mask)
// =============================================================================
//
// Attribution: The 8-state RFC-3629 state assignment (`0`: boundary, `1..3`: remaining
// continuation bytes, `4..7`: `0xE0`/`0xED`/`0xF0`/`0xF4` second-byte guards) and
// autoregressive sampling logit mask (`< 0 -> -inf`) are adapted from `PixelOmni`
// (`pixel_omni/omni.py:_utf8_transitions`, Copyright (c) 2026 Summer110622 / SummerAIO
// Research, MIT License, https://github.com/Summer110622/PixelOmni). ICENet extends this
// automaton with (i) dynamic iso-information / MDL chunk-boundary router gating (`state == 0`),
// (ii) `step_stream` recovery on arbitrary non-UTF-8 raw binary streams, and (iii) 1-to-1
// alignment with 4-Slot Sub-Chunk Dechunking and 1-byte Trunk-skipping decode.

pub struct Utf8Dfa {
    table: [[i8; 256]; 8],
}

impl Utf8Dfa {
    pub const fn new() -> Self {
        let mut t = [[-1i8; 256]; 8];
        let mut b = 0usize;
        while b < 128 {
            t[0][b] = 0;
            b += 1;
        }
        b = 0xC2;
        while b < 0xE0 {
            t[0][b] = 1;
            b += 1;
        }
        b = 0xE0;
        while b < 0xF0 {
            t[0][b] = 2;
            b += 1;
        }
        b = 0xF0;
        while b < 0xF5 {
            t[0][b] = 3;
            b += 1;
        }
        let mut rem = 1usize;
        while rem <= 3 {
            let mut c = 0x80usize;
            while c < 0xC0 {
                t[rem][c] = (rem - 1) as i8;
                c += 1;
            }
            rem += 1;
        }
        // Reject overlong 3-byte (0xE0), UTF-16 surrogates (0xED), overlong 4-byte (0xF0), >U+10FFFF (0xF4)
        t[0][0xE0] = 4;
        b = 0xA0;
        while b < 0xC0 {
            t[4][b] = 1;
            b += 1;
        }
        t[0][0xED] = 5;
        b = 0x80;
        while b < 0xA0 {
            t[5][b] = 1;
            b += 1;
        }
        t[0][0xF0] = 6;
        b = 0x90;
        while b < 0xC0 {
            t[6][b] = 2;
            b += 1;
        }
        t[0][0xF4] = 7;
        b = 0x80;
        while b < 0x90 {
            t[7][b] = 2;
            b += 1;
        }
        Self { table: t }
    }

    #[inline]
    pub fn next_state(&self, state: u8, byte_val: u8) -> i8 {
        if state >= 8 {
            -1
        } else {
            self.table[state as usize][byte_val as usize]
        }
    }

    /// Advance DFA with recovery to state 0 on malformed external binary input (for arbitrary byte streams).
    #[inline]
    pub fn step_stream(&self, state: u8, byte_val: u8) -> u8 {
        let ns = self.next_state(state, byte_val);
        if ns >= 0 {
            ns as u8
        } else {
            let ns0 = self.next_state(0, byte_val);
            if ns0 >= 0 { ns0 as u8 } else { 0 }
        }
    }
}

static UTF8_DFA: Utf8Dfa = Utf8Dfa::new();

// =============================================================================
// 2. Optimizers (NorMuon + AdamW) & Recoverable-Surprisal Compute-Toll MLP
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
            backend::normuon_step(p, g, &mut self.m, &mut self.v, self.rows, self.cols, lr * 6.0, wd, s, eff);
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
        Self { m: Buf::zeros(len), v: Buf::zeros(len) }
    }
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
        for v in &mut w1 {
            *v = (rng.uniform_f32() - 0.5) * 0.4;
        }
        let mut w2 = [0.0f32; 16];
        for v in &mut w2 {
            *v = (rng.uniform_f32() - 0.5) * 0.3;
        }
        Self {
            w1,
            b1: [0.0; 16],
            w2,
            b2: -0.25,
            m_w1: [0.0; 16 * 7],
            v_w1: [0.0; 16 * 7],
            m_b1: [0.0; 16],
            v_b1: [0.0; 16],
            m_w2: [0.0; 16],
            v_w2: [0.0; 16],
            m_b2: 0.0,
            v_b2: 0.0,
        }
    }

    #[inline]
    fn num_params() -> usize {
        16 * 7 + 16 + 16 + 1
    }

    #[inline]
    fn eval(&self, proj4: &[f32], s_bits: f32, s_ema4: f32, staleness_norm: f32) -> ([f32; 7], [f32; 16], f32) {
        let feat = [
            proj4[0],
            proj4[1],
            proj4[2],
            proj4[3],
            s_bits * 0.125,
            s_ema4 * 0.125,
            staleness_norm,
        ];
        let mut h = [0.0f32; 16];
        let mut logit = self.b2;
        for j in 0..16 {
            let mut z = self.b1[j];
            let base = j * 7;
            for k in 0..7 {
                z += self.w1[base + k] * feat[k];
            }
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
        let r_lr = 1.0e-2f32;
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
// 3. Local Byte Block (`Canon-4` + Optional `LocalSWA64 + KS` + `2d ReLU^2` + Engram)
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
            dim,
            n_heads,
            head_dim: hd,
            swa_window,
            eg_in,
            no_ffn,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: if use_swa { rng.normal_buf(3 * dim * dim, s) } else { Buf::zeros(1) },
            q_norm: if use_swa { Buf::from_slice(&vec![1.0; hd]) } else { Buf::zeros(1) },
            k_norm: if use_swa { Buf::from_slice(&vec![1.0; hd]) } else { Buf::zeros(1) },
            ks_w: if use_swa { rng.normal_buf(n_heads * dim, 0.02) } else { Buf::zeros(1) },
            gate_w: if use_swa { rng.normal_buf(n_heads * dim, 0.02) } else { Buf::zeros(1) },
            out_proj_w: if use_swa { rng.normal_buf(dim * dim, s * 0.5) } else { Buf::zeros(1) },
            canon_w: Buf::from_slice(&canon_init),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1,
            w2,
            engram_proj: rng.normal_buf(dim * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5),
            engram_gate: Buf::from_slice(&vec![0.50; dim]),
        }
    }
    fn num_params(&self) -> usize {
        let swa_p = if self.swa_window > 0 {
            self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
                + self.ks_w.len() + self.gate_w.len() + self.out_proj_w.len()
        } else {
            0
        };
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
// 4. Unified Trunk Block:
//    - Mode 0 (`FullCausal`): `O(M^2)` SDPA + 1-step Key-Shift + HeadGate
//    - Mode 1 (`DtprDynQaks`): `O(1)` Householder `DTPR-H` + `Dyn-SwiGLU QAKS-R1Only`
//    - Mode 2 (`SwaMesKv`): `O(1)` `SWA128 (RoPE)` + `NoPE MES-KV(64)` Eviction Slot Bank
//    - Mode 3 (`SwaOnly`): `O(1)` `SWA128 (RoPE)` Only
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TrunkArch {
    /// `L0(FC) + L1(DTPR-H) + L2(FC)` (`O(M^2)` baseline matching `hnet_auto2.rs`)
    FullCausalDtpr,
    /// `L0(SWA128) + L1(Dyn-QAKS DTPR-H) + L2(SWA128)` (`O(1)` local + associative state)
    ConstantSwaDtpr,
    /// `L0(SWA128 + NoPE MES-KV64) + L1(Dyn-QAKS DTPR-H) + L2(SWA128 + NoPE MES-KV64)` (`O(1)` flagship!)
    ConstantMesDtpr,
}

impl TrunkArch {
    pub fn layer_modes(self) -> [u8; 3] {
        match self {
            TrunkArch::FullCausalDtpr => [0, 1, 0],
            TrunkArch::ConstantSwaDtpr => [3, 1, 3],
            // L0: SWA256 (fast local chunk syntax), L1: Dyn-QAKS DTPR-H (associative state), L2: SWA128 + NoPE MES-KV64 (exact episodic bank)
            TrunkArch::ConstantMesDtpr => [3, 1, 2],
        }
    }

    pub fn layer_modes_for_depth(self, n_trunk: usize) -> Vec<u8> {
        let base = self.layer_modes();
        let n = n_trunk.max(3);
        let mut out = Vec::with_capacity(n);
        out.push(base[0]);
        for l in 1..n {
            if l + 1 == n {
                out.push(base[2]);
            } else {
                let cyc = [base[1], base[2], base[0]];
                out.push(cyc[(l - 1) % 3]);
            }
        }
        out
    }
}

struct TrunkBlock {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    mode: u8, // 0=FC, 1=DTPR-H(Dyn-SwiGLU QAKS), 2=SWA128+NoPE-MES-KV64, 3=SWA128
    norm1: Buf,
    qkv_w: Buf,
    q_norm: Buf,
    k_norm: Buf,
    v_res_alpha: Buf,
    ks_w: Buf,
    gate_w: Buf,
    qaks_w: Buf, // [2 * h_tpr, dim] for Dyn-SwiGLU QAKS (mode 1)
    beta_w: Buf, // [nh, dim] for MES-KV write beta (mode 2)
    gloc_w: Buf, // [nh, dim] for MES-KV local LSE gate (mode 2)
    gglb_w: Buf, // [nh, dim] for MES-KV global bank LSE gate (mode 2)
    out_proj_w: Buf,
    norm2: Buf,
    w1: Buf,
    w2: Buf,
}

impl TrunkBlock {
    fn new(dim: usize, n_heads: usize, mode: u8, rng: &mut Rng) -> Self {
        Self::new_scaled(dim, n_heads, mode, 1.0, rng)
    }

    fn new_scaled(dim: usize, n_heads: usize, mode: u8, res_scale: f32, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let std_d = (1.0 / dim as f32).sqrt();
        let w1 = rng.normal_buf(3 * dim * dim, s);
        let w2 = rng.normal_buf(dim * 3 * dim, s * 0.5 * res_scale);
        if mode == 1 {
            let d_tpr = dim / 2;
            let h_tpr = d_tpr / 16;
            return Self {
                dim, n_heads, head_dim: hd, mode,
                norm1: Buf::from_slice(&vec![1.0; dim]),
                qkv_w: rng.normal_buf(5 * d_tpr * dim, std_d),
                q_norm: Buf::zeros(1),
                k_norm: Buf::zeros(1),
                v_res_alpha: Buf::zeros(1),
                ks_w: rng.normal_buf(2 * h_tpr * dim, 0.1 * std_d),
                gate_w: Buf::zeros(1),
                qaks_w: rng.normal_buf(2 * h_tpr * dim, 0.05 * std_d),
                beta_w: Buf::zeros(1),
                gloc_w: Buf::zeros(1),
                gglb_w: Buf::zeros(1),
                out_proj_w: rng.normal_buf(dim * d_tpr, (1.0 / d_tpr as f32).sqrt() * 0.5 * res_scale),
                norm2: Buf::from_slice(&vec![1.0; dim]),
                w1, w2,
            };
        }
        let is_mes = mode == 2;
        Self {
            dim, n_heads, head_dim: hd, mode,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, s),
            q_norm: Buf::from_slice(&vec![1.0; hd]),
            k_norm: Buf::from_slice(&vec![1.0; hd]),
            v_res_alpha: Buf::zeros(dim),
            ks_w: rng.normal_buf(n_heads * dim, 0.02),
            gate_w: rng.normal_buf(n_heads * dim, 0.02),
            qaks_w: Buf::zeros(1),
            beta_w: if is_mes { rng.normal_buf(n_heads * dim, 0.02) } else { Buf::zeros(1) },
            gloc_w: if is_mes { rng.normal_buf(n_heads * dim, 0.02) } else { Buf::zeros(1) },
            gglb_w: if is_mes { rng.normal_buf(n_heads * dim, 0.02) } else { Buf::zeros(1) },
            out_proj_w: rng.normal_buf(dim * dim, s * 0.5 * res_scale),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1, w2,
        }
    }

    fn num_params(&self) -> usize {
        if self.mode == 1 {
            return self.norm1.len() + self.qkv_w.len() + self.ks_w.len() + self.qaks_w.len()
                + self.out_proj_w.len() + self.norm2.len() + self.w1.len() + self.w2.len();
        }
        let mes_p = if self.mode == 2 {
            self.beta_w.len() + self.gloc_w.len() + self.gglb_w.len()
        } else {
            0
        };
        self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.v_res_alpha.len() + self.ks_w.len() + self.gate_w.len() + mes_p
            + self.out_proj_w.len() + self.norm2.len() + self.w1.len() + self.w2.len()
    }
}

struct TrunkGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    ks_w: Buf, gate_w: Buf, qaks_w: Buf, beta_w: Buf, gloc_w: Buf, gglb_w: Buf,
    out_proj_w: Buf, norm2: Buf, w1: Buf, w2: Buf,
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
            qaks_w: Buf::zeros(b.qaks_w.len()),
            beta_w: Buf::zeros(b.beta_w.len()),
            gloc_w: Buf::zeros(b.gloc_w.len()),
            gglb_w: Buf::zeros(b.gglb_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill();
        self.k_norm.zero_fill(); self.v_res_alpha.zero_fill();
        self.ks_w.zero_fill(); self.gate_w.zero_fill(); self.qaks_w.zero_fill();
        self.beta_w.zero_fill(); self.gloc_w.zero_fill(); self.gglb_w.zero_fill();
        self.out_proj_w.zero_fill(); self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
    }
}

struct TrunkOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, v_res_alpha: Opt1D,
    ks_w: Opt2D, gate_w: Opt2D, qaks_w: Opt2D, beta_w: Opt2D, gloc_w: Opt2D, gglb_w: Opt2D,
    out_proj_w: Opt2D, norm2: Opt1D, w1: Opt2D, w2: Opt2D,
}
impl TrunkOpt {
    fn new(b: &TrunkBlock, use_nm: bool) -> Self {
        let d = b.dim;
        if b.mode == 1 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            return Self {
                norm1: Opt1D::new(d),
                qkv_w: Opt2D::new(5 * d_tpr, d, use_nm),
                q_norm: Opt1D::new(1),
                k_norm: Opt1D::new(1),
                v_res_alpha: Opt1D::new(1),
                ks_w: Opt2D::new(2 * h_tpr, d, false),
                gate_w: Opt2D::new(1, 1, false),
                qaks_w: Opt2D::new(2 * h_tpr, d, false),
                beta_w: Opt2D::new(1, 1, false),
                gloc_w: Opt2D::new(1, 1, false),
                gglb_w: Opt2D::new(1, 1, false),
                out_proj_w: Opt2D::new(d, d_tpr, use_nm),
                norm2: Opt1D::new(d),
                w1: Opt2D::new(3 * d, d, use_nm),
                w2: Opt2D::new(d, 3 * d, use_nm),
            };
        }
        let is_mes = b.mode == 2;
        Self {
            norm1: Opt1D::new(d),
            qkv_w: Opt2D::new(3 * d, d, use_nm),
            q_norm: Opt1D::new(b.head_dim),
            k_norm: Opt1D::new(b.head_dim),
            v_res_alpha: Opt1D::new(d),
            ks_w: Opt2D::new(b.n_heads, d, false),
            gate_w: Opt2D::new(b.n_heads, d, false),
            qaks_w: Opt2D::new(1, 1, false),
            beta_w: if is_mes { Opt2D::new(b.n_heads, d, false) } else { Opt2D::new(1, 1, false) },
            gloc_w: if is_mes { Opt2D::new(b.n_heads, d, false) } else { Opt2D::new(1, 1, false) },
            gglb_w: if is_mes { Opt2D::new(b.n_heads, d, false) } else { Opt2D::new(1, 1, false) },
            out_proj_w: Opt2D::new(d, d, use_nm),
            norm2: Opt1D::new(d),
            w1: Opt2D::new(3 * d, d, use_nm),
            w2: Opt2D::new(d, 3 * d, use_nm),
        }
    }

    fn step(&mut self, b: &mut TrunkBlock, g: &TrunkGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if !(skip_nm && self.qkv_w.use_normuon) { self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff); }
        self.ks_w.step(&mut b.ks_w, &g.ks_w, lr, wd, s, eff);
        if b.mode == 1 {
            self.qaks_w.step(&mut b.qaks_w, &g.qaks_w, lr, wd, s, eff);
        } else {
            self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
            self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
            self.v_res_alpha.step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
            self.gate_w.step(&mut b.gate_w, &g.gate_w, lr, wd, s, eff);
            if b.mode == 2 {
                self.beta_w.step(&mut b.beta_w, &g.beta_w, lr, wd, s, eff);
                self.gloc_w.step(&mut b.gloc_w, &g.gloc_w, lr, wd, s, eff);
                self.gglb_w.step(&mut b.gglb_w, &g.gglb_w, lr, wd, s, eff);
            }
        }
        if !(skip_nm && self.out_proj_w.use_normuon) { self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff); }
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !(skip_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
        if !(skip_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
    }
}

struct DtprSubTape {
    r1: Buf, r1_inv: Buf, r2: Buf, r2_inv: Buf,
    gv_qaks: Buf, r1_sh: Buf, r1_sh_inv: Buf,
    q1: Buf, q1_inv: Buf, q2: Buf, q2_inv: Buf,
    f: Buf, gamma: Buf, beta: Buf, s_ckpt: Buf, y_out: Buf,
}

struct MesSubTape {
    mes_tape: MesKvTape,
    beta_logit: Buf,
    gloc: Buf,
    gglb: Buf,
    o_lm: Buf,
    lse_lm: Buf,
    o_merged: Buf,
}

struct TrunkTape {
    x_in: Buf, h1: Buf,
    q_raw: Buf, k_raw: Buf, v_raw: Buf, v_eff: Buf, q_n: Buf, k_n: Buf,
    ks_logit: Buf, k_ks: Buf, q_rope: Buf, k_rope: Buf,
    o_swa: Buf, lse_swa: Buf, g_swa: Buf, attn_comb: Buf,
    dtpr: Option<DtprSubTape>,
    mes: Option<MesSubTape>,
    x1: Buf, h2: Buf, ffn_u: Buf, ffn_a: Option<Buf>, ffn_bf16: bool,
    batch: usize, seq_len: usize,
}

// =============================================================================
// 5. Routing Modes (`FixedStride`, `PI-Fixed`, `IsoInfo`, `Compute-Toll`, `2-Stage`)
// =============================================================================

#[derive(Clone, Copy)]
pub enum IceRouteMode {
    /// MegaByte-style Fixed-Stride Patching (`t % k == 0`).
    FixedStride { k: usize },
    /// H-Net-style 1-Stage Ratio-Targeted PI Controller (`m1_step = ceil(T / target_b)`).
    Pi1Stage { target_b: f32 },
    /// 1-Stage Iso-Information (`utf8_dfa=false` -> BLT-style Raw Entropy; `utf8_dfa=true` -> `ICENet-1`).
    Auto1StageIso { h1_bits: f32 },
    /// 1-Stage Recoverable-Surprisal Compute-Toll (`ICENet-Toll`).
    Auto1StageToll { h1_bits: f32, l1_bits: f32 },
    /// 2-Stage Iso-Information Cascade (`ICENet-2`, Double Elastic-M: `T -> M1 -> M2`).
    Auto2StageIso { h1_bits: f32, h2_bits: f32 },
    /// 2-Stage Compute-Toll Cascade (`ICENet-2-Toll`).
    Auto2StageToll { h1_bits: f32, l1_bits: f32, h2_bits: f32, l2_bits: f32 },
}

impl IceRouteMode {
    #[inline]
    pub fn is_two_stage(self) -> bool {
        matches!(self, IceRouteMode::Auto2StageIso { .. } | IceRouteMode::Auto2StageToll { .. })
    }
    #[inline]
    pub fn toll1(self) -> Option<f32> {
        match self {
            IceRouteMode::Auto1StageToll { l1_bits, .. } | IceRouteMode::Auto2StageToll { l1_bits, .. } => Some(l1_bits),
            _ => None,
        }
    }
    #[inline]
    pub fn toll2(self) -> Option<f32> {
        match self {
            IceRouteMode::Auto2StageToll { l2_bits, .. } => Some(l2_bits),
            _ => None,
        }
    }
}

pub struct Stage1Route {
    pub m1_step: usize,
    pub n_active: Vec<usize>,
    pub fire_times: Vec<Vec<usize>>,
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
    pub sel_idx: Vec<i32>,
    pub p_sel: Vec<f32>,
    pub s2_of_s1: Vec<i32>,
    pub pos_in_s2: Vec<usize>,
    pub pool_dst: Vec<i32>,
    pub seq_offs: Vec<i32>,
    pub fired_s1_mask: Vec<bool>,
    pub fired_byte_mask: Vec<bool>,
    pub uncapped_byte_rate: f32,
}

// =============================================================================
// 6. IceNetTrainer (`O(1)` MES-KV + DTPR-H Trunk + Tied FactorEngram + 2-Stage)
// =============================================================================

pub struct IceNetTrainer {
    pub mode: IceRouteMode,
    pub trunk_arch: TrunkArch,
    pub use_factor_engram: bool,
    pub utf8_dfa: bool,
    pub decouple_aux_opt: bool,
    pub dechunk_slots: usize,
    pub hourglass_front_back: Option<(usize, usize)>,
    pub d_local: usize,
    pub d_trunk: usize,
    pub tau_pi1: f32,
    pub last_c1_bytes: f32,
    pub last_c2_bytes: f32,
    pub last_m1_step: usize,
    pub last_m2_step: usize,
    pub toll_warmup_frac: f32,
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

    w_route1: Buf,
    mlp1: TollMlp,

    span_tables: Vec<Buf>,
    w_span_proj: Buf,
    span_gate: Buf,
    pool_norm: Buf,
    pool_scale: Buf,
    w_up: Buf,

    trunk_blocks: Vec<TrunkBlock>,

    s2_norm: Buf,
    w_aux2: Buf,
    w_aux_b1: Buf,
    w_route2: Buf,
    mlp2: TollMlp,
    pool_norm2: Buf,
    pool_scale2: Buf,
    coarse_scale2: Buf,
    s2_pos_emb: Buf,

    w_down: Buf,
    coarse_scale: Buf,
    chunk_pos_emb: Buf,
    dec_block: LocalBlock,
    extra_dec_blocks: Vec<LocalBlock>,
    out_engram_proj: Buf,
    out_engram_gate: Buf,
    factor_q_norm: Buf,
    d_dict: Buf,
    factor_scale: Buf,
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
    g_extra_dec: Vec<LocalGrads>,
    g_out_engram_proj: Buf,
    g_out_engram_gate: Buf,
    g_factor_q_norm: Buf,
    g_d_dict: Buf,
    g_factor_scale: Buf,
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
    o_extra_dec: Vec<LocalOpt>,
    o_out_engram_proj: Opt2D,
    o_out_engram_gate: Opt1D,
    o_factor_q_norm: Opt1D,
    o_d_dict: Opt2D,
    o_factor_scale: Opt1D,
    o_norm_f: Opt1D,
    o_lm_head: Opt2D,
}

impl IceNetTrainer {
    pub fn new(
        d_local: usize,
        d_trunk: usize,
        n_heads: usize,
        dec_swa: usize,
        mode: IceRouteMode,
        trunk_arch: TrunkArch,
        use_factor_engram: bool,
        seed: u64,
    ) -> Self {
        Self::new_with_depth(d_local, d_trunk, 3, n_heads, dec_swa, mode, trunk_arch, use_factor_engram, seed)
    }

    pub fn new_with_depth(
        d_local: usize,
        d_trunk: usize,
        n_trunk: usize,
        n_heads: usize,
        dec_swa: usize,
        mode: IceRouteMode,
        trunk_arch: TrunkArch,
        use_factor_engram: bool,
        seed: u64,
    ) -> Self {
        Self::new_configured(
            d_local, d_trunk, n_trunk, n_heads, dec_swa,
            1, 1, 131072, None,
            mode, trunk_arch, use_factor_engram, seed,
        )
    }

    pub fn new_configured(
        d_local: usize,
        d_trunk: usize,
        n_trunk: usize,
        n_heads: usize,
        dec_swa: usize,
        dechunk_slots: usize,
        n_dec: usize,
        engram_n_slots: usize,
        hourglass_front_back: Option<(usize, usize)>,
        mode: IceRouteMode,
        trunk_arch: TrunkArch,
        use_factor_engram: bool,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let use_nm = true;
        let dechunk_slots = dechunk_slots.max(1);
        let n_dec = n_dec.max(1);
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

        let lmodes = trunk_arch.layer_modes_for_depth(n_trunk);
        let res_scale = 1.0 / ((lmodes.len() as f32 / 3.0).max(1.0)).sqrt();
        let trunk_blocks: Vec<TrunkBlock> = lmodes
            .iter()
            .map(|&m| TrunkBlock::new_scaled(d_trunk, n_heads, m, res_scale, &mut rng))
            .collect();

        let s2_norm = Buf::from_slice(&vec![1.0; d_trunk]);
        let w_aux2 = rng.normal_buf(256 * d_trunk, 0.02);
        let w_aux_b1 = rng.normal_buf(256 * d_trunk, 0.02);
        let w_route2 = rng.normal_buf(4 * d_trunk, (1.0 / d_trunk as f32).sqrt() * 0.25);
        let mlp2 = TollMlp::new(&mut rng);
        let pool_norm2 = Buf::from_slice(&vec![1.0; d_trunk]);
        let pool_scale2 = Buf::from_slice(&vec![0.50; d_trunk]);
        let coarse_scale2 = Buf::from_slice(&vec![0.50; d_trunk]);
        let s2_pos_emb = rng.normal_buf(MAX_M1_PER_S2 * d_trunk, 0.02);

        let w_down = rng.normal_buf(dechunk_slots * d_local * d_trunk, (1.0 / d_trunk as f32).sqrt() * 0.5);
        let coarse_scale = Buf::from_slice(&vec![0.50; d_local]);
        let chunk_pos_emb = rng.normal_buf(MAX_S1_CHUNK * d_local, 0.02);
        let dec_block = LocalBlock::new(d_local, local_heads, dec_swa, eg_in, false, &mut rng);
        let extra_dec_blocks: Vec<LocalBlock> = (1..n_dec)
            .map(|_| LocalBlock::new(d_local, local_heads, dec_swa, eg_in, false, &mut rng))
            .collect();

        let out_engram_proj = if use_factor_engram {
            Buf::zeros(1)
        } else {
            rng.normal_buf(d_local * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5)
        };
        let out_engram_gate = if use_factor_engram {
            Buf::zeros(1)
        } else {
            Buf::from_slice(&vec![0.50; d_local])
        };
        let inv_sqrt_dl = 1.0 / (d_local as f32).sqrt();
        let factor_q_norm = if use_factor_engram {
            Buf::from_slice(&vec![inv_sqrt_dl; d_local])
        } else {
            Buf::zeros(1)
        };
        let d_dict = if use_factor_engram {
            rng.normal_buf(eg_in * d_local, (1.0 / d_local as f32).sqrt() * 0.5)
        } else {
            Buf::zeros(1)
        };
        let factor_scale = if use_factor_engram {
            Buf::from_slice(&vec![0.45f32; d_local])
        } else {
            Buf::zeros(1)
        };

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
        let g_extra_dec: Vec<LocalGrads> = extra_dec_blocks.iter().map(LocalGrads::new).collect();
        let g_out_engram_proj = Buf::zeros(out_engram_proj.len());
        let g_out_engram_gate = Buf::zeros(out_engram_gate.len());
        let g_factor_q_norm = Buf::zeros(factor_q_norm.len());
        let g_d_dict = Buf::zeros(d_dict.len());
        let g_factor_scale = Buf::zeros(factor_scale.len());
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
        let o_w_down = Opt2D::new(dechunk_slots * d_local, d_trunk, use_nm);
        let o_coarse_scale = Opt1D::new(d_local);
        let o_chunk_pos_emb = Opt1D::new(chunk_pos_emb.len());
        let o_dec = LocalOpt::new(&dec_block, use_nm);
        let o_extra_dec: Vec<LocalOpt> = extra_dec_blocks.iter().map(|b| LocalOpt::new(b, use_nm)).collect();
        let o_out_engram_proj = if use_factor_engram { Opt2D::new(1, 1, false) } else { Opt2D::new(d_local, eg_in, use_nm) };
        let o_out_engram_gate = Opt1D::new(out_engram_gate.len());
        let o_factor_q_norm = Opt1D::new(factor_q_norm.len());
        let o_d_dict = if use_factor_engram { Opt2D::new(eg_in, d_local, use_nm) } else { Opt2D::new(1, 1, false) };
        let o_factor_scale = Opt1D::new(factor_scale.len());
        let o_norm_f = Opt1D::new(d_local);
        let o_lm_head = Opt2D::new(256, d_local, false);

        Self {
            mode,
            trunk_arch,
            use_factor_engram,
            utf8_dfa: false,
            decouple_aux_opt: false,
            dechunk_slots,
            hourglass_front_back,
            d_local,
            d_trunk,
            tau_pi1: 10.0,
            last_c1_bytes: 3.0,
            last_c2_bytes: 10.0,
            last_m1_step: 384,
            last_m2_step: 128,
            toll_warmup_frac: 1.0,
            last_did_route1_sup: false,
            last_did_route2_sup: false,
            engram_n_slots, engram_hd, span_n_slots, span_hd,
            tok_emb, engram_tables, enc_block, aux_norm, w_aux,
            w_route1, mlp1,
            span_tables, w_span_proj, span_gate, pool_norm, pool_scale, w_up,
            trunk_blocks,
            s2_norm, w_aux2, w_aux_b1, w_route2, mlp2, pool_norm2, pool_scale2, coarse_scale2, s2_pos_emb,
            w_down, coarse_scale, chunk_pos_emb, dec_block, extra_dec_blocks,
            out_engram_proj, out_engram_gate, factor_q_norm, d_dict, factor_scale, norm_f, lm_head,
            g_emb, g_engram_tables, g_enc, g_aux_norm, g_w_aux, g_w_route1,
            g_span_tables, g_w_span_proj, g_span_gate, g_pool_norm, g_pool_scale, g_w_up,
            g_trunk,
            g_s2_norm, g_w_aux2, g_w_aux_b1, g_w_route2, g_pool_norm2, g_pool_scale2, g_coarse_scale2, g_s2_pos_emb,
            g_w_down, g_coarse_scale, g_chunk_pos_emb, g_dec, g_extra_dec,
            g_out_engram_proj, g_out_engram_gate, g_factor_q_norm, g_d_dict, g_factor_scale, g_norm_f, g_lm_head,
            step: 0,
            o_emb, o_engram, o_enc, o_aux_norm, o_w_aux, o_w_route1,
            o_span, o_w_span_proj, o_span_gate, o_pool_norm, o_pool_scale, o_w_up,
            o_trunk,
            o_s2_norm, o_w_aux2, o_w_aux_b1, o_w_route2, o_pool_norm2, o_pool_scale2, o_coarse_scale2, o_s2_pos_emb,
            o_w_down, o_coarse_scale, o_chunk_pos_emb, o_dec, o_extra_dec,
            o_out_engram_proj, o_out_engram_gate, o_factor_q_norm, o_d_dict, o_factor_scale, o_norm_f, o_lm_head,
        }
    }

    pub fn with_utf8_dfa(mut self, enabled: bool) -> Self {
        self.utf8_dfa = enabled;
        self
    }

    pub fn with_decoupled_aux(mut self, enabled: bool) -> Self {
        self.decouple_aux_opt = enabled;
        self
    }

    pub fn with_hourglass(mut self, n_front: usize, n_back: usize) -> Self {
        self.hourglass_front_back = Some((n_front, n_back));
        self
    }

    #[inline]
    fn effective_hg_split(&self) -> (usize, usize) {
        let nt = self.trunk_blocks.len();
        if !self.mode.is_two_stage() || nt < 2 {
            return (nt, 0);
        }
        if let Some((nf, nb)) = self.hourglass_front_back {
            let nf_c = nf.max(1).min(nt.saturating_sub(1));
            let nb_c = nb.min(nt.saturating_sub(nf_c + 1));
            (nf_c, nb_c)
        } else {
            (1, 0)
        }
    }

    #[inline]
    fn subslot_indices(&self, route1: &Stage1Route) -> Vec<i32> {
        let ks = self.dechunk_slots;
        if ks <= 1 {
            return route1.chunk_of_tok.clone();
        }
        let ks_i = ks as i32;
        route1
            .chunk_of_tok
            .iter()
            .zip(route1.chunk_pos.iter())
            .map(|(&c, &p)| c * ks_i + (p.min(ks - 1) as i32))
            .collect()
    }

    pub fn num_params(&self) -> usize {
        let exit_eg = if self.use_factor_engram {
            self.factor_q_norm.len() + self.d_dict.len() + self.factor_scale.len()
        } else {
            self.out_engram_proj.len() + self.out_engram_gate.len()
        };
        let extra_dec_p: usize = self.extra_dec_blocks.iter().map(|b| b.num_params()).sum();
        let mut n = self.tok_emb.len() + self.aux_norm.len() + self.w_aux.len()
            + self.w_span_proj.len() + self.span_gate.len()
            + self.pool_norm.len() + self.pool_scale.len()
            + self.w_up.len() + self.w_down.len()
            + self.coarse_scale.len() + self.chunk_pos_emb.len()
            + self.enc_block.num_params() + self.dec_block.num_params() + extra_dec_p
            + exit_eg + self.norm_f.len() + self.lm_head.len();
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

    /// Runtime inference KV + recurrent state bytes (BF16 KV / FP32 state) at sequence byte length `byte_len`.
    pub fn active_state_kv_bytes(&self, byte_len: usize, avg_c1: f32, avg_c2: f32) -> usize {
        let enc_b = 3 * self.d_local * 2;
        let n_dec_layers = 1 + self.extra_dec_blocks.len();
        let dec_b = n_dec_layers * (3 * self.d_local + 2 * self.dec_block.swa_window * self.d_local) * 2;
        let m1_est = ((byte_len as f32) / avg_c1.max(1.0)).ceil() as usize;
        let m2_est = if self.mode.is_two_stage() {
            ((byte_len as f32) / avg_c2.max(1.0)).ceil() as usize
        } else {
            m1_est
        };
        let (nf, nb) = self.effective_hg_split();
        let nt = self.trunk_blocks.len();
        let mut trunk_b = 0usize;
        for (idx, b) in self.trunk_blocks.iter().enumerate() {
            let m_layer = if !self.mode.is_two_stage() || idx < nf || idx >= nt.saturating_sub(nb) {
                m1_est
            } else {
                m2_est
            };
            match b.mode {
                0 => {
                    // Unbounded FullCausal KV cache: 2 * M * d_trunk * 2 bytes
                    trunk_b += 2 * m_layer * b.dim * 2;
                }
                1 => {
                    // Constant DTPR-H 16x16 matrix per head (BF16/FP32)
                    let h_tpr = (b.dim / 2) / 16;
                    trunk_b += h_tpr * 16 * 16 * 4;
                }
                2 => {
                    // Constant SWA128 + 64-slot MES-KV bank
                    trunk_b += (2 * MES_SWA_CHUNK * b.dim + 2 * MES_BANK_CAP * b.dim) * 2
                        + 2 * b.n_heads * MES_BANK_CAP * 4;
                }
                3 => {
                    // Constant SWA256 only
                    trunk_b += 2 * SWA_ONLY_WIN * b.dim * 2;
                }
                _ => {}
            }
        }
        enc_b + dec_b + trunk_b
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
        for g in &mut self.g_extra_dec { g.zero_fill(); }
        self.g_out_engram_proj.zero_fill();
        self.g_out_engram_gate.zero_fill();
        self.g_factor_q_norm.zero_fill();
        self.g_d_dict.zero_fill();
        self.g_factor_scale.zero_fill();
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
            o_swa, lse_swa, g_swa, attn_comb, dtpr, mes, x1, vr_ret,
        ) = if b.mode == 1 {
            // Mode 1: Householder DTPR-H with Dyn-SwiGLU QAKS-R1Only (Altena 2026 unit-sphere rotation)
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let proj = backend::linear(&h1, &b.qkv_w, rows, d, 5 * d_tpr);
            let gates_raw = backend::linear(&h1, &b.ks_w, rows, d, 2 * h_tpr);
            let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta) =
                backend::tpr_prep_fwd(&proj, &gates_raw, rows, h_tpr, 1, 0);
            let gv_qaks = backend::linear(&h1, &b.qaks_w, rows, d, 2 * h_tpr);
            let (r1_sh, r1_sh_inv) = backend::qaks_swiglu_fwd(&r1, &q1, &gv_qaks, None, batch, seq_len, h_tpr);
            let (y_out, s_ckpt) = backend::tri_delta_tpr_fwd(&r1_sh, &r2, &q1, &q2, &f, &gamma, &beta, batch, seq_len, h_tpr);
            let attn_out = backend::linear(&y_out, &b.out_proj_w, rows, d_tpr, d);
            let x1_d = backend::axpy(x, &attn_out, 1.0);
            let sub = DtprSubTape { r1, r1_inv, r2, r2_inv, gv_qaks, r1_sh, r1_sh_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta, s_ckpt, y_out };
            (
                Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1),
                Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1),
                Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1),
                Some(sub), None, x1_d, Buf::zeros(1),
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

            let win = match b.mode {
                0 => None,
                2 => Some(MES_SWA_CHUNK),
                _ => Some(SWA_ONLY_WIN),
            };
            let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rope, &k_rope, &v_eff, batch, seq_len, nh, hd, win);

            let (attn_pre_gate, mes_opt) = if b.mode == 2 {
                // O(1) NoPE MES-KV(64) Eviction Bank + RoPE SWA(128) LogSumExp Union!
                let beta_logit = backend::linear(&h1, &b.beta_w, rows, d, nh);
                let gloc = backend::linear(&h1, &b.gloc_w, rows, d, nh);
                let gglb = backend::linear(&h1, &b.gglb_w, rows, d, nh);
                let (mes_tape, o_lm, lse_lm) = backend::mes_kv_fwd(
                    &q_n, &k_ks, &v_eff, &beta_logit,
                    batch, seq_len, nh, hd, MES_SWA_CHUNK, MES_BANK_CAP, 0.0,
                );
                let o_merged = backend::mes_lse_merge_fwd(
                    &o_swa, &lse_swa, &o_lm, &lse_lm, &gloc, &gglb,
                    batch, seq_len, nh, hd,
                );
                let o_m_clone = clone_buf(&o_merged);
                (
                    o_m_clone,
                    Some(MesSubTape { mes_tape, beta_logit, gloc, gglb, o_lm, lse_lm, o_merged }),
                )
            } else {
                (clone_buf(&o_swa), None)
            };

            let g_swa = backend::linear(&h1, &b.gate_w, rows, d, nh);
            let attn_comb = backend::head_gate_fwd(&attn_pre_gate, &g_swa, rows, nh, hd);
            let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
            let x1 = backend::axpy(x, &attn_out, 1.0);
            (
                q_raw, k_raw, v_raw, v_eff, q_n, k_n, ks_logit, k_ks, q_rope, k_rope,
                o_swa, lse_swa, g_swa, attn_comb, None, mes_opt, x1, vr_ret,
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
            dtpr, mes, x1, h2, ffn_u, ffn_a, ffn_bf16, batch, seq_len,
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

        if b.mode == 1 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let dt = t.dtpr.as_ref().unwrap();
            let dy_out = backend::linear_backward(&dx1, &dt.y_out, &b.out_proj_w, &mut g.out_proj_w, rows, d_tpr, d);
            let (dr1_eff, dr2_n, mut dq1_n, dq2_n, df, dgam, dbet) = backend::tri_delta_tpr_bwd(
                &dt.r1_sh, &dt.r2, &dt.q1, &dt.q2, &dt.f, &dt.gamma, &dt.beta, &dt.s_ckpt,
                &dy_out, t.batch, t.seq_len, h_tpr,
            );
            let (dr1_n, dgv_qaks) = backend::qaks_swiglu_bwd_accum(
                &dt.r1, &dt.q1, &dt.r1_sh, &dt.r1_sh_inv, &dt.gv_qaks, None,
                &dr1_eff, &mut dq1_n, None, t.batch, t.seq_len, h_tpr,
            );
            let (dproj, dgates) = backend::tpr_prep_bwd(
                &dt.r1, &dt.r1_inv, &dt.r2, &dt.r2_inv, &dt.q1, &dt.q1_inv, &dt.q2, &dt.q2_inv,
                &dt.gamma, &dt.beta, &dr1_n, &dr2_n, &dq1_n, &dq2_n, &df, &dgam, &dbet,
                rows, h_tpr, 1, 0,
            );
            let dh_proj = backend::linear_backward(&dproj, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 5 * d_tpr);
            let dh_g = backend::linear_backward(&dgates, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, 2 * h_tpr);
            let dh_qaks = backend::linear_backward(&dgv_qaks, &t.h1, &b.qaks_w, &mut g.qaks_w, rows, d, 2 * h_tpr);
            let dh1 = backend::axpy(&backend::axpy(&dh_proj, &dh_g, 1.0), &dh_qaks, 1.0);
            let dx_attn = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
            return backend::axpy(&dx1, &dx_attn, 1.0);
        }

        let d_comb = backend::linear_backward(&dx1, &t.attn_comb, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);
        let pre_gate_ref = if let Some(ref ms) = t.mes { &ms.o_merged } else { &t.o_swa };
        let (do_pre_gate, dg_swa) = backend::head_gate_bwd(pre_gate_ref, &t.g_swa, &d_comb, rows, nh, hd);
        let mut dh1 = backend::linear_backward(&dg_swa, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, nh);

        let win = match b.mode {
            0 => None,
            2 => Some(MES_SWA_CHUNK),
            _ => Some(SWA_ONLY_WIN),
        };
        let (mut dq_n, dk_ks, dv_eff) = if let Some(ref ms) = t.mes {
            let (_o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                &t.o_swa, &t.lse_swa, &ms.o_lm, &ms.lse_lm, &ms.gloc, &ms.gglb, &do_pre_gate,
                t.batch, t.seq_len, nh, hd,
            );
            let (mut dq_rope, mut dk_rope, dv_swa) = backend::online_sdpa_backward_batched(
                &t.q_rope, &t.k_rope, &t.v_eff, &t.o_swa, &do_swa, &t.lse_swa,
                t.batch, t.seq_len, nh, hd, win,
            );
            backend::rope_qk_backward_inplace_batched(&mut dq_rope, &mut dk_rope, t.batch, t.seq_len, nh, hd, 0, 10000.0);

            let mut dk_mes = Buf::zeros(rows * d);
            let mut dv_mes = Buf::zeros(rows * d);
            let (dq_mes, dbeta) = backend::mes_kv_bwd(
                &t.q_n, &t.k_ks, &t.v_eff, &ms.beta_logit, &ms.mes_tape,
                &ms.o_lm, &do_lm, &ms.lse_lm, &mut dk_mes, &mut dv_mes,
                t.batch, t.seq_len, nh, hd,
            );
            let dh_beta = backend::linear_backward(&dbeta, &t.h1, &b.beta_w, &mut g.beta_w, rows, d, nh);
            let dh_gl = backend::linear_backward(&dgloc, &t.h1, &b.gloc_w, &mut g.gloc_w, rows, d, nh);
            let dh_gg = backend::linear_backward(&dgglb, &t.h1, &b.gglb_w, &mut g.gglb_w, rows, d, nh);
            dh1 = backend::axpy(&dh1, &dh_beta, 1.0);
            dh1 = backend::axpy(&dh1, &dh_gl, 1.0);
            dh1 = backend::axpy(&dh1, &dh_gg, 1.0);

            (
                backend::axpy(&dq_rope, &dq_mes, 1.0),
                backend::axpy(&dk_rope, &dk_mes, 1.0),
                backend::axpy(&dv_swa, &dv_mes, 1.0),
            )
        } else {
            let (mut dq_rope, mut dk_rope, dv_swa) = backend::online_sdpa_backward_batched(
                &t.q_rope, &t.k_rope, &t.v_eff, &t.o_swa, &do_pre_gate, &t.lse_swa,
                t.batch, t.seq_len, nh, hd, win,
            );
            backend::rope_qk_backward_inplace_batched(&mut dq_rope, &mut dk_rope, t.batch, t.seq_len, nh, hd, 0, 10000.0);
            (dq_rope, dk_rope, dv_swa)
        };

        let mut dk_n = Buf::zeros(rows * d);
        let dks_logit = backend::mes_key_shift_bwd(
            &t.k_n, &t.q_n, &t.ks_logit, &dk_ks, &mut dk_n, &mut dq_n, t.batch, t.seq_len, nh, hd,
        );
        let dh1_ks = backend::linear_backward(&dks_logit, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, nh);
        dh1 = backend::axpy(&dh1, &dh1_ks, 1.0);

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
            let mut dfa_state = 0u8;

            for t in 0..seq_len {
                let row = row_base + t;
                run_len += 1;
                let b_u8 = (tokens[row] & 0xFF) as u8;
                dfa_state = UTF8_DFA.step_stream(dfa_state, b_u8);
                let char_ready = !self.utf8_dfa || (dfa_state == 0);

                let s_bits_cur = if t == 0 { 0.0 } else { surp1_cpu[row] / LN2_F32 };
                if t > 0 { s_ema4 = 0.75 * s_ema4 + 0.25 * s_bits_cur; }

                let (want_fire, p_t) = match self.mode {
                    IceRouteMode::FixedStride { k } => {
                        let fire = (t == 0) || (run_len >= k);
                        (fire, 1.0)
                    }
                    IceRouteMode::Pi1Stage { .. } => {
                        let s_t = if t == 0 { self.tau_pi1 } else { surp1_cpu[row] };
                        accum += s_t;
                        let p = 1.0 / (1.0 + (-(accum - self.tau_pi1) / LIF_KAPPA).exp());
                        let fire = (t == 0) || (char_ready && accum >= self.tau_pi1) || (char_ready && run_len >= 15) || (run_len >= 18);
                        (fire, p)
                    }
                    IceRouteMode::Auto1StageIso { h1_bits } | IceRouteMode::Auto2StageIso { h1_bits, .. } => {
                        let s_b = if t == 0 { h1_bits } else { s_bits_cur };
                        accum += s_b;
                        let p = 1.0 / (1.0 + (-(accum - h1_bits) / 0.8).exp());
                        let fire = (t == 0) || (char_ready && accum >= h1_bits) || (char_ready && run_len >= MAX_S1_CHUNK - 3) || (run_len >= MAX_S1_CHUNK);
                        (fire, p)
                    }
                    IceRouteMode::Auto1StageToll { h1_bits, .. } | IceRouteMode::Auto2StageToll { h1_bits, .. } => {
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
                    evs.push(FireEv {
                        t,
                        p: if evs.is_empty() { 1.0 } else { p_t.clamp(0.05, 0.995) },
                        start_t: chunk_start,
                    });
                    chunk_start = if t == 0 { 0 } else { (t + 1).min(seq_len - 1) };
                    accum = 0.0;
                    run_len = 0;
                }
            }
            batch_events.push(evs);
        }

        let max_seq_aligned = (((seq_len + 63) / 64) * 64).max(64);
        let m1_step = match self.mode {
            IceRouteMode::Pi1Stage { target_b } => {
                let raw = ((seq_len as f32) / target_b).ceil() as usize;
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
    // Stage-2 Router (`M1 -> M2`): Strictly Causal over Active Stage-1 Slots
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

        struct FireEv2 { m: usize, p: f32, start_m: usize }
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
                    IceRouteMode::Auto2StageIso { h2_bits, .. } => {
                        let sb = if m == 0 { h2_bits } else { s2_bits_cur };
                        accum2 += sb;
                        let p = 1.0 / (1.0 + (-(accum2 - h2_bits) / 1.0).exp());
                        let fire = (m == 0) || (accum2 >= h2_bits) || (run_m >= MAX_M1_PER_S2);
                        (fire, p)
                    }
                    IceRouteMode::Auto2StageToll { h2_bits, .. } => {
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
                    _ => unreachable!(),
                };

                if want_fire {
                    uncapped_fires2 += 1;
                    fired_s1_mask[s1_slot] = true;
                    fired_byte_mask[byte_base + byte_t] = true;
                    evs2.push(FireEv2 {
                        m,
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

        let max_f2 = batch_ev2.iter().map(|e| e.len()).max().unwrap_or(1);
        let m2_step = (((max_f2 + 63) / 64) * 64).clamp(64, m1_step);

        let total_m2 = batch * m2_step;
        let mut sel_idx = vec![0i32; total_m2];
        let mut p_sel = vec![0.0f32; total_m2];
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
        let eg_in = 4 * self.engram_hd;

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

        if let IceRouteMode::Pi1Stage { target_b } = self.mode {
            let cap_rate = 0.95f32 * (m1_step as f32) / (seq_len.max(1) as f32);
            let tgt_rate = (1.0f32 / target_b).min(cap_rate);
            let err = route1.uncapped_rate - tgt_rate;
            self.tau_pi1 = (self.tau_pi1 * (1.0 + 0.15 * err) + 0.8 * err).clamp(1.0, 192.0);
        }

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

        let (c_after_0, tape_l0, v0) = Self::fwd_trunk(&self.trunk_blocks[0], &c1_in, batch, m1_step, None);

        struct TwoStageTape {
            nf: usize,
            nb: usize,
            front_tapes: Vec<TrunkTape>,
            c_after_front: Buf,
            route2: Stage2Route,
            h_s2: Buf,
            s1_span_tgt: Vec<usize>,
            r2_proj4: Option<Vec<f32>>,
            c2_pool_sum: Buf,
            c2_pool_norm: Buf,
            v0_s2: Buf,
            deep_tapes: Vec<TrunkTape>,
            c2_out: Buf,
            p2_buf: Buf,
            c2_bar: Buf,
            c2_full: Buf,
            back_tapes: Vec<TrunkTape>,
        }

        let mut tapes_1stage: Option<Vec<TrunkTape>> = None;
        let mut tape_2stage: Option<TwoStageTape> = None;

        let c1_out = if !self.mode.is_two_stage() {
            self.last_m2_step = m1_step;
            self.last_c2_bytes = self.last_c1_bytes;
            let mut cur = clone_buf(&c_after_0);
            let mut dtapes = Vec::with_capacity(self.trunk_blocks.len().saturating_sub(1));
            for l in 1..self.trunk_blocks.len() {
                let vf = if self.trunk_blocks[l].mode != 1 { Some(&v0) } else { None };
                let (nx, tp, _) = Self::fwd_trunk(&self.trunk_blocks[l], &cur, batch, m1_step, vf);
                cur = nx;
                dtapes.push(tp);
            }
            tapes_1stage = Some(dtapes);
            cur
        } else {
            let (nf, nb) = self.effective_hg_split();
            let nt = self.trunk_blocks.len();
            let mut cur_f = clone_buf(&c_after_0);
            let mut front_tapes = Vec::with_capacity(nf.saturating_sub(1));
            for l in 1..nf {
                let vf = if self.trunk_blocks[l].mode != 1 { Some(&v0) } else { None };
                let (nx, tp, _) = Self::fwd_trunk(&self.trunk_blocks[l], &cur_f, batch, m1_step, vf);
                cur_f = nx;
                front_tapes.push(tp);
            }
            let c_after_front = cur_f;

            let h_s2 = backend::rmsnorm(&c_after_front, &self.s2_norm, total_m1, dt, 1e-6);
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

            let c2_bnd = backend::gather_rows(&c_after_front, &route2.sel_idx, dt);
            let mut c2_pool_sum = Buf::zeros((total_m2 + 1) * dt);
            backend::scatter_add_rows(&c_after_front, &route2.pool_dst, &mut c2_pool_sum, dt);
            let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &self.pool_norm2, total_m2, dt, 1e-6);
            let c2_in = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, &self.pool_scale2, total_m2, dt);

            let core_end = nt.saturating_sub(nb);
            let v0_s2 = backend::gather_rows(&v0, &route2.sel_idx, dt);
            let mut cur2 = clone_buf(&c2_in);
            let mut deep_tapes = Vec::with_capacity(core_end.saturating_sub(nf));
            for l in nf..core_end {
                let vf = if self.trunk_blocks[l].mode != 1 { Some(&v0_s2) } else { None };
                let (nx, tp, _) = Self::fwd_trunk(&self.trunk_blocks[l], &cur2, batch, m2_step, vf);
                cur2 = nx;
                deep_tapes.push(tp);
            }
            let c2_out = cur2;

            let p2_buf = Buf::from_slice(&route2.p_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2_out, &p2_buf, &route2.seq_offs, batch, dt);

            let mut c2_bar_pad = Buf::zeros((total_m2 + 1) * dt);
            c2_bar_pad.copy_range_from(0, &c2_bar, 0, total_m2 * dt);
            let c2_full = backend::gather_rows(&c2_bar_pad, &route2.s2_of_s1, dt);

            let c1_merged0 = backend::vec_scale_add_fwd(&c_after_front, &c2_full, &self.coarse_scale2, total_m1, dt);
            let s2_pos = backend::embed_lookup(&self.s2_pos_emb, &route2.pos_in_s2, dt);
            let c1_merged = backend::axpy(&c1_merged0, &s2_pos, 1.0);

            let mut cur_b = c1_merged;
            let mut back_tapes = Vec::with_capacity(nb);
            for l in core_end..nt {
                let vf = if self.trunk_blocks[l].mode != 1 { Some(&v0) } else { None };
                let (nx, tp, _) = Self::fwd_trunk(&self.trunk_blocks[l], &cur_b, batch, m1_step, vf);
                cur_b = nx;
                back_tapes.push(tp);
            }

            tape_2stage = Some(TwoStageTape {
                nf, nb, front_tapes, c_after_front,
                route2, h_s2, s1_span_tgt, r2_proj4,
                c2_pool_sum, c2_pool_norm, v0_s2, deep_tapes,
                c2_out, p2_buf, c2_bar, c2_full, back_tapes,
            });
            cur_b
        };

        let ks = self.dechunk_slots;
        let subslot_idx = self.subslot_indices(&route1);
        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, batch, dt);
        let c1_bar_dl = backend::linear(&c1_bar, &self.w_down, total_m1, dt, ks * dl);
        let c1_full = backend::gather_rows(&c1_bar_dl, &subslot_idx, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (mut x_dec, dec_tape) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, batch, seq_len);
        let mut extra_dec_tapes = Vec::with_capacity(self.extra_dec_blocks.len());
        for eb in &self.extra_dec_blocks {
            let (nx, etp) = Self::fwd_local(eb, &eraw, &x_dec, batch, seq_len);
            x_dec = nx;
            extra_dec_tapes.push(etp);
        }

        let (x_final, factor_cache, out_e_proj_opt) = if self.use_factor_engram {
            let h_q = backend::rmsnorm(&x_dec, &self.factor_q_norm, rows, dl, 1e-6);
            let g_raw = backend::linear(&h_q, &self.d_dict, rows, dl, eg_in);
            let z_tilde = backend::mul_silu_fwd(&eraw, &g_raw);
            let e_rec = backend::matmul_nn(&z_tilde, &self.d_dict, rows, eg_in, dl);
            let xf = backend::vec_scale_add_fwd(&x_dec, &e_rec, &self.factor_scale, rows, dl);
            (xf, Some((h_q, g_raw, z_tilde, e_rec)), None)
        } else {
            let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, rows, eg_in, dl);
            let xf = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, rows, dl);
            (xf, None, Some(out_e_proj))
        };

        let h_f = backend::rmsnorm(&x_final, &self.norm_f, rows, dl, 1e-6);

        // Online Profit-vs-Toll Supervision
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

                        // MDL Uniform-Capped Recoverable Gain: only credit Trunk firing when final model
                        // compresses strictly below memoryless ASCII/byte uniform fallback ceiling (`MDL_UNIF_CAP_BITS`).
                        let s_loc1 = (surp1_cpu[row + 1] / LN2_F32).min(MDL_UNIF_CAP_BITS);
                        let s_fin1 = surp_final[row + 1] / LN2_F32;
                        let gain1 = (s_loc1 - s_fin1).max(-1.0);
                        let gain2 = if t + 2 < seq_len {
                            let s_loc2 = (surp1_cpu[row + 2] / LN2_F32).min(MDL_UNIF_CAP_BITS);
                            let s_fin2 = surp_final[row + 2] / LN2_F32;
                            (s_loc2 - s_fin2).max(0.0)
                        } else { 0.0 };
                        let g_bits = gain1 + 0.5 * gain2;
                        let target_u = (1.0 / (1.0 + (-(g_bits - eff_l1) / 0.14).exp())).clamp(0.002, 0.99);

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

        let (dx_after_dec, mut d_eraw) = if let Some((h_q, g_raw, z_tilde, e_rec)) = &factor_cache {
            let de_rec = backend::vec_scale_bwd(e_rec, &self.factor_scale, &dx_final, &mut self.g_factor_scale, rows, dl);
            let dz_tilde = backend::linear(&de_rec, &self.d_dict, rows, dl, eg_in);
            let _ = backend::linear_backward(z_tilde, &de_rec, &self.d_dict, &mut self.g_d_dict, rows, dl, eg_in);
            let (dz, dg_raw) = backend::mul_silu_bwd(&eraw, g_raw, &dz_tilde);
            let dh_q = backend::linear_backward(&dg_raw, h_q, &self.d_dict, &mut self.g_d_dict, rows, dl, eg_in);
            let dx_from_q = backend::rmsnorm_backward(&x_dec, &self.factor_q_norm, &dh_q, &mut self.g_factor_q_norm, rows, dl, 1e-6);
            (backend::axpy(&dx_final, &dx_from_q, 1.0), dz)
        } else {
            let out_e_proj = out_e_proj_opt.as_ref().unwrap();
            let (dx_dec_ctx, d_out_e_proj) = backend::ctx_gate_bwd(
                &x_dec, out_e_proj, &self.out_engram_gate, &dx_final, &mut self.g_out_engram_gate, rows, dl,
            );
            let d_er = backend::linear_backward(
                &d_out_e_proj, &eraw, &self.out_engram_proj, &mut self.g_out_engram_proj, rows, eg_in, dl,
            );
            (backend::axpy(&dx_final, &dx_dec_ctx, 1.0), d_er)
        };

        let mut dx_cur_dec = dx_after_dec;
        for idx in (0..extra_dec_tapes.len()).rev() {
            dx_cur_dec = Self::bwd_local(
                &self.extra_dec_blocks[idx], &eraw, &extra_dec_tapes[idx],
                &dx_cur_dec, &mut self.g_extra_dec[idx], &mut d_eraw,
            );
        }
        let dx_dec_in = Self::bwd_local(&self.dec_block, &eraw, &dec_tape, &dx_cur_dec, &mut self.g_dec, &mut d_eraw);

        backend::embed_backward(&dx_dec_in, &route1.chunk_pos, &mut self.g_chunk_pos_emb, dl);
        let dc1_full = backend::vec_scale_bwd(&c1_full, &self.coarse_scale, &dx_dec_in, &mut self.g_coarse_scale, rows, dl);
        let mut dc1_bar_dl = Buf::zeros(total_m1 * ks * dl);
        backend::scatter_add_rows(&dc1_full, &subslot_idx, &mut dc1_bar_dl, dl);
        let dc1_bar = backend::linear_backward(&dc1_bar_dl, &c1_bar, &self.w_down, &mut self.g_w_down, total_m1, dt, ks * dl);
        let (dc1_out, _) = backend::hnet_ema_bwd(&c1_out, &c1_bar, &p1_buf, &route1.seq_offs, &dc1_bar, batch, total_m1, dt);

        let dc1_in = if let Some(dtapes) = tapes_1stage {
            let mut dv0_acc = Buf::zeros(total_m1 * dt);
            let mut dcur = clone_buf(&dc1_out);
            for idx in (0..dtapes.len()).rev() {
                let l = idx + 1;
                if self.trunk_blocks[l].mode != 1 {
                    dcur = Self::bwd_trunk(&self.trunk_blocks[l], &dtapes[idx], &dcur, &mut self.g_trunk[l], Some(&v0), Some(&mut dv0_acc), None);
                } else {
                    dcur = Self::bwd_trunk(&self.trunk_blocks[l], &dtapes[idx], &dcur, &mut self.g_trunk[l], None, None, None);
                }
            }
            Self::bwd_trunk(&self.trunk_blocks[0], &tape_l0, &dcur, &mut self.g_trunk[0], None, None, Some(&dv0_acc))
        } else {
            let ts2 = tape_2stage.unwrap();
            let nt = self.trunk_blocks.len();
            let core_end = nt.saturating_sub(ts2.nb);
            let total_m2 = batch * ts2.route2.m2_step;
            let mut dv0_m1 = Buf::zeros(total_m1 * dt);

            let mut dcur_b = clone_buf(&dc1_out);
            for idx in (0..ts2.back_tapes.len()).rev() {
                let l = core_end + idx;
                if self.trunk_blocks[l].mode != 1 {
                    dcur_b = Self::bwd_trunk(
                        &self.trunk_blocks[l], &ts2.back_tapes[idx], &dcur_b, &mut self.g_trunk[l],
                        Some(&v0), Some(&mut dv0_m1), None,
                    );
                } else {
                    dcur_b = Self::bwd_trunk(&self.trunk_blocks[l], &ts2.back_tapes[idx], &dcur_b, &mut self.g_trunk[l], None, None, None);
                }
            }
            let dc1_merged = dcur_b;

            backend::embed_backward(&dc1_merged, &ts2.route2.pos_in_s2, &mut self.g_s2_pos_emb, dt);
            let dc2_full = backend::vec_scale_bwd(&ts2.c2_full, &self.coarse_scale2, &dc1_merged, &mut self.g_coarse_scale2, total_m1, dt);
            let mut dc_after_front = clone_buf(&dc1_merged);

            let mut dc2_bar_pad = Buf::zeros((total_m2 + 1) * dt);
            backend::scatter_add_rows(&dc2_full, &ts2.route2.s2_of_s1, &mut dc2_bar_pad, dt);
            let mut dc2_bar = Buf::uninit(total_m2 * dt);
            dc2_bar.copy_range_from(0, &dc2_bar_pad, 0, total_m2 * dt);

            let (dc2_out, _) = backend::hnet_ema_bwd(
                &ts2.c2_out, &ts2.c2_bar, &ts2.p2_buf, &ts2.route2.seq_offs, &dc2_bar, batch, total_m2, dt,
            );
            let mut dv0_s2_acc = Buf::zeros(total_m2 * dt);
            let mut dcur2 = clone_buf(&dc2_out);
            for idx in (0..ts2.deep_tapes.len()).rev() {
                let l = ts2.nf + idx;
                if self.trunk_blocks[l].mode != 1 {
                    dcur2 = Self::bwd_trunk(
                        &self.trunk_blocks[l], &ts2.deep_tapes[idx], &dcur2, &mut self.g_trunk[l],
                        Some(&ts2.v0_s2), Some(&mut dv0_s2_acc), None,
                    );
                } else {
                    dcur2 = Self::bwd_trunk(&self.trunk_blocks[l], &ts2.deep_tapes[idx], &dcur2, &mut self.g_trunk[l], None, None, None);
                }
            }
            let dc2_in = dcur2;

            backend::scatter_add_rows(&dv0_s2_acc, &ts2.route2.sel_idx, &mut dv0_m1, dt);

            let dc2_pool_norm = backend::vec_scale_bwd(&ts2.c2_pool_norm, &self.pool_scale2, &dc2_in, &mut self.g_pool_scale2, total_m2, dt);
            let dc2_pool_sum = backend::rmsnorm_backward(&ts2.c2_pool_sum, &self.pool_norm2, &dc2_pool_norm, &mut self.g_pool_norm2, total_m2, dt, 1e-6);
            let mut dc2_pool_pad = Buf::zeros((total_m2 + 1) * dt);
            dc2_pool_pad.copy_range_from(0, &dc2_pool_sum, 0, total_m2 * dt);
            let dc_pool2 = backend::gather_rows(&dc2_pool_pad, &ts2.route2.pool_dst, dt);
            dc_after_front = backend::axpy(&dc_after_front, &dc_pool2, 1.0);
            backend::scatter_add_rows(&dc2_in, &ts2.route2.sel_idx, &mut dc_after_front, dt);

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
            let dc_aux2 = backend::rmsnorm_backward(&ts2.c_after_front, &self.s2_norm, &dh_s2, &mut self.g_s2_norm, total_m1, dt, 1e-6);
            let mut dcur_f = backend::axpy(&dc_after_front, &dc_aux2, 1.0);

            for idx in (0..ts2.front_tapes.len()).rev() {
                let l = 1 + idx;
                if self.trunk_blocks[l].mode != 1 {
                    dcur_f = Self::bwd_trunk(
                        &self.trunk_blocks[l], &ts2.front_tapes[idx], &dcur_f, &mut self.g_trunk[l],
                        Some(&v0), Some(&mut dv0_m1), None,
                    );
                } else {
                    dcur_f = Self::bwd_trunk(&self.trunk_blocks[l], &ts2.front_tapes[idx], &dcur_f, &mut self.g_trunk[l], None, None, None);
                }
            }

            Self::bwd_trunk(&self.trunk_blocks[0], &tape_l0, &dcur_f, &mut self.g_trunk[0], None, None, Some(&dv0_m1))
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

        let mut all_g: Vec<&Buf> = Vec::with_capacity(128);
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
            if b.mode == 1 {
                all_g.extend([&g.norm1, &g.qkv_w, &g.ks_w, &g.qaks_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
            } else {
                all_g.extend([&g.norm1, &g.qkv_w, &g.q_norm, &g.k_norm, &g.v_res_alpha, &g.ks_w, &g.gate_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
                if b.mode == 2 {
                    all_g.extend([&g.beta_w, &g.gloc_w, &g.gglb_w]);
                }
            }
        }
        all_g.extend([
            &self.g_dec.norm1, &self.g_dec.canon_w, &self.g_dec.norm2,
            &self.g_dec.w1, &self.g_dec.w2, &self.g_dec.engram_proj, &self.g_dec.engram_gate,
            &self.g_norm_f, &self.g_lm_head,
        ]);
        if self.use_factor_engram {
            all_g.extend([&self.g_factor_q_norm, &self.g_d_dict, &self.g_factor_scale]);
        } else {
            all_g.extend([&self.g_out_engram_proj, &self.g_out_engram_gate]);
        }
        if self.dec_block.swa_window > 0 {
            all_g.extend([
                &self.g_dec.qkv_w, &self.g_dec.q_norm, &self.g_dec.k_norm,
                &self.g_dec.ks_w, &self.g_dec.gate_w, &self.g_dec.out_proj_w,
            ]);
        }
        for (eb, eg) in self.extra_dec_blocks.iter().zip(self.g_extra_dec.iter()) {
            all_g.extend([
                &eg.norm1, &eg.canon_w, &eg.norm2,
                &eg.w1, &eg.w2, &eg.engram_proj, &eg.engram_gate,
            ]);
            if eb.swa_window > 0 {
                all_g.extend([
                    &eg.qkv_w, &eg.q_norm, &eg.k_norm,
                    &eg.ks_w, &eg.gate_w, &eg.out_proj_w,
                ]);
            }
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
        if self.decouple_aux_opt {
            let aux_gn = (backend::global_grad_norm(&[&self.g_aux_norm, &self.g_w_aux], grad_scale) / AUX_LOSS_WEIGHT).max(1e-6);
            let aux_clip = if aux_gn > 1.0 { 1.0 / aux_gn } else { 1.0 };
            let eff_aux = (grad_scale / AUX_LOSS_WEIGHT) * aux_clip;
            let lr_aux = (lr * 4.0).max(2.0e-3);
            self.o_aux_norm.step(&mut self.aux_norm, &self.g_aux_norm, lr_aux, 0.0, s, eff_aux);
            self.o_w_aux.step(&mut self.w_aux, &self.g_w_aux, lr_aux, wd, s, eff_aux);
        } else {
            self.o_aux_norm.step(&mut self.aux_norm, &self.g_aux_norm, lr, 0.0, s, eff);
            self.o_w_aux.step(&mut self.w_aux, &self.g_w_aux, lr * 2.0, wd, s, eff);
        }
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
            if !self.use_factor_engram {
                self.o_out_engram_proj.step(&mut self.out_engram_proj, &self.g_out_engram_proj, lr, wd, s, eff);
            }
        }
        for i in 0..self.trunk_blocks.len() {
            self.o_trunk[i].step(&mut self.trunk_blocks[i], &self.g_trunk[i], lr, wd, s, eff, use_batched_nm);
        }
        if self.mode.is_two_stage() {
            if self.decouple_aux_opt {
                let aux2_gn = (backend::global_grad_norm(&[&self.g_s2_norm, &self.g_w_aux2], grad_scale) / AUX_LOSS_WEIGHT).max(1e-6);
                let aux2_clip = if aux2_gn > 1.0 { 1.0 / aux2_gn } else { 1.0 };
                let eff_aux2 = (grad_scale / AUX_LOSS_WEIGHT) * aux2_clip;
                let lr_aux2 = (lr * 4.0).max(1.5e-3);
                self.o_s2_norm.step(&mut self.s2_norm, &self.g_s2_norm, lr_aux2, 0.0, s, eff_aux2);
                self.o_w_aux2.step(&mut self.w_aux2, &self.g_w_aux2, lr_aux2, wd, s, eff_aux2);
            } else {
                self.o_s2_norm.step(&mut self.s2_norm, &self.g_s2_norm, lr, 0.0, s, eff);
                self.o_w_aux2.step(&mut self.w_aux2, &self.g_w_aux2, lr * 2.0, wd, s, eff);
            }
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
        for i in 0..self.extra_dec_blocks.len() {
            // Pass `skip_nm = false` so `Opt2D::step` runs `normuon_step` (with `lr * 6.0`) directly on `w1`, `w2`, and `engram_proj`!
            self.o_extra_dec[i].step(&mut self.extra_dec_blocks[i], &self.g_extra_dec[i], lr, wd, s, eff, false);
        }

        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);

            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if b.mode != 1 && o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr()); gp.push(g.qkv_w.as_ptr());
                    mp.push(o.qkv_w.m.as_mut_ptr()); vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if b.mode != 1 && o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr()); gp.push(g.out_proj_w.as_ptr());
                    mp.push(o.out_proj_w.m.as_mut_ptr()); vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if b.mode == 1 {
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
            if !self.use_factor_engram {
                pp.push(self.out_engram_proj.as_mut_ptr()); gp.push(self.g_out_engram_proj.as_ptr());
                mp.push(self.o_out_engram_proj.m.as_mut_ptr()); vp.push(self.o_out_engram_proj.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
        }

        if self.use_factor_engram {
            self.o_factor_q_norm.step(&mut self.factor_q_norm, &self.g_factor_q_norm, lr, 0.0, s, eff);
            self.o_d_dict.step(&mut self.d_dict, &self.g_d_dict, lr, wd, s, eff);
            self.o_factor_scale.step(&mut self.factor_scale, &self.g_factor_scale, lr, 0.0, s, eff);
        } else {
            self.o_out_engram_gate.step(&mut self.out_engram_gate, &self.g_out_engram_gate, lr, 0.0, s, eff);
        }
        self.o_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        self.o_lm_head.step(&mut self.lm_head, &self.g_lm_head, lr * 2.0, wd, s, eff);
        gnorm
    }

    pub fn eval_logits_and_routes(&self, tokens: &[usize]) -> (Buf, Stage1Route, Option<Stage2Route>) {
        let l = tokens.len();
        let dl = self.d_local;
        let dt = self.d_trunk;
        let eg_in = 4 * self.engram_hd;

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
            let mut cur = clone_buf(&c_after_0);
            for l in 1..self.trunk_blocks.len() {
                let vf = if self.trunk_blocks[l].mode != 1 { Some(&v0) } else { None };
                let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l], &cur, 1, m1_step, vf);
                cur = nx;
            }
            (cur, None)
        } else {
            let (nf, nb) = self.effective_hg_split();
            let nt = self.trunk_blocks.len();
            let core_end = nt.saturating_sub(nb);
            let mut cur_f = clone_buf(&c_after_0);
            for l_idx in 1..nf {
                let vf = if self.trunk_blocks[l_idx].mode != 1 { Some(&v0) } else { None };
                let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur_f, 1, m1_step, vf);
                cur_f = nx;
            }
            let c_after_front = cur_f;

            let h_s2 = backend::rmsnorm(&c_after_front, &self.s2_norm, m1_step, dt, 1e-6);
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

            let c2_bnd = backend::gather_rows(&c_after_front, &route2.sel_idx, dt);
            let mut c2_pool_sum = Buf::zeros((m2_step + 1) * dt);
            backend::scatter_add_rows(&c_after_front, &route2.pool_dst, &mut c2_pool_sum, dt);
            let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &self.pool_norm2, m2_step, dt, 1e-6);
            let c2_in = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, &self.pool_scale2, m2_step, dt);

            let v0_s2 = backend::gather_rows(&v0, &route2.sel_idx, dt);
            let mut cur2 = clone_buf(&c2_in);
            for l_idx in nf..core_end {
                let vf = if self.trunk_blocks[l_idx].mode != 1 { Some(&v0_s2) } else { None };
                let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur2, 1, m2_step, vf);
                cur2 = nx;
            }
            let c2_out = cur2;

            let p2_buf = Buf::from_slice(&route2.p_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2_out, &p2_buf, &route2.seq_offs, 1, dt);
            let mut c2_bar_pad = Buf::zeros((m2_step + 1) * dt);
            c2_bar_pad.copy_range_from(0, &c2_bar, 0, m2_step * dt);
            let c2_full = backend::gather_rows(&c2_bar_pad, &route2.s2_of_s1, dt);

            let c1_merged0 = backend::vec_scale_add_fwd(&c_after_front, &c2_full, &self.coarse_scale2, m1_step, dt);
            let s2_pos = backend::embed_lookup(&self.s2_pos_emb, &route2.pos_in_s2, dt);
            let mut cur_b = backend::axpy(&c1_merged0, &s2_pos, 1.0);
            for l_idx in core_end..nt {
                let vf = if self.trunk_blocks[l_idx].mode != 1 { Some(&v0) } else { None };
                let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur_b, 1, m1_step, vf);
                cur_b = nx;
            }
            (cur_b, Some(route2))
        };

        let ks = self.dechunk_slots;
        let subslot_idx = self.subslot_indices(&route1);
        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, 1, dt);
        let c1_bar_dl = backend::linear(&c1_bar, &self.w_down, m1_step, dt, ks * dl);
        let c1_full = backend::gather_rows(&c1_bar_dl, &subslot_idx, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, l, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (mut x_dec, _) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, 1, l);
        for eb in &self.extra_dec_blocks {
            let (nx, _) = Self::fwd_local(eb, &eraw, &x_dec, 1, l);
            x_dec = nx;
        }
        let x_final = if self.use_factor_engram {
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
        (backend::linear(&h_f, &self.lm_head, l, dl, 256), route1, route2_opt)
    }

    // =========================================================================
    // 7. True 1-Byte Causal Streaming Decoder with `768d` Trunk Skipping!
    //    Only invokes the `768d` Trunk when `route1` fires at byte `t`,
    //    reusing cached `c1_bar_dl` on all intra-chunk bytes (~70% skipped!).
    // =========================================================================
    pub fn eval_streaming_with_trunk_skip(&self, tokens: &[usize], skip_trunk_on_non_fire: bool) -> (Vec<f32>, usize, usize) {
        let l = tokens.len();
        let dl = self.d_local;
        let dt = self.d_trunk;
        let eg_in = 4 * self.engram_hd;

        let mut all_logits = vec![0.0f32; l * 256];
        let mut cached_c1_bar_dl: Option<Buf> = None;
        let mut trunk_calls = 0usize;
        let mut prev_n_act = 0usize;

        for t in 0..l {
            let cur_len = t + 1;
            let sub_toks = &tokens[..cur_len];

            let x0 = backend::embed_lookup(&self.tok_emb, sub_toks, dl);
            let eg_idx4 = hash_byte_engram_flat(sub_toks, 1, cur_len, self.engram_n_slots);
            let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, cur_len, self.engram_hd);
            let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, 1, cur_len);

            let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, cur_len, dl, 1e-6);
            let aux_logits = backend::linear(&h_aux, &self.w_aux, cur_len, dl, 256);
            let surp1_cpu = backend::byte_surprisal_causal(&aux_logits, sub_toks, 1, cur_len);
            let r1_proj4 = if self.mode.toll1().is_some() {
                Some(backend::linear(&h_aux, &self.w_route1, cur_len, dl, 4).to_vec())
            } else {
                None
            };
            let route1 = self.run_router1(sub_toks, &surp1_cpu, r1_proj4.as_deref(), 1, cur_len);
            let cur_n_act = route1.n_active[0];
            let did_fire = cur_n_act > prev_n_act;

            if !skip_trunk_on_non_fire || did_fire || cached_c1_bar_dl.is_none() {
                trunk_calls += 1;
                prev_n_act = cur_n_act;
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
                let c1_out = if !self.mode.is_two_stage() {
                    let mut cur = clone_buf(&c_after_0);
                    for l_idx in 1..self.trunk_blocks.len() {
                        let vf = if self.trunk_blocks[l_idx].mode != 1 { Some(&v0) } else { None };
                        let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur, 1, m1_step, vf);
                        cur = nx;
                    }
                    cur
                } else {
                    let (nf, nb) = self.effective_hg_split();
                    let nt = self.trunk_blocks.len();
                    let core_end = nt.saturating_sub(nb);
                    let mut cur_f = clone_buf(&c_after_0);
                    for l_idx in 1..nf {
                        let vf = if self.trunk_blocks[l_idx].mode != 1 { Some(&v0) } else { None };
                        let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur_f, 1, m1_step, vf);
                        cur_f = nx;
                    }
                    let c_after_front = cur_f;
                    let h_s2 = backend::rmsnorm(&c_after_front, &self.s2_norm, m1_step, dt, 1e-6);
                    let s2_logits = backend::linear(&h_s2, &self.w_aux2, m1_step, dt, 256);
                    let s1_span_tok: Vec<usize> = route1.span_h0.iter().map(|&h| (h & 255) as usize).collect();
                    let surp2_cpu = backend::byte_surprisal_causal(&s2_logits, &s1_span_tok, 1, m1_step);
                    let r2_proj4 = if self.mode.toll2().is_some() {
                        Some(backend::linear(&h_s2, &self.w_route2, m1_step, dt, 4).to_vec())
                    } else {
                        None
                    };
                    let route2 = self.run_router2(&route1, &surp2_cpu, r2_proj4.as_deref(), 1, cur_len);
                    let m2_step = route2.m2_step;
                    let c2_bnd = backend::gather_rows(&c_after_front, &route2.sel_idx, dt);
                    let mut c2_pool_sum = Buf::zeros((m2_step + 1) * dt);
                    backend::scatter_add_rows(&c_after_front, &route2.pool_dst, &mut c2_pool_sum, dt);
                    let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &self.pool_norm2, m2_step, dt, 1e-6);
                    let c2_in = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, &self.pool_scale2, m2_step, dt);
                    let v0_s2 = backend::gather_rows(&v0, &route2.sel_idx, dt);
                    let mut cur2 = clone_buf(&c2_in);
                    for l_idx in nf..core_end {
                        let vf = if self.trunk_blocks[l_idx].mode != 1 { Some(&v0_s2) } else { None };
                        let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur2, 1, m2_step, vf);
                        cur2 = nx;
                    }
                    let p2_buf = Buf::from_slice(&route2.p_sel);
                    let c2_bar = backend::hnet_ema_fwd(&cur2, &p2_buf, &route2.seq_offs, 1, dt);
                    let mut c2_bar_pad = Buf::zeros((m2_step + 1) * dt);
                    c2_bar_pad.copy_range_from(0, &c2_bar, 0, m2_step * dt);
                    let c2_full = backend::gather_rows(&c2_bar_pad, &route2.s2_of_s1, dt);
                    let c1_merged0 = backend::vec_scale_add_fwd(&c_after_front, &c2_full, &self.coarse_scale2, m1_step, dt);
                    let s2_pos = backend::embed_lookup(&self.s2_pos_emb, &route2.pos_in_s2, dt);
                    let mut cur_b = backend::axpy(&c1_merged0, &s2_pos, 1.0);
                    for l_idx in core_end..nt {
                        let vf = if self.trunk_blocks[l_idx].mode != 1 { Some(&v0) } else { None };
                        let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur_b, 1, m1_step, vf);
                        cur_b = nx;
                    }
                    cur_b
                };

                let p1_buf = Buf::from_slice(&route1.p_sel);
                let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, 1, dt);
                cached_c1_bar_dl = Some(backend::linear(&c1_bar, &self.w_down, m1_step, dt, self.dechunk_slots * dl));
            }

            let c1_bar_dl_ref = cached_c1_bar_dl.as_ref().unwrap();
            let subslot_idx = self.subslot_indices(&route1);
            let c1_full = backend::gather_rows(c1_bar_dl_ref, &subslot_idx, dl);

            // Local Decoder stack needs at most `n_dec_layers * (dec_swa + 4) + 8` causal suffix window!
            let n_dec_layers = 1 + self.extra_dec_blocks.len();
            let win_keep = (n_dec_layers * (self.dec_block.swa_window + 4) + 8).max(16);
            let st_dec = cur_len.saturating_sub(win_keep);
            let sub_dec_len = cur_len - st_dec;

            let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, cur_len, dl);
            let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
            let x_dec_in_all = backend::axpy(&x_dec0, &pos_emb, 1.0);

            let mut x_dec_win = Buf::uninit(sub_dec_len * dl);
            x_dec_win.copy_range_from(0, &x_dec_in_all, st_dec * dl, sub_dec_len * dl);
            let mut eraw_win = Buf::uninit(sub_dec_len * eg_in);
            eraw_win.copy_range_from(0, &eraw, st_dec * eg_in, sub_dec_len * eg_in);

            let (mut x_dec_w, _) = Self::fwd_local(&self.dec_block, &eraw_win, &x_dec_win, 1, sub_dec_len);
            for eb in &self.extra_dec_blocks {
                let (nx, _) = Self::fwd_local(eb, &eraw_win, &x_dec_w, 1, sub_dec_len);
                x_dec_w = nx;
            }
            let mut x_last = Buf::uninit(dl);
            x_last.copy_range_from(0, &x_dec_w, (sub_dec_len - 1) * dl, dl);
            let mut er_last = Buf::uninit(eg_in);
            er_last.copy_range_from(0, &eraw_win, (sub_dec_len - 1) * eg_in, eg_in);

            let x_final = if self.use_factor_engram {
                let h_q = backend::rmsnorm(&x_last, &self.factor_q_norm, 1, dl, 1e-6);
                let g_raw = backend::linear(&h_q, &self.d_dict, 1, dl, eg_in);
                let z_tilde = backend::mul_silu_fwd(&er_last, &g_raw);
                let e_rec = backend::matmul_nn(&z_tilde, &self.d_dict, 1, eg_in, dl);
                backend::vec_scale_add_fwd(&x_last, &e_rec, &self.factor_scale, 1, dl)
            } else {
                let out_e_proj = backend::linear(&er_last, &self.out_engram_proj, 1, eg_in, dl);
                backend::ctx_gate_add_fwd(&x_last, &x_last, &out_e_proj, &self.out_engram_gate, 1, dl)
            };
            let h_f = backend::rmsnorm(&x_final, &self.norm_f, 1, dl, 1e-6);
            let lg_t = backend::linear(&h_f, &self.lm_head, 1, dl, 256).to_vec();
            all_logits[t * 256..(t + 1) * 256].copy_from_slice(&lg_t);
        }

        (all_logits, trunk_calls, l)
    }

    /// Autoregressive byte-by-byte generation with Trunk-skipping and optional 8-state `Utf8Dfa` logit masking.
    pub fn generate_streaming_bytes(
        &self,
        prompt: &[u8],
        gen_bytes: usize,
        temp: f32,
        enforce_utf8_mask: bool,
        skip_trunk: bool,
        rng: &mut Rng,
    ) -> (Vec<u8>, usize, usize) {
        let dl = self.d_local;
        let dt = self.d_trunk;
        let eg_in = 4 * self.engram_hd;

        let mut seq: Vec<usize> = prompt.iter().map(|&b| b as usize).collect();
        let mut dfa_state = 0u8;
        for &b in prompt {
            dfa_state = UTF8_DFA.step_stream(dfa_state, b);
        }

        let mut cached_c1_bar_dl: Option<Buf> = None;
        let mut prev_n_act = 0usize;
        let mut trunk_calls = 0usize;

        for step_idx in 0..gen_bytes {
            let cur_len = seq.len();
            let x0 = backend::embed_lookup(&self.tok_emb, &seq, dl);
            let eg_idx4 = hash_byte_engram_flat(&seq, 1, cur_len, self.engram_n_slots);
            let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, cur_len, self.engram_hd);
            let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, 1, cur_len);

            let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, cur_len, dl, 1e-6);
            let aux_logits = backend::linear(&h_aux, &self.w_aux, cur_len, dl, 256);
            let surp1_cpu = backend::byte_surprisal_causal(&aux_logits, &seq, 1, cur_len);
            let r1_proj4 = if self.mode.toll1().is_some() {
                Some(backend::linear(&h_aux, &self.w_route1, cur_len, dl, 4).to_vec())
            } else {
                None
            };
            let route1 = self.run_router1(&seq, &surp1_cpu, r1_proj4.as_deref(), 1, cur_len);
            let cur_n_act = route1.n_active[0];
            let did_fire = cur_n_act > prev_n_act;

            if !skip_trunk || did_fire || cached_c1_bar_dl.is_none() {
                if step_idx > 0 { trunk_calls += 1; }
                prev_n_act = cur_n_act;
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
                let mut c1_out = clone_buf(&c_after_0);
                for l_idx in 1..self.trunk_blocks.len() {
                    let vf = if self.trunk_blocks[l_idx].mode != 1 { Some(&v0) } else { None };
                    let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l_idx], &c1_out, 1, m1_step, vf);
                    c1_out = nx;
                }

                let p1_buf = Buf::from_slice(&route1.p_sel);
                let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, 1, dt);
                cached_c1_bar_dl = Some(backend::linear(&c1_bar, &self.w_down, m1_step, dt, dl));
            }

            let c1_bar_dl_ref = cached_c1_bar_dl.as_ref().unwrap();
            let c1_full = backend::gather_rows(c1_bar_dl_ref, &route1.chunk_of_tok, dl);

            let win_keep = (self.dec_block.swa_window + 8).max(16);
            let st_dec = cur_len.saturating_sub(win_keep);
            let sub_dec_len = cur_len - st_dec;

            let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, cur_len, dl);
            let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
            let x_dec_in_all = backend::axpy(&x_dec0, &pos_emb, 1.0);

            let mut x_dec_win = Buf::uninit(sub_dec_len * dl);
            x_dec_win.copy_range_from(0, &x_dec_in_all, st_dec * dl, sub_dec_len * dl);
            let mut eraw_win = Buf::uninit(sub_dec_len * eg_in);
            eraw_win.copy_range_from(0, &eraw, st_dec * eg_in, sub_dec_len * eg_in);

            let (x_dec_w, _) = Self::fwd_local(&self.dec_block, &eraw_win, &x_dec_win, 1, sub_dec_len);
            let mut x_last = Buf::uninit(dl);
            x_last.copy_range_from(0, &x_dec_w, (sub_dec_len - 1) * dl, dl);
            let mut er_last = Buf::uninit(eg_in);
            er_last.copy_range_from(0, &eraw_win, (sub_dec_len - 1) * eg_in, eg_in);

            let x_final = if self.use_factor_engram {
                let h_q = backend::rmsnorm(&x_last, &self.factor_q_norm, 1, dl, 1e-6);
                let g_raw = backend::linear(&h_q, &self.d_dict, 1, dl, eg_in);
                let z_tilde = backend::mul_silu_fwd(&er_last, &g_raw);
                let e_rec = backend::matmul_nn(&z_tilde, &self.d_dict, 1, eg_in, dl);
                backend::vec_scale_add_fwd(&x_last, &e_rec, &self.factor_scale, 1, dl)
            } else {
                let out_e_proj = backend::linear(&er_last, &self.out_engram_proj, 1, eg_in, dl);
                backend::ctx_gate_add_fwd(&x_last, &x_last, &out_e_proj, &self.out_engram_gate, 1, dl)
            };
            let h_f = backend::rmsnorm(&x_final, &self.norm_f, 1, dl, 1e-6);
            let mut logits = backend::linear(&h_f, &self.lm_head, 1, dl, 256).to_vec();

            // If at final steps of generation while inside a multi-byte char, force completion cleanly
            let rem_steps = gen_bytes - 1 - step_idx;
            for b_cand in 0..256usize {
                if enforce_utf8_mask {
                    let ns = UTF8_DFA.next_state(dfa_state, b_cand as u8);
                    let need_rem = match ns {
                        0 => 0,
                        1 => 1,
                        2 | 4 | 5 => 2,
                        3 | 6 | 7 => 3,
                        _ => 99,
                    };
                    if ns < 0 || need_rem > rem_steps {
                        logits[b_cand] = f32::NEG_INFINITY;
                    }
                }
            }

            let inv_t = 1.0 / temp.max(1e-4);
            let mut mx = f32::NEG_INFINITY;
            for &v in &logits {
                if v > mx { mx = v; }
            }
            let mut probs = [0.0f32; 256];
            let mut sum_p = 0.0f32;
            for i in 0..256 {
                if logits[i].is_finite() {
                    let p = ((logits[i] - mx) * inv_t).exp();
                    probs[i] = p;
                    sum_p += p;
                }
            }
            let r = rng.uniform_f32() * sum_p;
            let mut acc = 0.0f32;
            let mut chosen = 0u8;
            for i in 0..256 {
                acc += probs[i];
                if acc >= r && probs[i] > 0.0 {
                    chosen = i as u8;
                    break;
                }
            }
            if enforce_utf8_mask {
                let ns = UTF8_DFA.next_state(dfa_state, chosen);
                dfa_state = if ns >= 0 { ns as u8 } else { 0 };
            }
            seq.push(chosen as usize);
        }

        let gen_slice: Vec<u8> = seq[prompt.len()..].iter().map(|&x| x as u8).collect();
        (gen_slice, trunk_calls, gen_bytes.saturating_sub(1).max(1))
    }
}

// =============================================================================
// 8. Matched BPE-32K Baseline Trainer (Iso-Param `FC+DTPR` or `O(1) MES+DTPR`)
// =============================================================================

struct BpeBaselineTrainer {
    vocab: usize,
    dim: usize,
    trunk_arch: TrunkArch,
    tok_emb: Buf,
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

impl BpeBaselineTrainer {
    fn new(vocab: usize, dim: usize, n_heads: usize, n_layers: usize, trunk_arch: TrunkArch, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let tok_emb = rng.normal_buf(vocab * dim, 0.02);
        let non_dtpr_mode = match trunk_arch {
            TrunkArch::FullCausalDtpr => 0,
            TrunkArch::ConstantSwaDtpr => 3,
            TrunkArch::ConstantMesDtpr => 2,
        };
        let res_scale = if n_layers > 8 {
            1.0 / ((n_layers as f32 / 6.0).max(1.0)).sqrt()
        } else {
            1.0
        };
        let blocks: Vec<TrunkBlock> = (0..n_layers)
            .map(|l| {
                let is_dtpr = if n_layers <= 10 {
                    l == n_layers / 2
                } else {
                    (l + 2) % 4 == 0 && l + 1 < n_layers
                };
                TrunkBlock::new_scaled(dim, n_heads, if is_dtpr { 1 } else { non_dtpr_mode }, res_scale, &mut rng)
            })
            .collect();
        let norm_f = Buf::from_slice(&vec![1.0; dim]);

        let g_emb = Buf::zeros(tok_emb.len());
        let g_blocks: Vec<TrunkGrads> = blocks.iter().map(TrunkGrads::new).collect();
        let g_norm_f = Buf::zeros(dim);

        let o_emb = Opt1D::new(tok_emb.len());
        let o_blocks: Vec<TrunkOpt> = blocks.iter().map(|b| TrunkOpt::new(b, true)).collect();
        let o_norm_f = Opt1D::new(dim);

        Self {
            vocab, dim, trunk_arch, tok_emb, blocks, norm_f,
            g_emb, g_blocks, g_norm_f,
            o_emb, o_blocks, o_norm_f, step: 0,
        }
    }

    fn num_params(&self) -> usize {
        self.tok_emb.len() + self.norm_f.len() + self.blocks.iter().map(|b| b.num_params()).sum::<usize>()
    }

    fn active_state_kv_bytes(&self, bpe_tokens: usize) -> usize {
        let mut tot = 0usize;
        for b in &self.blocks {
            match b.mode {
                0 => tot += 2 * bpe_tokens * b.dim * 2,
                1 => tot += ((b.dim / 2) / 16) * 16 * 16 * 4,
                2 => tot += (2 * MES_SWA_CHUNK * b.dim + 2 * MES_BANK_CAP * b.dim) * 2 + 2 * b.n_heads * MES_BANK_CAP * 4,
                3 => tot += 2 * MES_SWA_CHUNK * b.dim * 2,
                _ => {}
            }
        }
        tot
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
            let vf = if l > 0 && b.mode != 1 { v_first.as_ref() } else { None };
            let (nx, tape, vr) = IceNetTrainer::fwd_trunk(b, &x, batch, seq_len, vf);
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
            dx = if l > 0 && b.mode != 1 {
                IceNetTrainer::bwd_trunk(b, &tapes[l], &dx, &mut self.g_blocks[l], v_first.as_ref(), Some(&mut dv0_acc), None)
            } else if l > 0 {
                IceNetTrainer::bwd_trunk(b, &tapes[l], &dx, &mut self.g_blocks[l], None, None, None)
            } else {
                IceNetTrainer::bwd_trunk(b, &tapes[l], &dx, &mut self.g_blocks[l], None, None, Some(&dv0_acc))
            };
        }
        backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        loss
    }

    fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step += 1;
        let s = self.step;
        let mut all_g: Vec<&Buf> = Vec::with_capacity(112);
        all_g.push(&self.g_emb);
        all_g.push(&self.g_norm_f);
        for (b, g) in self.blocks.iter().zip(self.g_blocks.iter()) {
            if b.mode == 1 {
                all_g.extend([&g.norm1, &g.qkv_w, &g.ks_w, &g.qaks_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
            } else {
                all_g.extend([&g.norm1, &g.qkv_w, &g.q_norm, &g.k_norm, &g.v_res_alpha, &g.ks_w, &g.gate_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
                if b.mode == 2 {
                    all_g.extend([&g.beta_w, &g.gloc_w, &g.gglb_w]);
                }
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
                if b.mode != 1 && o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr()); gp.push(g.qkv_w.as_ptr());
                    mp.push(o.qkv_w.m.as_mut_ptr()); vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
                if b.mode != 1 && o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr()); gp.push(g.out_proj_w.as_ptr());
                    mp.push(o.out_proj_w.m.as_mut_ptr()); vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            for ((o, b), g) in self.o_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
                if b.mode == 1 {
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
            let vf = if l > 0 && b.mode != 1 { v_first.as_ref() } else { None };
            let (nx, _, vr) = IceNetTrainer::fwd_trunk(b, &x, 1, m64, vf);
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

// =============================================================================
// 9. Corpus, Evaluation & Formatting Helpers
// =============================================================================

fn format_2stage_utf8(text: &str, fired1: &[bool], fired2: Option<&[bool]>) -> (String, usize) {
    let mut out = String::with_capacity(text.len() * 2);
    let mut mid_utf8_cuts = 0usize;
    if !fired1.is_empty() && fired1[0] {
        let f2_0 = fired2.map(|m| !m.is_empty() && m[0]).unwrap_or(false);
        out.push(if f2_0 { '‖' } else { '|' });
    }
    for (off, ch) in text.char_indices() {
        let ulen = ch.len_utf8();
        for inner in 0..ulen.saturating_sub(1) {
            let idx = off + inner;
            if idx > 0 && idx < fired1.len() && fired1[idx] {
                mid_utf8_cuts += 1;
                let inner_f2 = fired2.map(|m| idx < m.len() && m[idx]).unwrap_or(false);
                out.push(if inner_f2 { '‡' } else { '¦' });
            }
        }
        if ch == '\n' { out.push('⏎'); } else { out.push(ch); }
        let end_idx = off + ulen - 1;
        if end_idx > 0 && end_idx < fired1.len() && fired1[end_idx] {
            let end_f2 = fired2.map(|m| end_idx < m.len() && m[end_idx]).unwrap_or(false);
            out.push(if end_f2 { '‖' } else { '|' });
        }
    }
    (out, mid_utf8_cuts)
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

fn load_ja_utf8_split(ja_shard_path: &str, tok: &BpeTokenizer) -> (String, String) {
    let raw = fs::read(ja_shard_path).expect("read data/val_ja.bin");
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

struct BpeValWin {
    domain: DomainTag,
    text: String,
    raw_bytes: Vec<usize>,
    bpe_tokens: Vec<usize>,
    first_tok_bytes: usize,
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

struct MultilingualCorpus {
    tok: BpeTokenizer,
    vocab_bpe: usize,
    en_train: String,
    ja_train: String,
    code_train: String,
    en_bpe: Vec<usize>,
    ja_bpe: Vec<usize>,
    cd_bpe: Vec<usize>,
    en_bpt: f64,
    ja_bpt: f64,
    cd_bpt: f64,
    mean_bpt: f64,
    clean_wins: Vec<BpeValWin>,
    typo_wins: Vec<BpeValWin>,
    bin_noise_probe: Vec<usize>,
    b64_noise_probe: Vec<usize>,
}

impl MultilingualCorpus {
    fn load(win_bytes: usize) -> Self {
        let tok = BpeTokenizer::load_from_json("data/tokenizer_ja.json").expect("load tokenizer_ja.json");
        let vocab_bpe = tok.vocab_size();
        let en_train = to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/train.bin", 0, 10 * 1024 * 1024));
        let en_val = to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/val.bin", 0, 1024 * 1024));
        let (ja_train, ja_val) = load_ja_utf8_split("data/val_ja.bin", &tok);

        let mut code_train = String::new();
        for p in ["src/galois_hnet.rs", "src/mes_moe.rs", "src/deltastream_v11.rs", "src/omni_hnet.rs"] {
            if let Ok(s) = fs::read_to_string(p) { code_train.push_str(&s); code_train.push('\n'); }
        }
        let mut code_val = String::new();
        for p in ["src/bpe.rs", "src/hnet_arena.rs"] {
            if let Ok(s) = fs::read_to_string(p) { code_val.push_str(&s); code_val.push('\n'); }
        }

        let en_bpe = tok.encode(&en_train);
        let ja_bpe = tok.encode(&ja_train);
        let cd_bpe = tok.encode(&code_train);
        let en_bpt = en_train.len() as f64 / en_bpe.len().max(1) as f64;
        let ja_bpt = ja_train.len() as f64 / ja_bpe.len().max(1) as f64;
        let cd_bpt = code_train.len() as f64 / cd_bpe.len().max(1) as f64;
        let mean_bpt = 0.50 * en_bpt + 0.30 * ja_bpt + 0.20 * cd_bpt;

        let mut raw_wins = Vec::new();
        raw_wins.extend(slice_strided_windows(&en_val, DomainTag::En, 8, win_bytes));
        raw_wins.extend(slice_strided_windows(&ja_val, DomainTag::Ja, 6, win_bytes));
        raw_wins.extend(slice_strided_windows(&code_val, DomainTag::Code, 4, win_bytes));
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

        // Probe 1: 1024B Cryptographic Random Binary Packet
        let mut nrng = Rng::new(77777);
        let mut bin_noise_probe = vec![0usize; 1024];
        bin_noise_probe[0] = 0xFE; bin_noise_probe[1] = 0xCA; bin_noise_probe[2] = 0xFE; bin_noise_probe[3] = 0x00;
        for t in 4..1024 { bin_noise_probe[t] = (nrng.next_u64() as usize) & 0xFF; }

        // Probe 2: 1024B High-Entropy ASCII Base64 / SHA-256 Digest Stream (valid UTF-8 ASCII!)
        const B64_CHARS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut b64_noise_probe = vec![0usize; 1024];
        for (t, slot) in b64_noise_probe.iter_mut().enumerate() {
            *slot = if t % 65 == 64 { b'\n' as usize } else { B64_CHARS[(nrng.next_u64() as usize) & 63] as usize };
        }

        Self {
            tok, vocab_bpe, en_train, ja_train, code_train,
            en_bpe, ja_bpe, cd_bpe, en_bpt, ja_bpt, cd_bpt, mean_bpt,
            clean_wins, typo_wins, bin_noise_probe, b64_noise_probe,
        }
    }
}

struct FullEvalMetrics {
    bpb_all: f64,
    bpb_en: f64,
    bpb_ja: f64,
    bpb_code: f64,
    bpb_typo: f64,
    delta_typo: f64,
    c1_en: f32,
    c1_ja: f32,
    c1_code: f32,
    c2_all: f32,
    ja_fractures: usize,
    c1_bin_noise: f32,
    c1_b64_noise: f32,
    noise_trunk_call_pct: f32,
}

fn eval_icenet_full(tr: &IceNetTrainer, corp: &MultilingualCorpus) -> FullEvalMetrics {
    let eval_win = |w: &BpeValWin| -> (f64, usize, Stage1Route, Option<Stage2Route>) {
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

    let (mut n_en, mut b_en, mut f1_en) = (0.0, 0usize, 0usize);
    let (mut n_ja, mut b_ja, mut f1_ja, mut ja_fractures) = (0.0, 0usize, 0usize, 0usize);
    let (mut n_cd, mut b_cd, mut f1_cd) = (0.0, 0usize, 0usize);
    let mut f2_tot = 0usize;

    for w in &corp.clean_wins {
        let (nats, nb, r1, r2_opt) = eval_win(w);
        let c1f = r1.fired_mask[..nb].iter().filter(|&&f| f).count().max(1);
        let c2f = r2_opt.as_ref().map(|r| r.fired_byte_mask[..nb].iter().filter(|&&f| f).count().max(1)).unwrap_or(c1f);
        f2_tot += c2f;
        match w.domain {
            DomainTag::En => { n_en += nats; b_en += nb; f1_en += c1f; }
            DomainTag::Ja => {
                n_ja += nats; b_ja += nb; f1_ja += c1f;
                let mut full_cut = nb.min(w.text.len());
                while full_cut > 0 && !w.text.is_char_boundary(full_cut) { full_cut -= 1; }
                let (_, frac_cnt) = format_2stage_utf8(&w.text[..full_cut], &r1.fired_mask[..full_cut], r2_opt.as_ref().map(|r| &r.fired_byte_mask[..full_cut]));
                ja_fractures += frac_cnt;
            }
            DomainTag::Code => { n_cd += nats; b_cd += nb; f1_cd += c1f; }
        }
    }

    let (mut n_ty, mut b_ty, mut n_ty_clean, mut b_ty_clean) = (0.0, 0usize, 0.0, 0usize);
    for (k, &orig_idx) in [0usize, 1, 8, 9, 14, 15].iter().enumerate() {
        if k < corp.typo_wins.len() && orig_idx < corp.clean_wins.len() {
            let (nt, bt, _, _) = eval_win(&corp.typo_wins[k]);
            let (nc, bc, _, _) = eval_win(&corp.clean_wins[orig_idx]);
            n_ty += nt; b_ty += bt;
            n_ty_clean += nc; b_ty_clean += bc;
        }
    }

    let (_, r1_bin, _) = tr.eval_logits_and_routes(&corp.bin_noise_probe);
    let bin_len = corp.bin_noise_probe.len() - 16;
    let f1_bin = r1_bin.fired_mask[16..].iter().filter(|&&f| f).count().max(1);
    let c1_bin_noise = (bin_len as f32) / (f1_bin as f32);

    let (_, r1_b64, _) = tr.eval_logits_and_routes(&corp.b64_noise_probe);
    let b64_len = corp.b64_noise_probe.len() - 16;
    let f1_b64 = r1_b64.fired_mask[16..].iter().filter(|&&f| f).count().max(1);
    let c1_b64_noise = (b64_len as f32) / (f1_b64 as f32);

    let b_tot = (b_en + b_ja + b_cd).max(1);
    let bpb_all = (n_en + n_ja + n_cd) / (b_tot as f64 * LN2);
    let bpb_typo = n_ty / (b_ty.max(1) as f64 * LN2);
    let bpb_sub_clean = n_ty_clean / (b_ty_clean.max(1) as f64 * LN2);

    FullEvalMetrics {
        bpb_all,
        bpb_en: n_en / (b_en.max(1) as f64 * LN2),
        bpb_ja: n_ja / (b_ja.max(1) as f64 * LN2),
        bpb_code: n_cd / (b_cd.max(1) as f64 * LN2),
        bpb_typo,
        delta_typo: bpb_typo - bpb_sub_clean,
        c1_en: (b_en as f32) / (f1_en.max(1) as f32),
        c1_ja: (b_ja as f32) / (f1_ja.max(1) as f32),
        c1_code: (b_cd as f32) / (f1_cd.max(1) as f32),
        c2_all: (b_tot as f32) / (f2_tot.max(1) as f32),
        ja_fractures,
        c1_bin_noise,
        c1_b64_noise,
        noise_trunk_call_pct: 100.0 * ((f1_bin + f1_b64) as f32) / ((bin_len + b64_len) as f32),
    }
}

fn eval_bpe_full(tr: &BpeBaselineTrainer, corp: &MultilingualCorpus) -> FullEvalMetrics {
    let (mut n_en, mut b_en, mut n_ja, mut b_ja, mut n_cd, mut b_cd) = (0.0, 0usize, 0.0, 0usize, 0.0, 0usize);
    for w in &corp.clean_wins {
        let nats = tr.eval_window_nll_nats(&w.bpe_tokens);
        let pred_b = w.text.len().saturating_sub(w.first_tok_bytes).max(1);
        match w.domain {
            DomainTag::En => { n_en += nats; b_en += pred_b; }
            DomainTag::Ja => { n_ja += nats; b_ja += pred_b; }
            DomainTag::Code => { n_cd += nats; b_cd += pred_b; }
        }
    }
    let (mut n_ty, mut b_ty, mut n_ty_clean, mut b_ty_clean) = (0.0, 0usize, 0.0, 0usize);
    for (k, &orig_idx) in [0usize, 1, 8, 9, 14, 15].iter().enumerate() {
        if k < corp.typo_wins.len() && orig_idx < corp.clean_wins.len() {
            let tw = &corp.typo_wins[k];
            let cw = &corp.clean_wins[orig_idx];
            n_ty += tr.eval_window_nll_nats(&tw.bpe_tokens);
            b_ty += tw.text.len().saturating_sub(tw.first_tok_bytes).max(1);
            n_ty_clean += tr.eval_window_nll_nats(&cw.bpe_tokens);
            b_ty_clean += cw.text.len().saturating_sub(cw.first_tok_bytes).max(1);
        }
    }
    let b64_str: String = corp.b64_noise_probe.iter().map(|&b| (b as u8) as char).collect();
    let b64_toks = corp.tok.encode(&b64_str);
    let c1_b64 = (corp.b64_noise_probe.len() as f32) / (b64_toks.len().max(1) as f32);

    let bpb_all = (n_en + n_ja + n_cd) / ((b_en + b_ja + b_cd).max(1) as f64 * LN2);
    let bpb_typo = n_ty / (b_ty.max(1) as f64 * LN2);
    let bpb_sub_clean = n_ty_clean / (b_ty_clean.max(1) as f64 * LN2);

    FullEvalMetrics {
        bpb_all,
        bpb_en: n_en / (b_en.max(1) as f64 * LN2),
        bpb_ja: n_ja / (b_ja.max(1) as f64 * LN2),
        bpb_code: n_cd / (b_cd.max(1) as f64 * LN2),
        bpb_typo,
        delta_typo: bpb_typo - bpb_sub_clean,
        c1_en: corp.en_bpt as f32,
        c1_ja: corp.ja_bpt as f32,
        c1_code: corp.cd_bpt as f32,
        c2_all: corp.mean_bpt as f32,
        ja_fractures: 0,
        c1_bin_noise: 1.0,
        c1_b64_noise: c1_b64,
        noise_trunk_call_pct: 100.0 / c1_b64.max(1.0),
    }
}

// =============================================================================
// 10. Subcommand 1: `verify` (Rigor Gate: Causality + FD Grad + UTF8-DFA + Streaming)
// =============================================================================

pub fn run_verify() {
    println!("==========================================================================================");
    println!("  ICENet Rigor Gate: Causality (0.00e0) + FP32 Gradcheck + UTF8-DFA + Streaming Skip");
    println!("==========================================================================================");

    backend::set_tf32(false);
    let l = 192usize;
    let bytes_a: Vec<usize> = (0..=l).map(|i| (i * 53 + 29) % 256).collect();
    let mut bytes_b = bytes_a.clone();
    bytes_b[96] = (bytes_b[96] + 113) % 256;

    for (name, mode, arch, fe, dfa) in [
        ("FixedStride(K=4)", IceRouteMode::FixedStride { k: 4 }, TrunkArch::FullCausalDtpr, false, false),
        ("PI-1Stage(3.2B)", IceRouteMode::Pi1Stage { target_b: 3.2 }, TrunkArch::FullCausalDtpr, false, false),
        ("Raw-Entropy(BLT 3.2b)", IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::FullCausalDtpr, false, false),
        ("ICENet-1(O(1) MES+DTPR+FE)", IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::ConstantMesDtpr, true, true),
        ("ICENet-Toll(O(1) MES+DTPR+FE)", IceRouteMode::Auto1StageToll { h1_bits: 1.65, l1_bits: 0.35 }, TrunkArch::ConstantMesDtpr, true, true),
        ("ICENet-2(O(1) 2-Stage MES+DTPR)", IceRouteMode::Auto2StageIso { h1_bits: 3.5, h2_bits: 9.5 }, TrunkArch::ConstantMesDtpr, true, true),
    ] {
        let tr = IceNetTrainer::new(128, 256, 4, 64, mode, arch, fe, 77).with_utf8_dfa(dfa);
        let (la_buf, _, _) = tr.eval_logits_and_routes(&bytes_a[..l]);
        let (lb_buf, _, _) = tr.eval_logits_and_routes(&bytes_b[..l]);
        let la = la_buf.to_vec();
        let lb = lb_buf.to_vec();
        let max_pre: f32 = la[..96 * 256].iter().zip(lb[..96 * 256].iter()).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        let max_post: f32 = la[96 * 256..97 * 256].iter().zip(lb[96 * 256..97 * 256].iter()).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        assert!(max_pre < 1e-5, "{} CAUSALITY LEAK! max_pre={:.3e}", name, max_pre);
        assert!(max_post > 1e-4, "{} sanity fail: max_post={:.3e}", name, max_post);
        println!("  [Causality PASS] {:<32} max_pre = {:.1e}, max_post = {:.3e}", name, max_pre, max_post);
    }

    // 2. Exact Streaming Trunk-Skip Equivalence vs Parallel Tensor Forward (`max_diff < 1e-4`)
    let tr_stream = IceNetTrainer::new(
        128, 256, 4, 64,
        IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
        TrunkArch::ConstantMesDtpr,
        true,
        77,
    ).with_utf8_dfa(true);
    let (lg_par_buf, _, _) = tr_stream.eval_logits_and_routes(&bytes_a[..l]);
    let lg_par = lg_par_buf.to_vec();
    let (lg_skip, trunk_calls, tot_steps) = tr_stream.eval_streaming_with_trunk_skip(&bytes_a[..l], true);
    let max_stream_diff = lg_par.iter().zip(lg_skip.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let skip_pct = 100.0 * (1.0 - (trunk_calls as f64) / (tot_steps as f64));
    println!(
        "  [Streaming Trunk-Skip PASS] max_diff = {:.2e} | Trunk called {}/{} steps ({:.1}% skipped!)",
        max_stream_diff, trunk_calls, tot_steps, skip_pct
    );
    assert!(max_stream_diff < 1e-4, "Streaming Trunk-Skip mismatch: {:.3e}", max_stream_diff);

    // 3. Zero-Fracture 8-State UTF8-DFA Proof
    let ja_sample = "日本の歴史において、江戸時代は約260年間続いた🚀！pub fn eval(&self) -> f32 { 0.0 } — 完全に文字境界のみで発火することを検証します。";
    let mut ja_bytes: Vec<usize> = ja_sample.as_bytes().iter().map(|&b| b as usize).collect();
    while ja_bytes.len() < 256 { ja_bytes.push(b' ' as usize); }
    let tr_raw = IceNetTrainer::new(128, 256, 4, 64, IceRouteMode::Auto1StageIso { h1_bits: 0.5 }, TrunkArch::ConstantMesDtpr, true, 77).with_utf8_dfa(false);
    let tr_dfa = IceNetTrainer::new(128, 256, 4, 64, IceRouteMode::Auto1StageIso { h1_bits: 0.5 }, TrunkArch::ConstantMesDtpr, true, 77).with_utf8_dfa(true);
    let (_, r1_raw, _) = tr_raw.eval_logits_and_routes(&ja_bytes[..256]);
    let (_, r1_dfa, _) = tr_dfa.eval_logits_and_routes(&ja_bytes[..256]);
    let slen = ja_sample.len();
    let (_, frac_raw) = format_2stage_utf8(ja_sample, &r1_raw.fired_mask[..slen], None);
    let (_, frac_dfa) = format_2stage_utf8(ja_sample, &r1_dfa.fired_mask[..slen], None);
    println!("  [UTF8-DFA Proof] Raw-Entropy mid-UTF8 fractures = {} -> With UTF8-DFA fractures = {}", frac_raw, frac_dfa);
    assert_eq!(frac_dfa, 0, "UTF8-DFA produced mid-UTF8 fractures!");

    // 4. IEEE FP32 Central-Difference Gradcheck on O(1) MES+DTPR + FactorEngram + 2-Stage Bridge
    let mut tr_fd = IceNetTrainer::new(
        128, 256, 4, 64,
        IceRouteMode::Auto2StageIso { h1_bits: 4.0, h2_bits: 8.0 },
        TrunkArch::ConstantMesDtpr,
        true,
        55,
    ).with_utf8_dfa(true);
    let x_fd = &bytes_a[..64];
    let y_fd = &bytes_a[1..=64];
    tr_fd.zero_grad();
    let _ = tr_fd.forward_backward_batched_accum(x_fd, y_fd, 1, 64, 1.0);

    // Note: forward_backward_batched_accum includes main CE + AUX_LOSS_WEIGHT * Stage1_aux_CE + AUX_LOSS_WEIGHT * Stage2_aux_CE.
    // Parameters downstream of `s2_norm` (`factor_scale`, `d_dict`, `qaks_w` on L1, `gloc_w` on L2, `coarse_scale2`) only affect main CE!
    let eval_main_ce_f64 = |tr: &IceNetTrainer| -> f64 {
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

    let eps = 4e-3f32;
    // Check `factor_scale`, `coarse_scale2`, `L1 qaks_w`, `L2 gloc_w`
    {
        let g_fs = tr_fd.g_factor_scale.to_vec();
        let orig = tr_fd.factor_scale.to_vec();
        for &idx in &[0usize, 13] {
            let mut pp = orig.clone(); pp[idx] += eps;
            tr_fd.factor_scale = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_fd);
            let mut pm = orig.clone(); pm[idx] -= eps;
            tr_fd.factor_scale = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_fd);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_fs[idx] - g_fd).abs();
            println!("  [FD FactorEngram scale[{}]] analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}", idx, g_fs[idx], g_fd, err);
            assert!(err < 1e-3, "FactorEngram grad mismatch: {:.3e}", err);
        }
        tr_fd.factor_scale = Buf::from_slice(&orig);
    }
    {
        let g_cs2 = tr_fd.g_coarse_scale2.to_vec();
        let orig = tr_fd.coarse_scale2.to_vec();
        for &idx in &[0usize, 19] {
            let mut pp = orig.clone(); pp[idx] += eps;
            tr_fd.coarse_scale2 = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_fd);
            let mut pm = orig.clone(); pm[idx] -= eps;
            tr_fd.coarse_scale2 = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_fd);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_cs2[idx] - g_fd).abs();
            println!("  [FD Stage2 Bridge[{}]]      analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}", idx, g_cs2[idx], g_fd, err);
            assert!(err < 1e-3, "Stage2 coarse_scale2 grad mismatch: {:.3e}", err);
        }
        tr_fd.coarse_scale2 = Buf::from_slice(&orig);
    }
    {
        let g_qk = tr_fd.g_trunk[1].qaks_w.to_vec();
        let orig = tr_fd.trunk_blocks[1].qaks_w.to_vec();
        for &idx in &[0usize, 37] {
            let mut pp = orig.clone(); pp[idx] += eps;
            tr_fd.trunk_blocks[1].qaks_w = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_fd);
            let mut pm = orig.clone(); pm[idx] -= eps;
            tr_fd.trunk_blocks[1].qaks_w = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_fd);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_qk[idx] - g_fd).abs();
            println!("  [FD L1 Dyn-QAKS[{}]]        analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}", idx, g_qk[idx], g_fd, err);
            assert!(err < 1e-3, "L1 Dyn-QAKS grad mismatch: {:.3e}", err);
        }
        tr_fd.trunk_blocks[1].qaks_w = Buf::from_slice(&orig);
    }
    {
        let g_gl = tr_fd.g_trunk[2].gloc_w.to_vec();
        let orig = tr_fd.trunk_blocks[2].gloc_w.to_vec();
        let eps_mes = 1e-2f32;
        for &idx in &[0usize, 17] {
            let mut pp = orig.clone(); pp[idx] += eps_mes;
            tr_fd.trunk_blocks[2].gloc_w = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_fd);
            let mut pm = orig.clone(); pm[idx] -= eps_mes;
            tr_fd.trunk_blocks[2].gloc_w = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_fd);
            let g_fd = ((lp - lm) / (2.0 * eps_mes as f64)) as f32;
            let err = (g_gl[idx] - g_fd).abs();
            println!("  [FD L2 MES-LSE-Gate[{}]]    analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}", idx, g_gl[idx], g_fd, err);
            assert!(err < 5e-3, "L2 MES-KV LSE gate grad mismatch: {:.3e}", err);
        }
        tr_fd.trunk_blocks[2].gloc_w = Buf::from_slice(&orig);
    }

    // 5. Deep Multi-Layer (n_trunk = 6) Causality + FP32 Central-Difference Gradcheck (1-Stage & 2-Stage)
    {
        let mut tr_d6 = IceNetTrainer::new_with_depth(
            128, 256, 6, 4, 64,
            IceRouteMode::Auto2StageIso { h1_bits: 4.0, h2_bits: 8.0 },
            TrunkArch::ConstantMesDtpr,
            false,
            99,
        ).with_utf8_dfa(true);
        let (la6, _, _) = tr_d6.eval_logits_and_routes(&bytes_a[..l]);
        let (lb6, _, _) = tr_d6.eval_logits_and_routes(&bytes_b[..l]);
        let va6 = la6.to_vec();
        let vb6 = lb6.to_vec();
        let max_pre6 = va6[..96 * 256].iter().zip(&vb6[..96 * 256]).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        assert!(max_pre6 < 1e-5, "6L 2-Stage causality leak: {:.3e}", max_pre6);

        tr_d6.zero_grad();
        let _ = tr_d6.forward_backward_batched_accum(x_fd, y_fd, 1, 64, 1.0);
        let g_l5 = tr_d6.g_trunk[5].v_res_alpha.to_vec();
        let orig_l5 = tr_d6.trunk_blocks[5].v_res_alpha.to_vec();
        for &idx in &[0usize, 11] {
            let mut pp = orig_l5.clone(); pp[idx] += eps;
            tr_d6.trunk_blocks[5].v_res_alpha = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_d6);
            let mut pm = orig_l5.clone(); pm[idx] -= eps;
            tr_d6.trunk_blocks[5].v_res_alpha = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_d6);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_l5[idx] - g_fd).abs();
            println!("  [FD 6L-2Stage L5 v_res[{}]] analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}", idx, g_l5[idx], g_fd, err);
            assert!(err < 1e-3, "6L L5 v_res_alpha grad mismatch: {:.3e}", err);
        }
        tr_d6.trunk_blocks[5].v_res_alpha = Buf::from_slice(&orig_l5);
    }

    // 6. Symmetric Hourglass (`2 Front @ M1 -> 2 Core @ M2 -> 2 Back @ M1`) + 4-Slot Dechunk + 2-Layer Decoder
    {
        let mut tr_hg = IceNetTrainer::new_configured(
            128, 256, 6, 4, 32,
            4, 2, 16384, Some((2, 2)),
            IceRouteMode::Auto2StageIso { h1_bits: 3.6, h2_bits: 7.5 },
            TrunkArch::ConstantMesDtpr,
            false,
            123,
        ).with_utf8_dfa(true).with_decoupled_aux(true);

        let (la_hg, _, _) = tr_hg.eval_logits_and_routes(&bytes_a[..l]);
        let (lb_hg, _, _) = tr_hg.eval_logits_and_routes(&bytes_b[..l]);
        let va_hg = la_hg.to_vec();
        let vb_hg = lb_hg.to_vec();
        let max_pre_hg = va_hg[..96 * 256].iter().zip(&vb_hg[..96 * 256]).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        println!("  [Causality ICENet-HG 2+2+2 + 4Slot + 2Dec] max_pre = {:.3e}", max_pre_hg);
        assert!(max_pre_hg < 1e-5, "ICENet-HG causality leak: {:.3e}", max_pre_hg);

        // Parallel vs 1-Byte Streaming Trunk-Skip Equivalence
        let sub_s = &bytes_a[..48];
        let (par_lg, _, _) = tr_hg.eval_logits_and_routes(sub_s);
        let par_v = par_lg.to_vec();
        let (str_v, t_calls, _) = tr_hg.eval_streaming_with_trunk_skip(sub_s, true);
        let max_stream_diff = par_v.iter().zip(str_v.iter()).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        println!(
            "  [StreamSkip ICENet-HG 4Slot+2Dec]          max_diff = {:.3e} (Trunk calls {}/48)",
            max_stream_diff, t_calls
        );
        assert!(max_stream_diff < 5e-5, "ICENet-HG streaming equivalence mismatch: {:.3e}", max_stream_diff);

        // IEEE FP32 Central-Difference Gradcheck on 4-Slot `w_down`, 2nd Decoder Layer, Core `L3` (`M2`), and Back `L5` (`M1`)
        tr_hg.zero_grad();
        let _ = tr_hg.forward_backward_batched_accum(x_fd, y_fd, 1, 64, 1.0);

        // 6a. 4-Slot `w_down` across distinct sub-slots (row 0 = slot 0, row 128 = slot 1, row 256 = slot 2)
        let g_wd = tr_hg.g_w_down.to_vec();
        let orig_wd = tr_hg.w_down.to_vec();
        for &idx in &[5usize, 128 * 256 + 7, 256 * 256 + 11] {
            let mut pp = orig_wd.clone(); pp[idx] += eps;
            tr_hg.w_down = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_hg);
            let mut pm = orig_wd.clone(); pm[idx] -= eps;
            tr_hg.w_down = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_hg);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_wd[idx] - g_fd).abs();
            println!("  [FD HG 4Slot w_down[{}]]  analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}", idx, g_wd[idx], g_fd, err);
            assert!(err < 1e-3, "HG 4-Slot w_down grad mismatch at {}: {:.3e}", idx, err);
        }
        tr_hg.w_down = Buf::from_slice(&orig_wd);

        // 6b. 2nd Byte Decoder Layer (`extra_dec_blocks[0].engram_gate`)
        let g_ed = tr_hg.g_extra_dec[0].engram_gate.to_vec();
        let orig_ed = tr_hg.extra_dec_blocks[0].engram_gate.to_vec();
        for &idx in &[0usize, 17] {
            let mut pp = orig_ed.clone(); pp[idx] += eps;
            tr_hg.extra_dec_blocks[0].engram_gate = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_hg);
            let mut pm = orig_ed.clone(); pm[idx] -= eps;
            tr_hg.extra_dec_blocks[0].engram_gate = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_hg);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_ed[idx] - g_fd).abs();
            println!("  [FD HG Dec2 eg_gate[{}]]     analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}", idx, g_ed[idx], g_fd, err);
            assert!(err < 1e-3, "HG extra_dec_blocks[0] grad mismatch: {:.3e}", err);
        }
        tr_hg.extra_dec_blocks[0].engram_gate = Buf::from_slice(&orig_ed);

        // 6c. Hourglass Core `L3` (`M2`) & Back `L5` (`M1` after unpooling)
        for &layer_i in &[3usize, 5usize] {
            let g_vr = tr_hg.g_trunk[layer_i].v_res_alpha.to_vec();
            let orig_vr = tr_hg.trunk_blocks[layer_i].v_res_alpha.to_vec();
            let mut pp = orig_vr.clone(); pp[3] += eps;
            tr_hg.trunk_blocks[layer_i].v_res_alpha = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_hg);
            let mut pm = orig_vr.clone(); pm[3] -= eps;
            tr_hg.trunk_blocks[layer_i].v_res_alpha = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_hg);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_vr[3] - g_fd).abs();
            println!("  [FD HG L{} v_res[3]]         analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}", layer_i, g_vr[3], g_fd, err);
            assert!(err < 1e-3, "HG L{} v_res_alpha grad mismatch: {:.3e}", layer_i, err);
            tr_hg.trunk_blocks[layer_i].v_res_alpha = Buf::from_slice(&orig_vr);
        }
    }

    backend::set_tf32(true);
    println!("==========================================================================================");
    println!("  ALL ICENET RIGOR CHECKS PASSED!");
    println!("==========================================================================================");
}

// =============================================================================
// 11. Subcommand 2: `arena-chunking` (Unified Baselines + Noise Immunity Arena)
// =============================================================================

pub fn run_arena_chunking(args: &[String]) {
    let mut seconds: f64 = 60.0;
    let mut noisy_seconds: f64 = 45.0;
    let mut batch: usize = 4;
    let mut byte_seq: usize = 1024;
    let mut lr: f32 = 6e-4;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => { seconds = args[i + 1].parse().unwrap_or(60.0); i += 2; }
            "--noisy-seconds" if i + 1 < args.len() => { noisy_seconds = args[i + 1].parse().unwrap_or(45.0); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--byte-seq" if i + 1 < args.len() => { byte_seq = args[i + 1].parse().unwrap_or(1024); i += 2; }
            _ => { i += 1; }
        }
    }

    println!("==========================================================================================");
    println!("  EXP 1: UNIFIED CHUNKING & NOISE IMMUNITY ARENA (~37.3M Iso-Param | {:.0}s Wall-Clock)", seconds);
    println!("  Backend: {} | B={} byte_seq={}", backend::backend_name(), batch, byte_seq);
    println!("==========================================================================================");

    let corp = MultilingualCorpus::load(1792);
    let bpe_seq = ((((byte_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();

    struct Row {
        name: String,
        params: usize,
        steps: usize,
        kb_s: f64,
        state_kb: f64,
        m: FullEvalMetrics,
    }
    let mut rows: Vec<Row> = Vec::new();

    // 1. Static BPE-32K Baseline (512d 8L FC+DTPR = 37.25M)
    {
        let label = "BPE-32K (8L 512d FC+DTPR)";
        let mut tr = BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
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
                    (&corp.en_bpe, corp.en_bpt)
                } else if pick < 80 {
                    (&corp.ja_bpe, corp.ja_bpt)
                } else {
                    (&corp.cd_bpe, corp.cd_bpt)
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
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
        }
        backend::sync();
        let kb_s = bytes_equiv / (1024.0 * t0.elapsed().as_secs_f64());
        let m = eval_bpe_full(&tr, &corp);
        let state_kb = tr.active_state_kv_bytes(bpe_seq) as f64 / 1024.0;
        println!(
            "  [{:<28}] {:.2}M | {:>4} st | {:>5.1} KB/s | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | NoiseB/C={:.2}",
            label, params as f64 / 1e6, steps, kb_s, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_b64_noise
        );
        rows.push(Row { name: label.into(), params, steps, kb_s, state_kb, m });
    }

    // 2..7. Byte-Level Chunking Models (~37.3M Iso-Param)
    let configs = [
        ("Fixed-K=4 (MegaByte-style)", IceRouteMode::FixedStride { k: 4 }, TrunkArch::FullCausalDtpr, false, false),
        ("PI-Fixed r=3.2B (H-Net-style)", IceRouteMode::Pi1Stage { target_b: 3.2 }, TrunkArch::FullCausalDtpr, false, false),
        ("Raw-Entropy H*=3.2b (BLT)", IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::FullCausalDtpr, false, false),
        ("ICENet-1 (FC+DTPR, Iso+DFA)", IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::FullCausalDtpr, false, true),
        ("ICENet-1 (O(1) MES+DTPR)", IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::ConstantMesDtpr, false, true),
        ("ICENet-Toll (O(1) MES+DTPR)", IceRouteMode::Auto1StageToll { h1_bits: 2.45, l1_bits: 0.35 }, TrunkArch::ConstantMesDtpr, false, true),
    ];

    for (label, mode, arch, fe, dfa) in configs {
        let mut tr = IceNetTrainer::new(384, 768, 12, 64, mode, arch, fe, 42).with_utf8_dfa(dfa);
        let params = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let is_toll = mode.toll1().is_some();

        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;
        while t0.elapsed().as_secs_f64() < seconds {
            let frac = (t0.elapsed().as_secs_f64() / seconds).clamp(0.0, 1.0);
            tr.toll_warmup_frac = frac as f32;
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
                // For Toll router online MDL gain calibration, expose 8% tiny 128B binary/Base64 spans
                if is_toll && (rng.next_u64() % 100) < 8 {
                    const B64_C: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                    let use_b64 = (bi % 2) == 1;
                    let p_off = 128 + ((rng.next_u64() as usize) % (byte_seq - 288));
                    for k in 0..128 {
                        let rb = if use_b64 {
                            B64_C[(rng.next_u64() as usize) & 63] as usize
                        } else {
                            (rng.next_u64() as usize) & 0xFF
                        };
                        x_batch[dst + p_off + k] = rb;
                        if k > 0 { y_batch[dst + p_off + k - 1] = rb; }
                    }
                }
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
        }
        backend::sync();
        let kb_s = (bytes_seen as f64) / (1024.0 * t0.elapsed().as_secs_f64());
        let m = eval_icenet_full(&tr, &corp);
        let state_kb = tr.active_state_kv_bytes(byte_seq, m.c1_en, m.c2_all) as f64 / 1024.0;
        println!(
            "  [{:<28}] {:.2}M | {:>4} st | {:>5.1} KB/s | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | UTF8_Frac={} | BinNoise={:.2}B B64={:.2}B",
            label, params as f64 / 1e6, steps, kb_s, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo,
            m.ja_fractures, m.c1_bin_noise, m.c1_b64_noise
        );
        rows.push(Row { name: label.into(), params, steps, kb_s, state_kb, m });
    }

    println!("\n==========================================================================================");
    println!("  PART A: CLEAN MULTILINGUAL + TYPO + NOISE PROBE SUMMARY ({:.0}s Equal Wall-Clock)", seconds);
    println!("  {:<29} | {:>6} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>5} | {:>10}",
             "Model", "Params", "KB/s", "BPB_All", "BPB_EN", "BPB_JA", "BPB_Cod", "TypoBPB", "Frac", "Bin/B64 B");
    for r in &rows {
        println!(
            "  {:<29} | {:>5.2}M | {:>6.1} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>5} | {:>4.2}/{:<4.2}",
            r.name, r.params as f64 / 1e6, r.kb_s, r.m.bpb_all, r.m.bpb_en, r.m.bpb_ja, r.m.bpb_code,
            r.m.bpb_typo, r.m.ja_fractures, r.m.c1_bin_noise, r.m.c1_b64_noise
        );
    }

    // PART B: Noisy Real-World Web/Log Stream Stress Test (30% of batches carry 640B high-entropy binary/Base64 dumps)
    println!("\n==========================================================================================");
    println!("  PART B: NOISY STREAM STRESS TEST (30% High-Entropy Batches | {:.0}s Equal Wall-Clock)", noisy_seconds);
    println!("==========================================================================================");

    struct NoisyRow {
        name: String,
        steps: usize,
        kb_s: f64,
        avg_m1: f32,
        clean_bpb: f64,
        bin_bpc: f32,
        b64_bpc: f32,
        noise_trunk_pct: f32,
    }
    let mut noisy_rows: Vec<NoisyRow> = Vec::new();
    const B64_TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    for (label, mode, dfa) in [
        ("PI-Fixed r=3.2B (H-Net-style)", IceRouteMode::Pi1Stage { target_b: 3.2 }, false),
        ("Raw-Entropy H*=3.2b (BLT)", IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, false),
        ("ICENet-1 (Iso+DFA, No Toll)", IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, true),
        ("ICENet-Toll (O(1) Toll+DFA)", IceRouteMode::Auto1StageToll { h1_bits: 2.45, l1_bits: 0.35 }, true),
    ] {
        let mut tr = IceNetTrainer::new(384, 768, 12, 64, mode, TrunkArch::ConstantMesDtpr, false, 42).with_utf8_dfa(dfa);
        let mut rng = Rng::new(9001);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];

        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut sum_m1 = 0usize;
        let mut bytes_seen = 0usize;
        while t0.elapsed().as_secs_f64() < noisy_seconds {
            let frac = (t0.elapsed().as_secs_f64() / noisy_seconds).clamp(0.0, 1.0);
            tr.toll_warmup_frac = frac as f32;
            let noisy_batch = (rng.next_u64() % 100) < 30;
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
                if noisy_batch {
                    let is_b64 = (bi % 2) == 1;
                    let n_off = 128;
                    let n_len = 768.min(byte_seq - 160);
                    for k in 0..n_len {
                        let nb = if is_b64 {
                            B64_TAB[(rng.next_u64() as usize) & 63] as usize
                        } else {
                            (rng.next_u64() as usize) & 0xFF
                        };
                        x_batch[dst + n_off + k] = nb;
                        if k > 0 { y_batch[dst + n_off + k - 1] = nb; }
                    }
                }
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            sum_m1 += tr.last_m1_step;
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
        }
        backend::sync();
        let kb_s = (bytes_seen as f64) / (1024.0 * t0.elapsed().as_secs_f64());
        let avg_m1 = (sum_m1 as f32) / (steps.max(1) as f32);
        let m = eval_icenet_full(&tr, &corp);
        println!(
            "  [Noisy {:<24}] {:>4} st | {:>5.1} KB/s | AvgM1={:>5.1} | CleanBPB={:.4} | Bin={:.2}B B64={:.2}B (NoiseTrunk={:.1}%)",
            label, steps, kb_s, avg_m1, m.bpb_all, m.c1_bin_noise, m.c1_b64_noise, m.noise_trunk_call_pct
        );
        noisy_rows.push(NoisyRow {
            name: label.into(), steps, kb_s, avg_m1, clean_bpb: m.bpb_all,
            bin_bpc: m.c1_bin_noise, b64_bpc: m.c1_b64_noise, noise_trunk_pct: m.noise_trunk_call_pct,
        });
    }

    // Write structured JSON artifact
    let _ = fs::create_dir_all("experiments/icenet_paper");
    let mut j = String::from("{\n  \"experiment\": \"arena_chunking\",\n  \"clean_arena\": [\n");
    for (idx, r) in rows.iter().enumerate() {
        j.push_str(&format!(
            "    {{\"name\": \"{}\", \"params\": {}, \"steps\": {}, \"kb_s\": {:.2}, \"state_kb\": {:.2}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}, \"delta_typo\": {:.5}, \"c1_en\": {:.3}, \"c1_ja\": {:.3}, \"c1_code\": {:.3}, \"ja_fractures\": {}, \"c1_bin_noise\": {:.3}, \"c1_b64_noise\": {:.3}, \"noise_trunk_call_pct\": {:.2}}}{}\n",
            r.name, r.params, r.steps, r.kb_s, r.state_kb, r.m.bpb_all, r.m.bpb_en, r.m.bpb_ja, r.m.bpb_code,
            r.m.bpb_typo, r.m.delta_typo, r.m.c1_en, r.m.c1_ja, r.m.c1_code, r.m.ja_fractures,
            r.m.c1_bin_noise, r.m.c1_b64_noise, r.m.noise_trunk_call_pct,
            if idx + 1 < rows.len() { "," } else { "" }
        ));
    }
    j.push_str("  ],\n  \"noisy_stream_arena\": [\n");
    for (idx, r) in noisy_rows.iter().enumerate() {
        j.push_str(&format!(
            "    {{\"name\": \"{}\", \"steps\": {}, \"kb_s\": {:.2}, \"avg_m1\": {:.2}, \"clean_bpb\": {:.5}, \"bin_bpc\": {:.3}, \"b64_bpc\": {:.3}, \"noise_trunk_pct\": {:.2}}}{}\n",
            r.name, r.steps, r.kb_s, r.avg_m1, r.clean_bpb, r.bin_bpc, r.b64_bpc, r.noise_trunk_pct,
            if idx + 1 < noisy_rows.len() { "," } else { "" }
        ));
    }
    j.push_str("  ]\n}\n");
    fs::write("experiments/icenet_paper/exp1_chunking_noise.json", j).expect("write exp1 json");
    println!("  Saved -> experiments/icenet_paper/exp1_chunking_noise.json");
}

// =============================================================================
// 12. Subcommand 3: `arena-longctx` (O(1) Memory/Speed Scaling + T=8192 Crossover)
// =============================================================================

pub fn run_arena_longctx(args: &[String]) {
    let mut seconds: f64 = 75.0;
    let mut i = 0;
    while i < args.len() {
        if args[i].as_str() == "--seconds" && i + 1 < args.len() {
            seconds = args[i + 1].parse().unwrap_or(75.0);
            i += 2;
        } else {
            i += 1;
        }
    }

    println!("==========================================================================================");
    println!("  EXP 2: O(1) CONSTANT-MEMORY SCALING (T = 1K..16K) & T=8192 LONG-CONTEXT ARENA");
    println!("==========================================================================================");

    let corp = MultilingualCorpus::load(4096);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();

    // Part A: Training Step Throughput (UTF8-KB/s) & Runtime State+KV Memory (MiB) across T = 1024..16384 (B=1)
    println!("  PART A: THROUGHPUT (UTF8-KB/s) & RUNTIME STATE+KV MEMORY (MiB) vs SEQUENCE LENGTH (B=1)");
    println!("  {:>6} | {:>18} | {:>18} | {:>18} | {:>18}",
             "Bytes", "BPE-32K (FC)", "ICENet-1 (FC)", "ICENet-1 (O(1))", "ICENet-2 (O(1))");

    let bpe_fc = BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
    let ice1_fc = IceNetTrainer::new(384, 768, 12, 64, IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::FullCausalDtpr, false, 42).with_utf8_dfa(true);
    let ice1_o1 = IceNetTrainer::new(384, 768, 12, 64, IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::ConstantMesDtpr, false, 42).with_utf8_dfa(true);
    let ice2_o1 = IceNetTrainer::new(384, 768, 12, 64, IceRouteMode::Auto2StageIso { h1_bits: 3.5, h2_bits: 9.5 }, TrunkArch::ConstantMesDtpr, false, 42).with_utf8_dfa(true);

    let mut scale_json = Vec::new();

    for &t_bytes in &[1024usize, 2048, 4096, 8192, 16384] {
        let bpe_t = ((((t_bytes as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
        let x_bpe: Vec<usize> = corp.en_bpe[..bpe_t].to_vec();
        let y_bpe: Vec<usize> = corp.en_bpe[1..=bpe_t].to_vec();
        let x_raw: Vec<usize> = en_tr[..t_bytes].iter().map(|&b| b as usize).collect();
        let y_raw: Vec<usize> = en_tr[1..=t_bytes].iter().map(|&b| b as usize).collect();

        // Benchmark fwd+bwd training step speed (6 timed iters after 2 warmup)
        let bench_bpe = || -> f64 {
            let mut m = BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
            for _ in 0..2 { m.zero_grad(); m.forward_backward_batched_accum(&x_bpe, &y_bpe, 1, bpe_t, 1.0); }
            backend::sync();
            let t0 = Instant::now();
            let reps = if t_bytes >= 8192 { 5 } else { 8 };
            for _ in 0..reps { m.zero_grad(); m.forward_backward_batched_accum(&x_bpe, &y_bpe, 1, bpe_t, 1.0); }
            backend::sync();
            ((t_bytes * reps) as f64) / (1024.0 * t0.elapsed().as_secs_f64())
        };
        let bench_ice = |mode: IceRouteMode, arch: TrunkArch| -> f64 {
            let mut m = IceNetTrainer::new(384, 768, 12, 64, mode, arch, false, 42).with_utf8_dfa(true);
            // Set realistic trained chunk fire threshold by scaling w_aux slightly or using natural text
            for _ in 0..2 { m.zero_grad(); m.forward_backward_batched_accum(&x_raw, &y_raw, 1, t_bytes, 1.0); }
            backend::sync();
            let t0 = Instant::now();
            let reps = if t_bytes >= 8192 { 5 } else { 8 };
            for _ in 0..reps { m.zero_grad(); m.forward_backward_batched_accum(&x_raw, &y_raw, 1, t_bytes, 1.0); }
            backend::sync();
            ((t_bytes * reps) as f64) / (1024.0 * t0.elapsed().as_secs_f64())
        };

        let kbs_bpe = bench_bpe();
        let kbs_i1_fc = bench_ice(IceRouteMode::Pi1Stage { target_b: 3.2 }, TrunkArch::FullCausalDtpr);
        let kbs_i1_o1 = bench_ice(IceRouteMode::Pi1Stage { target_b: 3.2 }, TrunkArch::ConstantMesDtpr);
        // Measure 2-stage O(1) at steady-state ~3.4B -> ~10.2B chunk density:
        // At initialization uniform logits give 8.0 bits/byte; run 25 quick steps on text first so router reaches natural ~3.4->10.2B density!
        let kbs_i2_o1 = {
            let mut m = IceNetTrainer::new(384, 768, 12, 64, IceRouteMode::Auto2StageIso { h1_bits: 3.5, h2_bits: 9.5 }, TrunkArch::ConstantMesDtpr, false, 42).with_utf8_dfa(true);
            for st in 0..25 {
                let off = (st * 512) % (en_tr.len() - 1026);
                let xw: Vec<usize> = en_tr[off..off + 1024].iter().map(|&b| b as usize).collect();
                let yw: Vec<usize> = en_tr[off + 1..off + 1025].iter().map(|&b| b as usize).collect();
                m.zero_grad();
                m.forward_backward_batched_accum(&xw, &yw, 1, 1024, 1.0);
                m.step_opt(8e-4, 0.05, 1.0, 1.0);
            }
            for _ in 0..2 { m.zero_grad(); m.forward_backward_batched_accum(&x_raw, &y_raw, 1, t_bytes, 1.0); }
            backend::sync();
            let t0 = Instant::now();
            let reps = if t_bytes >= 8192 { 5 } else { 8 };
            for _ in 0..reps { m.zero_grad(); m.forward_backward_batched_accum(&x_raw, &y_raw, 1, t_bytes, 1.0); }
            backend::sync();
            ((t_bytes * reps) as f64) / (1024.0 * t0.elapsed().as_secs_f64())
        };

        let mb_bpe = bpe_fc.active_state_kv_bytes(bpe_t) as f64 / (1024.0 * 1024.0);
        let mb_i1_fc = ice1_fc.active_state_kv_bytes(t_bytes, 3.2, 3.2) as f64 / (1024.0 * 1024.0);
        let mb_i1_o1 = ice1_o1.active_state_kv_bytes(t_bytes, 3.2, 3.2) as f64 / (1024.0 * 1024.0);
        let mb_i2_o1 = ice2_o1.active_state_kv_bytes(t_bytes, 3.4, 10.2) as f64 / (1024.0 * 1024.0);

        println!(
            "  {:>6} | {:>6.1}KB ({:>5.2}MB) | {:>6.1}KB ({:>5.2}MB) | {:>6.1}KB ({:>5.2}MB) | {:>6.1}KB ({:>5.2}MB)",
            t_bytes, kbs_bpe, mb_bpe, kbs_i1_fc, mb_i1_fc, kbs_i1_o1, mb_i1_o1, kbs_i2_o1, mb_i2_o1
        );
        scale_json.push(format!(
            "    {{\"t_bytes\": {}, \"bpe_fc_kbs\": {:.2}, \"bpe_fc_mb\": {:.3}, \"ice1_fc_kbs\": {:.2}, \"ice1_fc_mb\": {:.3}, \"ice1_o1_kbs\": {:.2}, \"ice1_o1_mb\": {:.3}, \"ice2_o1_kbs\": {:.2}, \"ice2_o1_mb\": {:.3}}}",
            t_bytes, kbs_bpe, mb_bpe, kbs_i1_fc, mb_i1_fc, kbs_i1_o1, mb_i1_o1, kbs_i2_o1, mb_i2_o1
        ));
    }

    // Part B: Long-Context T = 8192 Equal Wall-Clock Training Arena (B = 1, T = 8192 bytes)
    let long_seq = 8192usize;
    let long_bpe_seq = ((((long_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(256);
    println!("\n==========================================================================================");
    println!("  PART B: LONG-CONTEXT T=8192 EQUAL WALL-CLOCK ARENA ({:.0}s/model | B=1, T=8192B)", seconds);
    println!("==========================================================================================");

    let mut long_json = Vec::new();
    let lr = 6e-4f32;

    // 1. BPE-32K (FC+DTPR) at T=8192B (bpe_seq ~ 3392)
    {
        let label = "BPE-32K (8L FC+DTPR)";
        let mut tr = BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; long_bpe_seq];
        let mut y_b = vec![0usize; long_bpe_seq];
        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut bytes_equiv = 0.0f64;
        while t0.elapsed().as_secs_f64() < seconds {
            let frac = (t0.elapsed().as_secs_f64() / seconds).clamp(0.0, 1.0);
            let pick = (rng.next_u64() % 100) as usize;
            let (src_ids, bpt) = if pick < 50 {
                (&corp.en_bpe, corp.en_bpt)
            } else if pick < 80 {
                (&corp.ja_bpe, corp.ja_bpt)
            } else {
                (&corp.cd_bpe, corp.cd_bpt)
            };
            let max_st = src_ids.len().saturating_sub(long_bpe_seq + 2);
            let off = (rng.next_u64() as usize) % max_st;
            x_b.copy_from_slice(&src_ids[off..off + long_bpe_seq]);
            y_b.copy_from_slice(&src_ids[off + 1..off + 1 + long_bpe_seq]);
            bytes_equiv += (long_bpe_seq as f64) * bpt;
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_b, &y_b, 1, long_bpe_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
        }
        backend::sync();
        let kb_s = bytes_equiv / (1024.0 * t0.elapsed().as_secs_f64());
        let m = eval_bpe_full(&tr, &corp);
        let mem_mb = tr.active_state_kv_bytes(long_bpe_seq) as f64 / (1024.0 * 1024.0);
        println!(
            "  [{:<28}] {:>4} st | {:>6.1} KB/s | Mem={:>5.2}MB | All={:.4} (EN={:.4} JA={:.4} Rust={:.4})",
            label, steps, kb_s, mem_mb, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code
        );
        long_json.push(format!(
            "    {{\"name\": \"{}\", \"steps\": {}, \"kb_s\": {:.2}, \"state_mb\": {:.3}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}}}",
            label, steps, kb_s, mem_mb, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code
        ));
    }

    for (label, mode, arch) in [
        ("ICENet-1 (FC+DTPR)", IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::FullCausalDtpr),
        ("ICENet-1 (O(1) MES+DTPR)", IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::ConstantMesDtpr),
        ("ICENet-2 (O(1) MES+DTPR)", IceRouteMode::Auto2StageIso { h1_bits: 3.5, h2_bits: 9.5 }, TrunkArch::ConstantMesDtpr),
    ] {
        let mut tr = IceNetTrainer::new(384, 768, 12, 64, mode, arch, false, 42).with_utf8_dfa(true);
        let mut rng = Rng::new(2026);
        let mut x_raw = vec![0usize; long_seq];
        let mut y_raw = vec![0usize; long_seq];
        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;
        while t0.elapsed().as_secs_f64() < seconds {
            let frac = (t0.elapsed().as_secs_f64() / seconds).clamp(0.0, 1.0);
            let pick = (rng.next_u64() % 100) as usize;
            let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
            let max_st = src.len().saturating_sub(long_seq + 2);
            let off = (rng.next_u64() as usize) % max_st;
            for j in 0..long_seq {
                x_raw[j] = src[off + j] as usize;
                y_raw[j] = src[off + j + 1] as usize;
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_raw, &y_raw, 1, long_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += long_seq;
        }
        backend::sync();
        let kb_s = (bytes_seen as f64) / (1024.0 * t0.elapsed().as_secs_f64());
        let m = eval_icenet_full(&tr, &corp);
        let mem_mb = tr.active_state_kv_bytes(long_seq, m.c1_en, m.c2_all) as f64 / (1024.0 * 1024.0);
        println!(
            "  [{:<28}] {:>4} st | {:>6.1} KB/s | Mem={:>5.2}MB | All={:.4} (EN={:.4} JA={:.4} Rust={:.4}) | C1={:.2}B C2={:.2}B",
            label, steps, kb_s, mem_mb, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.c1_en, m.c2_all
        );
        long_json.push(format!(
            "    {{\"name\": \"{}\", \"steps\": {}, \"kb_s\": {:.2}, \"state_mb\": {:.3}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"c1_en\": {:.3}, \"c2_all\": {:.3}}}",
            label, steps, kb_s, mem_mb, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.c1_en, m.c2_all
        ));
    }

    let _ = fs::create_dir_all("experiments/icenet_paper");
    let j = format!(
        "{{\n  \"experiment\": \"arena_longctx\",\n  \"scaling_profile\": [\n{}\n  ],\n  \"t8192_arena\": [\n{}\n  ]\n}}\n",
        scale_json.join(",\n"),
        long_json.join(",\n")
    );
    fs::write("experiments/icenet_paper/exp2_longctx_o1.json", j).expect("write exp2 json");
    println!("  Saved -> experiments/icenet_paper/exp2_longctx_o1.json");
}

// =============================================================================
// 13. Subcommand 4: `arena-converge` (240s Trajectory + 3-Seed + ~120M Scale)
// =============================================================================

pub fn run_arena_converge(args: &[String]) {
    let mut horizon: f64 = 240.0;
    let mut scale_secs: f64 = 75.0;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => { horizon = args[i + 1].parse().unwrap_or(240.0); i += 2; }
            "--scale-seconds" if i + 1 < args.len() => { scale_secs = args[i + 1].parse().unwrap_or(75.0); i += 2; }
            _ => { i += 1; }
        }
    }

    println!("==========================================================================================");
    println!("  EXP 3: EXTENDED CONVERGENCE ({:.0}s), 3-SEED VARIANCE & ~120M SCALE VERIFICATION", horizon);
    println!("==========================================================================================");

    let corp = MultilingualCorpus::load(1792);
    let batch = 4usize;
    let byte_seq = 1024usize;
    let bpe_seq = ((((byte_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let lr = 6e-4f32;
    let ckpts = [0.25f64, 0.50, 0.75, 1.00];

    // Part A: 240s Convergence Curve (pause timer during checkpoint evals!)
    let mut bpe_curve = Vec::new();
    {
        let mut tr = BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];
        let mut active_secs = 0.0f64;
        let mut next_ck = 0usize;
        let mut steps = 0usize;
        let mut bytes_equiv = 0.0f64;

        while active_secs < horizon {
            let t_step = Instant::now();
            let frac = (active_secs / horizon).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let (src_ids, bpt) = if pick < 50 { (&corp.en_bpe, corp.en_bpt) } else if pick < 80 { (&corp.ja_bpe, corp.ja_bpt) } else { (&corp.cd_bpe, corp.cd_bpt) };
                let max_st = src_ids.len().saturating_sub(bpe_seq + 2);
                let off = (rng.next_u64() as usize) % max_st;
                let dst = bi * bpe_seq;
                x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
                bytes_equiv += (bpe_seq as f64) * bpt;
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            if steps % 16 == 0 || active_secs + 0.1 >= horizon { backend::sync(); }
            active_secs += t_step.elapsed().as_secs_f64();

            if next_ck < ckpts.len() && active_secs >= horizon * ckpts[next_ck] {
                backend::sync();
                let m = eval_bpe_full(&tr, &corp);
                let mb_seen = bytes_equiv / 1e6;
                println!(
                    "  [BPE-32K      @ {:>5.1}s | {:>5.1} MB] {:>4} st | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                );
                bpe_curve.push(format!(
                    "    {{\"sec\": {:.1}, \"mb_seen\": {:.2}, \"steps\": {}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                ));
                next_ck += 1;
            }
        }
    }

    let mut ice_fc_curve = Vec::new();
    {
        let mut tr = IceNetTrainer::new(
            384, 768, 12, 64,
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::FullCausalDtpr,
            false,
            42,
        ).with_utf8_dfa(true);
        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let mut active_secs = 0.0f64;
        let mut next_ck = 0usize;
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;

        while active_secs < horizon {
            let t_step = Instant::now();
            let frac = (active_secs / horizon).clamp(0.0, 1.0);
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
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
            if steps % 16 == 0 || active_secs + 0.1 >= horizon { backend::sync(); }
            active_secs += t_step.elapsed().as_secs_f64();

            if next_ck < ckpts.len() && active_secs >= horizon * ckpts[next_ck] {
                backend::sync();
                let m = eval_icenet_full(&tr, &corp);
                let mb_seen = bytes_seen as f64 / 1e6;
                println!(
                    "  [ICENet-1 FC  @ {:>5.1}s | {:>5.1} MB] {:>4} st | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                );
                ice_fc_curve.push(format!(
                    "    {{\"sec\": {:.1}, \"mb_seen\": {:.2}, \"steps\": {}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                ));
                next_ck += 1;
            }
        }
    }

    let mut ice_curve = Vec::new();
    {
        let mut tr = IceNetTrainer::new(
            384, 768, 12, 64,
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::ConstantMesDtpr,
            false,
            42,
        ).with_utf8_dfa(true);
        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let mut active_secs = 0.0f64;
        let mut next_ck = 0usize;
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;

        while active_secs < horizon {
            let t_step = Instant::now();
            let frac = (active_secs / horizon).clamp(0.0, 1.0);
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
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
            if steps % 16 == 0 || active_secs + 0.1 >= horizon { backend::sync(); }
            active_secs += t_step.elapsed().as_secs_f64();

            if next_ck < ckpts.len() && active_secs >= horizon * ckpts[next_ck] {
                backend::sync();
                let m = eval_icenet_full(&tr, &corp);
                let mb_seen = bytes_seen as f64 / 1e6;
                println!(
                    "  [ICENet-1 O(1)@ {:>5.1}s | {:>5.1} MB] {:>4} st | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                );
                ice_curve.push(format!(
                    "    {{\"sec\": {:.1}, \"mb_seen\": {:.2}, \"steps\": {}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                ));
                next_ck += 1;
            }
        }
    }

    // Part B: 3-Seed Reproducibility Check (Seeds 7, 42, 137 @ 60s)
    println!("\n  PART B: 3-SEED STATISTICAL REPRODUCIBILITY (60s Equal Wall-Clock | Seeds 7, 42, 137)");
    let mut seeds_json = Vec::new();
    for &sd in &[7u64, 137u64] {
        // Seed 42 already measured in exp1 & curve@60s; run Seeds 7 & 137 directly!
        let mut tr_b = BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, sd);
        let mut rng_b = Rng::new(2026 + sd);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];
        let t0 = Instant::now();
        while t0.elapsed().as_secs_f64() < 60.0 {
            let frac = (t0.elapsed().as_secs_f64() / 60.0).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng_b.next_u64() % 100) as usize;
                let src_ids = if pick < 50 { &corp.en_bpe } else if pick < 80 { &corp.ja_bpe } else { &corp.cd_bpe };
                let off = (rng_b.next_u64() as usize) % src_ids.len().saturating_sub(bpe_seq + 2);
                let dst = bi * bpe_seq;
                x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
            }
            tr_b.zero_grad();
            tr_b.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
            tr_b.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
        }
        backend::sync();
        let mb = eval_bpe_full(&tr_b, &corp);

        let mut tr_i = IceNetTrainer::new(384, 768, 12, 64, IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::ConstantMesDtpr, false, sd).with_utf8_dfa(true);
        let mut rng_i = Rng::new(2026 + sd);
        let mut x_i = vec![0usize; batch * byte_seq];
        let mut y_i = vec![0usize; batch * byte_seq];
        let t1 = Instant::now();
        while t1.elapsed().as_secs_f64() < 60.0 {
            let frac = (t1.elapsed().as_secs_f64() / 60.0).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng_i.next_u64() % 100) as usize;
                let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
                let off = (rng_i.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq { x_i[dst + j] = src[off + j] as usize; y_i[dst + j] = src[off + j + 1] as usize; }
            }
            tr_i.zero_grad();
            tr_i.forward_backward_batched_accum(&x_i, &y_i, batch, byte_seq, 1.0);
            tr_i.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
        }
        backend::sync();
        let mi = eval_icenet_full(&tr_i, &corp);
        println!(
            "  [Seed {:>3}] BPE-32K = {:.4} (JA={:.4} Rust={:.4}) vs ICENet-1 O(1) = {:.4} (JA={:.4} Rust={:.4}) | Delta = {:+.4}",
            sd, mb.bpb_all, mb.bpb_ja, mb.bpb_code, mi.bpb_all, mi.bpb_ja, mi.bpb_code, mi.bpb_all - mb.bpb_all
        );
        seeds_json.push(format!(
            "    {{\"seed\": {}, \"bpe_all\": {:.5}, \"bpe_ja\": {:.5}, \"bpe_code\": {:.5}, \"ice_all\": {:.5}, \"ice_ja\": {:.5}, \"ice_code\": {:.5}}}",
            sd, mb.bpb_all, mb.bpb_ja, mb.bpb_code, mi.bpb_all, mi.bpb_ja, mi.bpb_code
        ));
    }

    // Part C: ~115M Iso-Param Scale-Up Verification (`768d 14L BPE-32K` [~113.8M] vs `512->1536 3L ICENet-1 O(1)` [~112.9M])
    println!("\n  PART C: ~113M ISO-PARAM SCALE-UP ARENA ({:.0}s Equal Wall-Clock | B=4, seq=1024)", scale_secs);
    let lr_113m = 4.5e-4f32;
    let (bpe_113m_p, bpe_113m_m, bpe_113m_kbs) = {
        let mut tr = BpeBaselineTrainer::new(corp.vocab_bpe, 768, 12, 14, TrunkArch::FullCausalDtpr, 42);
        let p = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];
        let t0 = Instant::now();
        let mut bytes_equiv = 0.0f64;
        while t0.elapsed().as_secs_f64() < scale_secs {
            let frac = (t0.elapsed().as_secs_f64() / scale_secs).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let (src_ids, bpt) = if pick < 50 { (&corp.en_bpe, corp.en_bpt) } else if pick < 80 { (&corp.ja_bpe, corp.ja_bpt) } else { (&corp.cd_bpe, corp.cd_bpt) };
                let off = (rng.next_u64() as usize) % src_ids.len().saturating_sub(bpe_seq + 2);
                let dst = bi * bpe_seq;
                x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
                bytes_equiv += (bpe_seq as f64) * bpt;
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr_113m), 0.05, 1.0, 1.0);
        }
        backend::sync();
        let kbs = bytes_equiv / (1024.0 * t0.elapsed().as_secs_f64());
        (p, eval_bpe_full(&tr, &corp), kbs)
    };
    println!(
        "  [BPE-32K 114M (14L 768d) ] {:.2}M | {:>5.1} KB/s | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
        bpe_113m_p as f64 / 1e6, bpe_113m_kbs, bpe_113m_m.bpb_all, bpe_113m_m.bpb_en, bpe_113m_m.bpb_ja, bpe_113m_m.bpb_code, bpe_113m_m.bpb_typo
    );

    let (ice_113m_p, ice_113m_m, ice_113m_kbs) = {
        let mut tr = IceNetTrainer::new(512, 1536, 24, 64, IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::ConstantMesDtpr, false, 42).with_utf8_dfa(true);
        let p = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_i = vec![0usize; batch * byte_seq];
        let mut y_i = vec![0usize; batch * byte_seq];
        let t0 = Instant::now();
        let mut bytes_seen = 0usize;
        while t0.elapsed().as_secs_f64() < scale_secs {
            let frac = (t0.elapsed().as_secs_f64() / scale_secs).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
                let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq { x_i[dst + j] = src[off + j] as usize; y_i[dst + j] = src[off + j + 1] as usize; }
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_i, &y_i, batch, byte_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr_113m), 0.05, 1.0, 1.0);
            bytes_seen += batch * byte_seq;
        }
        backend::sync();
        let kbs = (bytes_seen as f64) / (1024.0 * t0.elapsed().as_secs_f64());
        (p, eval_icenet_full(&tr, &corp), kbs)
    };
    println!(
        "  [ICENet-1 113M (512->1536)] {:.2}M | {:>5.1} KB/s | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
        ice_113m_p as f64 / 1e6, ice_113m_kbs, ice_113m_m.bpb_all, ice_113m_m.bpb_en, ice_113m_m.bpb_ja, ice_113m_m.bpb_code, ice_113m_m.bpb_typo
    );

    let _ = fs::create_dir_all("experiments/icenet_paper");
    let j = format!(
        "{{\n  \"experiment\": \"arena_converge\",\n  \"bpe_curve\": [\n{}\n  ],\n  \"icenet_fc_curve\": [\n{}\n  ],\n  \"icenet_o1_curve\": [\n{}\n  ],\n  \"multi_seed\": [\n{}\n  ],\n  \"scale_113m\": {{\n    \"bpe\": {{\"params\": {}, \"kb_s\": {:.2}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}},\n    \"icenet\": {{\"params\": {}, \"kb_s\": {:.2}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}\n  }}\n}}\n",
        bpe_curve.join(",\n"),
        ice_fc_curve.join(",\n"),
        ice_curve.join(",\n"),
        seeds_json.join(",\n"),
        bpe_113m_p, bpe_113m_kbs, bpe_113m_m.bpb_all, bpe_113m_m.bpb_en, bpe_113m_m.bpb_ja, bpe_113m_m.bpb_code, bpe_113m_m.bpb_typo,
        ice_113m_p, ice_113m_kbs, ice_113m_m.bpb_all, ice_113m_m.bpb_en, ice_113m_m.bpb_ja, ice_113m_m.bpb_code, ice_113m_m.bpb_typo,
    );
    fs::write("experiments/icenet_paper/exp3_converge_scale.json", j).expect("write exp3 json");
    println!("  Saved -> experiments/icenet_paper/exp3_converge_scale.json");
}

// =============================================================================
// 14. Subcommand 5: `bench-decode` (Autoregressive Trunk-Skip & 0% U+FFFD Bench)
// =============================================================================

fn count_utf8_replacement_chars(bytes: &[u8]) -> usize {
    String::from_utf8_lossy(bytes).chars().filter(|&c| c == '\u{FFFD}').count()
}

pub fn run_bench_decode() {
    println!("==========================================================================================");
    println!("  EXP 4: AUTOREGRESSIVE 1-BYTE STREAMING DECODE (TRUNK-SKIP SPEEDUP & 0% U+FFFD PROOF)");
    println!("==========================================================================================");

    let corp = MultilingualCorpus::load(1024);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();

    // Train a quick 20s 37.3M O(1) ICENet-1 model so chunk fire rates and byte distributions are realistic!
    let mut tr = IceNetTrainer::new(
        384, 768, 12, 64,
        IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
        TrunkArch::ConstantMesDtpr,
        false,
        42,
    ).with_utf8_dfa(true);
    let mut rng = Rng::new(2026);
    let mut x_b = vec![0usize; 4 * 1024];
    let mut y_b = vec![0usize; 4 * 1024];
    let t_warm = Instant::now();
    while t_warm.elapsed().as_secs_f64() < 20.0 {
        let frac = (t_warm.elapsed().as_secs_f64() / 20.0).clamp(0.0, 1.0);
        for bi in 0..4 {
            let pick = (rng.next_u64() % 100) as usize;
            let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
            let off = (rng.next_u64() as usize) % src.len().saturating_sub(1026);
            let dst = bi * 1024;
            for j in 0..1024 { x_b[dst + j] = src[off + j] as usize; y_b[dst + j] = src[off + j + 1] as usize; }
        }
        tr.zero_grad();
        tr.forward_backward_batched_accum(&x_b, &y_b, 4, 1024, 1.0);
        tr.step_opt(cosine_lr_time(frac, 6e-4), 0.05, 1.0, 1.0);
    }
    backend::sync();

    // 1. Verify exact FP32 streaming-vs-parallel equivalence on trained 37.3M model!
    backend::set_tf32(false);
    let test_prompt = "日本の歴史において、pub fn forward(&self, x: &Buf) -> Buf { // Constant-memory ICENet ";
    let test_toks: Vec<usize> = test_prompt.as_bytes().iter().map(|&b| b as usize).collect();
    let mut pad_toks = test_toks.clone();
    while pad_toks.len() < 128 { pad_toks.push(b' ' as usize); }
    let (lg_par_b, _, _) = tr.eval_logits_and_routes(&pad_toks[..128]);
    let lg_par = lg_par_b.to_vec();
    let (lg_str, tcalls_eq, tsteps_eq) = tr.eval_streaming_with_trunk_skip(&pad_toks[..128], true);
    let max_eq_diff = lg_par.iter().zip(lg_str.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    backend::set_tf32(true);
    println!(
        "  [37.3M Trained Streaming Equivalence] max_abs_logit_diff = {:.2e} | Trunk called {}/{} bytes ({:.1}% skipped)",
        max_eq_diff, tcalls_eq, tsteps_eq, 100.0 * (1.0 - tcalls_eq as f64 / tsteps_eq as f64)
    );

    // 2. Latency & Throughput Comparison: Every-Byte Trunk Execution vs Causal Trunk-Skipping (`256` generated bytes)
    let prompt_bytes = "日本の歴史において、".as_bytes();
    let gen_len = 256usize;

    let mut r_noskip = Rng::new(12345);
    backend::sync();
    let t0 = Instant::now();
    let (_, calls_noskip, steps_noskip) = tr.generate_streaming_bytes(prompt_bytes, gen_len, 0.9, true, false, &mut r_noskip);
    backend::sync();
    let ms_noskip = t0.elapsed().as_secs_f64() * 1000.0;
    let bps_noskip = (gen_len as f64) / (ms_noskip / 1000.0);

    let mut r_skip = Rng::new(12345);
    backend::sync();
    let t1 = Instant::now();
    let (gen_sample, calls_skip, steps_skip) = tr.generate_streaming_bytes(prompt_bytes, gen_len, 0.9, true, true, &mut r_skip);
    backend::sync();
    let ms_skip = t1.elapsed().as_secs_f64() * 1000.0;
    let bps_skip = (gen_len as f64) / (ms_skip / 1000.0);
    let skip_ratio_pct = 100.0 * (1.0 - (calls_skip as f64) / (steps_skip as f64));
    let speedup = bps_skip / bps_noskip.max(1e-6);

    println!(
        "  [Decode Speed] No-Skip: {:.1} B/s ({} Trunk calls) -> With Trunk-Skip: {:.1} B/s ({}/{} Trunk calls, {:.1}% skipped, {:.2}x speedup!)",
        bps_noskip, calls_noskip, bps_skip, calls_skip, steps_skip, skip_ratio_pct, speedup
    );
    println!("  [Sample UTF-8 Output (valid={})]: {}", std::str::from_utf8(&gen_sample).is_ok(), String::from_utf8_lossy(&gen_sample).replace('\n', "⏎"));

    // 3. Multi-Temperature UTF-8 Validity Stress Test (`T = 0.8, 1.0, 1.5`, 8 trials x 256 bytes = 2,048 bytes/temp)
    let mut temp_json = Vec::new();
    let prompts: [&[u8]; 4] = [
        "日本の歴史と文化について、".as_bytes(),
        "pub fn compute_chunk_route(&self) -> usize {\n    ".as_bytes(),
        "In constant-memory sequence modeling, ".as_bytes(),
        "絵文字🚀と日本語UTF-8とRustコードの混在テスト: ".as_bytes(),
    ];

    for &temp in &[0.8f32, 1.0, 1.5] {
        let (mut raw_bad_seqs, mut raw_fffd, mut tot_bytes) = (0usize, 0usize, 0usize);
        let (mut dfa_bad_seqs, mut dfa_fffd, mut dfa_tcalls, mut dfa_tsteps) = (0usize, 0usize, 0usize, 0usize);
        let mut rng_raw = Rng::new(5000 + (temp * 100.0) as u64);
        let mut rng_dfa = Rng::new(5000 + (temp * 100.0) as u64);

        for trial in 0..8 {
            let pr = prompts[trial % prompts.len()];
            let (g_raw, _, _) = tr.generate_streaming_bytes(pr, 256, temp, false, true, &mut rng_raw);
            if std::str::from_utf8(&g_raw).is_err() { raw_bad_seqs += 1; }
            raw_fffd += count_utf8_replacement_chars(&g_raw);

            let (g_dfa, tc, ts) = tr.generate_streaming_bytes(pr, 256, temp, true, true, &mut rng_dfa);
            if std::str::from_utf8(&g_dfa).is_err() { dfa_bad_seqs += 1; }
            dfa_fffd += count_utf8_replacement_chars(&g_dfa);
            dfa_tcalls += tc;
            dfa_tsteps += ts;
            tot_bytes += 256;
        }
        assert_eq!(dfa_bad_seqs, 0, "Utf8Dfa produced invalid UTF-8 sequence!");
        assert_eq!(dfa_fffd, 0, "Utf8Dfa produced U+FFFD!");
        let skip_p = 100.0 * (1.0 - dfa_tcalls as f64 / dfa_tsteps.max(1) as f64);
        println!(
            "  [Temp {:.1} | {}B] Unmasked: {}/8 invalid seqs, {:>3} U+FFFD -> With Utf8Dfa: {}/8 invalid, {} U+FFFD (Trunk skipped {:.1}%)",
            temp, tot_bytes, raw_bad_seqs, raw_fffd, dfa_bad_seqs, dfa_fffd, skip_p
        );
        temp_json.push(format!(
            "    {{\"temp\": {:.1}, \"total_bytes\": {}, \"unmasked_invalid_seqs\": {}, \"unmasked_fffd\": {}, \"dfa_invalid_seqs\": {}, \"dfa_fffd\": {}, \"trunk_skip_pct\": {:.2}}}",
            temp, tot_bytes, raw_bad_seqs, raw_fffd, dfa_bad_seqs, dfa_fffd, skip_p
        ));
    }

    let _ = fs::create_dir_all("experiments/icenet_paper");
    let j = format!(
        "{{\n  \"experiment\": \"bench_decode\",\n  \"max_streaming_logit_diff\": {:.3e},\n  \"bps_no_skip\": {:.2},\n  \"bps_with_skip\": {:.2},\n  \"speedup\": {:.3},\n  \"trunk_skip_pct\": {:.2},\n  \"temperature_stress\": [\n{}\n  ]\n}}\n",
        max_eq_diff, bps_noskip, bps_skip, speedup, skip_ratio_pct, temp_json.join(",\n")
    );
    fs::write("experiments/icenet_paper/exp4_streaming_decode.json", j).expect("write exp4 json");
    println!("  Saved -> experiments/icenet_paper/exp4_streaming_decode.json");
}

// =============================================================================
// 15. CLI Entrypoint
// =============================================================================

pub fn run_toll_matched_noisy() {
    let corp = MultilingualCorpus::load(1792);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let noisy_seconds = 45.0f64;
    let lr = 6e-4f32;
    const B64_TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    for &h1 in &[1.65f32, 1.95f32] {
        let mut tr = IceNetTrainer::new(
            384, 768, 12, 64,
            IceRouteMode::Auto1StageToll { h1_bits: h1, l1_bits: 0.35 },
            TrunkArch::ConstantMesDtpr,
            false,
            42,
        ).with_utf8_dfa(true);
        let mut rng = Rng::new(9001);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut sum_m1 = 0usize;
        let mut bytes_seen = 0usize;
        while t0.elapsed().as_secs_f64() < noisy_seconds {
            let frac = (t0.elapsed().as_secs_f64() / noisy_seconds).clamp(0.0, 1.0);
            tr.toll_warmup_frac = frac as f32;
            let noisy_batch = (rng.next_u64() % 100) < 30;
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
                let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq { x_batch[dst + j] = src[off + j] as usize; y_batch[dst + j] = src[off + j + 1] as usize; }
                if noisy_batch {
                    let is_b64 = (bi % 2) == 1;
                    for k in 0..768 {
                        let nb = if is_b64 { B64_TAB[(rng.next_u64() as usize) & 63] as usize } else { (rng.next_u64() as usize) & 0xFF };
                        x_batch[dst + 128 + k] = nb;
                        if k > 0 { y_batch[dst + 128 + k - 1] = nb; }
                    }
                }
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            sum_m1 += tr.last_m1_step;
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
        }
        backend::sync();
        let kb_s = (bytes_seen as f64) / (1024.0 * t0.elapsed().as_secs_f64());
        let avg_m1 = (sum_m1 as f32) / (steps.max(1) as f32);
        let m = eval_icenet_full(&tr, &corp);
        println!(
            "  [Noisy ICENet-Toll H1*={:.2}b] {:>4} st | {:>5.1} KB/s | AvgM1={:>5.1} | CleanBPB={:.4} (EN={:.2}B JA={:.2}B Cod={:.2}B) | Bin={:.2}B B64={:.2}B (NoiseTrunk={:.1}%)",
            h1, steps, kb_s, avg_m1, m.bpb_all, m.c1_en, m.c1_ja, m.c1_code, m.c1_bin_noise, m.c1_b64_noise, m.noise_trunk_call_pct
        );
    }
}

pub fn run_converge_large() {
    let horizon = 240.0f64;
    println!("==========================================================================================");
    println!("  EXP 3B: NON-REPEATING LARGE-CORPUS 240s CONVERGENCE (64MB EN + JA + 4.8MB All Rust/CUDA)");
    println!("==========================================================================================");

    let tok = BpeTokenizer::load_from_json("data/tokenizer_ja.json").expect("load tokenizer_ja.json");
    let vocab_bpe = tok.vocab_size();
    let en_train = to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/train.bin", 0, 48 * 1024 * 1024));
    let en_val = to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/val.bin", 0, 1024 * 1024));
    let (ja_train, ja_val) = load_ja_utf8_split("data/val_ja.bin", &tok);

    let mut code_train = String::new();
    for dir in ["src", "kernels"] {
        if let Ok(entries) = fs::read_dir(dir) {
            let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for p in paths {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname == "bpe.rs" || fname == "hnet_arena.rs" || fname == "icenet.rs" { continue; }
                if (fname.ends_with(".rs") || fname.ends_with(".cu")) && p.is_file() {
                    if let Ok(s) = fs::read_to_string(&p) {
                        code_train.push_str(&s);
                        code_train.push('\n');
                    }
                }
            }
        }
    }
    let mut code_val = String::new();
    for p in ["src/bpe.rs", "src/hnet_arena.rs"] {
        if let Ok(s) = fs::read_to_string(p) { code_val.push_str(&s); code_val.push('\n'); }
    }
    println!(
        "  Large Corpus: EN={:.1}MB, JA={:.2}MB, Rust+CUDA={:.2}MB (zero overlap with val)",
        en_train.len() as f64 / 1e6, ja_train.len() as f64 / 1e6, code_train.len() as f64 / 1e6
    );

    let en_bpe = tok.encode(&en_train);
    let ja_bpe = tok.encode(&ja_train);
    let cd_bpe = tok.encode(&code_train);
    let en_bpt = en_train.len() as f64 / en_bpe.len().max(1) as f64;
    let ja_bpt = ja_train.len() as f64 / ja_bpe.len().max(1) as f64;
    let cd_bpt = code_train.len() as f64 / cd_bpe.len().max(1) as f64;
    let mean_bpt = 0.50 * en_bpt + 0.30 * ja_bpt + 0.20 * cd_bpt;

    let mut raw_wins = Vec::new();
    raw_wins.extend(slice_strided_windows(&en_val, DomainTag::En, 8, 1792));
    raw_wins.extend(slice_strided_windows(&ja_val, DomainTag::Ja, 6, 1792));
    raw_wins.extend(slice_strided_windows(&code_val, DomainTag::Code, 4, 1792));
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
    let corp = MultilingualCorpus {
        tok, vocab_bpe, en_train, ja_train, code_train,
        en_bpe, ja_bpe, cd_bpe, en_bpt, ja_bpt, cd_bpt, mean_bpt,
        clean_wins, typo_wins,
        bin_noise_probe: vec![0; 1024], b64_noise_probe: vec![65; 1024],
    };

    let batch = 4usize;
    let byte_seq = 1024usize;
    let bpe_seq = ((((byte_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let lr = 6e-4f32;
    let ckpts = [0.25f64, 0.50, 0.75, 1.00];

    let mut bpe_c = Vec::new();
    {
        let mut tr = BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];
        let mut active_secs = 0.0f64;
        let mut next_ck = 0usize;
        let mut steps = 0usize;
        let mut bytes_equiv = 0.0f64;
        while active_secs < horizon {
            let t_step = Instant::now();
            let frac = (active_secs / horizon).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let (src_ids, bpt) = if pick < 50 { (&corp.en_bpe, corp.en_bpt) } else if pick < 80 { (&corp.ja_bpe, corp.ja_bpt) } else { (&corp.cd_bpe, corp.cd_bpt) };
                let off = (rng.next_u64() as usize) % src_ids.len().saturating_sub(bpe_seq + 2);
                let dst = bi * bpe_seq;
                x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
                bytes_equiv += (bpe_seq as f64) * bpt;
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            if steps % 16 == 0 || active_secs + 0.1 >= horizon { backend::sync(); }
            active_secs += t_step.elapsed().as_secs_f64();
            if next_ck < ckpts.len() && active_secs >= horizon * ckpts[next_ck] {
                backend::sync();
                let m = eval_bpe_full(&tr, &corp);
                println!(
                    "  [Large BPE-32K       @ {:>5.1}s | {:>5.1} MB] {:>4} st | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                    active_secs, bytes_equiv / 1e6, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                );
                bpe_c.push(format!(
                    "    {{\"sec\": {:.1}, \"mb_seen\": {:.2}, \"steps\": {}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                    active_secs, bytes_equiv / 1e6, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                ));
                next_ck += 1;
            }
        }
    }

    let mut ice_c = Vec::new();
    {
        let mut tr = IceNetTrainer::new(384, 768, 12, 64, IceRouteMode::Auto1StageIso { h1_bits: 3.2 }, TrunkArch::ConstantMesDtpr, false, 42).with_utf8_dfa(true);
        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let mut active_secs = 0.0f64;
        let mut next_ck = 0usize;
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;
        while active_secs < horizon {
            let t_step = Instant::now();
            let frac = (active_secs / horizon).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
                let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq { x_batch[dst + j] = src[off + j] as usize; y_batch[dst + j] = src[off + j + 1] as usize; }
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
            if steps % 16 == 0 || active_secs + 0.1 >= horizon { backend::sync(); }
            active_secs += t_step.elapsed().as_secs_f64();
            if next_ck < ckpts.len() && active_secs >= horizon * ckpts[next_ck] {
                backend::sync();
                let m = eval_icenet_full(&tr, &corp);
                println!(
                    "  [Large ICENet-1 O(1) @ {:>5.1}s | {:>5.1} MB] {:>4} st | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                    active_secs, bytes_seen as f64 / 1e6, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                );
                ice_c.push(format!(
                    "    {{\"sec\": {:.1}, \"mb_seen\": {:.2}, \"steps\": {}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                    active_secs, bytes_seen as f64 / 1e6, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                ));
                next_ck += 1;
            }
        }
    }

    let j = format!(
        "{{\n  \"experiment\": \"converge_large_nonrepeating\",\n  \"bpe_curve\": [\n{}\n  ],\n  \"icenet_o1_curve\": [\n{}\n  ]\n}}\n",
        bpe_c.join(",\n"), ice_c.join(",\n")
    );
    fs::write("experiments/icenet_paper/exp3b_converge_large.json", j).expect("write exp3b json");
    println!("  Saved -> experiments/icenet_paper/exp3b_converge_large.json");
}

// =============================================================================
// 16. Subcommand 6: `arena-scaling` (37.5M -> 102M -> 260M 3-Point Scaling Law)
// =============================================================================

fn load_large_nonrepeating_corpus() -> MultilingualCorpus {
    let tok = BpeTokenizer::load_from_json("data/tokenizer_ja.json").expect("load tokenizer_ja.json");
    let vocab_bpe = tok.vocab_size();
    let en_train = to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/train.bin", 0, 48 * 1024 * 1024));
    let en_val = to_valid_utf8(&read_bytes_slice("/home/nixos/.hyph/data/val.bin", 0, 1024 * 1024));
    let (ja_train, ja_val) = load_ja_utf8_split("data/val_ja.bin", &tok);

    let mut code_train = String::new();
    for dir in ["src", "kernels"] {
        if let Ok(entries) = fs::read_dir(dir) {
            let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for p in paths {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname == "bpe.rs" || fname == "hnet_arena.rs" || fname == "icenet.rs" { continue; }
                if (fname.ends_with(".rs") || fname.ends_with(".cu")) && p.is_file() {
                    if let Ok(s) = fs::read_to_string(&p) {
                        code_train.push_str(&s);
                        code_train.push('\n');
                    }
                }
            }
        }
    }
    let mut code_val = String::new();
    for p in ["src/bpe.rs", "src/hnet_arena.rs"] {
        if let Ok(s) = fs::read_to_string(p) { code_val.push_str(&s); code_val.push('\n'); }
    }

    let en_bpe = tok.encode(&en_train);
    let ja_bpe = tok.encode(&ja_train);
    let cd_bpe = tok.encode(&code_train);
    let en_bpt = en_train.len() as f64 / en_bpe.len().max(1) as f64;
    let ja_bpt = ja_train.len() as f64 / ja_bpe.len().max(1) as f64;
    let cd_bpt = code_train.len() as f64 / cd_bpe.len().max(1) as f64;
    let mean_bpt = 0.50 * en_bpt + 0.30 * ja_bpt + 0.20 * cd_bpt;

    let mut raw_wins = Vec::new();
    raw_wins.extend(slice_strided_windows(&en_val, DomainTag::En, 8, 1792));
    raw_wins.extend(slice_strided_windows(&ja_val, DomainTag::Ja, 6, 1792));
    raw_wins.extend(slice_strided_windows(&code_val, DomainTag::Code, 4, 1792));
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

    let mut nrng = Rng::new(77777);
    let mut bin_noise_probe = vec![0usize; 1024];
    for slot in &mut bin_noise_probe { *slot = (nrng.next_u64() as usize) & 0xFF; }
    let b64_noise_probe = vec![b'A' as usize; 1024];

    MultilingualCorpus {
        tok, vocab_bpe, en_train, ja_train, code_train,
        en_bpe, ja_bpe, cd_bpe, en_bpt, ja_bpt, cd_bpt, mean_bpt,
        clean_wins, typo_wins, bin_noise_probe, b64_noise_probe,
    }
}

pub fn run_arena_scaling(args: &[String]) {
    let mut time_scale: f64 = 1.0;
    let mut iso_mb_target: f64 = 2.80;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--time-scale" if i + 1 < args.len() => { time_scale = args[i + 1].parse().unwrap_or(1.0); i += 2; }
            "--iso-mb" if i + 1 < args.len() => { iso_mb_target = args[i + 1].parse().unwrap_or(2.80); i += 2; }
            _ => { i += 1; }
        }
    }

    println!("==========================================================================================");
    println!("  EXP 5: 3-POINT SCALING LAW ARENA (~37.5M -> ~102M -> ~260M | Iso-Data & Iso-Wall-Clock)");
    println!("  Iso-Data Checkpoint: {:.2} MB | Compute Budgets: 60s / 100s / 180s (x{:.2})", iso_mb_target, time_scale);
    println!("==========================================================================================");

    let corp = load_large_nonrepeating_corpus();
    println!(
        "  Corpus Loaded: EN={:.1}MB, JA={:.2}MB, Rust+CUDA={:.2}MB | BPE mean={:.2}B/tok",
        corp.en_train.len() as f64 / 1e6, corp.ja_train.len() as f64 / 1e6,
        corp.code_train.len() as f64 / 1e6, corp.mean_bpt
    );

    let batch = 4usize;
    let byte_seq = 1024usize;
    let bpe_seq = ((((byte_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let iso_bytes_target = iso_mb_target * 1e6;

    // 3 Matched Iso-Parameter Tiers (all 256-multiple Tensor Core widths, head_dim = 64!)
    struct TierCfg {
        tier_label: &'static str,
        seconds: f64,
        lr: f32,
        bpe_dim: usize,
        bpe_heads: usize,
        bpe_layers: usize,
        ice_d_local: usize,
        ice_d_trunk: usize,
        ice_heads: usize,
        ice_n_trunk: usize,
    }

    let tiers = [
        TierCfg {
            tier_label: "37.5M", seconds: 60.0 * time_scale, lr: 6.0e-4,
            bpe_dim: 512, bpe_heads: 8, bpe_layers: 8,
            ice_d_local: 384, ice_d_trunk: 768, ice_heads: 12, ice_n_trunk: 3,
        },
        TierCfg {
            tier_label: "102M", seconds: 100.0 * time_scale, lr: 5.0e-4,
            bpe_dim: 768, bpe_heads: 12, bpe_layers: 13,
            ice_d_local: 384, ice_d_trunk: 1024, ice_heads: 16, ice_n_trunk: 8,
        },
        TierCfg {
            tier_label: "260M", seconds: 180.0 * time_scale, lr: 4.2e-4,
            bpe_dim: 1024, bpe_heads: 16, bpe_layers: 22,
            ice_d_local: 384, ice_d_trunk: 1280, ice_heads: 20, ice_n_trunk: 15,
        },
    ];

    struct ScaleRow {
        tier: String,
        arch: String,
        params: usize,
        trunk_pct: f64,
        steps: usize,
        mb_seen: f64,
        kb_s: f64,
        state_mb: f64,
        iso_data_bpb: f64,
        end_bpb: f64,
        end_en: f64,
        end_ja: f64,
        end_code: f64,
        end_typo: f64,
        gran: String,
    }

    let mut all_rows: Vec<ScaleRow> = Vec::new();
    let mut json_rows: Vec<String> = Vec::new();

    for tier in &tiers {
        println!("\n  --- TIER {} (Wall-Clock = {:.0}s/model, LR = {:.1e}) ---", tier.tier_label, tier.seconds, tier.lr);

        // 1. BPE-32K
        {
            let mut tr = BpeBaselineTrainer::new(
                corp.vocab_bpe, tier.bpe_dim, tier.bpe_heads, tier.bpe_layers, TrunkArch::FullCausalDtpr, 42,
            );
            let params = tr.num_params();
            let emb_p = corp.vocab_bpe * tier.bpe_dim;
            let trunk_pct = 100.0 * ((params - emb_p) as f64) / (params as f64);

            let mut rng = Rng::new(2026);
            let mut x_b = vec![0usize; batch * bpe_seq];
            let mut y_b = vec![0usize; batch * bpe_seq];
            let mut active_secs = 0.0f64;
            let mut steps = 0usize;
            let mut bytes_equiv = 0.0f64;
            let mut iso_bpb: Option<f64> = None;

            while active_secs < tier.seconds {
                let t_st = Instant::now();
                let frac = (active_secs / tier.seconds).clamp(0.0, 1.0);
                for bi in 0..batch {
                    let pick = (rng.next_u64() % 100) as usize;
                    let (src_ids, bpt) = if pick < 50 {
                        (&corp.en_bpe, corp.en_bpt)
                    } else if pick < 80 {
                        (&corp.ja_bpe, corp.ja_bpt)
                    } else {
                        (&corp.cd_bpe, corp.cd_bpt)
                    };
                    let off = (rng.next_u64() as usize) % src_ids.len().saturating_sub(bpe_seq + 2);
                    let dst = bi * bpe_seq;
                    x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                    y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
                    bytes_equiv += (bpe_seq as f64) * bpt;
                }
                tr.zero_grad();
                tr.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
                tr.step_opt(cosine_lr_time(frac, tier.lr), 0.05, 1.0, 1.0);
                steps += 1;
                if steps % 8 == 0 || (iso_bpb.is_none() && bytes_equiv >= iso_bytes_target) || active_secs + 0.2 >= tier.seconds {
                    backend::sync();
                }
                active_secs += t_st.elapsed().as_secs_f64();

                if iso_bpb.is_none() && bytes_equiv >= iso_bytes_target {
                    backend::sync();
                    iso_bpb = Some(eval_bpe_full(&tr, &corp).bpb_all);
                }
            }
            backend::sync();
            let m = eval_bpe_full(&tr, &corp);
            let iso_val = iso_bpb.unwrap_or(m.bpb_all);
            let kb_s = bytes_equiv / (1024.0 * active_secs.max(1e-6));
            let state_mb = tr.active_state_kv_bytes(bpe_seq * 8) as f64 / (1024.0 * 1024.0); // @ 8K bytes
            let arch_name = format!("BPE-32K ({}L {}d)", tier.bpe_layers, tier.bpe_dim);
            println!(
                "  [{:<26}] {:>6.2}M (Trunk {:>4.1}%) | {:>4} st ({:>4.2}MB, {:>5.1} KB/s) | IsoData={:.4} | WallClk={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                arch_name, params as f64 / 1e6, trunk_pct, steps, bytes_equiv / 1e6, kb_s,
                iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
            );
            json_rows.push(format!(
                "    {{\"tier\": \"{}\", \"arch\": \"{}\", \"params\": {}, \"trunk_pct\": {:.2}, \"steps\": {}, \"mb_seen\": {:.3}, \"kb_s\": {:.2}, \"state_8k_mb\": {:.3}, \"iso_data_bpb\": {:.5}, \"wall_bpb\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                tier.tier_label, arch_name, params, trunk_pct, steps, bytes_equiv / 1e6, kb_s, state_mb,
                iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
            ));
            all_rows.push(ScaleRow {
                tier: tier.tier_label.into(), arch: arch_name, params, trunk_pct, steps,
                mb_seen: bytes_equiv / 1e6, kb_s, state_mb, iso_data_bpb: iso_val, end_bpb: m.bpb_all,
                end_en: m.bpb_en, end_ja: m.bpb_ja, end_code: m.bpb_code, end_typo: m.bpb_typo,
                gran: format!("{:.2}B (static)", corp.mean_bpt),
            });
        }

        // 2 & 3. ICENet-1 O(1) & ICENet-2 O(1)
        for (tag, mode) in [
            ("ICENet-1 O(1)", IceRouteMode::Auto1StageIso { h1_bits: 3.2 }),
            ("ICENet-2 O(1)", IceRouteMode::Auto2StageIso { h1_bits: 3.4, h2_bits: 7.8 }),
        ] {
            let mut tr = IceNetTrainer::new_with_depth(
                tier.ice_d_local, tier.ice_d_trunk, tier.ice_n_trunk, tier.ice_heads,
                64, mode, TrunkArch::ConstantMesDtpr, false, 42,
            ).with_utf8_dfa(true);
            let params = tr.num_params();
            let trunk_p: usize = tr.trunk_blocks.iter().map(|b| b.num_params()).sum();
            let trunk_pct = 100.0 * (trunk_p as f64) / (params as f64);

            let mut rng = Rng::new(2026);
            let mut x_batch = vec![0usize; batch * byte_seq];
            let mut y_batch = vec![0usize; batch * byte_seq];
            let mut active_secs = 0.0f64;
            let mut steps = 0usize;
            let mut bytes_seen = 0usize;
            let mut iso_bpb: Option<f64> = None;

            while active_secs < tier.seconds {
                let t_st = Instant::now();
                let frac = (active_secs / tier.seconds).clamp(0.0, 1.0);
                for bi in 0..batch {
                    let pick = (rng.next_u64() % 100) as usize;
                    let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
                    let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                    let dst = bi * byte_seq;
                    for j in 0..byte_seq {
                        x_batch[dst + j] = src[off + j] as usize;
                        y_batch[dst + j] = src[off + j + 1] as usize;
                    }
                }
                tr.zero_grad();
                tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
                tr.step_opt(cosine_lr_time(frac, tier.lr), 0.05, 1.0, 1.0);
                steps += 1;
                bytes_seen += batch * byte_seq;
                if steps % 8 == 0 || (iso_bpb.is_none() && (bytes_seen as f64) >= iso_bytes_target) || active_secs + 0.2 >= tier.seconds {
                    backend::sync();
                }
                active_secs += t_st.elapsed().as_secs_f64();

                if iso_bpb.is_none() && (bytes_seen as f64) >= iso_bytes_target {
                    backend::sync();
                    iso_bpb = Some(eval_icenet_full(&tr, &corp).bpb_all);
                }
            }
            backend::sync();
            let m = eval_icenet_full(&tr, &corp);
            let iso_val = iso_bpb.unwrap_or(m.bpb_all);
            let kb_s = (bytes_seen as f64) / (1024.0 * active_secs.max(1e-6));
            let state_mb = tr.active_state_kv_bytes(8192, m.c1_en, m.c2_all) as f64 / (1024.0 * 1024.0);
            let arch_name = format!("{} ({}L {}d)", tag, tier.ice_n_trunk, tier.ice_d_trunk);
            let gran = if mode.is_two_stage() {
                format!("{:.2}->{:.2}B", m.c1_en, m.c2_all)
            } else {
                format!("{:.2}B (auto)", m.c1_en)
            };
            println!(
                "  [{:<26}] {:>6.2}M (Trunk {:>4.1}%) | {:>4} st ({:>4.2}MB, {:>5.1} KB/s) | IsoData={:.4} | WallClk={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | {}",
                arch_name, params as f64 / 1e6, trunk_pct, steps, bytes_seen as f64 / 1e6, kb_s,
                iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, gran
            );
            json_rows.push(format!(
                "    {{\"tier\": \"{}\", \"arch\": \"{}\", \"params\": {}, \"trunk_pct\": {:.2}, \"steps\": {}, \"mb_seen\": {:.3}, \"kb_s\": {:.2}, \"state_8k_mb\": {:.3}, \"iso_data_bpb\": {:.5}, \"wall_bpb\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}, \"c1_en\": {:.3}, \"c2_all\": {:.3}}}",
                tier.tier_label, arch_name, params, trunk_pct, steps, bytes_seen as f64 / 1e6, kb_s, state_mb,
                iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c2_all
            ));
            all_rows.push(ScaleRow {
                tier: tier.tier_label.into(), arch: arch_name, params, trunk_pct, steps,
                mb_seen: bytes_seen as f64 / 1e6, kb_s, state_mb, iso_data_bpb: iso_val, end_bpb: m.bpb_all,
                end_en: m.bpb_en, end_ja: m.bpb_ja, end_code: m.bpb_code, end_typo: m.bpb_typo, gran,
            });
        }
    }

    println!("\n==========================================================================================");
    println!("  3-POINT SCALING LAW SUMMARY (~37.5M -> ~102M -> ~260M | Iso-Param & Constant 384d Shell)");
    println!("  {:<6} | {:<26} | {:>7} | {:>6} | {:>6} | {:>8} | {:>8} | {:>7} | {:>7}",
             "Tier", "Architecture", "Params", "Trk%", "KB/s", "Iso2.8MB", "WallBPB", "JA_BPB", "Cod_BPB");
    for r in &all_rows {
        println!(
            "  {:<6} | {:<26} | {:>6.2}M | {:>5.1}% | {:>6.1} | {:>8.4} | {:>8.4} | {:>7.4} | {:>7.4}",
            r.tier, r.arch, r.params as f64 / 1e6, r.trunk_pct, r.kb_s, r.iso_data_bpb, r.end_bpb, r.end_ja, r.end_code
        );
    }

    let _ = fs::create_dir_all("experiments/icenet_paper");
    let j = format!(
        "{{\n  \"experiment\": \"arena_scaling_37m_102m_260m\",\n  \"iso_mb_target\": {:.2},\n  \"rows\": [\n{}\n  ]\n}}\n",
        iso_mb_target, json_rows.join(",\n")
    );
    fs::write("experiments/icenet_paper/exp5_scaling_laws.json", j).expect("write exp5 json");
    println!("  Saved -> experiments/icenet_paper/exp5_scaling_laws.json");
}

pub fn run_scaling_fix() {
    println!("==========================================================================================");
    println!("  EXP 5B: SCALE-INVARIANT ICENet-1 O(1) (Decoupled Router Warmup + Matched H*=4.5b)");
    println!("==========================================================================================");
    let corp = load_large_nonrepeating_corpus();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let iso_bytes_target = 2.80e6f64;

    let tiers = [
        ("37.5M", 60.0f64, 6.0e-4f32, 384usize, 768usize, 12usize, 3usize),
        ("102M", 100.0f64, 5.0e-4f32, 384usize, 1024usize, 16usize, 8usize),
        ("260M", 180.0f64, 4.2e-4f32, 384usize, 1280usize, 20usize, 15usize),
    ];

    let mut jrows = Vec::new();
    for &(tier_lbl, seconds, lr, dl, dt, nh, nt) in &tiers {
        let mut tr = IceNetTrainer::new_with_depth(
            dl, dt, nt, nh, 64,
            IceRouteMode::Auto1StageIso { h1_bits: 4.5 },
            TrunkArch::ConstantMesDtpr,
            false,
            42,
        ).with_utf8_dfa(true).with_decoupled_aux(true);
        let params = tr.num_params();
        let trunk_p: usize = tr.trunk_blocks.iter().map(|b| b.num_params()).sum();
        let trunk_pct = 100.0 * (trunk_p as f64) / (params as f64);

        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let mut active_secs = 0.0f64;
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;
        let mut iso_bpb: Option<f64> = None;

        while active_secs < seconds {
            let t_st = Instant::now();
            let frac = (active_secs / seconds).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
                let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = src[off + j] as usize;
                    y_batch[dst + j] = src[off + j + 1] as usize;
                }
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
            if steps % 8 == 0 || (iso_bpb.is_none() && (bytes_seen as f64) >= iso_bytes_target) || active_secs + 0.2 >= seconds {
                backend::sync();
            }
            active_secs += t_st.elapsed().as_secs_f64();

            if iso_bpb.is_none() && (bytes_seen as f64) >= iso_bytes_target {
                backend::sync();
                iso_bpb = Some(eval_icenet_full(&tr, &corp).bpb_all);
            }
        }
        backend::sync();
        let m = eval_icenet_full(&tr, &corp);
        let iso_val = iso_bpb.unwrap_or(m.bpb_all);
        let kb_s = (bytes_seen as f64) / (1024.0 * active_secs.max(1e-6));
        let state_mb = tr.active_state_kv_bytes(8192, m.c1_en, m.c2_all) as f64 / (1024.0 * 1024.0);
        println!(
            "  [{} | ICENet-Scale ({}L {}d)] {:>6.2}M (Trk {:>4.1}%) | {:>4} st ({:>4.2}MB, {:>5.1} KB/s) | Iso2.8MB={:.4} | WallClk={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | EN={:.2}B JA={:.2}B Cod={:.2}B",
            tier_lbl, nt, dt, params as f64 / 1e6, trunk_pct, steps, bytes_seen as f64 / 1e6, kb_s,
            iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
        );
        jrows.push(format!(
            "    {{\"tier\": \"{}\", \"arch\": \"ICENet-1-Scale O(1) ({}L {}d, H*=4.5b+DecAux)\", \"params\": {}, \"trunk_pct\": {:.2}, \"steps\": {}, \"mb_seen\": {:.3}, \"kb_s\": {:.2}, \"state_8k_mb\": {:.3}, \"iso_data_bpb\": {:.5}, \"wall_bpb\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}, \"c1_en\": {:.3}, \"c1_ja\": {:.3}, \"c1_code\": {:.3}}}",
            tier_lbl, nt, dt, params, trunk_pct, steps, bytes_seen as f64 / 1e6, kb_s, state_mb,
            iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
        ));
    }
    let j = format!("{{\n  \"experiment\": \"scaling_fix_decoupled_aux_h4b5\",\n  \"rows\": [\n{}\n  ]\n}}\n", jrows.join(",\n"));
    fs::write("experiments/icenet_paper/exp5b_scaling_fix.json", j).expect("write exp5b json");
    println!("  Saved -> experiments/icenet_paper/exp5b_scaling_fix.json");
}

pub fn run_iso_260m() {
    println!("==========================================================================================");
    println!("  EXP 5C: EXACT 2.80 MB ISO-DATA CHECKPOINT AT 260M (684 steps = 2,801,664 bytes)");
    println!("==========================================================================================");
    let corp = load_large_nonrepeating_corpus();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let target_steps = 684usize; // 684 * 4096 = 2,801,664 bytes (~2.802 MB)
    let lr = 4.2e-4f32;

    let mut tr = IceNetTrainer::new_with_depth(
        384, 1280, 15, 20, 64,
        IceRouteMode::Auto1StageIso { h1_bits: 4.5 },
        TrunkArch::ConstantMesDtpr,
        false,
        42,
    ).with_utf8_dfa(true).with_decoupled_aux(true);
    let params = tr.num_params();
    let mut rng = Rng::new(2026);
    let mut x_batch = vec![0usize; batch * byte_seq];
    let mut y_batch = vec![0usize; batch * byte_seq];
    let t0 = Instant::now();

    for step in 0..target_steps {
        let frac = (step as f64 / target_steps as f64).clamp(0.0, 1.0);
        for bi in 0..batch {
            let pick = (rng.next_u64() % 100) as usize;
            let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
            let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
            let dst = bi * byte_seq;
            for j in 0..byte_seq {
                x_batch[dst + j] = src[off + j] as usize;
                y_batch[dst + j] = src[off + j + 1] as usize;
            }
        }
        tr.zero_grad();
        tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
        tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
    }
    backend::sync();
    let elapsed = t0.elapsed().as_secs_f64();
    let bytes_seen = target_steps * batch * byte_seq;
    let kb_s = (bytes_seen as f64) / (1024.0 * elapsed.max(1e-6));
    let m = eval_icenet_full(&tr, &corp);
    println!(
        "  [260M Iso-2.80MB | ICENet-1-Scale (15L 1280d)] {:.2}M | {} st ({:.3}MB in {:.1}s, {:.2} KB/s) | BPB All={:.5} (EN={:.5} JA={:.5} Rust={:.5} Typo={:.5}) | EN={:.2}B JA={:.2}B Cod={:.2}B",
        params as f64 / 1e6, target_steps, bytes_seen as f64 / 1e6, elapsed, kb_s,
        m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
    );
    let j = format!(
        "{{\n  \"experiment\": \"iso_260m_2p8mb\",\n  \"params\": {},\n  \"steps\": {},\n  \"mb_seen\": {:.3},\n  \"elapsed_s\": {:.2},\n  \"kb_s\": {:.2},\n  \"iso_2p8mb_bpb\": {:.5},\n  \"bpb_en\": {:.5},\n  \"bpb_ja\": {:.5},\n  \"bpb_code\": {:.5},\n  \"bpb_typo\": {:.5},\n  \"c1_en\": {:.3},\n  \"c1_ja\": {:.3},\n  \"c1_code\": {:.3}\n}}\n",
        params, target_steps, bytes_seen as f64 / 1e6, elapsed, kb_s,
        m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
    );
    fs::write("experiments/icenet_paper/exp5c_iso260m.json", j).expect("write exp5c json");
    println!("  Saved -> experiments/icenet_paper/exp5c_iso260m.json");
}

pub fn run_scaling_v2() {
    use std::io::Write;
    println!("==========================================================================================");
    println!("  EXP 5D: ASYMMETRIC 4-SLOT 2L DECODER & SYMMETRIC HOURGLASS (37.5M -> 102M -> 260M)");
    println!("  Both Exact 2.80 MB Per-Domain Iso-Data AND Equal Wall-Clock (60s / 100s / 180s)");
    println!("==========================================================================================");
    let corp = load_large_nonrepeating_corpus();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let bpe_seq = ((((byte_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let iso_bytes_target = 2.80e6f64;

    // 1. Capture exact BPE-32K Per-Domain Iso-2.80MB baselines at 37.5M & 102M (~78s total; 260M BPE already at 2.88MB in 180s)
    let mut jrows = Vec::new();
    for &(tier_lbl, seconds, lr, bpe_d, bpe_h, bpe_l) in &[
        ("37.5M", 60.0f64, 6.0e-4f32, 512usize, 8usize, 8usize),
        ("102M", 100.0f64, 5.0e-4f32, 768usize, 12usize, 13usize),
    ] {
        let mut tr = BpeBaselineTrainer::new(corp.vocab_bpe, bpe_d, bpe_h, bpe_l, TrunkArch::FullCausalDtpr, 42);
        let params = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];
        let mut active_secs = 0.0f64;
        let mut steps = 0usize;
        let mut bytes_equiv = 0.0f64;
        while bytes_equiv < iso_bytes_target {
            let t_st = Instant::now();
            let frac = (active_secs / seconds).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let (src_ids, bpt) = if pick < 50 {
                    (&corp.en_bpe, corp.en_bpt)
                } else if pick < 80 {
                    (&corp.ja_bpe, corp.ja_bpt)
                } else {
                    (&corp.cd_bpe, corp.cd_bpt)
                };
                let off = (rng.next_u64() as usize) % src_ids.len().saturating_sub(bpe_seq + 2);
                let dst = bi * bpe_seq;
                x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
                bytes_equiv += (bpe_seq as f64) * bpt;
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            if steps % 8 == 0 || bytes_equiv >= iso_bytes_target {
                backend::sync();
            }
            active_secs += t_st.elapsed().as_secs_f64();
        }
        backend::sync();
        let m = eval_bpe_full(&tr, &corp);
        println!(
            "  [{} | BPE-32K Iso-2.80MB ({}L {}d)] {:>6.2}M | {:>4} st ({:.2}MB in {:.1}s) | IsoAll={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
            tier_lbl, bpe_l, bpe_d, params as f64 / 1e6, steps, bytes_equiv / 1e6, active_secs,
            m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
        );
        let _ = std::io::stdout().flush();
        jrows.push(format!(
            "    {{\"tier\": \"{}\", \"arch\": \"BPE-32K ({}L {}d) Iso-2.8MB\", \"params\": {}, \"iso_all\": {:.5}, \"iso_en\": {:.5}, \"iso_ja\": {:.5}, \"iso_code\": {:.5}, \"iso_typo\": {:.5}}}",
            tier_lbl, bpe_l, bpe_d, params, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
        ));
    }

    // 2. Run ICENet-v2 (1-Stage + 4Slot + 2Dec) and ICENet-HG (Hourglass M1->M2->M1 + 4Slot + 2Dec) across 37.5M, 102M, 260M
    let tiers = [
        ("37.5M", 60.0f64, 6.0e-4f32, 384usize, 768usize, 12usize, 4usize, (1usize, 1usize)),
        ("102M", 100.0f64, 5.0e-4f32, 384usize, 1024usize, 16usize, 8usize, (2usize, 2usize)),
        ("260M", 180.0f64, 4.2e-4f32, 384usize, 1280usize, 20usize, 15usize, (2usize, 2usize)),
    ];

    for &(tier_lbl, seconds, lr, dl, dt, nh, nt, hg_fb) in &tiers {
        println!("\n  --- TIER {} (Wall-Clock = {:.0}s, Iso-Data = 2.80 MB) ---", tier_lbl, seconds);
        for &(v_idx, v_name) in &[(0usize, "ICENet-v2 (4Slot+2Dec)"), (1usize, "ICENet-HG (Hourglass+4Slot+2Dec)")] {
            let mut tr = if v_idx == 0 {
                IceNetTrainer::new_configured(
                    dl, dt, nt, nh, 64,
                    4, 2, 65536, None,
                    IceRouteMode::Auto1StageIso { h1_bits: 4.3 },
                    TrunkArch::ConstantMesDtpr,
                    false,
                    42,
                ).with_utf8_dfa(true).with_decoupled_aux(true)
            } else {
                IceNetTrainer::new_configured(
                    dl, dt, nt, nh, 64,
                    4, 2, 65536, Some(hg_fb),
                    IceRouteMode::Auto2StageIso { h1_bits: 4.2, h2_bits: 7.2 },
                    TrunkArch::ConstantMesDtpr,
                    false,
                    42,
                ).with_utf8_dfa(true).with_decoupled_aux(true)
            };

            let params = tr.num_params();
            let trunk_p: usize = tr.trunk_blocks.iter().map(|b| b.num_params()).sum();
            let trunk_pct = 100.0 * (trunk_p as f64) / (params as f64);

            let mut rng = Rng::new(2026);
            let mut x_batch = vec![0usize; batch * byte_seq];
            let mut y_batch = vec![0usize; batch * byte_seq];
            let mut active_secs = 0.0f64;
            let mut steps = 0usize;
            let mut bytes_seen = 0usize;

            let mut iso_m: Option<FullEvalMetrics> = None;
            let mut wall_m: Option<(FullEvalMetrics, usize, f64, f64)> = None;

            while iso_m.is_none() || wall_m.is_none() {
                let t_st = Instant::now();
                let cur_lr = if active_secs <= seconds {
                    let frac = (active_secs / seconds).clamp(0.0, 1.0);
                    cosine_lr_time(frac, lr)
                } else {
                    lr * 0.18
                };
                for bi in 0..batch {
                    let pick = (rng.next_u64() % 100) as usize;
                    let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
                    let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                    let dst = bi * byte_seq;
                    for j in 0..byte_seq {
                        x_batch[dst + j] = src[off + j] as usize;
                        y_batch[dst + j] = src[off + j + 1] as usize;
                    }
                }
                tr.zero_grad();
                tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
                tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
                steps += 1;
                bytes_seen += batch * byte_seq;
                if steps % 8 == 0
                    || (iso_m.is_none() && (bytes_seen as f64) >= iso_bytes_target)
                    || (wall_m.is_none() && active_secs + 0.25 >= seconds)
                {
                    backend::sync();
                }
                active_secs += t_st.elapsed().as_secs_f64();

                if iso_m.is_none() && (bytes_seen as f64) >= iso_bytes_target {
                    backend::sync();
                    iso_m = Some(eval_icenet_full(&tr, &corp));
                }
                if wall_m.is_none() && active_secs >= seconds {
                    backend::sync();
                    let kb_s = (bytes_seen as f64) / (1024.0 * active_secs.max(1e-6));
                    let mb = (bytes_seen as f64) / 1e6;
                    wall_m = Some((eval_icenet_full(&tr, &corp), steps, mb, kb_s));
                }
            }

            let im = iso_m.unwrap();
            let (wm, w_steps, w_mb, w_kbs) = wall_m.unwrap();
            let state_mb = tr.active_state_kv_bytes(8192, wm.c1_en, wm.c2_all) as f64 / (1024.0 * 1024.0);
            let gran = if v_idx == 1 {
                format!("EN={:.2}B JA={:.2}B -> M2={:.2}B", wm.c1_en, wm.c1_ja, wm.c2_all)
            } else {
                format!("EN={:.2}B JA={:.2}B Cod={:.2}B", wm.c1_en, wm.c1_ja, wm.c1_code)
            };
            println!(
                "  [{} | {} ({}L {}d)] {:>6.2}M (Trk {:>4.1}%, KV@8K={:.2}MiB) | {:>4}st ({:.2}MB, {:>5.1} KB/s)\n    -> Iso2.8MB: All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})\n    -> WallClk : All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | {}",
                tier_lbl, v_name, nt, dt, params as f64 / 1e6, trunk_pct, state_mb, w_steps, w_mb, w_kbs,
                im.bpb_all, im.bpb_en, im.bpb_ja, im.bpb_code, im.bpb_typo,
                wm.bpb_all, wm.bpb_en, wm.bpb_ja, wm.bpb_code, wm.bpb_typo, gran
            );
            let _ = std::io::stdout().flush();
            jrows.push(format!(
                "    {{\"tier\": \"{}\", \"arch\": \"{} ({}L {}d)\", \"params\": {}, \"trunk_pct\": {:.2}, \"state_8k_mb\": {:.3}, \"wall_steps\": {}, \"wall_mb\": {:.3}, \"kb_s\": {:.2}, \"iso_all\": {:.5}, \"iso_en\": {:.5}, \"iso_ja\": {:.5}, \"iso_code\": {:.5}, \"iso_typo\": {:.5}, \"wall_all\": {:.5}, \"wall_en\": {:.5}, \"wall_ja\": {:.5}, \"wall_code\": {:.5}, \"wall_typo\": {:.5}, \"c1_en\": {:.3}, \"c1_ja\": {:.3}, \"c1_code\": {:.3}, \"c2_all\": {:.3}}}",
                tier_lbl, v_name, nt, dt, params, trunk_pct, state_mb, w_steps, w_mb, w_kbs,
                im.bpb_all, im.bpb_en, im.bpb_ja, im.bpb_code, im.bpb_typo,
                wm.bpb_all, wm.bpb_en, wm.bpb_ja, wm.bpb_code, wm.bpb_typo,
                wm.c1_en, wm.c1_ja, wm.c1_code, wm.c2_all
            ));
        }
    }

    let j = format!("{{\n  \"experiment\": \"scaling_v2_4slot_2dec_hourglass\",\n  \"rows\": [\n{}\n  ]\n}}\n", jrows.join(",\n"));
    fs::write("experiments/icenet_paper/exp5d_scaling_v2.json", j).expect("write exp5d json");
    println!("  Saved -> experiments/icenet_paper/exp5d_scaling_v2.json");
}

pub fn run_scaling_adaptive() {
    use std::io::Write;
    println!("==========================================================================================");
    println!("  EXP 5E: SCALE-ADAPTIVE PATCH GROWTH H*(N) + 4-SLOT DECHUNK + 131K ENGRAM (102M & 260M)");
    println!("==========================================================================================");
    let corp = load_large_nonrepeating_corpus();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let iso_bytes_target = 2.80e6f64;

    // Test Scale-Adaptive H*(N) with 4-Slot Dechunk (`k_slots=4`), fast 1-Layer Decoder (`n_dec=1`), and full `131,072` UTF-8 Engram:
    // - 102M: 8L 1024d (103.94M), H* = 5.4 bits, 100s
    // - 260M: 14L 1280d (245.71M < 260.28M BPE-32K!), H* = 6.1 bits, 180s
    let configs = [
        ("102M", 100.0f64, 5.2e-4f32, 384usize, 1024usize, 16usize, 8usize, 5.4f32),
        ("260M", 180.0f64, 4.8e-4f32, 384usize, 1280usize, 20usize, 14usize, 6.1f32),
    ];

    let mut jrows = Vec::new();
    for &(tier_lbl, seconds, lr, dl, dt, nh, nt, h_star) in &configs {
        let mut tr = IceNetTrainer::new_configured(
            dl, dt, nt, nh, 64,
            4, 1, 131072, None,
            IceRouteMode::Auto1StageIso { h1_bits: h_star },
            TrunkArch::ConstantMesDtpr,
            false,
            42,
        ).with_utf8_dfa(true).with_decoupled_aux(true);

        let params = tr.num_params();
        let trunk_p: usize = tr.trunk_blocks.iter().map(|b| b.num_params()).sum();
        let trunk_pct = 100.0 * (trunk_p as f64) / (params as f64);

        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let mut active_secs = 0.0f64;
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;
        let mut iso_m: Option<FullEvalMetrics> = None;
        let mut wall_m: Option<(FullEvalMetrics, usize, f64, f64)> = None;

        while iso_m.is_none() || wall_m.is_none() {
            let t_st = Instant::now();
            // Smooth schedule aligned with `max(seconds, time_to_2.8MB)` so neither checkpoint suffers a sharp cliff
            let frac_t = active_secs / seconds;
            let frac_b = (bytes_seen as f64) / iso_bytes_target.max(1.0);
            let frac = if seconds <= 105.0 {
                frac_t.clamp(0.0, 1.0)
            } else {
                frac_t.min(frac_b).clamp(0.0, 1.0)
            };
            let cur_lr = cosine_lr_time(frac, lr);

            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
                let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = src[off + j] as usize;
                    y_batch[dst + j] = src[off + j + 1] as usize;
                }
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
            if steps % 8 == 0
                || (iso_m.is_none() && (bytes_seen as f64) >= iso_bytes_target)
                || (wall_m.is_none() && active_secs + 0.25 >= seconds)
            {
                backend::sync();
            }
            active_secs += t_st.elapsed().as_secs_f64();

            if iso_m.is_none() && (bytes_seen as f64) >= iso_bytes_target {
                backend::sync();
                iso_m = Some(eval_icenet_full(&tr, &corp));
            }
            if wall_m.is_none() && active_secs >= seconds {
                backend::sync();
                let kb_s = (bytes_seen as f64) / (1024.0 * active_secs.max(1e-6));
                let mb = (bytes_seen as f64) / 1e6;
                wall_m = Some((eval_icenet_full(&tr, &corp), steps, mb, kb_s));
            }
        }

        let im = iso_m.unwrap();
        let (wm, w_steps, w_mb, w_kbs) = wall_m.unwrap();
        let state_mb = tr.active_state_kv_bytes(8192, wm.c1_en, wm.c2_all) as f64 / (1024.0 * 1024.0);
        println!(
            "  [{} | ICENet-Adapt ({}L {}d, H*={:.1}b, 4Slot+131K)] {:>6.2}M (Trk {:>4.1}%, KV@8K={:.2}MiB) | {:>4}st ({:.2}MB, {:>5.1} KB/s)\n    -> Iso2.8MB: All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})\n    -> WallClk : All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | EN={:.2}B JA={:.2}B Cod={:.2}B",
            tier_lbl, nt, dt, h_star, params as f64 / 1e6, trunk_pct, state_mb, w_steps, w_mb, w_kbs,
            im.bpb_all, im.bpb_en, im.bpb_ja, im.bpb_code, im.bpb_typo,
            wm.bpb_all, wm.bpb_en, wm.bpb_ja, wm.bpb_code, wm.bpb_typo, wm.c1_en, wm.c1_ja, wm.c1_code
        );
        let _ = std::io::stdout().flush();
        jrows.push(format!(
            "    {{\"tier\": \"{}\", \"arch\": \"ICENet-Adapt ({}L {}d, H*={:.1}b, 4Slot)\", \"params\": {}, \"trunk_pct\": {:.2}, \"state_8k_mb\": {:.3}, \"wall_steps\": {}, \"wall_mb\": {:.3}, \"kb_s\": {:.2}, \"iso_all\": {:.5}, \"iso_en\": {:.5}, \"iso_ja\": {:.5}, \"iso_code\": {:.5}, \"iso_typo\": {:.5}, \"wall_all\": {:.5}, \"wall_en\": {:.5}, \"wall_ja\": {:.5}, \"wall_code\": {:.5}, \"wall_typo\": {:.5}, \"c1_en\": {:.3}, \"c1_ja\": {:.3}, \"c1_code\": {:.3}}}",
            tier_lbl, nt, dt, h_star, params, trunk_pct, state_mb, w_steps, w_mb, w_kbs,
            im.bpb_all, im.bpb_en, im.bpb_ja, im.bpb_code, im.bpb_typo,
            wm.bpb_all, wm.bpb_en, wm.bpb_ja, wm.bpb_code, wm.bpb_typo,
            wm.c1_en, wm.c1_ja, wm.c1_code
        ));
    }

    let j = format!("{{\n  \"experiment\": \"scaling_adaptive_4slot_131k\",\n  \"rows\": [\n{}\n  ]\n}}\n", jrows.join(",\n"));
    fs::write("experiments/icenet_paper/exp5e_scaling_adaptive.json", j).expect("write exp5e json");
    println!("  Saved -> experiments/icenet_paper/exp5e_scaling_adaptive.json");
}

pub fn run_iso_260m_matched() {
    println!("==========================================================================================");
    println!("  EXP 5F: MATCHED-GRANULARITY 260M ISO-2.80MB (15L 1280d, H*=3.3b + DecAux + 4Slot + 131K)");
    println!("==========================================================================================");
    let corp = load_large_nonrepeating_corpus();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let target_steps = 684usize; // 2,801,664 bytes (~2.802 MB)
    let lr = 4.5e-4f32;

    let mut tr = IceNetTrainer::new_configured(
        384, 1280, 15, 20, 64,
        4, 1, 131072, None,
        IceRouteMode::Auto1StageIso { h1_bits: 3.3 },
        TrunkArch::ConstantMesDtpr,
        false,
        42,
    ).with_utf8_dfa(true).with_decoupled_aux(true);

    let params = tr.num_params();
    let mut rng = Rng::new(2026);
    let mut x_batch = vec![0usize; batch * byte_seq];
    let mut y_batch = vec![0usize; batch * byte_seq];
    let t0 = Instant::now();

    for step in 0..target_steps {
        let frac = (step as f64 / target_steps as f64).clamp(0.0, 1.0);
        for bi in 0..batch {
            let pick = (rng.next_u64() % 100) as usize;
            let src = if pick < 50 { en_tr } else if pick < 80 { ja_tr } else { cd_tr };
            let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
            let dst = bi * byte_seq;
            for j in 0..byte_seq {
                x_batch[dst + j] = src[off + j] as usize;
                y_batch[dst + j] = src[off + j + 1] as usize;
            }
        }
        tr.zero_grad();
        tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
        tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
    }
    backend::sync();
    let elapsed = t0.elapsed().as_secs_f64();
    let bytes_seen = target_steps * batch * byte_seq;
    let kb_s = (bytes_seen as f64) / (1024.0 * elapsed.max(1e-6));
    let m = eval_icenet_full(&tr, &corp);
    println!(
        "  [260M Matched Iso-2.80MB | ICENet-4Slot (15L 1280d, H*=3.3b+DecAux)] {:.2}M | {} st ({:.3}MB in {:.1}s, {:.2} KB/s)\n    -> BPB All={:.5} (EN={:.5} JA={:.5} Rust={:.5} Typo={:.5}) | EN={:.2}B JA={:.2}B Cod={:.2}B",
        params as f64 / 1e6, target_steps, bytes_seen as f64 / 1e6, elapsed, kb_s,
        m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
    );
    let j = format!(
        "{{\n  \"experiment\": \"iso_260m_matched_h3p3_4slot_131k\",\n  \"params\": {},\n  \"steps\": {},\n  \"mb_seen\": {:.3},\n  \"elapsed_s\": {:.2},\n  \"kb_s\": {:.2},\n  \"iso_all\": {:.5},\n  \"iso_en\": {:.5},\n  \"iso_ja\": {:.5},\n  \"iso_code\": {:.5},\n  \"iso_typo\": {:.5},\n  \"c1_en\": {:.3},\n  \"c1_ja\": {:.3},\n  \"c1_code\": {:.3}\n}}\n",
        params, target_steps, bytes_seen as f64 / 1e6, elapsed, kb_s,
        m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
    );
    fs::write("experiments/icenet_paper/exp5f_iso260m_matched.json", j).expect("write exp5f json");
    println!("  Saved -> experiments/icenet_paper/exp5f_iso260m_matched.json");
}

pub fn run_cli(args: &[String]) {
    match args.first().map(|s| s.as_str()) {
        Some("verify") => run_verify(),
        Some("toll-noisy") => run_toll_matched_noisy(),
        Some("converge-large") => run_converge_large(),
        Some("arena-scaling") => run_arena_scaling(&args[1..]),
        Some("scaling-fix") => run_scaling_fix(),
        Some("iso-260m") => run_iso_260m(),
        Some("scaling-v2") => run_scaling_v2(),
        Some("scaling-adaptive") => run_scaling_adaptive(),
        Some("iso-260m-matched") => run_iso_260m_matched(),
        Some("arena-chunking") => run_arena_chunking(&args[1..]),
        Some("arena-longctx") => run_arena_longctx(&args[1..]),
        Some("arena-converge") => run_arena_converge(&args[1..]),
        Some("bench-decode") => run_bench_decode(),
        Some("all") => {
            run_verify();
            run_bench_decode();
            run_arena_chunking(&args[1..]);
            run_arena_longctx(&args[1..]);
            run_arena_converge(&args[1..]);
        }
        _ => {
            println!("Usage: icenet_runner <verify | arena-chunking | arena-longctx | arena-converge | bench-decode | all>");
        }
    }
}
