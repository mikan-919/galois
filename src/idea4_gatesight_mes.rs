//! Idea 4: Post-Hoc `GateSight` Cross-Memory KV/MES Eviction & `FwRT` Content-Gated Slot Revision
//!
//! Core mechanisms for Galois Paper #2 (Post-Hoc Elastic MES-TPR):
//!   1. Li, Lou & Li (2026-12 v2), "GATESIGHT: Recurrent Memory Anticipates Attention Memory
//!      for Query-Agnostic KV Eviction in Hybrid LLMs" (arXiv:2610.14754)
//!   2. Anokhin et al. (2026-11), "Fast Weights Recurrent Transformer (FwRT)" (arXiv:2611.36210)
//!
//! Zero external crates (`std` only); integrates with `crate::backend::{self, Buf}` and `crate::model::Rng`.

use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::model::Rng;

// =============================================================================
// Vocabulary & Task Constants (Multi-Needle / Variable-Tracking + Filler)
// =============================================================================

const VOCAB_A: usize = 68;
const TOK_BOS: usize = 0;
const TOK_QUERY: usize = 1;
const TOK_SEP: usize = 2;
const VAR_BASE: usize = 4;
const NUM_VARS_A: usize = 24; // VAR_0 .. VAR_23 -> 4..28
const VAL_BASE: usize = 28;
const NUM_VALS_A: usize = 16; // VAL_0 .. VAL_15 -> 28..44
const FIL_BASE: usize = 44;
const NUM_FILS_A: usize = 24; // FIL_0 .. FIL_23 -> 44..68

// Parameter-anchored multi-timescale rates A_m so tau_{1/2} = ln(2)/(-g_bar)
// spans < 4 tokens (Head 0: ~2.1 tok) up to >= 256 tokens (Head 3: ~380 tok).
const REC_HEADS: usize = 4;
const REC_KEY_DIM: usize = 3; // Bottlenecked fast-weight rank forces exact overflow recall via Attn KV bank
const ANCHOR_A: [f32; REC_HEADS] = [1.0 / 2.0, 1.0 / 14.0, 1.0 / 60.0, 1.0 / 480.0];

// =============================================================================
// Lightweight Host/Device Parameter & AdamW Helper
// =============================================================================

#[derive(Clone)]
struct Param {
    w: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Param {
    fn zeros(n: usize) -> Self {
        Self {
            w: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn ones(n: usize) -> Self {
        Self {
            w: vec![1.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn from_vec(w: Vec<f32>) -> Self {
        let n = w.len();
        Self {
            w,
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn normal(rng: &mut Rng, n: usize, std: f32) -> Self {
        let w = rng.normal_buf(n, std).to_vec();
        Self::from_vec(w)
    }

    fn adamw(&mut self, grad: &[f32], lr: f32, wd: f32, step: usize, gscale: f32) {
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        for i in 0..self.w.len() {
            let g = (grad[i] * gscale).clamp(-5.0, 5.0);
            let mi = beta1 * self.m[i] + (1.0 - beta1) * g;
            let vi = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            self.m[i] = mi;
            self.v[i] = vi;
            let wi = self.w[i];
            self.w[i] = wi - lr * ((mi / bc1) / ((vi / bc2).sqrt() + eps) + wd * wi);
        }
    }

    fn fnv1a_hash(&self, mut h: u64) -> u64 {
        for &v in &self.w {
            let bits = v.to_bits() as u64;
            h ^= bits;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }
}

/// GPU-backed linear projection `out[m, n] = x[m, k] @ w[n, k]^T` via `crate::backend::linear`
/// for larger matrices, with exact IEEE-754 f32 fallback for tiny shapes to avoid PCIe overhead.
fn matmul_nt_f32(x: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    if m >= 128 && m * k * n >= 2_097_152 {
        let bx = Buf::from_slice(x);
        let bw = Buf::from_slice(w);
        backend::linear(&bx, &bw, m, k, n).to_vec()
    } else {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            let xr = &x[i * k..(i + 1) * k];
            let orow = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                let wr = &w[j * k..(j + 1) * k];
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += xr[p] * wr[p];
                }
                orow[j] = acc;
            }
        }
        out
    }
}

fn matmul_nt_bwd_f32(
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    dw: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    if m >= 128 && m * k * n >= 2_097_152 {
        let bdy = Buf::from_slice(dy);
        let bx = Buf::from_slice(x);
        let bw = Buf::from_slice(w);
        let mut bdw = Buf::from_slice(dw);
        let bdx = backend::linear_backward(&bdy, &bx, &bw, &mut bdw, m, k, n);
        dw.copy_from_slice(&bdw.to_vec());
        bdx.to_vec()
    } else {
        let mut dx = vec![0.0f32; m * k];
        for i in 0..m {
            let dyr = &dy[i * n..(i + 1) * n];
            let xr = &x[i * k..(i + 1) * k];
            let dxr = &mut dx[i * k..(i + 1) * k];
            for j in 0..n {
                let g = dyr[j];
                if g == 0.0 {
                    continue;
                }
                let wr = &w[j * k..(j + 1) * k];
                let dwr = &mut dw[j * k..(j + 1) * k];
                for p in 0..k {
                    dxr[p] += g * wr[p];
                    dwr[p] += g * xr[p];
                }
            }
        }
        dx
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn gelu_f32(x: f32) -> f32 {
    let k = 0.797_884_6f32; // sqrt(2 / pi)
    let c = 0.044_715f32;
    let u = k * (x + c * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

#[inline]
fn gelu_bwd_f32(x: f32, dy: f32) -> f32 {
    let k = 0.797_884_6f32;
    let c = 0.044_715f32;
    let x2 = x * x;
    let u = k * (x + c * x * x2);
    let t = u.tanh();
    let du = k * (1.0 + 3.0 * c * x2);
    dy * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du)
}

fn rmsnorm_rows_fwd(x: &[f32], gamma: &[f32], rows: usize, dim: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let mut y = vec![0.0f32; rows * dim];
    let mut inv = vec![0.0f32; rows];
    let inv_d = 1.0 / (dim as f32);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        for &v in xr {
            sq += v * v;
        }
        let ir = 1.0 / (sq * inv_d + eps).sqrt();
        inv[r] = ir;
        let yr = &mut y[r * dim..(r + 1) * dim];
        for c in 0..dim {
            yr[c] = xr[c] * ir * gamma[c];
        }
    }
    (y, inv)
}

fn rmsnorm_rows_bwd(
    x: &[f32],
    inv: &[f32],
    gamma: &[f32],
    dy: &[f32],
    dgamma: &mut [f32],
    rows: usize,
    dim: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0f32; rows * dim];
    let inv_d = 1.0 / (dim as f32);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let dyr = &dy[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        let ir = inv[r];
        let mut dot = 0.0f32;
        for c in 0..dim {
            let gy = dyr[c] * gamma[c];
            dot += gy * xr[c];
            dgamma[c] += dyr[c] * xr[c] * ir;
        }
        let coeff = dot * ir * ir * inv_d;
        for c in 0..dim {
            dxr[c] = ir * (dyr[c] * gamma[c] - xr[c] * coeff);
        }
    }
    dx
}

#[inline]
fn l2_norm_vec(x: &[f32], eps: f32) -> (Vec<f32>, f32) {
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0 / (sq + eps).sqrt();
    let y = x.iter().map(|&v| v * inv).collect();
    (y, inv)
}

#[inline]
fn l2_norm_bwd_vec(y: &[f32], inv: f32, dy: &[f32]) -> Vec<f32> {
    let mut dot = 0.0f32;
    for i in 0..y.len() {
        dot += dy[i] * y[i];
    }
    (0..y.len()).map(|i| inv * (dy[i] - y[i] * dot)).collect()
}

fn swiglu_fwd_host(ab: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * hidden];
    for r in 0..rows {
        let base = r * 2 * hidden;
        let orow = &mut out[r * hidden..(r + 1) * hidden];
        for c in 0..hidden {
            let a = ab[base + c];
            let b = ab[base + hidden + c];
            orow[c] = a * sigmoid_f32(a) * b;
        }
    }
    out
}

fn swiglu_bwd_host(ab: &[f32], dout: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
    let mut dab = vec![0.0f32; rows * 2 * hidden];
    for r in 0..rows {
        let base = r * 2 * hidden;
        let drow = &dout[r * hidden..(r + 1) * hidden];
        for c in 0..hidden {
            let a = ab[base + c];
            let b = ab[base + hidden + c];
            let g = drow[c];
            let sig = sigmoid_f32(a);
            let silu = a * sig;
            let dsilu = sig * (1.0 + a * (1.0 - sig));
            dab[base + c] = g * b * dsilu;
            dab[base + hidden + c] = g * silu;
        }
    }
    dab
}

fn embed_lookup_host(table: &[f32], tokens: &[usize], dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens.len() * dim];
    for (i, &tok) in tokens.iter().enumerate() {
        out[i * dim..(i + 1) * dim].copy_from_slice(&table[tok * dim..(tok + 1) * dim]);
    }
    out
}

// =============================================================================
// 1. Multi-Timescale Recurrent Gated-Delta + Dynamic SwiGLU QAKS Layer
// =============================================================================

/// Native per-token, per-head recurrent signals extracted with ZERO positional features:
/// `x_i^{(l)} = { beta_{i,m}, g_{i,m}, ||v_{i,m}||_2, delta_err_{i,m}, |theta_{i,m}| }`.
#[derive(Clone)]
pub struct RecurrentSignals {
    pub batch: usize,
    pub seq_len: usize,
    pub n_heads: usize,
    /// Packed `[batch, seq_len, n_heads, 5]`:
    /// `[0]=beta, [1]=g, [2]=v_norm, [3]=delta_err, [4]=abs_theta`
    pub feats: Vec<f32>,
}

struct RecLayer {
    dim: usize,
    n_heads: usize,
    key_dim: usize,
    val_dim: usize,
    ffn_hidden: usize,
    train_conv1: bool,

    norm1: Param,
    conv_w0: Param, // 2-tap strictly causal depthwise conv (position-free local token framing)
    conv_w1: Param,
    w_q: Param,    // [n_heads * key_dim, dim]
    w_k: Param,    // [n_heads * key_dim, dim]
    w_v: Param,    // [dim, dim] (n_heads * val_dim = dim)
    w_qaks: Param, // [2 * n_heads, dim]
    b_qaks: Param, // [n_heads]
    w_g: Param,    // [n_heads, dim]
    b_g: Param,    // [n_heads]
    w_beta: Param, // [n_heads, dim]
    b_beta: Param, // [n_heads]
    w_o: Param,    // [dim, dim]

    norm2: Param,
    w12: Param, // [2 * ffn_hidden, dim]
    w3: Param,  // [dim, ffn_hidden]
}

struct RecGrads {
    norm1: Vec<f32>,
    conv_w0: Vec<f32>,
    conv_w1: Vec<f32>,
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_qaks: Vec<f32>,
    b_qaks: Vec<f32>,
    w_g: Vec<f32>,
    b_g: Vec<f32>,
    w_beta: Vec<f32>,
    b_beta: Vec<f32>,
    w_o: Vec<f32>,
    norm2: Vec<f32>,
    w12: Vec<f32>,
    w3: Vec<f32>,
}

struct RecStepTape {
    q: [f32; REC_KEY_DIM],
    inv_q: f32,
    kn: [f32; REC_KEY_DIM],
    inv_kn: f32,
    k_eff: [f32; REC_KEY_DIM],
    inv_u: f32,
    theta: f32,
    th_tanh: f32,
    ga: f32,
    gb: f32,
    raw_g: f32,
    z_g: f32,
    alpha: f32,
    sig_b: f32,
    beta: f32,
    v: Vec<f32>,
    e: Vec<f32>,
    s_prev: Vec<f32>, // [val_dim * key_dim]
    s_post: Vec<f32>, // [val_dim * key_dim]
}

struct RecTape {
    x_in: Vec<f32>,
    h1: Vec<f32>,
    h1_inv: Vec<f32>,
    hc: Vec<f32>,
    steps: Vec<RecStepTape>, // [batch * seq_len * n_heads]
    y_cat: Vec<f32>,
    x_mid: Vec<f32>,
    h2: Vec<f32>,
    h2_inv: Vec<f32>,
    ffn_ab: Vec<f32>,
    ffn_act: Vec<f32>,
}

impl RecLayer {
    fn new(dim: usize, ffn_hidden: usize, conv1_init: f32, train_conv1: bool, rng: &mut Rng) -> Self {
        let n_heads = REC_HEADS;
        let key_dim = REC_KEY_DIM;
        let val_dim = dim / n_heads;
        let std = (1.0 / (dim as f32)).sqrt() * 0.8;
        Self {
            dim,
            n_heads,
            key_dim,
            val_dim,
            ffn_hidden,
            train_conv1,
            norm1: Param::ones(dim),
            conv_w0: Param::ones(dim),
            conv_w1: Param::from_vec(vec![conv1_init; dim]),
            w_q: Param::normal(rng, n_heads * key_dim * dim, std),
            w_k: Param::normal(rng, n_heads * key_dim * dim, std),
            w_v: Param::normal(rng, dim * dim, std),
            w_qaks: Param::normal(rng, 2 * n_heads * dim, std * 0.5),
            b_qaks: Param::zeros(n_heads),
            w_g: Param::normal(rng, n_heads * dim, std * 0.4),
            b_g: Param::zeros(n_heads),
            w_beta: Param::normal(rng, n_heads * dim, std * 0.6),
            b_beta: Param::from_vec(vec![-0.3; n_heads]),
            w_o: Param::normal(rng, dim * dim, std * 0.15),
            norm2: Param::ones(dim),
            w12: Param::normal(rng, 2 * ffn_hidden * dim, std),
            w3: Param::normal(rng, dim * ffn_hidden, (1.0 / (ffn_hidden as f32)).sqrt() * 0.15),
        }
    }

    fn zero_grads(&self) -> RecGrads {
        RecGrads {
            norm1: vec![0.0; self.norm1.w.len()],
            conv_w0: vec![0.0; self.dim],
            conv_w1: vec![0.0; self.dim],
            w_q: vec![0.0; self.w_q.w.len()],
            w_k: vec![0.0; self.w_k.w.len()],
            w_v: vec![0.0; self.w_v.w.len()],
            w_qaks: vec![0.0; self.w_qaks.w.len()],
            b_qaks: vec![0.0; self.n_heads],
            w_g: vec![0.0; self.w_g.w.len()],
            b_g: vec![0.0; self.n_heads],
            w_beta: vec![0.0; self.w_beta.w.len()],
            b_beta: vec![0.0; self.n_heads],
            w_o: vec![0.0; self.w_o.w.len()],
            norm2: vec![0.0; self.dim],
            w12: vec![0.0; self.w12.w.len()],
            w3: vec![0.0; self.w3.w.len()],
        }
    }

    fn step_adamw(&mut self, g: &RecGrads, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.norm1.adamw(&g.norm1, lr, 0.0, step, gscale);
        self.conv_w0.adamw(&g.conv_w0, lr, 0.0, step, gscale);
        if self.train_conv1 {
            self.conv_w1.adamw(&g.conv_w1, lr, 0.0, step, gscale);
        }
        self.w_q.adamw(&g.w_q, lr, wd, step, gscale);
        self.w_k.adamw(&g.w_k, lr, wd, step, gscale);
        self.w_v.adamw(&g.w_v, lr, wd, step, gscale);
        self.w_qaks.adamw(&g.w_qaks, lr, wd, step, gscale);
        self.b_qaks.adamw(&g.b_qaks, lr, 0.0, step, gscale);
        self.w_g.adamw(&g.w_g, lr, wd, step, gscale);
        self.b_g.adamw(&g.b_g, lr, 0.0, step, gscale);
        self.w_beta.adamw(&g.w_beta, lr, wd, step, gscale);
        self.b_beta.adamw(&g.b_beta, lr, 0.0, step, gscale);
        self.w_o.adamw(&g.w_o, lr, wd, step, gscale);
        self.norm2.adamw(&g.norm2, lr, 0.0, step, gscale);
        self.w12.adamw(&g.w12, lr, wd, step, gscale);
        self.w3.adamw(&g.w3, lr, wd, step, gscale);
    }

    fn hash_params(&self, mut h: u64) -> u64 {
        for p in [
            &self.norm1,
            &self.conv_w0,
            &self.conv_w1,
            &self.w_q,
            &self.w_k,
            &self.w_v,
            &self.w_qaks,
            &self.b_qaks,
            &self.w_g,
            &self.b_g,
            &self.w_beta,
            &self.b_beta,
            &self.w_o,
            &self.norm2,
            &self.w12,
            &self.w3,
        ] {
            h = p.fnv1a_hash(h);
        }
        h
    }

    fn forward(
        &self,
        x: &[f32],
        batch: usize,
        seq_len: usize,
        need_tape: bool,
    ) -> (Vec<f32>, RecurrentSignals, Option<RecTape>) {
        let d = self.dim;
        let rows = batch * seq_len;
        let h_cnt = self.n_heads;
        let kd = self.key_dim;
        let vd = self.val_dim;

        let (h1, h1_inv) = rmsnorm_rows_fwd(x, &self.norm1.w, rows, d, 1e-5);

        // Strictly causal 2-tap depthwise conv1d (position-free)
        let mut hc = vec![0.0f32; rows * d];
        for b in 0..batch {
            for t in 0..seq_len {
                let cur = (b * seq_len + t) * d;
                if t == 0 {
                    for c in 0..d {
                        hc[cur + c] = self.conv_w0.w[c] * h1[cur + c];
                    }
                } else {
                    let prev = cur - d;
                    for c in 0..d {
                        hc[cur + c] =
                            self.conv_w0.w[c] * h1[cur + c] + self.conv_w1.w[c] * h1[prev + c];
                    }
                }
            }
        }

        let q_raw = matmul_nt_f32(&hc, &self.w_q.w, rows, d, h_cnt * kd);
        let k_raw = matmul_nt_f32(&hc, &self.w_k.w, rows, d, h_cnt * kd);
        let v_all = matmul_nt_f32(&hc, &self.w_v.w, rows, d, d);
        let qaks_gv = matmul_nt_f32(&hc, &self.w_qaks.w, rows, d, 2 * h_cnt);
        let g_lin = matmul_nt_f32(&hc, &self.w_g.w, rows, d, h_cnt);
        let b_lin = matmul_nt_f32(&hc, &self.w_beta.w, rows, d, h_cnt);

        let mut y_cat = vec![0.0f32; rows * d];
        let mut feats = vec![0.0f32; rows * h_cnt * 5];
        let mut steps = if need_tape {
            Vec::with_capacity(rows * h_cnt)
        } else {
            Vec::new()
        };
        if need_tape {
            for _ in 0..(rows * h_cnt) {
                steps.push(RecStepTape {
                    q: [0.0; REC_KEY_DIM],
                    inv_q: 1.0,
                    kn: [0.0; REC_KEY_DIM],
                    inv_kn: 1.0,
                    k_eff: [0.0; REC_KEY_DIM],
                    inv_u: 1.0,
                    theta: 0.0,
                    th_tanh: 0.0,
                    ga: 0.0,
                    gb: 0.0,
                    raw_g: 0.0,
                    z_g: 0.0,
                    alpha: 1.0,
                    sig_b: 0.5,
                    beta: 1.0,
                    v: Vec::new(),
                    e: Vec::new(),
                    s_prev: Vec::new(),
                    s_post: Vec::new(),
                });
            }
        }

        for b in 0..batch {
            for m in 0..h_cnt {
                let mut s_mat = vec![0.0f32; vd * kd];
                let mut prev_q = [0.0f32; REC_KEY_DIM];
                for t in 0..seq_len {
                    let row = b * seq_len + t;
                    let q_off = row * (h_cnt * kd) + m * kd;
                    let (qv, inv_q) = l2_norm_vec(&q_raw[q_off..q_off + kd], 1e-6);
                    let (knv, inv_kn) = l2_norm_vec(&k_raw[q_off..q_off + kd], 1e-6);

                    let mut q_arr = [0.0f32; REC_KEY_DIM];
                    let mut kn_arr = [0.0f32; REC_KEY_DIM];
                    q_arr.copy_from_slice(&qv);
                    kn_arr.copy_from_slice(&knv);

                    let ga = qaks_gv[row * (2 * h_cnt) + 2 * m];
                    let gb = qaks_gv[row * (2 * h_cnt) + 2 * m + 1];
                    let (k_eff_arr, inv_u, theta, th_tanh) = if t == 0 {
                        (kn_arr, 1.0f32, 0.0f32, 0.0f32)
                    } else {
                        let silu_ga = ga * sigmoid_f32(ga);
                        let z_q = silu_ga * (1.0 + gb) + self.b_qaks.w[m];
                        let th_t = z_q.tanh();
                        let th = 0.5 * PI * th_t;
                        let (sn, cs) = th.sin_cos();
                        let mut u = [0.0f32; REC_KEY_DIM];
                        let mut sq = 1e-6f32;
                        for j in 0..kd {
                            u[j] = cs * kn_arr[j] + sn * prev_q[j];
                            sq += u[j] * u[j];
                        }
                        let inv = 1.0 / sq.sqrt();
                        for j in 0..kd {
                            u[j] *= inv;
                        }
                        (u, inv, th, th_t)
                    };

                    // Parameter-anchored multi-timescale log-decay g_{t,m} < 0
                    let raw_g = g_lin[row * h_cnt + m] + self.b_g.w[m];
                    let z_g = 1.15 * raw_g.tanh();
                    let sp_g = softplus_f32(z_g);
                    let g_val = -ANCHOR_A[m] * sp_g;
                    let alpha = g_val.exp();

                    // Write gate beta_{t,m} in (0, 2)
                    let raw_b = b_lin[row * h_cnt + m] + self.b_beta.w[m];
                    let sig_b = sigmoid_f32(raw_b);
                    let beta = 2.0 * sig_b;

                    let v_off = row * d + m * vd;
                    let v_slice = &v_all[v_off..v_off + vd];
                    let mut v_sq = 0.0f32;
                    for &vv in v_slice {
                        v_sq += vv * vv;
                    }
                    let v_norm = v_sq.sqrt();

                    let s_prev_snapshot = if need_tape { s_mat.clone() } else { Vec::new() };

                    let mut e_vec = vec![0.0f32; vd];
                    let mut err_sq = 0.0f32;
                    for r in 0..vd {
                        let mut v_hat = 0.0f32;
                        for c in 0..kd {
                            s_mat[r * kd + c] *= alpha;
                            v_hat += s_mat[r * kd + c] * k_eff_arr[c];
                        }
                        let er = v_slice[r] - v_hat;
                        e_vec[r] = er;
                        err_sq += er * er;
                    }
                    let delta_err = err_sq.sqrt();

                    for r in 0..vd {
                        let be = beta * e_vec[r];
                        for c in 0..kd {
                            s_mat[r * kd + c] += be * k_eff_arr[c];
                        }
                    }

                    let y_off = row * d + m * vd;
                    for r in 0..vd {
                        let mut acc = 0.0f32;
                        for c in 0..kd {
                            acc += s_mat[r * kd + c] * q_arr[c];
                        }
                        y_cat[y_off + r] = acc;
                    }

                    let f_off = (row * h_cnt + m) * 5;
                    feats[f_off] = beta;
                    feats[f_off + 1] = g_val;
                    feats[f_off + 2] = v_norm;
                    feats[f_off + 3] = delta_err;
                    feats[f_off + 4] = theta.abs();

                    if need_tape {
                        steps[row * h_cnt + m] = RecStepTape {
                            q: q_arr,
                            inv_q,
                            kn: kn_arr,
                            inv_kn,
                            k_eff: k_eff_arr,
                            inv_u,
                            theta,
                            th_tanh,
                            ga,
                            gb,
                            raw_g,
                            z_g,
                            alpha,
                            sig_b,
                            beta,
                            v: v_slice.to_vec(),
                            e: e_vec,
                            s_prev: s_prev_snapshot,
                            s_post: s_mat.clone(),
                        };
                    }

                    prev_q = q_arr;
                }
            }
        }

        let o_proj = matmul_nt_f32(&y_cat, &self.w_o.w, rows, d, d);
        let mut x_mid = vec![0.0f32; rows * d];
        for i in 0..x_mid.len() {
            x_mid[i] = x[i] + o_proj[i];
        }

        let (h2, h2_inv) = rmsnorm_rows_fwd(&x_mid, &self.norm2.w, rows, d, 1e-5);
        let ffn_ab = matmul_nt_f32(&h2, &self.w12.w, rows, d, 2 * self.ffn_hidden);
        let ffn_act = swiglu_fwd_host(&ffn_ab, rows, self.ffn_hidden);
        let ffn_out = matmul_nt_f32(&ffn_act, &self.w3.w, rows, self.ffn_hidden, d);
        let mut x_out = vec![0.0f32; rows * d];
        for i in 0..x_out.len() {
            x_out[i] = x_mid[i] + ffn_out[i];
        }

        let sigs = RecurrentSignals {
            batch,
            seq_len,
            n_heads: h_cnt,
            feats,
        };
        let tape = if need_tape {
            Some(RecTape {
                x_in: x.to_vec(),
                h1,
                h1_inv,
                hc,
                steps,
                y_cat,
                x_mid,
                h2,
                h2_inv,
                ffn_ab,
                ffn_act,
            })
        } else {
            None
        };
        (x_out, sigs, tape)
    }

    fn backward(
        &self,
        tape: &RecTape,
        dx_out: &[f32],
        grads: &mut RecGrads,
        batch: usize,
        seq_len: usize,
    ) -> Vec<f32> {
        let d = self.dim;
        let rows = batch * seq_len;
        let h_cnt = self.n_heads;
        let kd = self.key_dim;
        let vd = self.val_dim;

        // FFN backward
        let dffn_act = matmul_nt_bwd_f32(
            dx_out,
            &tape.ffn_act,
            &self.w3.w,
            &mut grads.w3,
            rows,
            self.ffn_hidden,
            d,
        );
        let dffn_ab = swiglu_bwd_host(&tape.ffn_ab, &dffn_act, rows, self.ffn_hidden);
        let dh2 = matmul_nt_bwd_f32(
            &dffn_ab,
            &tape.h2,
            &self.w12.w,
            &mut grads.w12,
            rows,
            d,
            2 * self.ffn_hidden,
        );
        let mut dx_mid = rmsnorm_rows_bwd(
            &tape.x_mid,
            &tape.h2_inv,
            &self.norm2.w,
            &dh2,
            &mut grads.norm2,
            rows,
            d,
        );
        for i in 0..dx_mid.len() {
            dx_mid[i] += dx_out[i];
        }

        // Output proj backward
        let dy_cat = matmul_nt_bwd_f32(&dx_mid, &tape.y_cat, &self.w_o.w, &mut grads.w_o, rows, d, d);

        let mut dq_raw = vec![0.0f32; rows * h_cnt * kd];
        let mut dk_raw = vec![0.0f32; rows * h_cnt * kd];
        let mut dv_all = vec![0.0f32; rows * d];
        let mut dqaks_gv = vec![0.0f32; rows * 2 * h_cnt];
        let mut dg_lin = vec![0.0f32; rows * h_cnt];
        let mut db_lin = vec![0.0f32; rows * h_cnt];

        for b in 0..batch {
            for m in 0..h_cnt {
                let mut ds = vec![0.0f32; vd * kd];
                let mut dq_from_next = [0.0f32; REC_KEY_DIM];
                for t in (0..seq_len).rev() {
                    let row = b * seq_len + t;
                    let st = &tape.steps[row * h_cnt + m];
                    let y_off = row * d + m * vd;
                    let dy = &dy_cat[y_off..y_off + vd];

                    let mut dq = dq_from_next;
                    for r in 0..vd {
                        for c in 0..kd {
                            ds[r * kd + c] += dy[r] * st.q[c];
                            dq[c] += st.s_post[r * kd + c] * dy[r];
                        }
                    }

                    let mut dbeta = 0.0f32;
                    let mut de = vec![0.0f32; vd];
                    let mut dk_eff = [0.0f32; REC_KEY_DIM];
                    let mut ds_tilde = ds.clone();

                    for r in 0..vd {
                        for c in 0..kd {
                            let dsrc = ds[r * kd + c];
                            dbeta += dsrc * st.e[r] * st.k_eff[c];
                            de[r] += dsrc * st.beta * st.k_eff[c];
                            dk_eff[c] += dsrc * st.beta * st.e[r];
                        }
                    }

                    let v_off = row * d + m * vd;
                    for r in 0..vd {
                        dv_all[v_off + r] = de[r];
                        let dv_hat = -de[r];
                        for c in 0..kd {
                            let s_tilde_rc = st.alpha * st.s_prev[r * kd + c];
                            ds_tilde[r * kd + c] += dv_hat * st.k_eff[c];
                            dk_eff[c] += s_tilde_rc * dv_hat;
                        }
                    }

                    let mut dalpha = 0.0f32;
                    for idx in 0..(vd * kd) {
                        dalpha += ds_tilde[idx] * st.s_prev[idx];
                        ds[idx] = st.alpha * ds_tilde[idx];
                    }

                    // Log-decay & write-gate grads
                    let dg_val = dalpha * st.alpha;
                    let dsp_g = -ANCHOR_A[m] * dg_val;
                    let sig_zg = sigmoid_f32(st.z_g);
                    let th_rg = st.raw_g.tanh();
                    let draw_g = dsp_g * sig_zg * 1.15 * (1.0 - th_rg * th_rg);
                    dg_lin[row * h_cnt + m] = draw_g;
                    grads.b_g[m] += draw_g;

                    let draw_b = dbeta * 2.0 * st.sig_b * (1.0 - st.sig_b);
                    db_lin[row * h_cnt + m] = draw_b;
                    grads.b_beta[m] += draw_b;

                    // Dynamic SwiGLU QAKS backward
                    let dkn_vec = if t == 0 {
                        dq_from_next = [0.0; REC_KEY_DIM];
                        dk_eff.to_vec()
                    } else {
                        let prev_st = &tape.steps[(row - 1) * h_cnt + m];
                        let du = l2_norm_bwd_vec(&st.k_eff, st.inv_u, &dk_eff);
                        let (sn, cs) = st.theta.sin_cos();
                        let mut dkn = vec![0.0f32; kd];
                        let mut dtheta = 0.0f32;
                        for j in 0..kd {
                            dkn[j] = cs * du[j];
                            dq_from_next[j] = sn * du[j];
                            dtheta += du[j] * (-sn * st.kn[j] + cs * prev_st.q[j]);
                        }
                        let dz_q = dtheta * 0.5 * PI * (1.0 - st.th_tanh * st.th_tanh);
                        grads.b_qaks[m] += dz_q;
                        let sig_ga = sigmoid_f32(st.ga);
                        let silu_ga = st.ga * sig_ga;
                        let dsilu_ga = sig_ga * (1.0 + st.ga * (1.0 - sig_ga));
                        dqaks_gv[row * (2 * h_cnt) + 2 * m] = dz_q * (1.0 + st.gb) * dsilu_ga;
                        dqaks_gv[row * (2 * h_cnt) + 2 * m + 1] = dz_q * silu_ga;
                        dkn
                    };

                    let dq_r = l2_norm_bwd_vec(&st.q, st.inv_q, &dq);
                    let dk_r = l2_norm_bwd_vec(&st.kn, st.inv_kn, &dkn_vec);
                    let q_off = row * (h_cnt * kd) + m * kd;
                    dq_raw[q_off..q_off + kd].copy_from_slice(&dq_r);
                    dk_raw[q_off..q_off + kd].copy_from_slice(&dk_r);
                }
            }
        }

        let dhc_q = matmul_nt_bwd_f32(&dq_raw, &tape.hc, &self.w_q.w, &mut grads.w_q, rows, d, h_cnt * kd);
        let dhc_k = matmul_nt_bwd_f32(&dk_raw, &tape.hc, &self.w_k.w, &mut grads.w_k, rows, d, h_cnt * kd);
        let dhc_v = matmul_nt_bwd_f32(&dv_all, &tape.hc, &self.w_v.w, &mut grads.w_v, rows, d, d);
        let dhc_qk = matmul_nt_bwd_f32(&dqaks_gv, &tape.hc, &self.w_qaks.w, &mut grads.w_qaks, rows, d, 2 * h_cnt);
        let dhc_g = matmul_nt_bwd_f32(&dg_lin, &tape.hc, &self.w_g.w, &mut grads.w_g, rows, d, h_cnt);
        let dhc_b = matmul_nt_bwd_f32(&db_lin, &tape.hc, &self.w_beta.w, &mut grads.w_beta, rows, d, h_cnt);

        let mut dhc = vec![0.0f32; rows * d];
        for i in 0..dhc.len() {
            dhc[i] = dhc_q[i] + dhc_k[i] + dhc_v[i] + dhc_qk[i] + dhc_g[i] + dhc_b[i];
        }

        // 2-tap causal depthwise conv backward
        let mut dh1 = vec![0.0f32; rows * d];
        for b in 0..batch {
            for t in 0..seq_len {
                let cur = (b * seq_len + t) * d;
                for c in 0..d {
                    let g = dhc[cur + c];
                    dh1[cur + c] += g * self.conv_w0.w[c];
                    grads.conv_w0[c] += g * tape.h1[cur + c];
                    if t > 0 {
                        let prev = cur - d;
                        dh1[prev + c] += g * self.conv_w1.w[c];
                        grads.conv_w1[c] += g * tape.h1[prev + c];
                    }
                }
            }
        }

        let mut dx = rmsnorm_rows_bwd(
            &tape.x_in,
            &tape.h1_inv,
            &self.norm1.w,
            &dh1,
            &mut grads.norm1,
            rows,
            d,
        );
        for i in 0..dx.len() {
            dx[i] += dx_mid[i];
        }
        dx
    }
}

// =============================================================================
// 2. Gated Attention / Overflow KV-Slot Receiver Layer & Closed-Form LOO (Eq. 2)
// =============================================================================

struct AttnReceiverLayer {
    dim: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    ffn_hidden: usize,

    norm1: Param,
    w_q: Param,    // [dim, dim]
    w_k: Param,    // [n_kv_heads * head_dim, dim]
    w_v: Param,    // [n_kv_heads * head_dim, dim]
    q_norm: Param, // [head_dim]
    k_norm: Param, // [head_dim]
    w_gate: Param, // [n_q_heads, dim]
    b_gate: Param, // [n_q_heads]
    w_o: Param,    // [dim, dim]

    norm2: Param,
    w12: Param,
    w3: Param,
}

struct AttnGrads {
    norm1: Vec<f32>,
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    w_gate: Vec<f32>,
    b_gate: Vec<f32>,
    w_o: Vec<f32>,
    norm2: Vec<f32>,
    w12: Vec<f32>,
    w3: Vec<f32>,
}

/// Full attention forward cache for backprop, closed-form LOO Eq. 2, and SnapKV/KeyDiff probes.
pub struct AttnInspect {
    pub q: Vec<f32>,       // [batch, seq_len, n_q_heads, head_dim]
    pub k_raw: Vec<f32>,   // [batch, seq_len, n_kv_heads, head_dim]
    pub k: Vec<f32>,       // [batch, seq_len, n_kv_heads, head_dim]
    pub v: Vec<f32>,       // [batch, seq_len, n_kv_heads, head_dim]
    pub o_heads: Vec<f32>, // [batch, seq_len, n_q_heads, head_dim] (pre-gate head outputs o_j(t))
    pub o_heads_f64: Vec<f64>,
    pub gate_sig: Vec<f32>,// [batch, seq_len, n_q_heads] (sigma(z_{l,j}(t)))
    pub attn_probs: Vec<f64>, // [batch, n_q_heads, seq_len, seq_len]
    pub r_pre: Vec<f32>,   // [batch, seq_len, dim] = sum_j W_O^{(j)} o_j(t)
    pub r_gated: Vec<f32>, // [batch, seq_len, dim] = sum_j sigma(z_{l,j}(t)) W_O^{(j)} o_j(t)
}

struct AttnTape {
    x_in: Vec<f32>,
    h1: Vec<f32>,
    h1_ks: Vec<f32>,
    h1_inv: Vec<f32>,
    q_pre: Vec<f32>,
    q_inv: Vec<f32>,
    k_pre: Vec<f32>,
    k_inv: Vec<f32>,
    inspect: AttnInspect,
    o_gated: Vec<f32>,
    x_mid: Vec<f32>,
    h2: Vec<f32>,
    h2_inv: Vec<f32>,
    ffn_ab: Vec<f32>,
    ffn_act: Vec<f32>,
}

impl AttnReceiverLayer {
    fn new(
        dim: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        ffn_hidden: usize,
        init_gate_bias: f32,
        w_o_scale: f32,
        rng: &mut Rng,
    ) -> Self {
        let head_dim = dim / n_q_heads;
        let kv_dim = n_kv_heads * head_dim;
        let u_dim = 2 * dim;
        let std = (1.0 / (dim as f32)).sqrt() * 0.8;
        let std_u = (1.0 / (u_dim as f32)).sqrt() * 0.85;
        Self {
            dim,
            n_q_heads,
            n_kv_heads,
            head_dim,
            ffn_hidden,
            norm1: Param::ones(dim),
            w_q: Param::normal(rng, dim * u_dim, std_u),
            w_k: Param::normal(rng, kv_dim * u_dim, std_u),
            w_v: Param::normal(rng, kv_dim * dim, std),
            q_norm: Param::from_vec(vec![2.6; head_dim]),
            k_norm: Param::from_vec(vec![2.6; head_dim]),
            w_gate: Param::normal(rng, n_q_heads * u_dim, std_u * 0.35),
            b_gate: Param::from_vec(vec![init_gate_bias; n_q_heads]),
            w_o: Param::normal(rng, dim * dim, std * w_o_scale),
            norm2: Param::ones(dim),
            w12: Param::normal(rng, 2 * ffn_hidden * dim, std),
            w3: Param::normal(rng, dim * ffn_hidden, (1.0 / (ffn_hidden as f32)).sqrt() * 0.15),
        }
    }

    fn zero_grads(&self) -> AttnGrads {
        AttnGrads {
            norm1: vec![0.0; self.dim],
            w_q: vec![0.0; self.w_q.w.len()],
            w_k: vec![0.0; self.w_k.w.len()],
            w_v: vec![0.0; self.w_v.w.len()],
            q_norm: vec![0.0; self.head_dim],
            k_norm: vec![0.0; self.head_dim],
            w_gate: vec![0.0; self.w_gate.w.len()],
            b_gate: vec![0.0; self.n_q_heads],
            w_o: vec![0.0; self.w_o.w.len()],
            norm2: vec![0.0; self.dim],
            w12: vec![0.0; self.w12.w.len()],
            w3: vec![0.0; self.w3.w.len()],
        }
    }

    fn step_adamw(&mut self, g: &AttnGrads, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.norm1.adamw(&g.norm1, lr, 0.0, step, gscale);
        self.w_q.adamw(&g.w_q, lr, wd, step, gscale);
        self.w_k.adamw(&g.w_k, lr, wd, step, gscale);
        self.w_v.adamw(&g.w_v, lr, wd, step, gscale);
        self.q_norm.adamw(&g.q_norm, lr, 0.0, step, gscale);
        self.k_norm.adamw(&g.k_norm, lr, 0.0, step, gscale);
        self.w_gate.adamw(&g.w_gate, lr, wd, step, gscale);
        self.b_gate.adamw(&g.b_gate, lr, 0.0, step, gscale);
        self.w_o.adamw(&g.w_o, lr, wd, step, gscale);
        self.norm2.adamw(&g.norm2, lr, 0.0, step, gscale);
        self.w12.adamw(&g.w12, lr, wd, step, gscale);
        self.w3.adamw(&g.w3, lr, wd, step, gscale);
    }

    fn hash_params(&self, mut h: u64) -> u64 {
        for p in [
            &self.norm1,
            &self.w_q,
            &self.w_k,
            &self.w_v,
            &self.q_norm,
            &self.k_norm,
            &self.w_gate,
            &self.b_gate,
            &self.w_o,
            &self.norm2,
            &self.w12,
            &self.w3,
        ] {
            h = p.fnv1a_hash(h);
        }
        h
    }

    /// Forward pass with optional per-(batch, kv_head, token_pos) retention mask `kv_mask`.
    /// When `kv_mask` is `Some((prefill_len, mask))`, for queries `t >= prefill_len` (or any `t`),
    /// KV entry `i < prefill_len` in KV head `h` is active iff `mask[(b * n_kv_heads + h) * prefill_len + i]`.
    fn forward(
        &self,
        x: &[f32],
        batch: usize,
        seq_len: usize,
        kv_mask: Option<(usize, &[bool])>,
        need_tape: bool,
        need_inspect: bool,
    ) -> (Vec<f32>, Option<AttnInspect>, Option<AttnTape>) {
        let d = self.dim;
        let rows = batch * seq_len;
        let hq = self.n_q_heads;
        let hkv = self.n_kv_heads;
        let hd = self.head_dim;
        let kv_dim = hkv * hd;
        let group = hq / hkv;
        let scale = 1.0 / (hd as f32).sqrt();

        let (h1, h1_inv) = rmsnorm_rows_fwd(x, &self.norm1.w, rows, d, 1e-5);
        // Causal 2-tap KeyShift `[h1[t], h1[t-1]]` (width `2 * d`, position-free, zero positional features)
        // binds `[VAR_k, VAL_v]` into KV slot `i` (`VAL_v`) and `[QUERY, VAR_k]` into query `t` (`VAR_k`),
        // while `V(i)` projects strictly from `h1[i]` so evicting slot `i` removes `VAL_v` completely.
        let u_dim = 2 * d;
        let mut h1_ks = vec![0.0f32; rows * u_dim];
        for b in 0..batch {
            for t in 0..seq_len {
                let cur_h = (b * seq_len + t) * d;
                let cur_u = (b * seq_len + t) * u_dim;
                h1_ks[cur_u..cur_u + d].copy_from_slice(&h1[cur_h..cur_h + d]);
                if t > 0 {
                    let prev_h = cur_h - d;
                    h1_ks[cur_u + d..cur_u + u_dim].copy_from_slice(&h1[prev_h..prev_h + d]);
                }
            }
        }
        let q_pre = matmul_nt_f32(&h1_ks, &self.w_q.w, rows, u_dim, d);
        let k_pre = matmul_nt_f32(&h1_ks, &self.w_k.w, rows, u_dim, kv_dim);
        let v = matmul_nt_f32(&h1, &self.w_v.w, rows, d, kv_dim);

        let (q, q_inv) = rmsnorm_rows_fwd(&q_pre, &self.q_norm.w, rows * hq, hd, 1e-5);
        let (k, k_inv) = rmsnorm_rows_fwd(&k_pre, &self.k_norm.w, rows * hkv, hd, 1e-5);

        let gate_lin = matmul_nt_f32(&h1_ks, &self.w_gate.w, rows, u_dim, hq);
        let mut gate_sig = vec![0.0f32; rows * hq];
        for r in 0..rows {
            for j in 0..hq {
                gate_sig[r * hq + j] = sigmoid_f32(gate_lin[r * hq + j] + self.b_gate.w[j]);
            }
        }

        let store_probs = need_tape || need_inspect;
        let mut attn_probs = if store_probs {
            vec![0.0f64; batch * hq * seq_len * seq_len]
        } else {
            Vec::new()
        };
        let mut o_heads = vec![0.0f32; rows * d];
        let mut o_heads_f64 = if store_probs {
            vec![0.0f64; rows * d]
        } else {
            Vec::new()
        };
        let mut o_gated = vec![0.0f32; rows * d];

        for b in 0..batch {
            for j in 0..hq {
                let h = j / group;
                for t in 0..seq_len {
                    let q_off = ((b * seq_len + t) * hq + j) * hd;
                    let q_slice = &q[q_off..q_off + hd];
                    let mut max_s = f32::NEG_INFINITY;
                    let mut scores = vec![f32::NEG_INFINITY; t + 1];

                    for i in 0..=t {
                        if let Some((pref_len, msk)) = kv_mask {
                            // Eviction applies at the end of prefill: queries t >= pref_len only see retained prefill keys,
                            // or if pref_len == seq_len (explicit single-entry LOO deletion test!), all queries t see mask.
                            let apply_mask = if pref_len == seq_len {
                                i < pref_len
                            } else {
                                t >= pref_len && i < pref_len
                            };
                            if apply_mask && !msk[(b * hkv + h) * pref_len + i] {
                                continue;
                            }
                        }
                        let k_off = ((b * seq_len + i) * hkv + h) * hd;
                        let mut dot = 0.0f32;
                        for c in 0..hd {
                            dot += q_slice[c] * k[k_off + c];
                        }
                        let sc = dot * scale;
                        scores[i] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }

                    let o_off = ((b * seq_len + t) * hq + j) * hd;
                    let g_val = gate_sig[(b * seq_len + t) * hq + j];
                    if max_s.is_finite() {
                        let mut exp_v = vec![0.0f64; t + 1];
                        let mut sum_e = 0.0f64;
                        for i in 0..=t {
                            if scores[i].is_finite() {
                                let e = ((scores[i] - max_s) as f64).exp();
                                exp_v[i] = e;
                                sum_e += e;
                            }
                        }
                        let inv_s = 1.0 / sum_e.max(1e-30);
                        let mut o_acc = vec![0.0f64; hd];
                        for i in 0..=t {
                            let p64 = exp_v[i] * inv_s;
                            if store_probs {
                                attn_probs[((b * hq + j) * seq_len + t) * seq_len + i] = p64;
                            }
                            if p64 > 0.0 {
                                let v_off = ((b * seq_len + i) * hkv + h) * hd;
                                for c in 0..hd {
                                    o_acc[c] += p64 * (v[v_off + c] as f64);
                                }
                            }
                        }
                        for c in 0..hd {
                            if store_probs {
                                o_heads_f64[o_off + c] = o_acc[c];
                            }
                            o_heads[o_off + c] = o_acc[c] as f32;
                        }
                    }
                    for c in 0..hd {
                        o_gated[o_off + c] = g_val * o_heads[o_off + c];
                    }
                }
            }
        }

        let r_gated = matmul_nt_f32(&o_gated, &self.w_o.w, rows, d, d);
        let r_pre = if need_inspect {
            matmul_nt_f32(&o_heads, &self.w_o.w, rows, d, d)
        } else {
            Vec::new()
        };

        let mut x_mid = vec![0.0f32; rows * d];
        for i in 0..x_mid.len() {
            x_mid[i] = x[i] + r_gated[i];
        }

        let (h2, h2_inv) = rmsnorm_rows_fwd(&x_mid, &self.norm2.w, rows, d, 1e-5);
        let ffn_ab = matmul_nt_f32(&h2, &self.w12.w, rows, d, 2 * self.ffn_hidden);
        let ffn_act = swiglu_fwd_host(&ffn_ab, rows, self.ffn_hidden);
        let ffn_out = matmul_nt_f32(&ffn_act, &self.w3.w, rows, self.ffn_hidden, d);
        let mut x_out = vec![0.0f32; rows * d];
        for i in 0..x_out.len() {
            x_out[i] = x_mid[i] + ffn_out[i];
        }

        let inspect = if need_inspect || need_tape {
            Some(AttnInspect {
                q,
                k_raw: k_pre.clone(),
                k,
                v,
                o_heads,
                o_heads_f64,
                gate_sig,
                attn_probs,
                r_pre,
                r_gated,
            })
        } else {
            None
        };

        let tape = if need_tape {
            let ins = inspect.clone_for_tape();
            Some(AttnTape {
                x_in: x.to_vec(),
                h1,
                h1_ks,
                h1_inv,
                q_pre,
                q_inv,
                k_pre,
                k_inv,
                inspect: ins,
                o_gated,
                x_mid,
                h2,
                h2_inv,
                ffn_ab,
                ffn_act,
            })
        } else {
            None
        };

        (x_out, if need_inspect { inspect } else { None }, tape)
    }

    fn backward(
        &self,
        tape: &AttnTape,
        dx_out: &[f32],
        grads: &mut AttnGrads,
        batch: usize,
        seq_len: usize,
        gate_l1_weight: f32,
    ) -> Vec<f32> {
        let d = self.dim;
        let rows = batch * seq_len;
        let hq = self.n_q_heads;
        let hkv = self.n_kv_heads;
        let hd = self.head_dim;
        let kv_dim = hkv * hd;
        let group = hq / hkv;
        let scale = 1.0 / (hd as f32).sqrt();

        // FFN backward
        let dffn_act = matmul_nt_bwd_f32(
            dx_out,
            &tape.ffn_act,
            &self.w3.w,
            &mut grads.w3,
            rows,
            self.ffn_hidden,
            d,
        );
        let dffn_ab = swiglu_bwd_host(&tape.ffn_ab, &dffn_act, rows, self.ffn_hidden);
        let dh2 = matmul_nt_bwd_f32(
            &dffn_ab,
            &tape.h2,
            &self.w12.w,
            &mut grads.w12,
            rows,
            d,
            2 * self.ffn_hidden,
        );
        let mut dx_mid = rmsnorm_rows_bwd(
            &tape.x_mid,
            &tape.h2_inv,
            &self.norm2.w,
            &dh2,
            &mut grads.norm2,
            rows,
            d,
        );
        for i in 0..dx_mid.len() {
            dx_mid[i] += dx_out[i];
        }

        let do_gated = matmul_nt_bwd_f32(&dx_mid, &tape.o_gated, &self.w_o.w, &mut grads.w_o, rows, d, d);

        let mut do_heads = vec![0.0f32; rows * d];
        let mut dgate_lin = vec![0.0f32; rows * hq];
        let l2_scale = gate_l1_weight / ((rows * hq) as f32);
        for r in 0..rows {
            for j in 0..hq {
                let g = tape.inspect.gate_sig[r * hq + j];
                let base = (r * hq + j) * hd;
                let mut dot = 0.0f32;
                for c in 0..hd {
                    do_heads[base + c] = do_gated[base + c] * g;
                    dot += do_gated[base + c] * tape.inspect.o_heads[base + c];
                }
                let dg_sig = dot + l2_scale * g;
                let dz = dg_sig * g * (1.0 - g);
                dgate_lin[r * hq + j] = dz;
                grads.b_gate[j] += dz;
            }
        }

        let mut dq = vec![0.0f32; rows * d];
        let mut dk = vec![0.0f32; rows * kv_dim];
        let mut dv = vec![0.0f32; rows * kv_dim];

        for b in 0..batch {
            for j in 0..hq {
                let h = j / group;
                for t in 0..seq_len {
                    let o_off = ((b * seq_len + t) * hq + j) * hd;
                    let doh = &do_heads[o_off..o_off + hd];
                    let oh = &tape.inspect.o_heads[o_off..o_off + hd];
                    let mut di = 0.0f32;
                    for c in 0..hd {
                        di += doh[c] * oh[c];
                    }
                    for i in 0..=t {
                        let p = tape.inspect.attn_probs[((b * hq + j) * seq_len + t) * seq_len + i] as f32;
                        if p == 0.0 {
                            continue;
                        }
                        let kv_off = ((b * seq_len + i) * hkv + h) * hd;
                        let mut dp = 0.0f32;
                        for c in 0..hd {
                            dp += doh[c] * tape.inspect.v[kv_off + c];
                            dv[kv_off + c] += p * doh[c];
                        }
                        let ds = p * (dp - di) * scale;
                        for c in 0..hd {
                            dq[o_off + c] += ds * tape.inspect.k[kv_off + c];
                            dk[kv_off + c] += ds * tape.inspect.q[o_off + c];
                        }
                    }
                }
            }
        }

        let dq_pre = rmsnorm_rows_bwd(
            &tape.q_pre,
            &tape.q_inv,
            &self.q_norm.w,
            &dq,
            &mut grads.q_norm,
            rows * hq,
            hd,
        );
        let dk_pre = rmsnorm_rows_bwd(
            &tape.k_pre,
            &tape.k_inv,
            &self.k_norm.w,
            &dk,
            &mut grads.k_norm,
            rows * hkv,
            hd,
        );

        let u_dim = 2 * d;
        let dh1_q = matmul_nt_bwd_f32(&dq_pre, &tape.h1_ks, &self.w_q.w, &mut grads.w_q, rows, u_dim, d);
        let dh1_k = matmul_nt_bwd_f32(&dk_pre, &tape.h1_ks, &self.w_k.w, &mut grads.w_k, rows, u_dim, kv_dim);
        let dh1_v = matmul_nt_bwd_f32(&dv, &tape.h1, &self.w_v.w, &mut grads.w_v, rows, d, kv_dim);
        let dh1_g = matmul_nt_bwd_f32(&dgate_lin, &tape.h1_ks, &self.w_gate.w, &mut grads.w_gate, rows, u_dim, hq);

        let mut dh1 = dh1_v;
        for b in 0..batch {
            for t in 0..seq_len {
                let cur_h = (b * seq_len + t) * d;
                let cur_u = (b * seq_len + t) * u_dim;
                for c in 0..d {
                    dh1[cur_h + c] += dh1_q[cur_u + c] + dh1_k[cur_u + c] + dh1_g[cur_u + c];
                }
                if t > 0 {
                    let prev_h = cur_h - d;
                    for c in 0..d {
                        dh1[prev_h + c] += dh1_q[cur_u + d + c] + dh1_k[cur_u + d + c] + dh1_g[cur_u + d + c];
                    }
                }
            }
        }

        let mut dx = rmsnorm_rows_bwd(
            &tape.x_in,
            &tape.h1_inv,
            &self.norm1.w,
            &dh1,
            &mut grads.norm1,
            rows,
            d,
        );
        for i in 0..dx.len() {
            dx[i] += dx_mid[i];
        }
        dx
    }

    /// Exact closed-form single-pass Leave-One-Out (LOO) continuation perturbation (Eq. 2 of GateSight):
    /// `Delta r(t, i) = sum_{j in Q(h)} [a_j(t, i) / (1 - a_j(t, i))] W_O^{(j)} (v_i - o_j(t))`
    /// (when `include_output_gate == false`, matching Eq. 2 verbatim on `r_pre(t)`;
    ///  when `include_output_gate == true`, weights each query head `j` by `sigma(z_{l,j}(t))` matching `r_gated(t)`).
    fn closed_form_loo_delta_r(
        &self,
        ins: &AttnInspect,
        b: usize,
        seq_len: usize,
        kv_head: usize,
        key_idx: usize,
        query_t: usize,
        include_output_gate: bool,
    ) -> Vec<f32> {
        let d = self.dim;
        let hq = self.n_q_heads;
        let hkv = self.n_kv_heads;
        let hd = self.head_dim;
        let group = hq / hkv;

        let mut delta_r = vec![0.0f32; d];
        if key_idx > query_t {
            return delta_r;
        }
        let v_off = ((b * seq_len + key_idx) * hkv + kv_head) * hd;
        let v_i = &ins.v[v_off..v_off + hd];

        for g_idx in 0..group {
            let j = kv_head * group + g_idx;
            let a64 = ins.attn_probs[((b * hq + j) * seq_len + query_t) * seq_len + key_idx] as f64;
            if a64 <= 0.0 || a64 >= 1.0 - 1e-7 {
                continue;
            }
            let gate_mult = if include_output_gate {
                ins.gate_sig[(b * seq_len + query_t) * hq + j] as f64
            } else {
                1.0
            };
            let ratio = (a64 / (1.0 - a64)) * gate_mult;
            let o_off = ((b * seq_len + query_t) * hq + j) * hd;
            let o_j = &ins.o_heads_f64[o_off..o_off + hd];

            let mut diff = [0.0f64; 32];
            for c in 0..hd {
                diff[c] = ratio * ((v_i[c] as f64) - o_j[c]);
            }
            // W_O is [dim, dim] row-major: row `out_r`, col `j * hd + c`
            let col_base = j * hd;
            for out_r in 0..d {
                let w_row = &self.w_o.w[out_r * d + col_base..out_r * d + col_base + hd];
                let mut acc = 0.0f64;
                for c in 0..hd {
                    acc += (w_row[c] as f64) * diff[c];
                }
                delta_r[out_r] += acc as f32;
            }
        }
        delta_r
    }

    /// Computes `U(h, i) = max_{t in cont_start..seq_len} ||Delta r(t, i)||_2` for all `i in 0..cont_start`.
    fn closed_form_loo_utility(
        &self,
        ins: &AttnInspect,
        b: usize,
        seq_len: usize,
        cont_start: usize,
        kv_head: usize,
    ) -> Vec<f32> {
        let mut util = vec![0.0f32; cont_start];
        for i in 0..cont_start {
            let mut max_norm = 0.0f32;
            for t in cont_start..seq_len {
                let dr = self.closed_form_loo_delta_r(ins, b, seq_len, kv_head, i, t, false);
                let mut sq = 0.0f32;
                for &v in &dr {
                    sq += v * v;
                }
                let nrm = sq.sqrt();
                if nrm > max_norm {
                    max_norm = nrm;
                }
            }
            util[i] = max_norm;
        }
        util
    }
}

trait CloneInspectOpt {
    fn clone_for_tape(&self) -> AttnInspect;
}

impl CloneInspectOpt for Option<AttnInspect> {
    fn clone_for_tape(&self) -> AttnInspect {
        let s = self.as_ref().unwrap();
        AttnInspect {
            q: s.q.clone(),
            k_raw: s.k_raw.clone(),
            k: s.k.clone(),
            v: s.v.clone(),
            o_heads: s.o_heads.clone(),
            o_heads_f64: s.o_heads_f64.clone(),
            gate_sig: s.gate_sig.clone(),
            attn_probs: s.attn_probs.clone(),
            r_pre: s.r_pre.clone(),
            r_gated: s.r_gated.clone(),
        }
    }
}

// =============================================================================
// 3. Interleaved Hybrid Backbone ([R0, A1, R2, A3, R4, A5])
// =============================================================================

pub struct HybridBackbone {
    vocab_size: usize,
    dim: usize,
    rec_layers: Vec<RecLayer>,         // 3 recurrent layers: R0, R2, R4
    attn_layers: Vec<AttnReceiverLayer>, // 3 gated attention receiver layers: A1, A3, A5
    w_emb: Param,                      // [vocab_size, dim]
    norm_f: Param,                     // [dim]
    w_head: Param,                     // [vocab_size, dim]
}

pub struct HybridForwardInspect {
    pub logits: Vec<f32>,
    pub rec_signals: Vec<RecurrentSignals>, // len = 3
    pub attn_inspects: Vec<AttnInspect>,    // len = 3
}

impl HybridBackbone {
    fn new(vocab_size: usize, dim: usize, rng: &mut Rng) -> Self {
        let ffn_hidden = 2 * dim;
        let rec_layers = vec![
            RecLayer::new(dim, ffn_hidden, 0.35, true, rng),
            RecLayer::new(dim, ffn_hidden, 0.0, false, rng),
            RecLayer::new(dim, ffn_hidden, 0.0, false, rng),
        ];
        // Zero/small-init W_O preserves clean residual stream at step 0; A1 wide-open primary global receiver, A3 & A5 sparse low-gate receivers
        let attn_layers = vec![
            AttnReceiverLayer::new(dim, 4, 2, ffn_hidden, 1.80, 0.65, rng),
            AttnReceiverLayer::new(dim, 4, 2, ffn_hidden, -2.60, 0.03, rng),
            AttnReceiverLayer::new(dim, 4, 2, ffn_hidden, -3.80, 0.03, rng),
        ];
        let std = (1.0 / (dim as f32)).sqrt() * 0.8;
        Self {
            vocab_size,
            dim,
            rec_layers,
            attn_layers,
            w_emb: Param::normal(rng, vocab_size * dim, 0.85),
            norm_f: Param::ones(dim),
            w_head: Param::normal(rng, vocab_size * dim, std),
        }
    }

    /// 64-bit FNV-1a checksum over every single backbone weight tensor (verifies 100% frozen post-hoc guarantee).
    fn param_fingerprint(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        h = self.w_emb.fnv1a_hash(h);
        h = self.norm_f.fnv1a_hash(h);
        h = self.w_head.fnv1a_hash(h);
        for r in &self.rec_layers {
            h = r.hash_params(h);
        }
        for a in &self.attn_layers {
            h = a.hash_params(h);
        }
        h
    }

    /// Read-only inference / inspection pass with optional per-attention-layer KV eviction masks.
    fn forward_eval(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        layer_kv_masks: Option<(usize, &[Vec<bool>])>,
        need_inspect: bool,
    ) -> HybridForwardInspect {
        let d = self.dim;
        let rows = batch * seq_len;
        let mut x = embed_lookup_host(&self.w_emb.w, tokens, d);

        let mut rec_signals = Vec::with_capacity(3);
        let mut attn_inspects = Vec::with_capacity(3);

        for stage in 0..3 {
            let (x_rec, sig, _) = self.rec_layers[stage].forward(&x, batch, seq_len, false);
            rec_signals.push(sig);
            let msk_opt = layer_kv_masks.map(|(pref_len, masks)| (pref_len, masks[stage].as_slice()));
            let (x_att, ins_opt, _) =
                self.attn_layers[stage].forward(&x_rec, batch, seq_len, msk_opt, false, need_inspect);
            if let Some(ins) = ins_opt {
                attn_inspects.push(ins);
            }
            x = x_att;
        }

        let (hf, _) = rmsnorm_rows_fwd(&x, &self.norm_f.w, rows, d, 1e-5);
        let logits = matmul_nt_f32(&hf, &self.w_head.w, rows, d, self.vocab_size);
        HybridForwardInspect {
            logits,
            rec_signals,
            attn_inspects,
        }
    }

    /// One full end-to-end pretraining step (weighted causal LM cross-entropy + uniform L1 gate sparsity).
    fn train_step(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        loss_weights: &[f32],
        batch: usize,
        seq_len: usize,
        lr: f32,
        wd: f32,
        gate_l1_weight: f32,
        step: usize,
    ) -> f32 {
        let d = self.dim;
        let v = self.vocab_size;
        let rows = batch * seq_len;

        let mut x = embed_lookup_host(&self.w_emb.w, tokens, d);

        let mut rec_tapes = Vec::with_capacity(3);
        let mut attn_tapes = Vec::with_capacity(3);

        // Depth-progressive stochastic KV-drop during pretraining:
        // - When all 3 receiver layers drop KV (step % 5 == 0), recurrent slow heads (tau_{1/2} >= 256)
        //   receive direct gradient pressure to anticipate and write salient bindings.
        // - Shallow receiver A1 drops long-range KV more frequently than deep receiver A5, endogenously
        //   producing heterogeneous output-gate utilization (w_1 << w_3 < w_5) as observed in hybrid LLMs.
        let mut sink_only_mask = vec![false; batch * 2 * seq_len];
        for b in 0..batch {
            for h in 0..2 {
                sink_only_mask[(b * 2 + h) * seq_len] = true;
            }
        }

        for stage in 0..3 {
            let (x_rec, _, rt) = self.rec_layers[stage].forward(&x, batch, seq_len, true);
            rec_tapes.push(rt.unwrap());
            let drop_stage = if stage > 0 {
                true
            } else {
                (step % 4) == 0 && step < 260
            };
            let msk_arg = if drop_stage {
                Some((seq_len, sink_only_mask.as_slice()))
            } else {
                None
            };
            let (x_att, _, at) =
                self.attn_layers[stage].forward(&x_rec, batch, seq_len, msk_arg, true, false);
            attn_tapes.push(at.unwrap());
            x = x_att;
        }

        let (hf, hf_inv) = rmsnorm_rows_fwd(&x, &self.norm_f.w, rows, d, 1e-5);
        let logits = matmul_nt_f32(&hf, &self.w_head.w, rows, d, v);

        // Weighted Cross-Entropy loss & dlogits
        let weight_sum: f32 = loss_weights.iter().sum::<f32>().max(1e-6);
        let mut dlogits = vec![0.0f32; rows * v];
        let mut ce_loss = 0.0f32;
        for r in 0..rows {
            let w_r = loss_weights[r] / weight_sum;
            if w_r == 0.0 {
                continue;
            }
            let lr_slice = &logits[r * v..(r + 1) * v];
            let mut mx = f32::NEG_INFINITY;
            for &val in lr_slice {
                if val > mx {
                    mx = val;
                }
            }
            let mut sm = 0.0f32;
            for c in 0..v {
                let e = (lr_slice[c] - mx).exp();
                dlogits[r * v + c] = e;
                sm += e;
            }
            let tgt = targets[r];
            ce_loss += w_r * (mx + sm.ln() - lr_slice[tgt]);
            let inv_sm = 1.0 / sm;
            for c in 0..v {
                let p = dlogits[r * v + c] * inv_sm;
                dlogits[r * v + c] = w_r * (p - if c == tgt { 1.0 } else { 0.0 });
            }
        }

        let mut dw_head = vec![0.0f32; v * d];
        let dhf = matmul_nt_bwd_f32(&dlogits, &hf, &self.w_head.w, &mut dw_head, rows, d, v);
        let mut dnorm_f = vec![0.0f32; d];
        let mut dx = rmsnorm_rows_bwd(&x, &hf_inv, &self.norm_f.w, &dhf, &mut dnorm_f, rows, d);

        let mut rec_grads: Vec<RecGrads> = self.rec_layers.iter().map(|l| l.zero_grads()).collect();
        let mut attn_grads: Vec<AttnGrads> = self.attn_layers.iter().map(|l| l.zero_grads()).collect();

        for stage in (0..3).rev() {
            let dx_rec = self.attn_layers[stage].backward(
                &attn_tapes[stage],
                &dx,
                &mut attn_grads[stage],
                batch,
                seq_len,
                gate_l1_weight,
            );
            dx = self.rec_layers[stage].backward(
                &rec_tapes[stage],
                &dx_rec,
                &mut rec_grads[stage],
                batch,
                seq_len,
            );
        }

        let mut dw_emb = vec![0.0f32; v * d];
        for r in 0..rows {
            let tok = tokens[r];
            let dst = &mut dw_emb[tok * d..(tok + 1) * d];
            let src = &dx[r * d..(r + 1) * d];
            for c in 0..d {
                dst[c] += src[c];
            }
        }

        self.w_head.adamw(&dw_head, lr, wd, step, 1.0);
        self.norm_f.adamw(&dnorm_f, lr, 0.0, step, 1.0);
        self.w_emb.adamw(&dw_emb, lr, wd, step, 1.0);
        for stage in 0..3 {
            self.rec_layers[stage].step_adamw(&rec_grads[stage], lr, wd, step, 1.0);
            self.attn_layers[stage].step_adamw(&attn_grads[stage], lr, wd, step, 1.0);
        }

        ce_loss
    }
}

// =============================================================================
// 4. `GateSight` Position-Free Cross-Memory MLP & Gate-Proportional Budget Solver
// =============================================================================

/// Lightweight position-free per-head GELU-sigmoid MLP (`d_in -> 32 -> 1`) trained post-hoc
/// on frozen native recurrent features `x_i^{(l)} = {beta, g, ||v||, delta_err, |theta|}`.
#[derive(Clone)]
pub struct GateSightMlp {
    pub d_in: usize,
    pub hidden: usize,
    pub feat_mean: Vec<f32>,
    pub feat_inv_std: Vec<f32>,
    w1: Param, // [hidden, d_in]
    b1: Param, // [hidden]
    w2: Param, // [hidden]
    b2: Param, // [1]
}

pub struct GateSightMlpGrads {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: f32,
}

impl GateSightMlp {
    pub fn new(d_in: usize, hidden: usize, rng: &mut Rng) -> Self {
        let std1 = (2.0 / (d_in as f32)).sqrt() * 0.5;
        let std2 = (1.0 / (hidden as f32)).sqrt() * 0.5;
        Self {
            d_in,
            hidden,
            feat_mean: vec![0.0; d_in],
            feat_inv_std: vec![1.0; d_in],
            w1: Param::normal(rng, hidden * d_in, std1),
            b1: Param::zeros(hidden),
            w2: Param::normal(rng, hidden, std2),
            b2: Param::zeros(1),
        }
    }

    pub fn calibrate_standardizer(&mut self, samples: &[Vec<f32>]) {
        if samples.is_empty() {
            return;
        }
        let n = samples.len() as f64;
        let mut mean = vec![0.0f64; self.d_in];
        for s in samples {
            for c in 0..self.d_in {
                mean[c] += s[c] as f64;
            }
        }
        for c in 0..self.d_in {
            mean[c] /= n;
            self.feat_mean[c] = mean[c] as f32;
        }
        let mut var = vec![0.0f64; self.d_in];
        for s in samples {
            for c in 0..self.d_in {
                let df = (s[c] as f64) - mean[c];
                var[c] += df * df;
            }
        }
        for c in 0..self.d_in {
            let std = (var[c] / n + 1e-6).sqrt();
            self.feat_inv_std[c] = (1.0 / std) as f32;
        }
    }

    #[inline]
    pub fn predict_prob(&self, raw_x: &[f32]) -> f32 {
        let logit = self.forward_logit(raw_x).0;
        sigmoid_f32(logit)
    }

    fn forward_logit(&self, raw_x: &[f32]) -> (f32, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut x_norm = vec![0.0f32; self.d_in];
        for c in 0..self.d_in {
            x_norm[c] = (raw_x[c] - self.feat_mean[c]) * self.feat_inv_std[c];
        }
        let mut z1 = vec![0.0f32; self.hidden];
        let mut a1 = vec![0.0f32; self.hidden];
        let mut logit = self.b2.w[0];
        for h in 0..self.hidden {
            let wrow = &self.w1.w[h * self.d_in..(h + 1) * self.d_in];
            let mut acc = self.b1.w[h];
            for c in 0..self.d_in {
                acc += wrow[c] * x_norm[c];
            }
            z1[h] = acc;
            let act = gelu_f32(acc);
            a1[h] = act;
            logit += self.w2.w[h] * act;
        }
        (logit, x_norm, z1, a1)
    }

    /// Computes BCE loss & exact analytical gradients over a batch of `(x, target_u in [0, 1])`.
    pub fn bce_loss_and_grads(&self, xs: &[Vec<f32>], targets: &[f32]) -> (f32, GateSightMlpGrads) {
        let inv_n = 1.0 / (xs.len().max(1) as f32);
        let mut grads = GateSightMlpGrads {
            w1: vec![0.0; self.hidden * self.d_in],
            b1: vec![0.0; self.hidden],
            w2: vec![0.0; self.hidden],
            b2: 0.0,
        };
        let mut loss_sum = 0.0f64;

        for (x, &y) in xs.iter().zip(targets.iter()) {
            let (z, x_norm, z1, a1) = self.forward_logit(x);
            // Stable BCE: max(z, 0) - z * y + ln(1 + exp(-|z|))
            let bce = z.max(0.0) - z * y + (1.0 + (-z.abs()).exp()).ln();
            loss_sum += (bce as f64) * (inv_n as f64);

            let p = sigmoid_f32(z);
            let dz = (p - y) * inv_n;
            grads.b2 += dz;
            for h in 0..self.hidden {
                grads.w2[h] += dz * a1[h];
                let da1 = dz * self.w2.w[h];
                let dz1 = gelu_bwd_f32(z1[h], da1);
                grads.b1[h] += dz1;
                let wrow = &mut grads.w1[h * self.d_in..(h + 1) * self.d_in];
                for c in 0..self.d_in {
                    wrow[c] += dz1 * x_norm[c];
                }
            }
        }
        (loss_sum as f32, grads)
    }

    pub fn step_adamw(&mut self, g: &GateSightMlpGrads, lr: f32, wd: f32, step: usize) {
        self.w1.adamw(&g.w1, lr, wd, step, 1.0);
        self.b1.adamw(&g.b1, lr, 0.0, step, 1.0);
        self.w2.adamw(&g.w2, lr, wd, step, 1.0);
        self.b2.adamw(&[g.b2], lr, 0.0, step, 1.0);
    }
}

/// Extracts position-free cross-memory feature vector `x_i^{(l)}` for attention stage `attn_stage in 0..3`
/// by concatenating `{beta_{i,m}, g_{i,m}, ||v_{i,m}||, delta_err_{i,m}, |theta_{i,m}|}` across all
/// preceding recurrent layers `0..=attn_stage`.
fn extract_cross_memory_features(
    rec_signals: &[RecurrentSignals],
    attn_stage: usize,
    b: usize,
    token_idx: usize,
) -> Vec<f32> {
    let n_prec_layers = attn_stage + 1;
    let mut out = Vec::with_capacity(n_prec_layers * REC_HEADS * 5);
    for rl in 0..n_prec_layers {
        let sig = &rec_signals[rl];
        let row = b * sig.seq_len + token_idx;
        let start = row * sig.n_heads * 5;
        let end = start + sig.n_heads * 5;
        out.extend_from_slice(&sig.feats[start..end]);
    }
    out
}

/// Bounded Gate-Proportional Cross-Layer Allocation Solver (GateSight Section 3.3):
/// Solves `b_l = K_l - n_prot = clip(lambda * w_l, k_min, n - n_prot)` via water-filling bisection
/// followed by bounded largest-remainder rounding so `sum_l (K_l - n_prot) == total_budget_b`
/// and `k_min <= K_l - n_prot <= n - n_prot` for every layer `l`.
pub fn solve_gate_proportional_budgets(
    gate_weights: &[f32],
    n_seq: usize,
    n_prot: usize,
    k_min: usize,
    total_budget_b: usize,
) -> (Vec<usize>, f64) {
    let n_layers = gate_weights.len();
    assert!(n_seq >= n_prot, "n_seq must be >= n_prot");
    let c_max = n_seq - n_prot;
    assert!(k_min <= c_max, "k_min must be <= n - n_prot");
    assert!(
        total_budget_b >= n_layers * k_min && total_budget_b <= n_layers * c_max,
        "total_budget_b={} out of feasible range [{}, {}]",
        total_budget_b,
        n_layers * k_min,
        n_layers * c_max
    );

    if total_budget_b == n_layers * k_min {
        return (vec![k_min; n_layers], 0.0);
    }
    if total_budget_b == n_layers * c_max {
        return (vec![c_max; n_layers], f64::INFINITY);
    }

    let w_pos: Vec<f64> = gate_weights.iter().map(|&w| (w as f64).max(1e-8)).collect();
    let min_w = w_pos.iter().copied().fold(f64::INFINITY, f64::min);
    let mut lo = 0.0f64;
    let mut hi = (c_max as f64) / min_w + 1.0;

    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let s: f64 = w_pos
            .iter()
            .map(|&w| (mid * w).clamp(k_min as f64, c_max as f64))
            .sum();
        if s < total_budget_b as f64 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lambda = 0.5 * (lo + hi);

    let continuous: Vec<f64> = w_pos
        .iter()
        .map(|&w| (lambda * w).clamp(k_min as f64, c_max as f64))
        .collect();

    let mut alloc: Vec<usize> = continuous
        .iter()
        .map(|&q| (q.floor() as usize).clamp(k_min, c_max))
        .collect();
    let mut cur_sum: usize = alloc.iter().sum();

    if cur_sum < total_budget_b {
        let need = total_budget_b - cur_sum;
        let mut order: Vec<(usize, f64, f64)> = (0..n_layers)
            .filter(|&l| alloc[l] < c_max)
            .map(|l| (l, continuous[l] - (alloc[l] as f64), w_pos[l]))
            .collect();
        order.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
        });
        for &(l, _, _) in order.iter().take(need) {
            alloc[l] += 1;
        }
    } else if cur_sum > total_budget_b {
        while cur_sum > total_budget_b {
            let mut best_l = None;
            let mut min_frac = f64::INFINITY;
            for l in 0..n_layers {
                if alloc[l] > k_min {
                    let frac = continuous[l] - (alloc[l] as f64);
                    if frac < min_frac {
                        min_frac = frac;
                        best_l = Some(l);
                    }
                }
            }
            let l = best_l.unwrap();
            alloc[l] -= 1;
            cur_sum -= 1;
        }
    }

    (alloc, lambda)
}

/// Online chunked GateSight KV scorer: processes sequence chunk-by-chunk (`chunk_size` tokens),
/// extracting causal recurrent features and scoring evictable KV entries strictly online.
pub fn gatesight_online_chunked_scores(
    backbone: &HybridBackbone,
    mlps: &[[GateSightMlp; 2]; 3],
    tokens: &[usize],
    chunk_size: usize,
) -> Vec<Vec<[f32; 2]>> {
    // Because every layer in HybridBackbone is strictly causal (RecLayer 2-tap causal conv + causal Gated-Delta + QAKS,
    // AttnReceiverLayer causal j <= t mask) and GateSightMlp is purely point-wise without positional normalization,
    // processing prefixes of lengths c, 2c, ..., L yields identical prefix scores! We explicitly execute
    // chunk-by-chunk incremental prefix evaluation here to verify strict online chunked causality.
    let seq_len = tokens.len();
    let mut scores_per_stage = vec![vec![[0.0f32; 2]; seq_len]; 3];
    let mut start = 0usize;
    while start < seq_len {
        let end = (start + chunk_size).min(seq_len);
        let prefix = &tokens[..end];
        let ins = backbone.forward_eval(prefix, 1, end, None, false);
        for stage in 0..3 {
            for t in start..end {
                let x_feat = extract_cross_memory_features(&ins.rec_signals, stage, 0, t);
                for h in 0..2 {
                    scores_per_stage[stage][t][h] = mlps[stage][h].predict_prob(&x_feat);
                }
            }
        }
        start = end;
    }
    scores_per_stage
}

// =============================================================================
// 5. `FwRT` Content-Gated Sparse KV Slot Refinement (vs FIFO Fixed-Slot Memory)
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SlotPolicy {
    FwRtContentGated,
    FifoRingBuffer,
}

pub struct FwRtSlotModel {
    pub vocab_size: usize,
    pub d_slot: usize,
    pub m_slots: usize,
    pub policy: SlotPolicy,

    w_emb: Param,   // [vocab_size, d_slot]
    k_init: Param,  // [m_slots, d_slot]
    v_init: Param,  // [m_slots, d_slot]
    w_qw: Param,    // [d_slot, 2 * d_slot]
    w_k: Param,     // [d_slot, 2 * d_slot]
    w_v: Param,     // [d_slot, 2 * d_slot]
    w_qr: Param,    // [d_slot, 2 * d_slot]
    w_gamma: Param, // [2 * d_slot]
    b_gamma: Param, // [1]
    g_k: Param,     // [d_slot] RMSNorm scale for K slots
    g_v: Param,     // [d_slot] RMSNorm scale for V slots
    w_res: Param,   // [d_slot, 2 * d_slot]
    w_out: Param,   // [vocab_size, d_slot]
}

pub struct FwRtGrads {
    pub w_emb: Vec<f32>,
    pub k_init: Vec<f32>,
    pub v_init: Vec<f32>,
    pub w_qw: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_qr: Vec<f32>,
    pub w_gamma: Vec<f32>,
    pub b_gamma: f32,
    pub g_k: Vec<f32>,
    pub g_v: Vec<f32>,
    pub w_res: Vec<f32>,
    pub w_out: Vec<f32>,
}

struct FwRtStepTape {
    u_in: Vec<f32>,  // [2 * d_slot]
    k_pre_bank: Vec<f32>, // [m_slots * d_slot]
    v_pre_bank: Vec<f32>,
    k_post_bank: Vec<f32>,
    v_post_bank: Vec<f32>,
    qw: Vec<f32>,
    k_new: Vec<f32>,
    v_new: Vec<f32>,
    qr: Vec<f32>,
    w_addr: Vec<f32>, // [m_slots]
    m_star: usize,
    gamma: f32,
    u_k: Vec<f32>,
    inv_uk: f32,
    u_v: Vec<f32>,
    inv_uv: f32,
    alpha_read: Vec<f32>, // [m_slots]
    h_comb: Vec<f32>,     // [d_slot]
}

pub struct FwRtForwardOut {
    pub logits: Vec<f32>,       // [seq_len * vocab_size]
    pub read_outs: Vec<f32>,    // [seq_len * d_slot]
    pub final_k: Vec<f32>,      // [m_slots * d_slot]
    pub final_v: Vec<f32>,      // [m_slots * d_slot]
    pub gates: Vec<f32>,        // [seq_len]
    pub slot_trace_m: Vec<usize>,
    tape: Vec<FwRtStepTape>,
    k0_inv: Vec<f32>,
    v0_inv: Vec<f32>,
}

fn softmax_slice(scores: &[f32]) -> Vec<f32> {
    let mut mx = f32::NEG_INFINITY;
    for &s in scores {
        if s > mx {
            mx = s;
        }
    }
    let mut out = vec![0.0f32; scores.len()];
    let mut sm = 0.0f32;
    for (i, &s) in scores.iter().enumerate() {
        let e = (s - mx).exp();
        out[i] = e;
        sm += e;
    }
    let inv = 1.0 / sm.max(1e-30);
    for v in &mut out {
        *v *= inv;
    }
    out
}

impl FwRtSlotModel {
    pub fn new(vocab_size: usize, d_slot: usize, m_slots: usize, policy: SlotPolicy, rng: &mut Rng) -> Self {
        let u_dim = 2 * d_slot;
        let std_u = (1.0 / (u_dim as f32)).sqrt() * 0.9;

        // Well-separated orthogonal-like initial slot keys prevent argmax ties at step 0
        let mut k_init_v = rng.normal_buf(m_slots * d_slot, 0.35).to_vec();
        for m in 0..m_slots {
            if m < d_slot {
                k_init_v[m * d_slot + m] += 2.2;
            }
            let alt = (m * 2 + 1) % d_slot;
            k_init_v[m * d_slot + alt] -= 1.4;
        }

        Self {
            vocab_size,
            d_slot,
            m_slots,
            policy,
            w_emb: Param::normal(rng, vocab_size * d_slot, 0.7),
            k_init: Param::from_vec(k_init_v),
            v_init: Param::normal(rng, m_slots * d_slot, 0.25),
            w_qw: Param::normal(rng, d_slot * u_dim, std_u),
            w_k: Param::normal(rng, d_slot * u_dim, 0.55),
            w_v: Param::normal(rng, d_slot * u_dim, 0.55),
            w_qr: Param::normal(rng, d_slot * u_dim, std_u),
            w_gamma: Param::normal(rng, u_dim, std_u * 0.8),
            b_gamma: Param::from_vec(vec![-0.4]),
            g_k: Param::from_vec(vec![1.5; d_slot]),
            g_v: Param::from_vec(vec![1.5; d_slot]),
            w_res: Param::normal(rng, d_slot * u_dim, std_u * 0.5),
            w_out: Param::normal(rng, vocab_size * d_slot, (1.0 / (d_slot as f32)).sqrt() * 0.8),
        }
    }

    pub fn zero_grads(&self) -> FwRtGrads {
        FwRtGrads {
            w_emb: vec![0.0; self.w_emb.w.len()],
            k_init: vec![0.0; self.k_init.w.len()],
            v_init: vec![0.0; self.v_init.w.len()],
            w_qw: vec![0.0; self.w_qw.w.len()],
            w_k: vec![0.0; self.w_k.w.len()],
            w_v: vec![0.0; self.w_v.w.len()],
            w_qr: vec![0.0; self.w_qr.w.len()],
            w_gamma: vec![0.0; self.w_gamma.w.len()],
            b_gamma: 0.0,
            g_k: vec![0.0; self.d_slot],
            g_v: vec![0.0; self.d_slot],
            w_res: vec![0.0; self.w_res.w.len()],
            w_out: vec![0.0; self.w_out.w.len()],
        }
    }

    pub fn accum_grads(dst: &mut FwRtGrads, src: &FwRtGrads) {
        for (a, b) in [
            (&mut dst.w_emb, &src.w_emb),
            (&mut dst.k_init, &src.k_init),
            (&mut dst.v_init, &src.v_init),
            (&mut dst.w_qw, &src.w_qw),
            (&mut dst.w_k, &src.w_k),
            (&mut dst.w_v, &src.w_v),
            (&mut dst.w_qr, &src.w_qr),
            (&mut dst.w_gamma, &src.w_gamma),
            (&mut dst.g_k, &src.g_k),
            (&mut dst.g_v, &src.g_v),
            (&mut dst.w_res, &src.w_res),
            (&mut dst.w_out, &src.w_out),
        ] {
            for i in 0..a.len() {
                a[i] += b[i];
            }
        }
        dst.b_gamma += src.b_gamma;
    }

    pub fn step_adamw(&mut self, g: &FwRtGrads, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.w_emb.adamw(&g.w_emb, lr, wd, step, gscale);
        self.k_init.adamw(&g.k_init, lr, 0.0, step, gscale);
        self.v_init.adamw(&g.v_init, lr, 0.0, step, gscale);
        self.w_qw.adamw(&g.w_qw, lr, wd, step, gscale);
        self.w_k.adamw(&g.w_k, lr, wd, step, gscale);
        self.w_v.adamw(&g.w_v, lr, wd, step, gscale);
        self.w_qr.adamw(&g.w_qr, lr, wd, step, gscale);
        self.w_gamma.adamw(&g.w_gamma, lr, wd, step, gscale);
        self.b_gamma.adamw(&[g.b_gamma], lr, 0.0, step, gscale);
        self.g_k.adamw(&g.g_k, lr, 0.0, step, gscale);
        self.g_v.adamw(&g.g_v, lr, 0.0, step, gscale);
        self.w_res.adamw(&g.w_res, lr, wd, step, gscale);
        self.w_out.adamw(&g.w_out, lr, wd, step, gscale);
    }

    /// Runs `FwRT` (or `FIFO`) causally over a token sequence of length `T`.
    pub fn forward(&self, tokens: &[usize], need_tape: bool) -> FwRtForwardOut {
        let d = self.d_slot;
        let u_dim = 2 * d;
        let m_cnt = self.m_slots;
        let seq_len = tokens.len();
        let scale = 1.0 / (d as f32).sqrt();

        let (mut k_bank, k0_inv) = rmsnorm_rows_fwd(&self.k_init.w, &self.g_k.w, m_cnt, d, 1e-5);
        let (mut v_bank, v0_inv) = rmsnorm_rows_fwd(&self.v_init.w, &self.g_v.w, m_cnt, d, 1e-5);

        let mut u_all = vec![0.0f32; seq_len * u_dim];
        for t in 0..seq_len {
            let cur_tok = tokens[t];
            u_all[t * u_dim..t * u_dim + d]
                .copy_from_slice(&self.w_emb.w[cur_tok * d..(cur_tok + 1) * d]);
            if t > 0 {
                let prev_tok = tokens[t - 1];
                u_all[t * u_dim + d..(t + 1) * u_dim]
                    .copy_from_slice(&self.w_emb.w[prev_tok * d..(prev_tok + 1) * d]);
            }
        }
        let qw_all = matmul_nt_f32(&u_all, &self.w_qw.w, seq_len, u_dim, d);
        let k_new_all = matmul_nt_f32(&u_all, &self.w_k.w, seq_len, u_dim, d);
        let v_new_all = matmul_nt_f32(&u_all, &self.w_v.w, seq_len, u_dim, d);
        let qr_all = matmul_nt_f32(&u_all, &self.w_qr.w, seq_len, u_dim, d);
        let res_all = matmul_nt_f32(&u_all, &self.w_res.w, seq_len, u_dim, d);

        let mut h_comb_all = vec![0.0f32; seq_len * d];
        let mut read_outs = vec![0.0f32; seq_len * d];
        let mut gates = vec![0.0f32; seq_len];
        let mut slot_trace_m = vec![0usize; seq_len];
        let mut tape = if need_tape {
            Vec::with_capacity(seq_len)
        } else {
            Vec::new()
        };

        for t in 0..seq_len {
            let u_in = &u_all[t * u_dim..(t + 1) * u_dim];
            let qw = &qw_all[t * d..(t + 1) * d];
            let k_new = &k_new_all[t * d..(t + 1) * d];
            let v_new = &v_new_all[t * d..(t + 1) * d];
            let qr = &qr_all[t * d..(t + 1) * d];
            let res = &res_all[t * d..(t + 1) * d];

            let mut g_dot = self.b_gamma.w[0];
            for i in 0..u_dim {
                g_dot += self.w_gamma.w[i] * u_in[i];
            }
            let gamma = sigmoid_f32(g_dot);
            gates[t] = gamma;

            let k_pre_bank = if need_tape { k_bank.clone() } else { Vec::new() };
            let v_pre_bank = if need_tape { v_bank.clone() } else { Vec::new() };

            let (w_addr, m_star, u_k, inv_uk, u_v, inv_uv) = match self.policy {
                SlotPolicy::FwRtContentGated => {
                    let mut addr_scores = [0.0f32; 32];
                    for m in 0..m_cnt {
                        let km = &k_bank[m * d..(m + 1) * d];
                        let mut dot = 0.0f32;
                        for c in 0..d {
                            dot += km[c] * qw[c];
                        }
                        addr_scores[m] = dot * scale;
                    }
                    let w = softmax_slice(&addr_scores[..m_cnt]);
                    let mut best_m = 0usize;
                    let mut best_w = w[0];
                    for m in 1..m_cnt {
                        if w[m] > best_w {
                            best_w = w[m];
                            best_m = m;
                        }
                    }
                    let c_write = best_w * gamma;
                    let mut uk = vec![0.0f32; d];
                    let mut uv = vec![0.0f32; d];
                    for c in 0..d {
                        uk[c] = k_bank[best_m * d + c] + c_write * k_new[c];
                        uv[c] = v_bank[best_m * d + c] + c_write * v_new[c];
                    }
                    let (k_normed, i_uk) = rmsnorm_rows_fwd(&uk, &self.g_k.w, 1, d, 1e-5);
                    let (v_normed, i_uv) = rmsnorm_rows_fwd(&uv, &self.g_v.w, 1, d, 1e-5);
                    k_bank[best_m * d..(best_m + 1) * d].copy_from_slice(&k_normed);
                    v_bank[best_m * d..(best_m + 1) * d].copy_from_slice(&v_normed);
                    (w, best_m, uk, i_uk[0], uv, i_uv[0])
                }
                SlotPolicy::FifoRingBuffer => {
                    let m_fifo = t % m_cnt;
                    let uk = k_new.to_vec();
                    let uv = v_new.to_vec();
                    let (k_normed, i_uk) = rmsnorm_rows_fwd(&uk, &self.g_k.w, 1, d, 1e-5);
                    let (v_normed, i_uv) = rmsnorm_rows_fwd(&uv, &self.g_v.w, 1, d, 1e-5);
                    k_bank[m_fifo * d..(m_fifo + 1) * d].copy_from_slice(&k_normed);
                    v_bank[m_fifo * d..(m_fifo + 1) * d].copy_from_slice(&v_normed);
                    (Vec::new(), m_fifo, uk, i_uk[0], uv, i_uv[0])
                }
            };

            slot_trace_m[t] = m_star;

            let mut read_scores = [0.0f32; 32];
            for m in 0..m_cnt {
                let km = &k_bank[m * d..(m + 1) * d];
                let mut dot = 0.0f32;
                for c in 0..d {
                    dot += km[c] * qr[c];
                }
                read_scores[m] = dot * scale;
            }
            let alpha_read = softmax_slice(&read_scores[..m_cnt]);
            let o_read = &mut read_outs[t * d..(t + 1) * d];
            for m in 0..m_cnt {
                let vm = &v_bank[m * d..(m + 1) * d];
                let a = alpha_read[m];
                for c in 0..d {
                    o_read[c] += a * vm[c];
                }
            }

            let h_comb = &mut h_comb_all[t * d..(t + 1) * d];
            for c in 0..d {
                h_comb[c] = o_read[c] + res[c];
            }

            if need_tape {
                tape.push(FwRtStepTape {
                    u_in: u_in.to_vec(),
                    k_pre_bank,
                    v_pre_bank,
                    k_post_bank: k_bank.clone(),
                    v_post_bank: v_bank.clone(),
                    qw: qw.to_vec(),
                    k_new: k_new.to_vec(),
                    v_new: v_new.to_vec(),
                    qr: qr.to_vec(),
                    w_addr,
                    m_star,
                    gamma,
                    u_k,
                    inv_uk,
                    u_v,
                    inv_uv,
                    alpha_read,
                    h_comb: h_comb.to_vec(),
                });
            }
        }

        let logits = matmul_nt_f32(&h_comb_all, &self.w_out.w, seq_len, d, self.vocab_size);

        FwRtForwardOut {
            logits,
            read_outs,
            final_k: k_bank,
            final_v: v_bank,
            gates,
            slot_trace_m,
            tape,
            k0_inv,
            v0_inv,
        }
    }

    /// Exact reverse-time analytical BPTT through `FwRT` top-1 sparse gated slot revision
    /// (and `FIFO` baseline). When `aux_lb_weight == 0.0`, gradients match central finite
    /// differences to `< 5e-3`.
    pub fn backward(
        &self,
        tokens: &[usize],
        out: &FwRtForwardOut,
        dlogits: &[f32],
        aux_lb_weight: f32,
    ) -> FwRtGrads {
        let d = self.d_slot;
        let u_dim = 2 * d;
        let m_cnt = self.m_slots;
        let seq_len = tokens.len();
        let scale = 1.0 / (d as f32).sqrt();
        let mut grads = self.zero_grads();

        let mut slot_freq = vec![0.0f32; m_cnt];
        if aux_lb_weight > 0.0 && self.policy == SlotPolicy::FwRtContentGated {
            let inv_t = 1.0 / (seq_len.max(1) as f32);
            for &ms in &out.slot_trace_m {
                slot_freq[ms] += inv_t;
            }
        }

        let mut u_all = vec![0.0f32; seq_len * u_dim];
        let mut h_comb_all = vec![0.0f32; seq_len * d];
        for t in 0..seq_len {
            u_all[t * u_dim..(t + 1) * u_dim].copy_from_slice(&out.tape[t].u_in);
            h_comb_all[t * d..(t + 1) * d].copy_from_slice(&out.tape[t].h_comb);
        }

        // Batched logits_all = h_comb_all @ W_out^T backward
        let dh_comb_all = matmul_nt_bwd_f32(
            dlogits,
            &h_comb_all,
            &self.w_out.w,
            &mut grads.w_out,
            seq_len,
            d,
            self.vocab_size,
        );
        let mut du_all = matmul_nt_bwd_f32(
            &dh_comb_all,
            &u_all,
            &self.w_res.w,
            &mut grads.w_res,
            seq_len,
            u_dim,
            d,
        );

        let mut dqr_all = vec![0.0f32; seq_len * d];
        let mut dqw_all = vec![0.0f32; seq_len * d];
        let mut dk_new_all = vec![0.0f32; seq_len * d];
        let mut dv_new_all = vec![0.0f32; seq_len * d];

        let mut dk_bank = vec![0.0f32; m_cnt * d];
        let mut dv_bank = vec![0.0f32; m_cnt * d];

        for t in (0..seq_len).rev() {
            let st = &out.tape[t];
            let do_read = &dh_comb_all[t * d..(t + 1) * d];
            let du_in = &mut du_all[t * u_dim..(t + 1) * u_dim];

            // Readout backward: o_read = sum_m alpha_m V'_m, alpha = softmax(K' qr / sqrt(d))
            let mut dalpha = [0.0f32; 32];
            for m in 0..m_cnt {
                let vm = &st.v_post_bank[m * d..(m + 1) * d];
                let mut dot = 0.0f32;
                for c in 0..d {
                    dot += do_read[c] * vm[c];
                    dv_bank[m * d + c] += st.alpha_read[m] * do_read[c];
                }
                dalpha[m] = dot;
            }
            let mut dot_a = 0.0f32;
            for m in 0..m_cnt {
                dot_a += st.alpha_read[m] * dalpha[m];
            }
            let dqr = &mut dqr_all[t * d..(t + 1) * d];
            for m in 0..m_cnt {
                let dr = st.alpha_read[m] * (dalpha[m] - dot_a) * scale;
                let km = &st.k_post_bank[m * d..(m + 1) * d];
                for c in 0..d {
                    dk_bank[m * d + c] += dr * st.qr[c];
                    dqr[c] += dr * km[c];
                }
            }

            // Slot update backward at selected slot m*
            let ms = st.m_star;
            let dk_ms = &dk_bank[ms * d..(ms + 1) * d];
            let dv_ms = &dv_bank[ms * d..(ms + 1) * d];

            let duk = rmsnorm_rows_bwd(
                &st.u_k,
                &[st.inv_uk],
                &self.g_k.w,
                dk_ms,
                &mut grads.g_k,
                1,
                d,
            );
            let duv = rmsnorm_rows_bwd(
                &st.u_v,
                &[st.inv_uv],
                &self.g_v.w,
                dv_ms,
                &mut grads.g_v,
                1,
                d,
            );

            match self.policy {
                SlotPolicy::FwRtContentGated => {
                    let w_ms = st.w_addr[ms];
                    let c_write = w_ms * st.gamma;

                    dk_bank[ms * d..(ms + 1) * d].copy_from_slice(&duk);
                    dv_bank[ms * d..(ms + 1) * d].copy_from_slice(&duv);

                    let dk_new = &mut dk_new_all[t * d..(t + 1) * d];
                    let dv_new = &mut dv_new_all[t * d..(t + 1) * d];
                    let mut dc_write = 0.0f32;
                    for c in 0..d {
                        dk_new[c] = c_write * duk[c];
                        dv_new[c] = c_write * duv[c];
                        dc_write += duk[c] * st.k_new[c] + duv[c] * st.v_new[c];
                    }

                    let dgamma = dc_write * w_ms;
                    let dz_gamma = dgamma * st.gamma * (1.0 - st.gamma);
                    grads.b_gamma += dz_gamma;
                    for i in 0..u_dim {
                        grads.w_gamma[i] += dz_gamma * st.u_in[i];
                        du_in[i] += dz_gamma * self.w_gamma.w[i];
                    }

                    let mut dw_addr = [0.0f32; 32];
                    dw_addr[ms] += dc_write * st.gamma;
                    if aux_lb_weight > 0.0 {
                        let lb_scale = aux_lb_weight * (m_cnt as f32) / (seq_len.max(1) as f32);
                        for m in 0..m_cnt {
                            dw_addr[m] += lb_scale * slot_freq[m];
                        }
                    }
                    let mut dot_w = 0.0f32;
                    for m in 0..m_cnt {
                        dot_w += st.w_addr[m] * dw_addr[m];
                    }
                    let dqw = &mut dqw_all[t * d..(t + 1) * d];
                    for m in 0..m_cnt {
                        let ds = st.w_addr[m] * (dw_addr[m] - dot_w) * scale;
                        let km_pre = &st.k_pre_bank[m * d..(m + 1) * d];
                        for c in 0..d {
                            dk_bank[m * d + c] += ds * st.qw[c];
                            dqw[c] += ds * km_pre[c];
                        }
                    }
                }
                SlotPolicy::FifoRingBuffer => {
                    for c in 0..d {
                        dk_bank[ms * d + c] = 0.0;
                        dv_bank[ms * d + c] = 0.0;
                    }
                    dk_new_all[t * d..(t + 1) * d].copy_from_slice(&duk);
                    dv_new_all[t * d..(t + 1) * d].copy_from_slice(&duv);
                }
            }
        }

        let du_qr = matmul_nt_bwd_f32(&dqr_all, &u_all, &self.w_qr.w, &mut grads.w_qr, seq_len, u_dim, d);
        let du_k = matmul_nt_bwd_f32(&dk_new_all, &u_all, &self.w_k.w, &mut grads.w_k, seq_len, u_dim, d);
        let du_v = matmul_nt_bwd_f32(&dv_new_all, &u_all, &self.w_v.w, &mut grads.w_v, seq_len, u_dim, d);
        for i in 0..du_all.len() {
            du_all[i] += du_qr[i] + du_k[i] + du_v[i];
        }
        if self.policy == SlotPolicy::FwRtContentGated {
            let du_qw = matmul_nt_bwd_f32(&dqw_all, &u_all, &self.w_qw.w, &mut grads.w_qw, seq_len, u_dim, d);
            for i in 0..du_all.len() {
                du_all[i] += du_qw[i];
            }
        }

        for t in 0..seq_len {
            let du_in = &du_all[t * u_dim..(t + 1) * u_dim];
            let cur_tok = tokens[t];
            for c in 0..d {
                grads.w_emb[cur_tok * d + c] += du_in[c];
            }
            if t > 0 {
                let prev_tok = tokens[t - 1];
                for c in 0..d {
                    grads.w_emb[prev_tok * d + c] += du_in[d + c];
                }
            }
        }

        // Backprop through initial slot bank RMSNorm
        grads.k_init = rmsnorm_rows_bwd(
            &self.k_init.w,
            &out.k0_inv,
            &self.g_k.w,
            &dk_bank,
            &mut grads.g_k,
            m_cnt,
            d,
        );
        grads.v_init = rmsnorm_rows_bwd(
            &self.v_init.w,
            &out.v0_inv,
            &self.g_v.w,
            &dv_bank,
            &mut grads.g_v,
            m_cnt,
            d,
        );

        grads
    }
}

// =============================================================================
// 6. Task Generators, Baselines & Rank/Utility Evaluation Metrics
// =============================================================================

struct MultiNeedleSample {
    tokens: Vec<usize>,       // length L
    targets: Vec<usize>,      // length L (next-token target)
    loss_weights: Vec<f32>,   // length L
    prefill_len: usize,       // L_ctx = L - 12
    query_positions: Vec<usize>, // indices t in [L_ctx .. L) where tok[t] = VAR_q and target[t] = VAL_ans
}

fn rand_usize(rng: &mut Rng, upper: usize) -> usize {
    (rng.next_u64() as usize) % upper
}

fn sample_multi_needle_seq(
    rng: &mut Rng,
    seq_len: usize,
    n_needles: usize,
    w_swa: usize,
) -> MultiNeedleSample {
    let l_cont = 12usize; // 4 queries x [QUERY, VAR_q, VAL_v]
    assert!(seq_len >= l_cont + w_swa + 2 * n_needles + 4);
    let prefill_len = seq_len - l_cont;
    let evict_end = prefill_len - w_swa; // [1 .. evict_end) is evictable region

    // Permute variables 0..NUM_VARS_A and pick `n_needles` distinct variables
    let mut var_perm: Vec<usize> = (0..NUM_VARS_A).collect();
    for i in (1..NUM_VARS_A).rev() {
        let j = rand_usize(rng, i + 1);
        var_perm.swap(i, j);
    }
    let chosen_vars = &var_perm[..n_needles];
    let chosen_vals: Vec<usize> = (0..n_needles)
        .map(|_| rand_usize(rng, NUM_VALS_A))
        .collect();

    // Place `n_needles` 2-token bindings `[VAR_k, VAL_v]` interspersed with `evict_len - 2*n_needles` filler slots
    let evict_len = evict_end - 1;
    let n_filler_items = evict_len - 2 * n_needles;
    let total_items = n_needles + n_filler_items;
    // Choose which item slots hold needles via Fisher-Yates
    let mut item_is_needle = vec![false; total_items];
    for item_slot in item_is_needle.iter_mut().take(n_needles) {
        *item_slot = true;
    }
    for i in (1..total_items).rev() {
        let j = rand_usize(rng, i + 1);
        item_is_needle.swap(i, j);
    }

    let mut seq = Vec::with_capacity(seq_len + 1);
    seq.push(TOK_BOS);

    let mut fil_state = rand_usize(rng, NUM_FILS_A);
    let mut needle_cursor = 0usize;
    for &is_ndl in &item_is_needle {
        if is_ndl {
            seq.push(VAR_BASE + chosen_vars[needle_cursor]);
            seq.push(VAL_BASE + chosen_vals[needle_cursor]);
            needle_cursor += 1;
        } else {
            // Structured predictable Markov filler chain (75% deterministic step, 25% jump/SEP)
            if rand_usize(rng, 100) < 75 {
                fil_state = (fil_state + 1) % NUM_FILS_A;
                seq.push(FIL_BASE + fil_state);
            } else if rand_usize(rng, 2) == 0 {
                seq.push(TOK_SEP);
            } else {
                fil_state = rand_usize(rng, NUM_FILS_A);
                seq.push(FIL_BASE + fil_state);
            }
        }
    }
    assert_eq!(seq.len(), evict_end);

    // Fill local SWA tail [evict_end .. prefill_len) with generic filler
    // (echoing 1 random variable token without its value in 50% of sequences so SnapKV tail probe has a realistic weak cue)
    let echo_var = if rand_usize(rng, 2) == 0 {
        Some(VAR_BASE + chosen_vars[0])
    } else {
        None
    };
    for idx in 0..w_swa {
        if idx == w_swa / 2 {
            if let Some(ev) = echo_var {
                seq.push(ev);
                continue;
            }
        }
        fil_state = (fil_state + 1) % NUM_FILS_A;
        seq.push(FIL_BASE + fil_state);
    }
    assert_eq!(seq.len(), prefill_len);

    // Continuation queries [prefill_len .. seq_len): query 4 distinct needles uniformly
    let mut q_order: Vec<usize> = (0..n_needles).collect();
    for i in (1..n_needles).rev() {
        let j = rand_usize(rng, i + 1);
        q_order.swap(i, j);
    }
    let n_queries = 4usize.min(n_needles);
    let mut query_positions = Vec::with_capacity(n_queries);
    for qi in 0..n_queries {
        let ni = q_order[qi];
        seq.push(TOK_QUERY);
        let var_pos = seq.len();
        seq.push(VAR_BASE + chosen_vars[ni]);
        seq.push(VAL_BASE + chosen_vals[ni]);
        query_positions.push(var_pos);
    }
    while seq.len() <= seq_len {
        seq.push(TOK_SEP);
    }

    let tokens = seq[..seq_len].to_vec();
    let targets = seq[1..seq_len + 1].to_vec();
    let mut loss_weights = vec![0.03f32; seq_len]; // background LM loss teaches recurrent fast heads Markov filler
    for &qp in &query_positions {
        loss_weights[qp] = 6.0; // sharp associative recall supervision on VAL prediction
    }

    MultiNeedleSample {
        tokens,
        targets,
        loss_weights,
        prefill_len,
        query_positions,
    }
}

/// Batched self-continuation generator for post-hoc `GateSight` MLP training at `L = 64`:
/// Takes ONLY generic unlabeled prefixes `[0..prefill_len)` (NO oracle evaluation queries!)
/// and lets the **frozen hybrid backbone** autoregressively sample its own continuations `T = [prefill_len..64)`.
fn generate_frozen_self_continuations_batched(
    backbone: &HybridBackbone,
    rng: &mut Rng,
    batch: usize,
    seq_len: usize,
    prefill_len: usize,
    n_needles: usize,
    w_swa: usize,
) -> Vec<usize> {
    let mut seqs: Vec<Vec<usize>> = (0..batch)
        .map(|_| {
            let base = sample_multi_needle_seq(rng, seq_len, n_needles, w_swa);
            base.tokens[..prefill_len].to_vec()
        })
        .collect();
    let temp = 0.75f32;
    let v = backbone.vocab_size;

    for cur_len in prefill_len..seq_len {
        let step_in_cont = cur_len - prefill_len;
        if step_in_cont % 3 == 0 {
            for b in 0..batch {
                seqs[b].push(TOK_QUERY);
            }
            continue;
        }
        if step_in_cont % 3 == 1 {
            // Query-agnostic uniform variable probe across vocabulary variables (zero knowledge of which vars were in prefill!)
            for b in 0..batch {
                seqs[b].push(VAR_BASE + rand_usize(rng, NUM_VARS_A));
            }
            continue;
        }
        let mut flat = Vec::with_capacity(batch * cur_len);
        for s in &seqs {
            flat.extend_from_slice(s);
        }
        let out = backbone.forward_eval(&flat, batch, cur_len, None, false);
        for b in 0..batch {
            let row = b * cur_len + (cur_len - 1);
            let last_logits = &out.logits[row * v..(row + 1) * v];
            let mut scaled = vec![0.0f32; v];
            for i in 0..v {
                scaled[i] = last_logits[i] / temp;
            }
            let probs = softmax_slice(&scaled);
            let u = rng.uniform_f32();
            let mut cdf = 0.0f32;
            let mut next_tok = v - 1;
            for (i, &p) in probs.iter().enumerate() {
                cdf += p;
                if u <= cdf {
                    next_tok = i;
                    break;
                }
            }
            seqs[b].push(next_tok);
        }
    }

    let mut all_flat = Vec::with_capacity(batch * seq_len);
    for s in seqs {
        all_flat.extend_from_slice(&s);
    }
    all_flat
}

fn average_ranks(vals: &[f32]) -> Vec<f64> {
    let n = vals.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| vals[a].partial_cmp(&vals[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut ranks = vec![0.0f64; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && (vals[idx[j]] - vals[idx[i]]).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + j - 1) as f64);
        for k in i..j {
            ranks[idx[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn spearman_correlation(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    if n < 2 {
        return 0.0;
    }
    let ra = average_ranks(a);
    let rb = average_ranks(b);
    let mean = 0.5 * ((n - 1) as f64);
    let mut num = 0.0f64;
    let mut da2 = 0.0f64;
    let mut db2 = 0.0f64;
    for i in 0..n {
        let xa = ra[i] - mean;
        let xb = rb[i] - mean;
        num += xa * xb;
        da2 += xa * xa;
        db2 += xb * xb;
    }
    let denom = (da2 * db2).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        num / denom
    }
}

/// Computes `(Spearman rho, Ov@10, Cov@10)` comparing predicted scores `pred` against ground-truth LOO `u_true`.
fn utility_ranking_metrics(pred: &[f32], u_true: &[f32]) -> (f64, f64, f64) {
    let n = u_true.len();
    let k = ((0.10 * (n as f64)).round() as usize).max(1).min(n);
    let rho = spearman_correlation(pred, u_true);

    let mut true_ord: Vec<usize> = (0..n).collect();
    true_ord.sort_by(|&a, &b| u_true[b].partial_cmp(&u_true[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut pred_ord: Vec<usize> = (0..n).collect();
    pred_ord.sort_by(|&a, &b| pred[b].partial_cmp(&pred[a]).unwrap_or(std::cmp::Ordering::Equal));

    let mut in_true_top = vec![false; n];
    let mut oracle_sum = 0.0f64;
    for &idx in true_ord.iter().take(k) {
        in_true_top[idx] = true;
        oracle_sum += u_true[idx] as f64;
    }

    let mut overlap = 0usize;
    let mut pred_sum = 0.0f64;
    for &idx in pred_ord.iter().take(k) {
        if in_true_top[idx] {
            overlap += 1;
        }
        pred_sum += u_true[idx] as f64;
    }

    let ov10 = (overlap as f64) / (k as f64);
    let cov10 = if oracle_sum > 1e-12 {
        (pred_sum / oracle_sum).clamp(0.0, 1.0)
    } else {
        1.0
    };
    (rho, ov10, cov10)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EvictPolicy {
    FullKv,
    FifoSwaOnly,
    KeyDiffHeuristic,
    SnapKvTailProbe,
    GateSightFlat,
    GateSightGateProp,
}

fn select_topk_mask(
    scores: &[f32],
    prefill_len: usize,
    n_sink: usize,
    w_swa: usize,
    keep_evictable: usize,
) -> Vec<bool> {
    let mut mask = vec![false; prefill_len];
    for m in mask.iter_mut().take(n_sink) {
        *m = true;
    }
    let swa_start = prefill_len - w_swa;
    for m in mask.iter_mut().take(prefill_len).skip(swa_start) {
        *m = true;
    }
    let mut cands: Vec<usize> = (n_sink..swa_start).collect();
    let keep = keep_evictable.min(cands.len());
    cands.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    for &idx in cands.iter().take(keep) {
        mask[idx] = true;
    }
    mask
}

/// Evaluates frozen `HybridBackbone` recall accuracy under a query-agnostic prefill KV eviction policy
/// using a precomputed batched prefill inspection `pref_ins` (strictly on `[0..prefill_len)`).
fn evaluate_eviction_policy(
    backbone: &HybridBackbone,
    pref_ins: &HybridForwardInspect,
    all_full_tokens: &[usize],
    mlps: &[[GateSightMlp; 2]; 3],
    gate_weights: &[f32; 3],
    samples: &[MultiNeedleSample],
    seq_len: usize,
    n_sink: usize,
    w_swa: usize,
    k_min: usize,
    retention_p: f32,
    policy: EvictPolicy,
) -> f64 {
    let n_batch = samples.len();
    let prefill_len = samples[0].prefill_len;
    let n_prot = n_sink + w_swa;
    let c_max = prefill_len - n_prot;
    let l_attn = 3usize;
    let total_b = ((retention_p * ((l_attn * c_max) as f32)).round() as usize)
        .clamp(l_attn * k_min, l_attn * c_max);

    let layer_budgets: [usize; 3] = match policy {
        EvictPolicy::FullKv => [c_max; 3],
        EvictPolicy::GateSightGateProp => {
            let (alloc, _) =
                solve_gate_proportional_budgets(gate_weights, prefill_len, n_prot, k_min, total_b);
            [alloc[0], alloc[1], alloc[2]]
        }
        _ => {
            let base = total_b / l_attn;
            let rem = total_b % l_attn;
            [
                base + usize::from(rem > 0),
                base + usize::from(rem > 1),
                base,
            ]
        }
    };
    if policy != EvictPolicy::FullKv {
        assert_eq!(layer_budgets.iter().sum::<usize>(), total_b);
    }

    let mut layer_masks: Vec<Vec<bool>> = Vec::with_capacity(3);
    for stage in 0..3 {
        let budget = layer_budgets[stage];
        let hkv = backbone.attn_layers[stage].n_kv_heads;
        if policy == EvictPolicy::FullKv {
            layer_masks.push(vec![true; n_batch * hkv * prefill_len]);
            continue;
        }
        let att_ins = &pref_ins.attn_inspects[stage];
        let hd = backbone.attn_layers[stage].head_dim;
        let hq = backbone.attn_layers[stage].n_q_heads;
        let group = hq / hkv;

        let mut stage_mask = Vec::with_capacity(n_batch * hkv * prefill_len);
        for b in 0..n_batch {
            for h in 0..hkv {
                let scores: Vec<f32> = match policy {
                    EvictPolicy::FullKv => vec![1.0; prefill_len],
                    EvictPolicy::FifoSwaOnly => (0..prefill_len).map(|i| i as f32).collect(),
                    EvictPolicy::KeyDiffHeuristic => {
                        let mut mean_dir = vec![0.0f32; hd];
                        for i in n_sink..(prefill_len - w_swa) {
                            let off = ((b * prefill_len + i) * hkv + h) * hd;
                            let (ku, _) = l2_norm_vec(&att_ins.k[off..off + hd], 1e-6);
                            for c in 0..hd {
                                mean_dir[c] += ku[c];
                            }
                        }
                        let (anchor, _) = l2_norm_vec(&mean_dir, 1e-6);
                        let mut sc = vec![0.0f32; prefill_len];
                        for i in n_sink..(prefill_len - w_swa) {
                            let off = ((b * prefill_len + i) * hkv + h) * hd;
                            let mut k_sq = 0.0f32;
                            for c in 0..hd {
                                let kv_c = att_ins.k[off + c];
                                k_sq += kv_c * kv_c;
                            }
                            let (ku, _) = l2_norm_vec(&att_ins.k[off..off + hd], 1e-6);
                            let mut cos_sim = 0.0f32;
                            for c in 0..hd {
                                cos_sim += ku[c] * anchor[c];
                            }
                            sc[i] = k_sq.sqrt() * (1.0 - cos_sim);
                        }
                        sc
                    }
                    EvictPolicy::SnapKvTailProbe => {
                        let mut raw = vec![0.0f32; prefill_len];
                        for t in (prefill_len - w_swa)..prefill_len {
                            for g_idx in 0..group {
                                let j = h * group + g_idx;
                                let prob_base = ((b * hq + j) * prefill_len + t) * prefill_len;
                                for i in n_sink..(prefill_len - w_swa) {
                                    raw[i] += att_ins.attn_probs[prob_base + i] as f32;
                                }
                            }
                        }
                        let mut pooled = vec![0.0f32; prefill_len];
                        for i in n_sink..(prefill_len - w_swa) {
                            let mut acc = raw[i];
                            let mut cnt = 1.0f32;
                            if i > n_sink {
                                acc += raw[i - 1];
                                cnt += 1.0;
                            }
                            if i + 1 < prefill_len - w_swa {
                                acc += raw[i + 1];
                                cnt += 1.0;
                            }
                            pooled[i] = acc / cnt;
                        }
                        pooled
                    }
                    EvictPolicy::GateSightFlat | EvictPolicy::GateSightGateProp => {
                        let mut sc = vec![0.0f32; prefill_len];
                        for i in n_sink..(prefill_len - w_swa) {
                            let x_feat = extract_cross_memory_features(&pref_ins.rec_signals, stage, b, i);
                            sc[i] = mlps[stage][h].predict_prob(&x_feat);
                        }
                        sc
                    }
                };
                let head_mask = select_topk_mask(&scores, prefill_len, n_sink, w_swa, budget);
                stage_mask.extend_from_slice(&head_mask);
            }
        }
        layer_masks.push(stage_mask);
    }

    let eval_out = backbone.forward_eval(
        all_full_tokens,
        n_batch,
        seq_len,
        Some((prefill_len, &layer_masks)),
        false,
    );
    let v = backbone.vocab_size;
    let mut correct = 0usize;
    let mut total_q = 0usize;
    for (b, sample) in samples.iter().enumerate() {
        for &qp in &sample.query_positions {
            let row = b * seq_len + qp;
            let row_logits = &eval_out.logits[row * v..(row + 1) * v];
            let mut best_tok = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (tok_id, &lv) in row_logits.iter().enumerate() {
                if lv > best_val {
                    best_val = lv;
                    best_tok = tok_id;
                }
            }
            if best_tok == sample.targets[qp] {
                correct += 1;
            }
            total_q += 1;
        }
    }

    (correct as f64) / (total_q.max(1) as f64)
}

// =============================================================================
// Experiment B Dataset Generator (`FwRT` vs `FIFO` Fixed-Slot Memory M = 16)
// =============================================================================

const VOCAB_B: usize = 44;
const B_VAR_BASE: usize = 3;
const B_NUM_VARS: usize = 12; // 3..15 (<= M=16 slots!)
const B_VAL_BASE: usize = 15;
const B_NUM_VALS: usize = 16; // 15..31
const B_FIL_BASE: usize = 31;
const B_NUM_FILS: usize = 13; // 31..44

struct SlotRecallSample {
    tokens: Vec<usize>,
    targets: Vec<usize>,
    query_positions: Vec<usize>,
}

fn sample_slot_recall_seq(rng: &mut Rng, seq_len: usize) -> SlotRecallSample {
    assert!(seq_len >= 24);
    let q_tail = 6usize; // 2 queries x [QUERY, VAR_q, VAL_ans]
    let stream_end = seq_len - q_tail;

    let n_vars = 6usize;
    let mut vperm: Vec<usize> = (0..B_NUM_VARS).collect();
    for i in (1..B_NUM_VARS).rev() {
        let j = rand_usize(rng, i + 1);
        vperm.swap(i, j);
    }
    let vars = &vperm[..n_vars];
    let mut vals: Vec<usize> = (0..n_vars).map(|_| rand_usize(rng, B_NUM_VALS)).collect();

    // Place initial writes in the first half of the stream + 1 variable revision/overwrite mid-stream,
    // followed by filler tokens so FIFO (M=16) inevitably evicts early/mid variables as L = 2M, 4M, 8M grows!
    let mut events: Vec<(usize, usize)> = (0..n_vars).map(|i| (vars[i], vals[i])).collect();
    let rev_idx = 0usize;
    let new_val = (vals[rev_idx] + 1 + rand_usize(rng, B_NUM_VALS - 1)) % B_NUM_VALS;
    vals[rev_idx] = new_val;

    let avail_len = stream_end - 1;
    let n_write_events = events.len() + 1;
    let n_fillers = avail_len - 2 * n_write_events;
    let total_slots = n_write_events + n_fillers;

    // Distribute write events across the prefix `[0 .. 3*total_slots/4)` so both old facts & revisions occur before tail filler
    let active_span = ((total_slots * 3) / 4).max(n_write_events);
    let mut slot_marks = vec![false; total_slots];
    for sm in slot_marks.iter_mut().take(n_write_events) {
        *sm = true;
    }
    for i in (1..active_span).rev() {
        let j = rand_usize(rng, i + 1);
        slot_marks.swap(i, j);
    }

    // Ensure the overwritten variable's revision comes strictly after its initial write
    events.push((vars[rev_idx], new_val));

    let mut seq = Vec::with_capacity(seq_len + 1);
    seq.push(TOK_BOS);
    let mut ev_cursor = 0usize;
    for &is_w in &slot_marks {
        if is_w {
            let (vk, vv) = events[ev_cursor];
            seq.push(B_VAR_BASE + vk);
            seq.push(B_VAL_BASE + vv);
            ev_cursor += 1;
        } else {
            seq.push(B_FIL_BASE + rand_usize(rng, B_NUM_FILS));
        }
    }
    assert_eq!(seq.len(), stream_end);

    // Query the revised variable (idx 0) and one early unrevised variable
    let q_indices = [0usize, 1 + rand_usize(rng, n_vars - 1)];
    let mut query_positions = Vec::with_capacity(2);
    for &qi in &q_indices {
        seq.push(TOK_QUERY);
        let qp = seq.len();
        seq.push(B_VAR_BASE + vars[qi]);
        seq.push(B_VAL_BASE + vals[qi]);
        query_positions.push(qp);
    }
    seq.push(TOK_SEP);

    SlotRecallSample {
        tokens: seq[..seq_len].to_vec(),
        targets: seq[1..seq_len + 1].to_vec(),
        query_positions,
    }
}

// =============================================================================
// 7. Mandatory Mathematical, Causality & Gradient Verification Suite (`verify`)
// =============================================================================

#[derive(Clone, Debug)]
pub struct VerifyReport {
    pub loo_eq2_max_abs_diff: f32,
    pub loo_gated_max_abs_diff: f32,
    pub loo_utility_max_abs_diff: f32,
    pub budget_max_sum_err: usize,
    pub budget_min_floor_margin: isize,
    pub gatesight_causality_max_diff: f32,
    pub fwrt_causality_max_diff: f32,
    pub gatesight_mlp_grad_max_rel_err: f32,
    pub fwrt_grad_max_rel_err: f32,
}

fn rel_err_fd(ana: f32, num: f32) -> f32 {
    let denom = ana.abs().max(num.abs()).max(5e-2);
    (ana - num).abs() / denom
}

pub fn run_verify() -> VerifyReport {
    backend::set_tf32(false);
    println!("================================================================================");
    println!("Idea 4 Verification Suite: GateSight Closed-Form LOO, Budget Solver, Causality & Grads");
    println!("Backend: {}", backend::backend_name());
    println!("================================================================================");

    let mut rng = Rng::new(20261212);

    // -------------------------------------------------------------------------
    // Check 1: Closed-form single-pass LOO utility Eq. 2 vs Brute-Force Deletion
    // -------------------------------------------------------------------------
    let seq_len = 28usize;
    let cont_start = 18usize;
    let backbone = HybridBackbone::new(VOCAB_A, 64, &mut rng);
    let sample = sample_multi_needle_seq(&mut rng, 64, 5, 5);
    let toks = &sample.tokens[..seq_len];

    // Feed through R0 to obtain realistic activation input `x_rec` to AttnReceiverLayer A1 (GQA: H_q=4, H_kv=2)
    let emb_buf = Buf::from_slice(&backbone.w_emb.w);
    let x0 = backend::embed_lookup(&emb_buf, toks, 64).to_vec();
    let (x_rec, _, _) = backbone.rec_layers[0].forward(&x0, 1, seq_len, false);
    let attn_layer = &backbone.attn_layers[0];
    let (_, full_ins_opt, _) = attn_layer.forward(&x_rec, 1, seq_len, None, false, true);
    let full_ins = full_ins_opt.unwrap();

    let mut max_eq2_diff = 0.0f32;
    let mut max_gated_diff = 0.0f32;
    let mut max_util_diff = 0.0f32;

    for h in 0..attn_layer.n_kv_heads {
        let u_closed = attn_layer.closed_form_loo_utility(&full_ins, 0, seq_len, cont_start, h);
        for i in 0..cont_start {
            // Explicit brute-force deletion forward pass removing ONLY entry `i` in KV head `h`
            let mut del_mask = vec![true; attn_layer.n_kv_heads * seq_len];
            del_mask[h * seq_len + i] = false;
            let (_, del_ins_opt, _) =
                attn_layer.forward(&x_rec, 1, seq_len, Some((seq_len, &del_mask)), false, true);
            let del_ins = del_ins_opt.unwrap();

            let mut u_brute_i = 0.0f32;
            for t in cont_start..seq_len {
                let dr_eq2 = attn_layer.closed_form_loo_delta_r(&full_ins, 0, seq_len, h, i, t, false);
                let dr_gat = attn_layer.closed_form_loo_delta_r(&full_ins, 0, seq_len, h, i, t, true);

                let mut sq_b = 0.0f32;
                for c in 0..attn_layer.dim {
                    let brute_pre = full_ins.r_pre[t * attn_layer.dim + c]
                        - del_ins.r_pre[t * attn_layer.dim + c];
                    let brute_gat = full_ins.r_gated[t * attn_layer.dim + c]
                        - del_ins.r_gated[t * attn_layer.dim + c];
                    sq_b += brute_pre * brute_pre;
                    max_eq2_diff = max_eq2_diff.max((dr_eq2[c] - brute_pre).abs());
                    max_gated_diff = max_gated_diff.max((dr_gat[c] - brute_gat).abs());
                }
                u_brute_i = u_brute_i.max(sq_b.sqrt());
            }
            max_util_diff = max_util_diff.max((u_closed[i] - u_brute_i).abs());
        }
    }

    println!(
        "[VERIFY 1/4] Closed-Form LOO Eq. 2 vs Brute-Force Key Deletion: max_eq2_diff={:.3e}, max_gated_diff={:.3e}, max_U_diff={:.3e} (< 1e-5)",
        max_eq2_diff, max_gated_diff, max_util_diff
    );
    assert!(
        max_eq2_diff < 1e-5 && max_gated_diff < 1e-5 && max_util_diff < 1e-5,
        "LOO verification exceeded 1e-5: eq2={:.3e}, gated={:.3e}, U={:.3e}",
        max_eq2_diff,
        max_gated_diff,
        max_util_diff
    );

    // -------------------------------------------------------------------------
    // Check 2: Bounded Gate-Proportional Cross-Layer Allocation Solver
    // -------------------------------------------------------------------------
    let weight_profiles: &[&[f32]] = &[
        &[0.11, 0.28, 0.83],
        &[0.04, 0.07, 0.15, 0.31, 0.62, 0.91, 0.88, 0.19],
    ];
    let n_seq_budget = 128usize;
    let n_prot_budget = 16usize;
    let k_min_budget = 4usize;
    let c_max_budget = n_seq_budget - n_prot_budget;

    let mut max_sum_err = 0usize;
    let mut min_floor_margin = isize::MAX;

    for weights in weight_profiles {
        let nl = weights.len();
        for &p in &[0.10f32, 0.20f32, 0.50f32] {
            let target_b = ((p * ((nl * c_max_budget) as f32)).round() as usize)
                .clamp(nl * k_min_budget, nl * c_max_budget);
            let (alloc, lambda) = solve_gate_proportional_budgets(
                weights,
                n_seq_budget,
                n_prot_budget,
                k_min_budget,
                target_b,
            );
            let sum_alloc: usize = alloc.iter().sum();
            let sum_err = sum_alloc.abs_diff(target_b);
            max_sum_err = max_sum_err.max(sum_err);
            for &b_l in &alloc {
                let margin = (b_l as isize) - (k_min_budget as isize);
                min_floor_margin = min_floor_margin.min(margin);
                assert!(b_l >= k_min_budget && b_l <= c_max_budget);
            }
            assert_eq!(sum_alloc, target_b);
            if nl == 3 {
                println!(
                    "  [Budget p={:.2}] B={:3}, lambda={:6.2}, K_l - n_prot = {:?} (sum={}, k_min={})",
                    p, target_b, lambda, alloc, sum_alloc, k_min_budget
                );
            }
        }
    }
    println!(
        "[VERIFY 2/4] Gate-Proportional Largest-Remainder Solver: max_sum_err={} (== 0), min_floor_margin={} (>= 0)",
        max_sum_err, min_floor_margin
    );
    assert_eq!(max_sum_err, 0);
    assert!(min_floor_margin >= 0);

    // -------------------------------------------------------------------------
    // Check 3: Strict Future-Perturbation Causality Check (< 1e-6)
    // -------------------------------------------------------------------------
    let caus_len = 40usize;
    let prefix_cut = 20usize;
    let mut seq_a = vec![TOK_BOS; caus_len];
    for tok in seq_a.iter_mut().skip(1) {
        *tok = 1 + rand_usize(&mut rng, VOCAB_A - 1);
    }
    let mut seq_b = seq_a.clone();
    for tok in seq_b.iter_mut().skip(prefix_cut) {
        *tok = 1 + ((*tok + 17) % (VOCAB_A - 1));
    }

    let dummy_mlps: [[GateSightMlp; 2]; 3] = [
        [GateSightMlp::new(20, 32, &mut rng), GateSightMlp::new(20, 32, &mut rng)],
        [GateSightMlp::new(40, 32, &mut rng), GateSightMlp::new(40, 32, &mut rng)],
        [GateSightMlp::new(60, 32, &mut rng), GateSightMlp::new(60, 32, &mut rng)],
    ];

    // Compare online chunked GateSight scores (chunk_size=8) AND full-sequence pass on seq_a vs seq_b over [0..prefix_cut)
    let gs_chunk_a = gatesight_online_chunked_scores(&backbone, &dummy_mlps, &seq_a, 8);
    let gs_chunk_b = gatesight_online_chunked_scores(&backbone, &dummy_mlps, &seq_b, 8);
    let gs_full_b = gatesight_online_chunked_scores(&backbone, &dummy_mlps, &seq_b, caus_len);

    let mut gs_caus_diff = 0.0f32;
    for stage in 0..3 {
        for t in 0..prefix_cut {
            for h in 0..2 {
                gs_caus_diff = gs_caus_diff
                    .max((gs_chunk_a[stage][t][h] - gs_chunk_b[stage][t][h]).abs())
                    .max((gs_chunk_a[stage][t][h] - gs_full_b[stage][t][h]).abs());
            }
        }
    }

    // FwRT recurrent slot refinement causality check
    let fwrt_model = FwRtSlotModel::new(VOCAB_B, 16, 8, SlotPolicy::FwRtContentGated, &mut rng);
    let fw_seq_a: Vec<usize> = seq_a.iter().map(|&x| x % VOCAB_B).collect();
    let fw_seq_b: Vec<usize> = seq_b.iter().map(|&x| x % VOCAB_B).collect();
    let fw_out_a = fwrt_model.forward(&fw_seq_a, true);
    let fw_out_b = fwrt_model.forward(&fw_seq_b, true);

    let mut fw_caus_diff = 0.0f32;
    for t in 0..prefix_cut {
        fw_caus_diff = fw_caus_diff.max((fw_out_a.gates[t] - fw_out_b.gates[t]).abs());
        assert_eq!(fw_out_a.slot_trace_m[t], fw_out_b.slot_trace_m[t]);
        for c in 0..fwrt_model.d_slot {
            fw_caus_diff = fw_caus_diff
                .max((fw_out_a.read_outs[t * 16 + c] - fw_out_b.read_outs[t * 16 + c]).abs());
        }
        for idx in 0..(fwrt_model.m_slots * fwrt_model.d_slot) {
            fw_caus_diff = fw_caus_diff.max(
                (fw_out_a.tape[t].k_post_bank[idx] - fw_out_b.tape[t].k_post_bank[idx]).abs(),
            );
            fw_caus_diff = fw_caus_diff.max(
                (fw_out_a.tape[t].v_post_bank[idx] - fw_out_b.tape[t].v_post_bank[idx]).abs(),
            );
        }
    }

    println!(
        "[VERIFY 3/4] Strict Future-Perturbation Causality: gatesight_max_diff={:.3e}, fwrt_max_diff={:.3e} (< 1e-6)",
        gs_caus_diff, fw_caus_diff
    );
    assert!(gs_caus_diff < 1e-6 && fw_caus_diff < 1e-6);

    // -------------------------------------------------------------------------
    // Check 4: Analytical vs Finite-Difference Gradient Check (< 2e-2)
    // -------------------------------------------------------------------------
    // 4a. GateSight Position-Free GELU-Sigmoid MLP (`d_in -> 32 -> 1`)
    let d_in_fd = 20usize;
    let mut mlp_fd = GateSightMlp::new(d_in_fd, 32, &mut rng);
    let mut fd_xs = Vec::with_capacity(12);
    let mut fd_ys = Vec::with_capacity(12);
    for _ in 0..12 {
        fd_xs.push(rng.normal_buf(d_in_fd, 1.1).to_vec());
        fd_ys.push(rng.uniform_f32());
    }
    mlp_fd.calibrate_standardizer(&fd_xs);
    let (_, mlp_grads) = mlp_fd.bce_loss_and_grads(&fd_xs, &fd_ys);

    let eps_mlp = 1e-3f32;
    let mut mlp_max_rel = 0.0f32;
    for &idx in &[0usize, 7, 39, 123, 311, 639] {
        let orig = mlp_fd.w1.w[idx];
        mlp_fd.w1.w[idx] = orig + eps_mlp;
        let lp = mlp_fd.bce_loss_and_grads(&fd_xs, &fd_ys).0;
        mlp_fd.w1.w[idx] = orig - eps_mlp;
        let lm = mlp_fd.bce_loss_and_grads(&fd_xs, &fd_ys).0;
        mlp_fd.w1.w[idx] = orig;
        let num = (lp - lm) / (2.0 * eps_mlp);
        mlp_max_rel = mlp_max_rel.max(rel_err_fd(mlp_grads.w1[idx], num));
    }
    for idx in 0..32 {
        let orig_b = mlp_fd.b1.w[idx];
        mlp_fd.b1.w[idx] = orig_b + eps_mlp;
        let lp = mlp_fd.bce_loss_and_grads(&fd_xs, &fd_ys).0;
        mlp_fd.b1.w[idx] = orig_b - eps_mlp;
        let lm = mlp_fd.bce_loss_and_grads(&fd_xs, &fd_ys).0;
        mlp_fd.b1.w[idx] = orig_b;
        mlp_max_rel = mlp_max_rel.max(rel_err_fd(mlp_grads.b1[idx], (lp - lm) / (2.0 * eps_mlp)));

        let orig_w2 = mlp_fd.w2.w[idx];
        mlp_fd.w2.w[idx] = orig_w2 + eps_mlp;
        let lp2 = mlp_fd.bce_loss_and_grads(&fd_xs, &fd_ys).0;
        mlp_fd.w2.w[idx] = orig_w2 - eps_mlp;
        let lm2 = mlp_fd.bce_loss_and_grads(&fd_xs, &fd_ys).0;
        mlp_fd.w2.w[idx] = orig_w2;
        mlp_max_rel = mlp_max_rel.max(rel_err_fd(mlp_grads.w2[idx], (lp2 - lm2) / (2.0 * eps_mlp)));
    }
    {
        let orig_b2 = mlp_fd.b2.w[0];
        mlp_fd.b2.w[0] = orig_b2 + eps_mlp;
        let lp = mlp_fd.bce_loss_and_grads(&fd_xs, &fd_ys).0;
        mlp_fd.b2.w[0] = orig_b2 - eps_mlp;
        let lm = mlp_fd.bce_loss_and_grads(&fd_xs, &fd_ys).0;
        mlp_fd.b2.w[0] = orig_b2;
        mlp_max_rel = mlp_max_rel.max(rel_err_fd(mlp_grads.b2, (lp - lm) / (2.0 * eps_mlp)));
    }

    // 4b. FwRT Write-Gate & Slot-Revision Projection Parameters (`w_gamma, b_gamma, W_qw, W_k, W_v, W_qr, g_k, g_v`)
    let mut fw_fd = FwRtSlotModel::new(16, 8, 6, SlotPolicy::FwRtContentGated, &mut rng);
    let fw_toks = [0usize, 3, 9, 5, 11, 2, 1];
    let dlog_probe = rng.normal_buf(fw_toks.len() * fw_fd.vocab_size, 0.6).to_vec();
    let eval_fw_scalar = |m: &FwRtSlotModel| -> (f64, Vec<usize>) {
        let o = m.forward(&fw_toks, false);
        let val = o
            .logits
            .iter()
            .zip(dlog_probe.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        (val, o.slot_trace_m)
    };
    let fw_base_out = fw_fd.forward(&fw_toks, true);
    let base_trace = &fw_base_out.slot_trace_m;
    let fw_grads = fw_fd.backward(&fw_toks, &fw_base_out, &dlog_probe, 0.0);

    let eps_fw = 1.5e-3f32;
    let mut fw_max_rel = 0.0f32;
    let mut fw_checked = 0usize;

    // Check w_gamma and b_gamma
    for idx in 0..fw_fd.w_gamma.w.len() {
        let orig = fw_fd.w_gamma.w[idx];
        fw_fd.w_gamma.w[idx] = orig + eps_fw;
        let (lp, tp) = eval_fw_scalar(&fw_fd);
        fw_fd.w_gamma.w[idx] = orig - eps_fw;
        let (lm, tm) = eval_fw_scalar(&fw_fd);
        fw_fd.w_gamma.w[idx] = orig;
        if &tp == base_trace && &tm == base_trace {
            let num = ((lp - lm) / (2.0 * (eps_fw as f64))) as f32;
            fw_max_rel = fw_max_rel.max(rel_err_fd(fw_grads.w_gamma[idx], num));
            fw_checked += 1;
        }
    }
    {
        let orig = fw_fd.b_gamma.w[0];
        fw_fd.b_gamma.w[0] = orig + eps_fw;
        let (lp, tp) = eval_fw_scalar(&fw_fd);
        fw_fd.b_gamma.w[0] = orig - eps_fw;
        let (lm, tm) = eval_fw_scalar(&fw_fd);
        fw_fd.b_gamma.w[0] = orig;
        if &tp == base_trace && &tm == base_trace {
            let num = ((lp - lm) / (2.0 * (eps_fw as f64))) as f32;
            fw_max_rel = fw_max_rel.max(rel_err_fd(fw_grads.b_gamma, num));
            fw_checked += 1;
        }
    }
    // Check W_qw, W_k, W_v, W_qr, g_k, g_v
    for &idx in &[0usize, 5, 19, 37, 63, 91, 127] {
        for which in 0..4 {
            let (orig, ana) = match which {
                0 => (fw_fd.w_qw.w[idx], fw_grads.w_qw[idx]),
                1 => (fw_fd.w_k.w[idx], fw_grads.w_k[idx]),
                2 => (fw_fd.w_v.w[idx], fw_grads.w_v[idx]),
                _ => (fw_fd.w_qr.w[idx], fw_grads.w_qr[idx]),
            };
            let set_val = |m: &mut FwRtSlotModel, val: f32| match which {
                0 => m.w_qw.w[idx] = val,
                1 => m.w_k.w[idx] = val,
                2 => m.w_v.w[idx] = val,
                _ => m.w_qr.w[idx] = val,
            };
            set_val(&mut fw_fd, orig + eps_fw);
            let (lp, tp) = eval_fw_scalar(&fw_fd);
            set_val(&mut fw_fd, orig - eps_fw);
            let (lm, tm) = eval_fw_scalar(&fw_fd);
            set_val(&mut fw_fd, orig);
            if &tp == base_trace && &tm == base_trace {
                let num = ((lp - lm) / (2.0 * (eps_fw as f64))) as f32;
                fw_max_rel = fw_max_rel.max(rel_err_fd(ana, num));
                fw_checked += 1;
            }
        }
    }
    for idx in 0..fw_fd.d_slot {
        let orig = fw_fd.g_k.w[idx];
        fw_fd.g_k.w[idx] = orig + eps_fw;
        let (lp, tp) = eval_fw_scalar(&fw_fd);
        fw_fd.g_k.w[idx] = orig - eps_fw;
        let (lm, tm) = eval_fw_scalar(&fw_fd);
        fw_fd.g_k.w[idx] = orig;
        if &tp == base_trace && &tm == base_trace {
            let num = ((lp - lm) / (2.0 * (eps_fw as f64))) as f32;
            fw_max_rel = fw_max_rel.max(rel_err_fd(fw_grads.g_k[idx], num));
            fw_checked += 1;
        }
    }
    assert!(fw_checked >= 40, "Too few smooth FD points checked: {}", fw_checked);

    println!(
        "[VERIFY 4/4] Analytical vs FD Gradcheck: gatesight_mlp_max_rel={:.3e}, fwrt_max_rel={:.3e} (< 2e-2)",
        mlp_max_rel, fw_max_rel
    );
    assert!(
        mlp_max_rel < 2e-2 && fw_max_rel < 2e-2,
        "Gradcheck failed: mlp={:.3e}, fwrt={:.3e}",
        mlp_max_rel,
        fw_max_rel
    );
    println!("All 4 mandatory mathematical, causality, and gradient verifications PASSED.\n");

    VerifyReport {
        loo_eq2_max_abs_diff: max_eq2_diff,
        loo_gated_max_abs_diff: max_gated_diff,
        loo_utility_max_abs_diff: max_util_diff,
        budget_max_sum_err: max_sum_err,
        budget_min_floor_margin: min_floor_margin,
        gatesight_causality_max_diff: gs_caus_diff,
        fwrt_causality_max_diff: fw_caus_diff,
        gatesight_mlp_grad_max_rel_err: mlp_max_rel,
        fwrt_grad_max_rel_err: fw_max_rel,
    }
}

// =============================================================================
// 8. Empirical Benchmark Suite (`bench`) & JSON Export
// =============================================================================

pub fn run_bench(verify_opt: Option<&VerifyReport>) {
    backend::set_tf32(false);
    let t0 = Instant::now();
    println!("================================================================================");
    println!("Idea 4 Empirical Benchmark: Post-Hoc GateSight MES/KV Eviction & FwRT Slot Revision");
    println!("================================================================================");

    let mut rng = Rng::new(424242);

    // -------------------------------------------------------------------------
    // Experiment A.1: Pretrain 6-Layer Hybrid Backbone at L = 64
    // -------------------------------------------------------------------------
    let dim = 48usize;
    let train_len = 64usize;
    let train_batch = 11usize;
    let pretrain_steps = 345usize;
    let n_sink = 1usize;
    let w_swa = 5usize;
    let k_min = 2usize;

    let mut backbone = HybridBackbone::new(VOCAB_A, dim, &mut rng);
    let t_pre = Instant::now();
    let mut last_loss = 0.0f32;

    for step in 1..=pretrain_steps {
        let mut batch_toks = Vec::with_capacity(train_batch * train_len);
        let mut batch_tgts = Vec::with_capacity(train_batch * train_len);
        let mut batch_wgts = Vec::with_capacity(train_batch * train_len);
        for _ in 0..train_batch {
            let n_ndl = 5 + rand_usize(&mut rng, 4); // 5..=8 needles at L=64
            let s = sample_multi_needle_seq(&mut rng, train_len, n_ndl, w_swa);
            batch_toks.extend_from_slice(&s.tokens);
            batch_tgts.extend_from_slice(&s.targets);
            batch_wgts.extend_from_slice(&s.loss_weights);
        }
        // Cosine decay from 8.0e-3 down to 8.0e-4
        let prog = (step as f32) / (pretrain_steps as f32);
        let lr = 8.0e-4 + 0.5 * (8.0e-3 - 8.0e-4) * (1.0 + (PI * prog).cos());
        let gate_reg = if step > 250 && (step % 4) != 0 { 0.005 } else { 0.0 };
        last_loss = backbone.train_step(
            &batch_toks,
            &batch_tgts,
            &batch_wgts,
            train_batch,
            train_len,
            lr,
            8e-3,
            gate_reg,
            step,
        );
        if step == 1 || step % 70 == 0 || step == pretrain_steps {
            println!(
                "[Exp-A Pretrain L=64] step {:3}/{} | weighted_ce={:.4} | elapsed={:.2}s",
                step,
                pretrain_steps,
                last_loss,
                t_pre.elapsed().as_secs_f64()
            );
        }
    }

    // -------------------------------------------------------------------------
    // Experiment A.2: Freeze 100% of Backbone Weights & Post-Hoc Train GateSight MLPs
    // -------------------------------------------------------------------------
    let frozen_hash_before = backbone.param_fingerprint();
    let backbone_ref: &HybridBackbone = &backbone; // Strictly immutable reference!

    let n_calib_seqs = 128usize;
    let calib_prefill = 52usize;
    let mut mlps: [[GateSightMlp; 2]; 3] = [
        [GateSightMlp::new(20, 32, &mut rng), GateSightMlp::new(20, 32, &mut rng)],
        [GateSightMlp::new(40, 32, &mut rng), GateSightMlp::new(40, 32, &mut rng)],
        [GateSightMlp::new(60, 32, &mut rng), GateSightMlp::new(60, 32, &mut rng)],
    ];

    // Collect self-continuation LOO trajectories & offline gate means / recurrent half-lives in ONE batch
    let mut train_xs: Vec<Vec<Vec<Vec<f32>>>> = vec![vec![Vec::new(); 2]; 3];
    let mut train_ys: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); 2]; 3];
    let mut gate_accum = [0.0f64; 3];
    let mut gate_count = [0usize; 3];
    let mut g_bar_accum = [[0.0f64; REC_HEADS]; 3];
    let mut g_bar_count = 0usize;

    let mut rho_slow = 0.0f64;
    let mut ov_slow = 0.0f64;
    let mut cov_slow = 0.0f64;
    let mut rho_all = 0.0f64;
    let mut ov_all = 0.0f64;
    let mut cov_all = 0.0f64;

    let all_self_seqs = generate_frozen_self_continuations_batched(
        backbone_ref,
        &mut rng,
        n_calib_seqs,
        train_len,
        calib_prefill,
        6,
        w_swa,
    );
    let calib_ins = backbone_ref.forward_eval(&all_self_seqs, n_calib_seqs, train_len, None, true);

    for b in 0..n_calib_seqs {
        for rl in 0..3 {
            for t in 0..calib_prefill {
                let row = b * train_len + t;
                for m in 0..REC_HEADS {
                    g_bar_accum[rl][m] +=
                        calib_ins.rec_signals[rl].feats[(row * REC_HEADS + m) * 5 + 1] as f64;
                }
            }
        }
        g_bar_count += calib_prefill;

        for stage in 0..3 {
            let g_off = b * train_len * 4;
            for &gs in &calib_ins.attn_inspects[stage].gate_sig[g_off..g_off + calib_prefill * 4] {
                gate_accum[stage] += gs as f64;
                gate_count[stage] += 1;
            }
            for h in 0..2 {
                let u_full = backbone_ref.attn_layers[stage].closed_form_loo_utility(
                    &calib_ins.attn_inspects[stage],
                    b,
                    train_len,
                    calib_prefill,
                    h,
                );
                let evict_slice = &u_full[n_sink..(calib_prefill - w_swa)];
                let max_u = evict_slice.iter().copied().fold(0.0f32, f32::max);
                if max_u < 1e-6 {
                    continue;
                }
                for i in n_sink..(calib_prefill - w_swa) {
                    let x_feat = extract_cross_memory_features(&calib_ins.rec_signals, stage, b, i);
                    let u_norm = (u_full[i] / max_u).clamp(0.0, 1.0);
                    train_xs[stage][h].push(x_feat);
                    train_ys[stage][h].push(u_norm);
                }
            }
        }
    }

    let mut head_half_lives = [[0.0f64; REC_HEADS]; 3];
    let mut min_hl = f64::INFINITY;
    let mut max_hl = 0.0f64;
    for rl in 0..3 {
        for m in 0..REC_HEADS {
            let g_bar = g_bar_accum[rl][m] / (g_bar_count as f64);
            let hl = std::f64::consts::LN_2 / (-g_bar).max(1e-9);
            head_half_lives[rl][m] = hl;
            min_hl = min_hl.min(hl);
            max_hl = max_hl.max(hl);
        }
    }
    println!(
        "[Exp-A Timescales] Measured head half-lives ln(2)/(-g_bar) across R0..R4: min={:.2} tok (<4), max={:.1} tok (>=256) | R0=[{:.2}, {:.1}, {:.1}, {:.1}]",
        min_hl, max_hl, head_half_lives[0][0], head_half_lives[0][1], head_half_lives[0][2], head_half_lives[0][3]
    );
    assert!(min_hl < 4.0 && max_hl >= 256.0, "Half-life span failed: min={}, max={}", min_hl, max_hl);

    let gate_weights = [
        (gate_accum[0] / (gate_count[0] as f64)) as f32,
        (gate_accum[1] / (gate_count[1] as f64)) as f32,
        (gate_accum[2] / (gate_count[2] as f64)) as f32,
    ];
    println!(
        "[Exp-A Offline Gates] Calibrated attention output-gate means w_l = E[sigma(z_l)]: A1={:.3}, A3={:.3}, A5={:.3}",
        gate_weights[0], gate_weights[1], gate_weights[2]
    );

    // Standardize & train position-free per-head GateSight MLPs (d_in -> 32 -> 1) via BCE
    let mlp_steps = 450usize;
    let mlp_batch = 64usize;
    for stage in 0..3 {
        for h in 0..2 {
            mlps[stage][h].calibrate_standardizer(&train_xs[stage][h]);
            let n_ex = train_xs[stage][h].len();
            assert!(n_ex > 0);
            for step in 1..=mlp_steps {
                let mut bx = Vec::with_capacity(mlp_batch);
                let mut by = Vec::with_capacity(mlp_batch);
                for _ in 0..mlp_batch {
                    let idx = rand_usize(&mut rng, n_ex);
                    bx.push(train_xs[stage][h][idx].clone());
                    by.push(train_ys[stage][h][idx]);
                }
                let (_, grads) = mlps[stage][h].bce_loss_and_grads(&bx, &by);
                mlps[stage][h].step_adamw(&grads, 3.5e-3, 1e-4, step);
            }
        }
    }

    // Evaluate Spearman rho, Ov@10, Cov@10 on held-out L=128 sequences (batched!)
    let mut rho_mlp = 0.0f64;
    let mut ov_mlp = 0.0f64;
    let mut cov_mlp = 0.0f64;
    let mut corr_cnt = 0usize;

    let n_corr = 48usize;
    let mut corr_samples = Vec::with_capacity(n_corr);
    let mut corr_flat = Vec::with_capacity(n_corr * 128);
    for _ in 0..n_corr {
        let s128 = sample_multi_needle_seq(&mut rng, 128, 13, w_swa);
        corr_flat.extend_from_slice(&s128.tokens);
        corr_samples.push(s128);
    }
    let corr_ins = backbone_ref.forward_eval(&corr_flat, n_corr, 128, None, true);
    let best_stage = if gate_weights[2] >= gate_weights[1] && gate_weights[2] >= gate_weights[0] {
        2
    } else if gate_weights[1] >= gate_weights[0] {
        1
    } else {
        0
    };
    let pref = corr_samples[0].prefill_len;
    let ev_range = n_sink..(pref - w_swa);

    for b in 0..n_corr {
        for h in 0..2 {
            let u_full = backbone_ref.attn_layers[best_stage].closed_form_loo_utility(
                &corr_ins.attn_inspects[best_stage],
                b,
                128,
                pref,
                h,
            );
            let u_ev: Vec<f32> = ev_range.clone().map(|i| u_full[i]).collect();
            let mut slow_sc = Vec::with_capacity(u_ev.len());
            let mut all_sc = Vec::with_capacity(u_ev.len());
            let mut mlp_sc = Vec::with_capacity(u_ev.len());

            for i in ev_range.clone() {
                let rsig = &corr_ins.rec_signals[best_stage];
                let row = b * 128 + i;
                let slow_m = REC_HEADS - 1;
                let f_slow =
                    &rsig.feats[(row * REC_HEADS + slow_m) * 5..(row * REC_HEADS + slow_m + 1) * 5];
                slow_sc.push(f_slow[0] * f_slow[2] + f_slow[4]);

                let mut avg_val = 0.0f32;
                for m in 0..REC_HEADS {
                    let fm = &rsig.feats[(row * REC_HEADS + m) * 5..(row * REC_HEADS + m + 1) * 5];
                    avg_val += fm[0] * fm[2] + fm[4];
                }
                all_sc.push(avg_val / (REC_HEADS as f32));

                let x_feat = extract_cross_memory_features(&corr_ins.rec_signals, best_stage, b, i);
                mlp_sc.push(mlps[best_stage][h].predict_prob(&x_feat));
            }

            let (rs, os, cs) = utility_ranking_metrics(&slow_sc, &u_ev);
            let (ra, oa, ca) = utility_ranking_metrics(&all_sc, &u_ev);
            let (rm, om, cm) = utility_ranking_metrics(&mlp_sc, &u_ev);
            rho_slow += rs;
            ov_slow += os;
            cov_slow += cs;
            rho_all += ra;
            ov_all += oa;
            cov_all += ca;
            rho_mlp += rm;
            ov_mlp += om;
            cov_mlp += cm;
            corr_cnt += 1;
        }
    }
    let inv_cc = 1.0 / (corr_cnt.max(1) as f64);
    rho_slow *= inv_cc;
    ov_slow *= inv_cc;
    cov_slow *= inv_cc;
    rho_all *= inv_cc;
    ov_all *= inv_cc;
    cov_all *= inv_cc;
    rho_mlp *= inv_cc;
    ov_mlp *= inv_cc;
    cov_mlp *= inv_cc;

    println!("\n[Exp-A Cross-Memory Utility Anticipation @ L=128 (2x OOD)]");
    println!(
        "  All-Head Avg (beta||v||+|theta|) : Spearman={:.3} | Ov@10={:.3} | Cov@10={:.3}",
        rho_all, ov_all, cov_all
    );
    println!(
        "  Slow-Head >=256 (beta||v||+|theta|): Spearman={:.3} | Ov@10={:.3} | Cov@10={:.3}",
        rho_slow, ov_slow, cov_slow
    );
    println!(
        "  GateSight Position-Free MLP      : Spearman={:.3} | Ov@10={:.3} | Cov@10={:.3}",
        rho_mlp, ov_mlp, cov_mlp
    );

    // -------------------------------------------------------------------------
    // Experiment A.3: Zero-Shot KV/MES Eviction Evaluation at L = 64, 128, 256 (4x OOD!)
    // -------------------------------------------------------------------------
    let eval_configs = [
        (64usize, 6usize, 96usize),   // 1x In-Distribution (6 needles)
        (128usize, 13usize, 80usize), // 2x OOD Extrapolation (13 needles)
        (256usize, 24usize, 64usize), // 4x OOD Extrapolation (24 needles)
    ];
    let budgets_p = [0.10f32, 0.20f32, 0.35f32];
    let policies = [
        ("FIFO / SWA-Only", EvictPolicy::FifoSwaOnly),
        ("Key-L2 / KeyDiff Heuristic", EvictPolicy::KeyDiffHeuristic),
        ("SnapKV Tail Probe", EvictPolicy::SnapKvTailProbe),
        ("GateSight (Flat Budget)", EvictPolicy::GateSightFlat),
        ("GateSight (Gate-Proportional)", EvictPolicy::GateSightGateProp),
    ];

    // Store [len_idx][budget_idx][policy_idx] and full_kv[len_idx]
    let mut full_kv_acc = [0.0f64; 3];
    let mut exp_a_grid = [[[0.0f64; 5]; 3]; 3];

    println!("\n[Exp-A Post-Hoc Frozen-Backbone KV Eviction Recall Accuracy (%)]");
    for (li, &(elen, n_ndl, n_eval)) in eval_configs.iter().enumerate() {
        let mut samples = Vec::with_capacity(n_eval);
        for _ in 0..n_eval {
            samples.push(sample_multi_needle_seq(&mut rng, elen, n_ndl, w_swa));
        }
        let pref_len = samples[0].prefill_len;
        let mut all_pref_toks = Vec::with_capacity(n_eval * pref_len);
        let mut all_full_toks = Vec::with_capacity(n_eval * elen);
        for s in &samples {
            all_pref_toks.extend_from_slice(&s.tokens[..pref_len]);
            all_full_toks.extend_from_slice(&s.tokens);
        }
        // Single batched query-agnostic prefill inspection strictly on `[0..pref_len)`!
        let pref_ins = backbone_ref.forward_eval(&all_pref_toks, n_eval, pref_len, None, true);

        full_kv_acc[li] = evaluate_eviction_policy(
            backbone_ref,
            &pref_ins,
            &all_full_toks,
            &mlps,
            &gate_weights,
            &samples,
            elen,
            n_sink,
            w_swa,
            k_min,
            1.0,
            EvictPolicy::FullKv,
        );
        println!(
            "  --- Context L={} ({}x train len, {} needles) | Full-KV Ceiling: {:5.1}% ---",
            elen,
            elen / train_len,
            n_ndl,
            full_kv_acc[li] * 100.0
        );
        for (bi, &p) in budgets_p.iter().enumerate() {
            for (pi, &(_, pol)) in policies.iter().enumerate() {
                exp_a_grid[li][bi][pi] = evaluate_eviction_policy(
                    backbone_ref,
                    &pref_ins,
                    &all_full_toks,
                    &mlps,
                    &gate_weights,
                    &samples,
                    elen,
                    n_sink,
                    w_swa,
                    k_min,
                    p,
                    pol,
                );
            }
            println!(
                "    p={:.2} | FIFO={:5.1}% | KeyDiff={:5.1}% | SnapKV={:5.1}% | GateSight-Flat={:5.1}% | GateSight-GateProp={:5.1}%",
                p,
                exp_a_grid[li][bi][0] * 100.0,
                exp_a_grid[li][bi][1] * 100.0,
                exp_a_grid[li][bi][2] * 100.0,
                exp_a_grid[li][bi][3] * 100.0,
                exp_a_grid[li][bi][4] * 100.0,
            );
        }
    }

    // Assert 100% of backbone weights remained bit-identical after all post-hoc GateSight steps!
    let frozen_hash_after = backbone.param_fingerprint();
    assert_eq!(
        frozen_hash_before, frozen_hash_after,
        "Backbone weights mutated during post-hoc GateSight!"
    );

    // -------------------------------------------------------------------------
    // Experiment B: FwRT Content-Gated Sparse Slot Revision vs FIFO Fixed-Slot Memory (M = 16)
    // -------------------------------------------------------------------------
    let mut rng_b = Rng::new(424242);
    let m_slots = 16usize;
    let d_slot = 32usize;
    let mut fwrt = FwRtSlotModel::new(VOCAB_B, d_slot, m_slots, SlotPolicy::FwRtContentGated, &mut rng_b);
    let mut fifo = FwRtSlotModel::new(VOCAB_B, d_slot, m_slots, SlotPolicy::FifoRingBuffer, &mut rng_b);

    let b_steps = 360usize;
    let b_batch = 6usize;
    let b_train_len = 36usize;

    for step in 1..=b_steps {
        let prog = (step as f32) / (b_steps as f32);
        let lr = 6e-4 + 0.5 * (5.2e-3 - 6e-4) * (1.0 + (PI * prog).cos());

        let mut g_fw_acc = fwrt.zero_grads();
        let mut g_fi_acc = fifo.zero_grads();

        for _ in 0..b_batch {
            let samp = sample_slot_recall_seq(&mut rng_b, b_train_len);
            for (is_fw, model) in [(true, &fwrt), (false, &fifo)] {
                let out = model.forward(&samp.tokens, true);
                let mut dlogits = vec![0.0f32; b_train_len * VOCAB_B];
                let mut w_sum = 0.0f32;
                let mut row_w = vec![0.03f32; b_train_len];
                for &qp in &samp.query_positions {
                    row_w[qp] = 3.0;
                }
                for &w in &row_w {
                    w_sum += w;
                }
                for t in 0..b_train_len {
                    let wt = row_w[t] / w_sum;
                    let probs = softmax_slice(&out.logits[t * VOCAB_B..(t + 1) * VOCAB_B]);
                    let tgt = samp.targets[t];
                    for c in 0..VOCAB_B {
                        dlogits[t * VOCAB_B + c] = wt * (probs[c] - if c == tgt { 1.0 } else { 0.0 });
                    }
                }
                let lb = if is_fw { 0.025 } else { 0.0 };
                let g = model.backward(&samp.tokens, &out, &dlogits, lb);
                if is_fw {
                    FwRtSlotModel::accum_grads(&mut g_fw_acc, &g);
                } else {
                    FwRtSlotModel::accum_grads(&mut g_fi_acc, &g);
                }
            }
        }
        let inv_b = 1.0 / (b_batch as f32);
        fwrt.step_adamw(&g_fw_acc, lr, 1e-3, step, inv_b);
        fifo.step_adamw(&g_fi_acc, lr, 1e-3, step, inv_b);
    }

    let exp_b_lens = [32usize, 64usize, 128usize]; // 2M, 4M, 8M for M = 16
    let mut fwrt_acc = [0.0f64; 3];
    let mut fifo_acc = [0.0f64; 3];
    let mut fwrt_filler_gate = 0.0f64;
    let mut fwrt_write_gate = 0.0f64;
    let mut fg_cnt = 0usize;
    let mut wg_cnt = 0usize;

    println!("\n[Exp-B Fixed-Slot Recurrent KV Bank (M = 16): FwRT Sparse Slot Revision vs FIFO]");
    for (li, &elen) in exp_b_lens.iter().enumerate() {
        let n_eval = 100usize;
        let mut c_fw = 0usize;
        let mut c_fi = 0usize;
        let mut tot = 0usize;
        for _ in 0..n_eval {
            let samp = sample_slot_recall_seq(&mut rng_b, elen);
            let o_fw = fwrt.forward(&samp.tokens, false);
            let o_fi = fifo.forward(&samp.tokens, false);
            for t in 1..(elen - 6) {
                let tok = samp.tokens[t];
                if (B_VAL_BASE..B_VAL_BASE + B_NUM_VALS).contains(&tok) {
                    fwrt_write_gate += o_fw.gates[t] as f64;
                    wg_cnt += 1;
                } else if tok >= B_FIL_BASE {
                    fwrt_filler_gate += o_fw.gates[t] as f64;
                    fg_cnt += 1;
                }
            }
            for &qp in &samp.query_positions {
                let pred_fw = o_fw.logits[qp * VOCAB_B..(qp + 1) * VOCAB_B]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0;
                let pred_fi = o_fi.logits[qp * VOCAB_B..(qp + 1) * VOCAB_B]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0;
                if pred_fw == samp.targets[qp] {
                    c_fw += 1;
                }
                if pred_fi == samp.targets[qp] {
                    c_fi += 1;
                }
                tot += 1;
            }
        }
        fwrt_acc[li] = (c_fw as f64) / (tot as f64);
        fifo_acc[li] = (c_fi as f64) / (tot as f64);
        println!(
            "  L={:3} ({}M, M={}) | FIFO Fixed-Slot: {:5.1}% | FwRT Content-Gated Slot Revision: {:5.1}% (delta={:+5.1}%)",
            elen,
            elen / m_slots,
            m_slots,
            fifo_acc[li] * 100.0,
            fwrt_acc[li] * 100.0,
            (fwrt_acc[li] - fifo_acc[li]) * 100.0
        );
    }
    let mean_wg = fwrt_write_gate / (wg_cnt.max(1) as f64);
    let mean_fg = fwrt_filler_gate / (fg_cnt.max(1) as f64);
    println!(
        "  [FwRT Gate Selectivity] mean gamma(binding)={:.3} vs mean gamma(filler)={:.3}",
        mean_wg, mean_fg
    );

    let total_elapsed = t0.elapsed().as_secs_f64();
    println!("\nTotal benchmark runtime: {:.2}s", total_elapsed);

    // -------------------------------------------------------------------------
    // Export Structured JSON to `galois/experiments/idea4_gatesight_mes.json`
    // -------------------------------------------------------------------------
    let out_path = if Path::new("Cargo.toml").exists() {
        "experiments/idea4_gatesight_mes.json"
    } else {
        "galois/experiments/idea4_gatesight_mes.json"
    };
    if let Some(parent) = Path::new(out_path).parent() {
        let _ = fs::create_dir_all(parent);
    }

    let verify_json = if let Some(vr) = verify_opt {
        format!(
            concat!(
                "  \"verification\": {{\n",
                "    \"passed\": true,\n",
                "    \"loo_eq2_max_abs_diff\": {:.6e},\n",
                "    \"loo_gated_max_abs_diff\": {:.6e},\n",
                "    \"loo_utility_max_abs_diff\": {:.6e},\n",
                "    \"budget_solver_max_sum_err\": {},\n",
                "    \"budget_solver_min_floor_margin\": {},\n",
                "    \"gatesight_online_causality_max_diff\": {:.6e},\n",
                "    \"fwrt_causality_max_diff\": {:.6e},\n",
                "    \"gatesight_mlp_grad_max_rel_err\": {:.6e},\n",
                "    \"fwrt_grad_max_rel_err\": {:.6e}\n",
                "  }},\n"
            ),
            vr.loo_eq2_max_abs_diff,
            vr.loo_gated_max_abs_diff,
            vr.loo_utility_max_abs_diff,
            vr.budget_max_sum_err,
            vr.budget_min_floor_margin,
            vr.gatesight_causality_max_diff,
            vr.fwrt_causality_max_diff,
            vr.gatesight_mlp_grad_max_rel_err,
            vr.fwrt_grad_max_rel_err,
        )
    } else {
        String::new()
    };

    let fmt_len_block = |li: usize| -> String {
        let (elen, n_ndl, _) = eval_configs[li];
        let mut s = format!(
            "      \"L_{}\": {{\n        \"seq_len\": {},\n        \"ood_multiplier\": {},\n        \"n_needles\": {},\n        \"full_kv_recall\": {:.4},\n        \"budgets\": {{\n",
            elen,
            elen,
            elen / train_len,
            n_ndl,
            full_kv_acc[li]
        );
        for (bi, &p) in budgets_p.iter().enumerate() {
            let comma = if bi + 1 < budgets_p.len() { "," } else { "" };
            s.push_str(&format!(
                "          \"p_{:.2}\": {{\"fifo_swa\": {:.4}, \"keydiff\": {:.4}, \"snapkv_tail\": {:.4}, \"gatesight_flat\": {:.4}, \"gatesight_gate_prop\": {:.4}}}{}\n",
                p,
                exp_a_grid[li][bi][0],
                exp_a_grid[li][bi][1],
                exp_a_grid[li][bi][2],
                exp_a_grid[li][bi][3],
                exp_a_grid[li][bi][4],
                comma
            ));
        }
        s.push_str("        }\n      }");
        s
    };

    let json = format!(
        concat!(
            "{{\n",
            "  \"experiment\": \"idea4_gatesight_mes\",\n",
            "  \"date\": \"2026-12-12\",\n",
            "  \"papers\": [\"arXiv:2610.14754 (GateSight)\", \"arXiv:2611.36210 (FwRT)\"],\n",
            "  \"backend\": \"{}\",\n",
            "  \"elapsed_seconds\": {:.3},\n",
            "{}",
            "  \"experiment_a_gatesight_posthoc_eviction\": {{\n",
            "    \"backbone_frozen_verified\": true,\n",
            "    \"backbone_fnv1a_fingerprint\": \"0x{:016x}\",\n",
            "    \"pretrain_seq_len\": {},\n",
            "    \"pretrain_final_ce\": {:.5},\n",
            "    \"recurrent_half_lives_tokens\": {{\n",
            "      \"min_half_life\": {:.3},\n",
            "      \"max_half_life\": {:.3},\n",
            "      \"layer0_heads\": [{:.3}, {:.3}, {:.3}, {:.3}],\n",
            "      \"layer2_heads\": [{:.3}, {:.3}, {:.3}, {:.3}],\n",
            "      \"layer4_heads\": [{:.3}, {:.3}, {:.3}, {:.3}]\n",
            "    }},\n",
            "    \"calibrated_output_gate_means\": [{:.4}, {:.4}, {:.4}],\n",
            "    \"utility_anticipation_metrics_l128\": {{\n",
            "      \"all_head_avg\": {{\"spearman_rho\": {:.4}, \"ov_at_10\": {:.4}, \"cov_at_10\": {:.4}}},\n",
            "      \"slow_head_ge256\": {{\"spearman_rho\": {:.4}, \"ov_at_10\": {:.4}, \"cov_at_10\": {:.4}}},\n",
            "      \"gatesight_mlp\": {{\"spearman_rho\": {:.4}, \"ov_at_10\": {:.4}, \"cov_at_10\": {:.4}}}\n",
            "    }},\n",
            "    \"recall_by_length\": {{\n",
            "{},\n",
            "{},\n",
            "{}\n",
            "    }}\n",
            "  }},\n",
            "  \"experiment_b_fwrt_sparse_slot_revision\": {{\n",
            "    \"slot_capacity_m\": {},\n",
            "    \"slot_dim\": {},\n",
            "    \"fwrt_mean_write_gate_on_bindings\": {:.4},\n",
            "    \"fwrt_mean_write_gate_on_filler\": {:.4},\n",
            "    \"recall_by_context_length\": {{\n",
            "      \"L_32_2M\": {{\"fifo_fixed_slot\": {:.4}, \"fwrt_gated_revision\": {:.4}}},\n",
            "      \"L_64_4M\": {{\"fifo_fixed_slot\": {:.4}, \"fwrt_gated_revision\": {:.4}}},\n",
            "      \"L_128_8M\": {{\"fifo_fixed_slot\": {:.4}, \"fwrt_gated_revision\": {:.4}}}\n",
            "    }}\n",
            "  }}\n",
            "}}\n"
        ),
        backend::backend_name(),
        total_elapsed,
        verify_json,
        frozen_hash_after,
        train_len,
        last_loss,
        min_hl,
        max_hl,
        head_half_lives[0][0],
        head_half_lives[0][1],
        head_half_lives[0][2],
        head_half_lives[0][3],
        head_half_lives[1][0],
        head_half_lives[1][1],
        head_half_lives[1][2],
        head_half_lives[1][3],
        head_half_lives[2][0],
        head_half_lives[2][1],
        head_half_lives[2][2],
        head_half_lives[2][3],
        gate_weights[0],
        gate_weights[1],
        gate_weights[2],
        rho_all,
        ov_all,
        cov_all,
        rho_slow,
        ov_slow,
        cov_slow,
        rho_mlp,
        ov_mlp,
        cov_mlp,
        fmt_len_block(0),
        fmt_len_block(1),
        fmt_len_block(2),
        m_slots,
        d_slot,
        mean_wg,
        mean_fg,
        fifo_acc[0],
        fwrt_acc[0],
        fifo_acc[1],
        fwrt_acc[1],
        fifo_acc[2],
        fwrt_acc[2],
    );

    fs::write(out_path, json).expect("Failed to write experiments/idea4_gatesight_mes.json");
    println!("Saved structured benchmark JSON to `{}`", out_path);
}

// =============================================================================
// 9. Public CLI Entry Point (`verify` | `bench` | `all` | `help`)
// =============================================================================

pub fn run_cli(args: &[String]) {
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("all");
    match cmd {
        "verify" => {
            let _ = run_verify();
        }
        "bench" => {
            run_bench(None);
        }
        "all" => {
            let vr = run_verify();
            run_bench(Some(&vr));
        }
        "help" | "--help" | "-h" => {
            println!("Usage: idea4_runner [verify | bench | all | help]");
            println!("  verify : Run closed-form LOO Eq. 2, gate-proportional budget, causality & FD gradient checks");
            println!("  bench  : Run post-hoc GateSight 4x-OOD KV eviction & FwRT M=16 slot revision benchmarks");
            println!("  all    : Run verify followed by bench and export experiments/idea4_gatesight_mes.json (default)");
        }
        other => {
            eprintln!("Unknown subcommand `{}` (expected: verify | bench | all | help)", other);
            std::process::exit(1);
        }
    }
}

