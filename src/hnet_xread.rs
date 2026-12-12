//! Zero-Blind-Spot Extreme-Compression (`1 -> 24B`) Galois-HNet:
//!   1. `LocalSWA64` (AdamW + Shared Key-Shift + HeadGate, zero Newton-Schulz overhead):
//!      Covers bytes `t-63..=t` (`64B >= max_chunk_len = 60B`), eliminating the `5..23B` intra-chunk prefix blind spot.
//!   2. `CrossRead` (`Write-24B / Read-1B` Fused CUDA Causal Cross-Attention, `T x M`):
//!      Eliminates the single-frozen-vector (`+c_{k-1}`) bottleneck by letting every byte `t`
//!      dynamically query all completed/active `24B` Trunk outputs `0 ..= chunk_of_tok[t]`
//!      with zero `(B, H, T, M)` score-matrix allocation and zero backward atomics.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::bpe::BpeTokenizer;
use crate::model::Rng;

const LN2: f64 = std::f64::consts::LN_2;
const AUX_LOSS_WEIGHT: f32 = 0.03;
const LIF_KAPPA: f32 = 1.5;

#[cfg(feature = "cuda")]
extern "C" {
    fn galois_cuda_hnet_xread_fwd_f32(
        q: *const f32, k: *const f32, v: *const f32, cot_host: *const i32,
        out: *mut f32, lse: *mut f32, b: i32, t: i32, m: i32, h: i32,
    );
    fn galois_cuda_hnet_xread_bwd_f32(
        q: *const f32, k: *const f32, v: *const f32,
        out: *const f32, dout: *const f32, lse: *const f32,
        cot_host: *const i32,
        dq: *mut f32, dk: *mut f32, dv: *mut f32, d_buf: *mut f32,
        b: i32, t: i32, m: i32, h: i32,
    );
}

pub fn hnet_xread_fwd(
    q: &Buf, k: &Buf, v: &Buf, cot: &[i32],
    batch: usize, seq_len: usize, m_slots: usize, n_heads: usize,
) -> (Buf, Buf) {
    let rows = batch * seq_len;
    let dim = n_heads * 64;
    let mut out = Buf::uninit(rows * dim);
    let mut lse = Buf::uninit(rows * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_hnet_xread_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), cot.as_ptr(),
            out.as_mut_ptr(), lse.as_mut_ptr(),
            batch as i32, seq_len as i32, m_slots as i32, n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, cot, m_slots, &mut out, &mut lse);
        panic!("hnet_xread requires --features cuda");
    }
    (out, lse)
}

pub fn hnet_xread_bwd(
    q: &Buf, k: &Buf, v: &Buf, out: &Buf, dout: &Buf, lse: &Buf, cot: &[i32],
    batch: usize, seq_len: usize, m_slots: usize, n_heads: usize,
) -> (Buf, Buf, Buf) {
    let rows = batch * seq_len;
    let total_m = batch * m_slots;
    let dim = n_heads * 64;
    let mut dq = Buf::uninit(rows * dim);
    let mut dk = Buf::uninit(total_m * dim);
    let mut dv = Buf::uninit(total_m * dim);
    let mut d_buf = Buf::uninit(rows * n_heads);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_hnet_xread_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(),
            out.as_ptr(), dout.as_ptr(), lse.as_ptr(),
            cot.as_ptr(),
            dq.as_mut_ptr(), dk.as_mut_ptr(), dv.as_mut_ptr(), d_buf.as_mut_ptr(),
            batch as i32, seq_len as i32, m_slots as i32, n_heads as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, out, dout, lse, cot, &mut dq, &mut dk, &mut dv, &mut d_buf);
    }
    (dq, dk, dv)
}

fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

fn compute_m_max(seq_len: usize, target_chunk_bytes: f32) -> usize {
    if target_chunk_bytes > 0.0 {
        let raw = ((seq_len as f32) / target_chunk_bytes).ceil() as usize;
        (((raw + 63) / 64) * 64).max(64)
    } else {
        (((seq_len * 7 + 15) / 16 + 63) / 64 * 64).max(64)
    }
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

// =============================================================================
// 1. Local Byte Block (Optional AdamW SWA(64)+KS+HeadGate + Canon-4 + 2d FFN + Engram)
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
        // SWA projections use AdamW (false) so zero extra Newton-Schulz launches are incurred!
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
    x_in: Buf, h1: Buf,
    swa: Option<LocalSwaSubTape>,
    x1: Buf, h2: Buf, ffn_u: Buf, ffn_a: Option<Buf>, ffn_bf16: bool, e_proj: Buf,
    batch: usize, seq_len: usize,
}

// =============================================================================
// 2. Write-24B / Read-1B Strictly-Causal CrossRead Block (Zero Newton-Schulz)
// =============================================================================

struct CrossReadBlock {
    dl: usize,
    dt: usize,
    n_heads: usize,
    q_in_norm: Buf, // [dl]
    c_in_norm: Buf, // [dt]
    w_q: Buf,       // [dl, dl]
    w_kv: Buf,      // [2 * dl, dt]
    q_norm: Buf,    // [64]
    k_norm: Buf,    // [64]
    w_gate: Buf,    // [H, dl]
    w_out: Buf,     // [dl, dl]
}

impl CrossReadBlock {
    fn new(dl: usize, dt: usize, rng: &mut Rng) -> Self {
        assert!(dl % 64 == 0, "CrossRead requires dl % 64 == 0");
        let n_heads = dl / 64;
        let sq = (2.0 / dl as f32).sqrt() * 0.5;
        let sc = (2.0 / dt as f32).sqrt() * 0.5;
        Self {
            dl, dt, n_heads,
            q_in_norm: Buf::from_slice(&vec![1.0; dl]),
            c_in_norm: Buf::from_slice(&vec![1.0; dt]),
            w_q: rng.normal_buf(dl * dl, sq),
            w_kv: rng.normal_buf((2 * dl) * dt, sc),
            q_norm: Buf::from_slice(&vec![1.0; 64]),
            k_norm: Buf::from_slice(&vec![1.0; 64]),
            w_gate: rng.normal_buf(n_heads * dl, 0.02),
            w_out: rng.normal_buf(dl * dl, sq * 0.5),
        }
    }
    fn num_params(&self) -> usize {
        self.q_in_norm.len() + self.c_in_norm.len() + self.w_q.len() + self.w_kv.len()
            + self.q_norm.len() + self.k_norm.len() + self.w_gate.len() + self.w_out.len()
    }
}

struct CrossReadGrads {
    q_in_norm: Buf, c_in_norm: Buf, w_q: Buf, w_kv: Buf,
    q_norm: Buf, k_norm: Buf, w_gate: Buf, w_out: Buf,
}
impl CrossReadGrads {
    fn new(b: &CrossReadBlock) -> Self {
        Self {
            q_in_norm: Buf::zeros(b.q_in_norm.len()),
            c_in_norm: Buf::zeros(b.c_in_norm.len()),
            w_q: Buf::zeros(b.w_q.len()),
            w_kv: Buf::zeros(b.w_kv.len()),
            q_norm: Buf::zeros(b.q_norm.len()),
            k_norm: Buf::zeros(b.k_norm.len()),
            w_gate: Buf::zeros(b.w_gate.len()),
            w_out: Buf::zeros(b.w_out.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.q_in_norm.zero_fill(); self.c_in_norm.zero_fill();
        self.w_q.zero_fill(); self.w_kv.zero_fill();
        self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.w_gate.zero_fill(); self.w_out.zero_fill();
    }
    fn push_grads<'a>(&'a self, all_g: &mut Vec<&'a Buf>) {
        all_g.extend([
            &self.q_in_norm, &self.c_in_norm, &self.w_q, &self.w_kv,
            &self.q_norm, &self.k_norm, &self.w_gate, &self.w_out,
        ]);
    }
}

struct CrossReadOpt {
    q_in_norm: Opt1D, c_in_norm: Opt1D, w_q: Opt2D, w_kv: Opt2D,
    q_norm: Opt1D, k_norm: Opt1D, w_gate: Opt2D, w_out: Opt2D,
}
impl CrossReadOpt {
    fn new(b: &CrossReadBlock) -> Self {
        Self {
            q_in_norm: Opt1D::new(b.dl),
            c_in_norm: Opt1D::new(b.dt),
            w_q: Opt2D::new(b.dl, b.dl, false),
            w_kv: Opt2D::new(2 * b.dl, b.dt, false),
            q_norm: Opt1D::new(64),
            k_norm: Opt1D::new(64),
            w_gate: Opt2D::new(b.n_heads, b.dl, false),
            w_out: Opt2D::new(b.dl, b.dl, false),
        }
    }
    fn step(&mut self, b: &mut CrossReadBlock, g: &CrossReadGrads, lr: f32, wd: f32, s: usize, eff: f32) {
        let xlr = lr * 2.0;
        self.q_in_norm.step(&mut b.q_in_norm, &g.q_in_norm, lr, 0.0, s, eff);
        self.c_in_norm.step(&mut b.c_in_norm, &g.c_in_norm, lr, 0.0, s, eff);
        self.w_q.step(&mut b.w_q, &g.w_q, xlr, wd, s, eff);
        self.w_kv.step(&mut b.w_kv, &g.w_kv, xlr, wd, s, eff);
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.w_gate.step(&mut b.w_gate, &g.w_gate, xlr, wd, s, eff);
        self.w_out.step(&mut b.w_out, &g.w_out, xlr, wd, s, eff);
    }
}

struct CrossReadTape {
    x_in: Buf,
    c_in: Buf,
    hq: Buf,
    hc: Buf,
    q_raw: Buf,
    k_raw: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    o_xr: Buf,
    lse_xr: Buf,
    gs: Buf,
    o_gated: Buf,
    batch: usize,
    seq_len: usize,
    m_slots: usize,
}

// =============================================================================
// 3. Trunk Block (FullCausal+KS+HeadGate on L0/L2, DTPR-H Static QAKS on L1)
// =============================================================================

struct TrunkBlock {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    dtpr_mode: u8,
    norm1: Buf,
    qkv_w: Buf,
    q_norm: Buf,
    k_norm: Buf,
    v_res_alpha: Buf,
    ks_w: Buf,
    gate_w: Buf,
    out_proj_w: Buf,
    norm2: Buf,
    w1: Buf,
    w2: Buf,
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

// =============================================================================
// 4. HNetXReadTrainer
// =============================================================================

#[derive(Clone, Copy)]
pub struct XReadCfg {
    pub d_local: usize,
    pub d_trunk: usize,
    pub n_trunk: usize,
    pub n_heads_trunk: usize,
    pub target_chunk_bytes: f32,
    pub dec_swa_window: usize,
    pub use_cross_read: bool,
}

pub struct HNetXReadTrainer {
    pub cfg: XReadCfg,
    pub tau_pi: f32,
    pub last_mean_chunk_len: f32,
    engram_n_slots: usize,
    engram_hd: usize,
    span_n_slots: usize,
    span_hd: usize,

    tok_emb: Buf,
    engram_tables: Vec<Buf>,
    enc_block: LocalBlock,
    aux_norm: Buf,
    w_aux: Buf,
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
    xread: Option<CrossReadBlock>,
    out_engram_proj: Buf,
    out_engram_gate: Buf,
    norm_f: Buf,
    lm_head: Buf,

    g_emb: Buf,
    g_engram_tables: Vec<Buf>,
    g_enc: LocalGrads,
    g_aux_norm: Buf,
    g_w_aux: Buf,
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
    g_xread: Option<CrossReadGrads>,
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
    o_xread: Option<CrossReadOpt>,
    o_out_engram_proj: Opt2D,
    o_out_engram_gate: Opt1D,
    o_norm_f: Opt1D,
    o_lm_head: Opt2D,
}

impl HNetXReadTrainer {
    pub fn new(cfg: XReadCfg, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let dl = cfg.d_local;
        let dt = cfg.d_trunk;
        let h_local = (dl / 64).max(2);
        let use_nm = true;

        let engram_n_slots = 131072usize;
        let engram_hd = 32usize;
        let eg_in = 4 * engram_hd;
        let span_n_slots = 16384usize;
        let span_hd = 32usize;
        let span_in = 2 * span_hd;

        let tok_emb = rng.normal_buf(256 * dl, 0.02);
        let engram_tables: Vec<Buf> = (0..4).map(|_| rng.normal_buf(engram_n_slots * engram_hd, 0.02)).collect();
        let enc_block = LocalBlock::new(dl, h_local, 0, eg_in, true, &mut rng);

        let aux_norm = Buf::from_slice(&vec![1.0; dl]);
        let w_aux = rng.normal_buf(256 * dl, 0.02);

        let span_tables: Vec<Buf> = (0..2).map(|_| rng.normal_buf(span_n_slots * span_hd, 0.02)).collect();
        let w_span_proj = rng.normal_buf(dt * span_in, (1.0 / span_in as f32).sqrt() * 0.5);
        let span_gate = Buf::from_slice(&vec![0.25; dt]);

        let pool_norm = Buf::from_slice(&vec![1.0; dl]);
        let pool_scale = Buf::from_slice(&vec![0.50; dl]);
        let w_up = rng.normal_buf(dt * dl, (1.0 / dl as f32).sqrt());
        let w_down = rng.normal_buf(dl * dt, (1.0 / dt as f32).sqrt() * 0.5);
        let coarse_scale = Buf::from_slice(&vec![0.50; dl]);
        let pos_cap = if cfg.target_chunk_bytes > 6.0 { 64usize } else { 12usize };
        let chunk_pos_emb = rng.normal_buf(pos_cap * dl, 0.02);

        let mut trunk_blocks = Vec::with_capacity(cfg.n_trunk);
        let dtpr_l = cfg.n_trunk / 2;
        for l in 0..cfg.n_trunk {
            let dm = if l == dtpr_l { 1u8 } else { 0u8 };
            trunk_blocks.push(TrunkBlock::new(dt, cfg.n_heads_trunk, dm, &mut rng));
        }

        let dec_block = LocalBlock::new(dl, h_local, cfg.dec_swa_window, eg_in, false, &mut rng);
        let xread = if cfg.use_cross_read { Some(CrossReadBlock::new(dl, dt, &mut rng)) } else { None };

        let out_engram_proj = rng.normal_buf(dl * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5);
        let out_engram_gate = Buf::from_slice(&vec![0.50; dl]);
        let norm_f = Buf::from_slice(&vec![1.0; dl]);
        let lm_head = rng.normal_buf(256 * dl, 0.02);

        let g_emb = Buf::zeros(tok_emb.len());
        let g_engram_tables: Vec<Buf> = engram_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_enc = LocalGrads::new(&enc_block);
        let g_aux_norm = Buf::zeros(dl);
        let g_w_aux = Buf::zeros(w_aux.len());
        let g_span_tables: Vec<Buf> = span_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_w_span_proj = Buf::zeros(w_span_proj.len());
        let g_span_gate = Buf::zeros(span_gate.len());
        let g_pool_norm = Buf::zeros(dl);
        let g_pool_scale = Buf::zeros(dl);
        let g_w_up = Buf::zeros(w_up.len());
        let g_trunk: Vec<TrunkGrads> = trunk_blocks.iter().map(TrunkGrads::new).collect();
        let g_w_down = Buf::zeros(w_down.len());
        let g_coarse_scale = Buf::zeros(dl);
        let g_chunk_pos_emb = Buf::zeros(chunk_pos_emb.len());
        let g_dec = LocalGrads::new(&dec_block);
        let g_xread = xread.as_ref().map(CrossReadGrads::new);
        let g_out_engram_proj = Buf::zeros(out_engram_proj.len());
        let g_out_engram_gate = Buf::zeros(dl);
        let g_norm_f = Buf::zeros(dl);
        let g_lm_head = Buf::zeros(lm_head.len());

        let o_emb = Opt1D::new(tok_emb.len());
        let o_engram: Vec<Opt1D> = engram_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_enc = LocalOpt::new(&enc_block, use_nm);
        let o_aux_norm = Opt1D::new(dl);
        let o_w_aux = Opt2D::new(256, dl, false);
        let o_span: Vec<Opt1D> = span_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_w_span_proj = Opt2D::new(dt, span_in, use_nm);
        let o_span_gate = Opt1D::new(dt);
        let o_pool_norm = Opt1D::new(dl);
        let o_pool_scale = Opt1D::new(dl);
        let o_w_up = Opt2D::new(dt, dl, use_nm);
        let o_trunk: Vec<TrunkOpt> = trunk_blocks.iter().map(|b| TrunkOpt::new(b, use_nm)).collect();
        let o_w_down = Opt2D::new(dl, dt, use_nm);
        let o_coarse_scale = Opt1D::new(dl);
        let o_chunk_pos_emb = Opt1D::new(chunk_pos_emb.len());
        let o_dec = LocalOpt::new(&dec_block, use_nm);
        let o_xread = xread.as_ref().map(CrossReadOpt::new);
        let o_out_engram_proj = Opt2D::new(dl, eg_in, use_nm);
        let o_out_engram_gate = Opt1D::new(dl);
        let o_norm_f = Opt1D::new(dl);
        let o_lm_head = Opt2D::new(256, dl, false);

        Self {
            cfg,
            tau_pi: if cfg.target_chunk_bytes > 0.0 { (cfg.target_chunk_bytes * 2.8).clamp(4.0, 90.0) } else { 11.0 },
            last_mean_chunk_len: if cfg.target_chunk_bytes > 0.0 { cfg.target_chunk_bytes } else { 2.5 },
            engram_n_slots, engram_hd, span_n_slots, span_hd,
            tok_emb, engram_tables, enc_block, aux_norm, w_aux,
            span_tables, w_span_proj, span_gate, pool_norm, pool_scale,
            w_up, trunk_blocks, w_down, coarse_scale, chunk_pos_emb,
            dec_block, xread, out_engram_proj, out_engram_gate, norm_f, lm_head,
            g_emb, g_engram_tables, g_enc, g_aux_norm, g_w_aux,
            g_span_tables, g_w_span_proj, g_span_gate, g_pool_norm, g_pool_scale,
            g_w_up, g_trunk, g_w_down, g_coarse_scale, g_chunk_pos_emb,
            g_dec, g_xread, g_out_engram_proj, g_out_engram_gate, g_norm_f, g_lm_head,
            step: 0,
            o_emb, o_engram, o_enc, o_aux_norm, o_w_aux,
            o_span, o_w_span_proj, o_span_gate, o_pool_norm, o_pool_scale,
            o_w_up, o_trunk, o_w_down, o_coarse_scale, o_chunk_pos_emb,
            o_dec, o_xread, o_out_engram_proj, o_out_engram_gate, o_norm_f, o_lm_head,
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
        for t in &self.engram_tables { n += t.len(); }
        for t in &self.span_tables { n += t.len(); }
        for b in &self.trunk_blocks { n += b.num_params(); }
        if let Some(ref xr) = self.xread { n += xr.num_params(); }
        n
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_engram_tables { g.zero_fill(); }
        for g in &mut self.g_span_tables { g.zero_fill(); }
        self.g_enc.zero_fill();
        self.g_aux_norm.zero_fill();
        self.g_w_aux.zero_fill();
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
        if let Some(ref mut gxr) = self.g_xread { gxr.zero_fill(); }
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
            let x1 = backend::axpy(&x1_a, &c4, 1.0);
            (
                Some(LocalSwaSubTape { q_raw, k_raw, v, q_n, k_n, ks_logit, k_ks, q_rope, k_rope, o_swa, lse_swa, g_swa, attn_comb }),
                x1,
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

    fn fwd_xread(
        xr: &CrossReadBlock, x_dec: &Buf, c_out: &Buf, cot: &[i32],
        batch: usize, seq_len: usize, m_slots: usize,
    ) -> (Buf, CrossReadTape) {
        let rows = batch * seq_len;
        let total_m = batch * m_slots;
        let dl = xr.dl;
        let dt = xr.dt;
        let nh = xr.n_heads;

        let hq = backend::rmsnorm(x_dec, &xr.q_in_norm, rows, dl, 1e-6);
        let hc = backend::rmsnorm(c_out, &xr.c_in_norm, total_m, dt, 1e-6);
        let q_raw = backend::linear(&hq, &xr.w_q, rows, dl, dl);
        let kv_raw = backend::linear(&hc, &xr.w_kv, total_m, dt, 2 * dl);
        let (k_raw, v) = backend::split_halves(&kv_raw, total_m, dl);

        let q = backend::rmsnorm(&q_raw, &xr.q_norm, rows * nh, 64, 1e-6);
        let k = backend::rmsnorm(&k_raw, &xr.k_norm, total_m * nh, 64, 1e-6);

        let (o_xr, lse_xr) = hnet_xread_fwd(&q, &k, &v, cot, batch, seq_len, m_slots, nh);
        let gs = backend::linear(&hq, &xr.w_gate, rows, dl, nh);
        let o_gated = backend::head_gate_fwd(&o_xr, &gs, rows, nh, 64);
        let proj_out = backend::linear(&o_gated, &xr.w_out, rows, dl, dl);
        let x_out = backend::axpy(x_dec, &proj_out, 1.0);

        let tape = CrossReadTape {
            x_in: clone_buf(x_dec), c_in: clone_buf(c_out),
            hq, hc, q_raw, k_raw, q, k, v, o_xr, lse_xr, gs, o_gated,
            batch, seq_len, m_slots,
        };
        (x_out, tape)
    }

    fn bwd_xread(
        xr: &CrossReadBlock, t: &CrossReadTape, cot: &[i32], dout: &Buf, g: &mut CrossReadGrads,
    ) -> (Buf, Buf) {
        let rows = t.batch * t.seq_len;
        let total_m = t.batch * t.m_slots;
        let dl = xr.dl;
        let dt = xr.dt;
        let nh = xr.n_heads;

        let do_gated = backend::linear_backward(dout, &t.o_gated, &xr.w_out, &mut g.w_out, rows, dl, dl);
        let (do_xr, dgs) = backend::head_gate_bwd(&t.o_xr, &t.gs, &do_gated, rows, nh, 64);
        let dhq_g = backend::linear_backward(&dgs, &t.hq, &xr.w_gate, &mut g.w_gate, rows, dl, nh);

        let (dq, dk, dv) = hnet_xread_bwd(
            &t.q, &t.k, &t.v, &t.o_xr, &do_xr, &t.lse_xr, cot,
            t.batch, t.seq_len, t.m_slots, nh,
        );
        let dq_raw = backend::rmsnorm_backward(&t.q_raw, &xr.q_norm, &dq, &mut g.q_norm, rows * nh, 64, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&t.k_raw, &xr.k_norm, &dk, &mut g.k_norm, total_m * nh, 64, 1e-6);

        let dhq_q = backend::linear_backward(&dq_raw, &t.hq, &xr.w_q, &mut g.w_q, rows, dl, dl);
        let dhq = backend::axpy(&dhq_q, &dhq_g, 1.0);
        let dx_norm = backend::rmsnorm_backward(&t.x_in, &xr.q_in_norm, &dhq, &mut g.q_in_norm, rows, dl, 1e-6);
        let dx = backend::axpy(dout, &dx_norm, 1.0);

        let dkv_raw = backend::concat_halves(&dk_raw, &dv, total_m, dl);
        let dhc = backend::linear_backward(&dkv_raw, &t.hc, &xr.w_kv, &mut g.w_kv, total_m, dt, 2 * dl);
        let dc = backend::rmsnorm_backward(&t.c_in, &xr.c_in_norm, &dhc, &mut g.c_in_norm, total_m, dt, 1e-6);
        (dx, dc)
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

    fn run_surprisal_lif_router(
        &self, tokens: &[usize], surp_cpu: &[f32], batch: usize, seq_len: usize, m_max: usize,
    ) -> (Vec<i32>, Vec<f32>, Vec<i32>, Vec<usize>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, f32) {
        let total_slots = batch * m_max;
        let rows = batch * seq_len;
        let mut sel_idx = vec![0i32; total_slots];
        let mut p_sel = vec![0.0f32; total_slots];
        let mut chunk_of_tok = vec![0i32; rows];
        let mut chunk_pos = vec![0usize; rows];
        let mut pool_dst = vec![total_slots as i32; rows];
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut span_h0 = vec![0i32; total_slots];
        let mut span_h1 = vec![0i32; total_slots];
        let mut uncapped_fires = 0usize;

        let pos_cap = self.chunk_pos_emb.len() / self.cfg.d_local.max(1);
        let max_chunk_len = if self.cfg.target_chunk_bytes > 6.0 {
            ((self.cfg.target_chunk_bytes * 2.5).ceil() as usize).clamp(24, pos_cap)
        } else {
            12
        };

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let slot_base = bi * m_max;
            seq_offs.push(slot_base as i32);

            let mut m = 0usize;
            let mut accum = 0.0f32;
            let mut run_len = 0usize;
            let mut chunk_start = 0usize;

            for t in 0..seq_len {
                let row = row_base + t;
                let s_t = if t == 0 { self.tau_pi } else { surp_cpu[row] };
                accum += s_t;
                run_len += 1;
                let p_t = 1.0 / (1.0 + (-(accum - self.tau_pi) / LIF_KAPPA).exp());
                let want_fire = (t == 0) || (accum >= self.tau_pi) || (run_len >= max_chunk_len);
                if want_fire {
                    uncapped_fires += 1;
                    if m < m_max {
                        let slot = slot_base + m;
                        sel_idx[slot] = row as i32;
                        p_sel[slot] = if m == 0 { 1.0 } else { p_t.clamp(0.05, 0.995) };
                        if m > 0 {
                            let start_r = row_base + chunk_start;
                            for r_prev in start_r..row {
                                pool_dst[r_prev] = slot as i32;
                            }
                        }
                        let (sh0, sh1) = hash_span_2head(&tokens[row_base + chunk_start..=row], self.span_n_slots);
                        span_h0[slot] = sh0;
                        span_h1[slot] = sh1;
                        chunk_of_tok[row] = slot as i32;
                        chunk_pos[row] = 0;
                        m += 1;
                        chunk_start = t;
                    } else {
                        let active = slot_base + m_max - 1;
                        chunk_of_tok[row] = active as i32;
                        chunk_pos[row] = (t - chunk_start).min(pos_cap - 1);
                    }
                    accum = 0.0;
                    run_len = 0;
                } else {
                    let active = slot_base + m.saturating_sub(1);
                    chunk_of_tok[row] = active as i32;
                    chunk_pos[row] = (t - chunk_start).min(pos_cap - 1);
                }
            }
            let last_tok = (row_base + seq_len - 1) as i32;
            for pad in m..m_max {
                sel_idx[slot_base + pad] = last_tok;
                p_sel[slot_base + pad] = 0.0;
            }
        }
        seq_offs.push(total_slots as i32);
        let uncapped_rate = (uncapped_fires as f32) / (rows.max(1) as f32);
        (sel_idx, p_sel, chunk_of_tok, chunk_pos, pool_dst, seq_offs, span_h0, span_h1, uncapped_rate)
    }

    pub fn forward_backward_batched_accum(
        &mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let dl = self.cfg.d_local;
        let dt = self.cfg.d_trunk;
        let m_max = compute_m_max(seq_len, self.cfg.target_chunk_bytes);
        let total_slots = batch * m_max;

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, batch, seq_len, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, rows, self.engram_hd);
        let (x_enc, enc_tape) = Self::fwd_local(&self.enc_block, &eraw, &x0, batch, seq_len);

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, rows, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, rows, dl, 256);
        let surp_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, batch, seq_len);

        let (sel_idx, p_sel, chunk_of_tok, chunk_pos, pool_dst, seq_offs, span_h0, span_h1, uncapped_rate) =
            self.run_surprisal_lif_router(tokens, &surp_cpu, batch, seq_len, m_max);

        let cap_rate = 0.95f32 * (m_max as f32) / (seq_len.max(1) as f32);
        let target_rate = if self.cfg.target_chunk_bytes >= 6.0 {
            (1.0f32 / self.cfg.target_chunk_bytes).min(cap_rate)
        } else {
            cap_rate
        };
        let err = uncapped_rate - target_rate;
        self.tau_pi = (self.tau_pi * (1.0 + 0.15 * err) + 0.8 * err).clamp(1.0, 192.0);
        self.last_mean_chunk_len = 1.0 / uncapped_rate.max(1e-3);

        let c_bnd = backend::gather_rows(&x_enc, &sel_idx, dl);
        let mut c_pool_sum = Buf::zeros((total_slots + 1) * dl);
        backend::scatter_add_rows(&x_enc, &pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, total_slots, dl, 1e-6);
        let c_byte = backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, total_slots, dl);
        let c_up = backend::linear(&c_byte, &self.w_up, total_slots, dl, dt);

        let s0 = backend::gather_rows(&self.span_tables[0], &span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_slots, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, total_slots, 2 * self.span_hd, dt);
        let mut c = backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, total_slots, dt);

        let mut trunk_tapes = Vec::with_capacity(self.trunk_blocks.len());
        let mut v_first: Option<Buf> = None;
        for (l, b) in self.trunk_blocks.iter().enumerate() {
            let (nc, tape, vr) = Self::fwd_trunk(b, &c, batch, m_max, if l > 0 { v_first.as_ref() } else { None });
            c = nc;
            trunk_tapes.push(tape);
            if l == 0 { v_first = Some(vr); }
        }
        let c_out = c;

        let p_buf = Buf::from_slice(&p_sel);
        let c_bar = backend::hnet_ema_fwd(&c_out, &p_buf, &seq_offs, batch, dt);
        let c_bar_dl = backend::linear(&c_bar, &self.w_down, total_slots, dt, dl);
        let c_full = backend::gather_rows(&c_bar_dl, &chunk_of_tok, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (x_after_local, dec_tape) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, batch, seq_len);
        let (x_dec, xr_tape) = if let Some(ref xr) = self.xread {
            let (nx, xt) = Self::fwd_xread(xr, &x_after_local, &c_out, &chunk_of_tok, batch, seq_len, m_max);
            (nx, Some(xt))
        } else {
            (x_after_local, None)
        };

        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, rows, 4 * self.engram_hd, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, rows, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, rows, dl, 1e-6);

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
        let dx_pre_xr = backend::axpy(&dx_final, &dx_dec_ctx, 1.0);

        let (dx_after_local, dc_from_xr) = if let (Some(ref xr), Some(ref xt), Some(ref mut gxr)) =
            (&self.xread, &xr_tape, &mut self.g_xread)
        {
            let (dx_l, dc_x) = Self::bwd_xread(xr, xt, &chunk_of_tok, &dx_pre_xr, gxr);
            (dx_l, Some(dc_x))
        } else {
            (dx_pre_xr, None)
        };

        let dx_dec_in = Self::bwd_local(&self.dec_block, &eraw, &dec_tape, &dx_after_local, &mut self.g_dec, &mut d_eraw);
        backend::embed_backward(&dx_dec_in, &chunk_pos, &mut self.g_chunk_pos_emb, dl);
        let dc_full = backend::vec_scale_bwd(&c_full, &self.coarse_scale, &dx_dec_in, &mut self.g_coarse_scale, rows, dl);

        let mut dc_bar_dl = Buf::zeros(total_slots * dl);
        backend::scatter_add_rows(&dc_full, &chunk_of_tok, &mut dc_bar_dl, dl);
        let dc_bar = backend::linear_backward(&dc_bar_dl, &c_bar, &self.w_down, &mut self.g_w_down, total_slots, dt, dl);
        let (mut dc, _) = backend::hnet_ema_bwd(&c_out, &c_bar, &p_buf, &seq_offs, &dc_bar, batch, total_slots, dt);
        if let Some(ref dc_x) = dc_from_xr {
            dc = backend::axpy(&dc, dc_x, 1.0);
        }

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
        backend::scatter_add_rows(&ds0, &span_h0, &mut self.g_span_tables[0], self.span_hd);
        backend::scatter_add_rows(&ds1, &span_h1, &mut self.g_span_tables[1], self.span_hd);
        let dc_up = backend::axpy(&dc, &dc_up_ctx, 1.0);

        let dc_byte = backend::linear_backward(&dc_up, &c_byte, &self.w_up, &mut self.g_w_up, total_slots, dl, dt);
        let dc_pool_norm = backend::vec_scale_bwd(&c_pool_norm, &self.pool_scale, &dc_byte, &mut self.g_pool_scale, total_slots, dl);
        let dc_pool_sum = backend::rmsnorm_backward(&c_pool_sum, &self.pool_norm, &dc_pool_norm, &mut self.g_pool_norm, total_slots, dl, 1e-6);
        let mut dc_pool_pad = Buf::zeros((total_slots + 1) * dl);
        dc_pool_pad.copy_range_from(0, &dc_pool_sum, 0, total_slots * dl);
        let dx_pool = backend::gather_rows(&dc_pool_pad, &pool_dst, dl);
        let mut dx_enc = backend::axpy(&dx_dec_in, &dx_pool, 1.0);
        backend::scatter_add_rows(&dc_byte, &sel_idx, &mut dx_enc, dl);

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
        for (b, g) in self.trunk_blocks.iter().zip(self.g_trunk.iter()) {
            if b.dtpr_mode > 0 {
                all_g.extend([&g.norm1, &g.qkv_w, &g.q_norm, &g.ks_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
            } else {
                all_g.extend([&g.norm1, &g.qkv_w, &g.q_norm, &g.k_norm, &g.v_res_alpha, &g.ks_w, &g.gate_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
            }
        }
        all_g.push(&self.g_dec.norm1);
        if self.dec_block.swa_window > 0 {
            all_g.extend([&self.g_dec.qkv_w, &self.g_dec.q_norm, &self.g_dec.k_norm, &self.g_dec.ks_w, &self.g_dec.gate_w, &self.g_dec.out_proj_w]);
        }
        all_g.extend([&self.g_dec.canon_w, &self.g_dec.norm2, &self.g_dec.w1, &self.g_dec.w2, &self.g_dec.engram_proj, &self.g_dec.engram_gate]);
        if let Some(ref gxr) = self.g_xread { gxr.push_grads(&mut all_g); }
        all_g.extend([&self.g_out_engram_proj, &self.g_out_engram_gate, &self.g_norm_f, &self.g_lm_head]);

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
        self.o_w_span_proj.step(&mut self.w_span_proj, &self.g_w_span_proj, lr, wd, s, eff);
        self.o_span_gate.step(&mut self.span_gate, &self.g_span_gate, lr, 0.0, s, eff);
        self.o_pool_norm.step(&mut self.pool_norm, &self.g_pool_norm, lr, 0.0, s, eff);
        self.o_pool_scale.step(&mut self.pool_scale, &self.g_pool_scale, lr, 0.0, s, eff);
        if !use_batched_nm {
            self.o_w_up.step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
            self.o_w_down.step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
        }
        for i in 0..self.trunk_blocks.len() {
            self.o_trunk[i].step(&mut self.trunk_blocks[i], &self.g_trunk[i], lr, wd, s, eff, use_batched_nm);
        }
        self.o_coarse_scale.step(&mut self.coarse_scale, &self.g_coarse_scale, lr, 0.0, s, eff);
        self.o_chunk_pos_emb.step(&mut self.chunk_pos_emb, &self.g_chunk_pos_emb, lr * 2.0, 0.0, s, eff);
        self.o_dec.step(&mut self.dec_block, &self.g_dec, lr, wd, s, eff, use_batched_nm);
        if let (Some(ref mut xr), Some(ref gxr), Some(ref mut oxr)) = (&mut self.xread, &self.g_xread, &mut self.o_xread) {
            oxr.step(xr, gxr, lr, wd, s, eff);
        }
        if !use_batched_nm {
            self.o_out_engram_proj.step(&mut self.out_engram_proj, &self.g_out_engram_proj, lr, wd, s, eff);
        }

        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);

            // 1. Trunk qkv_w
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr()); gp.push(g.qkv_w.as_ptr());
                    mp.push(o.qkv_w.m.as_mut_ptr()); vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            // 2. Trunk out_proj_w
            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr()); gp.push(g.out_proj_w.as_ptr());
                    mp.push(o.out_proj_w.m.as_mut_ptr()); vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            // 3. Trunk w1
            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                sh = (o.w1.rows, o.w1.cols);
                pp.push(b.w1.as_mut_ptr()); gp.push(g.w1.as_ptr());
                mp.push(o.w1.m.as_mut_ptr()); vp.push(o.w1.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            // 4. Trunk w2
            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                sh = (o.w2.rows, o.w2.cols);
                pp.push(b.w2.as_mut_ptr()); gp.push(g.w2.as_ptr());
                mp.push(o.w2.m.as_mut_ptr()); vp.push(o.w2.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            // 5. Local dec.w1 + w_up ([2*dl, dl] = [768, 384] matches [dt, dl]!)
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

            // 6. Local dec.w2 + w_down ([dl, 2*dl] = [384, 768] matches [dl, dt]!)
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

            // 7. Local engram_proj (enc + dec + out_engram_proj)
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

    pub fn eval_logits(&self, tokens: &[usize]) -> Buf {
        let l = tokens.len();
        let dl = self.cfg.d_local;
        let dt = self.cfg.d_trunk;
        let m_max = compute_m_max(l, self.cfg.target_chunk_bytes);

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, 1, l, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, l, self.engram_hd);
        let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, 1, l);

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, l, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, l, dl, 256);
        let surp_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, 1, l);
        let (sel_idx, p_sel, chunk_of_tok, chunk_pos, pool_dst, seq_offs, span_h0, span_h1, _) =
            self.run_surprisal_lif_router(tokens, &surp_cpu, 1, l, m_max);

        let c_bnd = backend::gather_rows(&x_enc, &sel_idx, dl);
        let mut c_pool_sum = Buf::zeros((m_max + 1) * dl);
        backend::scatter_add_rows(&x_enc, &pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, m_max, dl, 1e-6);
        let c_byte = backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, m_max, dl);
        let c_up = backend::linear(&c_byte, &self.w_up, m_max, dl, dt);

        let s0 = backend::gather_rows(&self.span_tables[0], &span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, m_max, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, m_max, 2 * self.span_hd, dt);
        let mut c = backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, m_max, dt);

        let mut v_first: Option<Buf> = None;
        for (idx, b) in self.trunk_blocks.iter().enumerate() {
            let (nc, _, vr) = Self::fwd_trunk(b, &c, 1, m_max, if idx > 0 { v_first.as_ref() } else { None });
            c = nc;
            if idx == 0 { v_first = Some(vr); }
        }
        let c_out = c;

        let p_buf = Buf::from_slice(&p_sel);
        let c_bar = backend::hnet_ema_fwd(&c_out, &p_buf, &seq_offs, 1, dt);
        let c_bar_dl = backend::linear(&c_bar, &self.w_down, m_max, dt, dl);
        let c_full = backend::gather_rows(&c_bar_dl, &chunk_of_tok, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, l, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (x_after_local, _) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, 1, l);
        let x_dec = if let Some(ref xr) = self.xread {
            let (nx, _) = Self::fwd_xread(xr, &x_after_local, &c_out, &chunk_of_tok, 1, l, m_max);
            nx
        } else {
            x_after_local
        };

        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, l, 4 * self.engram_hd, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, l, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, l, dl, 1e-6);
        backend::linear(&h_f, &self.lm_head, l, dl, 256)
    }

    pub fn eval_loss(&self, tokens: &[usize], targets: &[usize]) -> f32 {
        let logits = self.eval_logits(tokens);
        let (loss, _) = backend::cross_entropy(&logits, targets, tokens.len(), 256);
        loss
    }
}

// =============================================================================
// 5. Verification & Fair Gate-0 Arena Runner
// =============================================================================

pub fn verify_xread_causality_and_gradcheck() {
    println!("==========================================================================================");
    println!("  Zero-Blind-Spot 24B H-Net Verification (Kernel FD + Strict Causality + End-to-End FD)");
    println!("==========================================================================================");

    // 1. Direct CUDA Kernel Finite-Difference Gradcheck (B=2, T=16, M=4, H=6)
    let mut rng = Rng::new(777);
    let (b, t, m, h) = (2usize, 16usize, 4usize, 6usize);
    let dim = h * 64;
    let q_v = rng.normal_buf(b * t * dim, 0.4).to_vec();
    let k_v = rng.normal_buf(b * m * dim, 0.4).to_vec();
    let v_v = rng.normal_buf(b * m * dim, 0.4).to_vec();
    let dout_v = rng.normal_buf(b * t * dim, 0.4).to_vec();
    let mut cot = vec![0i32; b * t];
    for bi in 0..b {
        for ti in 0..t {
            cot[bi * t + ti] = (bi * m + (ti / 5).min(m - 1)) as i32;
        }
    }
    let q_b = Buf::from_slice(&q_v);
    let k_b = Buf::from_slice(&k_v);
    let v_b = Buf::from_slice(&v_v);
    let dout_b = Buf::from_slice(&dout_v);
    let (out_b, lse_b) = hnet_xread_fwd(&q_b, &k_b, &v_b, &cot, b, t, m, h);
    let (dq_b, dk_b, dv_b) = hnet_xread_bwd(&q_b, &k_b, &v_b, &out_b, &dout_b, &lse_b, &cot, b, t, m, h);
    let (dq_a, dk_a, dv_a) = (dq_b.to_vec(), dk_b.to_vec(), dv_b.to_vec());

    let eps = 1e-3f32;
    let mut max_k_err = 0.0f32;
    for &idx in &[0usize, 71, 5 * dim + 4 * 64 + 19, (b * t - 1) * dim + 5 * 64 + 63] {
        let mut qp = q_v.clone(); qp[idx] += eps;
        let mut qm = q_v.clone(); qm[idx] -= eps;
        let (yp, _) = hnet_xread_fwd(&Buf::from_slice(&qp), &k_b, &v_b, &cot, b, t, m, h);
        let (ym, _) = hnet_xread_fwd(&Buf::from_slice(&qm), &k_b, &v_b, &cot, b, t, m, h);
        let num: f32 = yp.to_vec().iter().zip(ym.to_vec().iter()).zip(dout_v.iter())
            .map(|((&a, &c), &g)| (a - c) * g).sum::<f32>() / (2.0 * eps);
        max_k_err = max_k_err.max((num - dq_a[idx]).abs());
    }
    for &idx in &[0usize, 13, 2 * dim + 3 * 64 + 41, (b * m - 2) * dim + 5 * 64 + 11] {
        let mut kp = k_v.clone(); kp[idx] += eps;
        let mut km = k_v.clone(); km[idx] -= eps;
        let (yp, _) = hnet_xread_fwd(&q_b, &Buf::from_slice(&kp), &v_b, &cot, b, t, m, h);
        let (ym, _) = hnet_xread_fwd(&q_b, &Buf::from_slice(&km), &v_b, &cot, b, t, m, h);
        let num_k: f32 = yp.to_vec().iter().zip(ym.to_vec().iter()).zip(dout_v.iter())
            .map(|((&a, &c), &g)| (a - c) * g).sum::<f32>() / (2.0 * eps);
        max_k_err = max_k_err.max((num_k - dk_a[idx]).abs());

        let mut vp = v_v.clone(); vp[idx] += eps;
        let mut vm = v_v.clone(); vm[idx] -= eps;
        let (yvp, _) = hnet_xread_fwd(&q_b, &k_b, &Buf::from_slice(&vp), &cot, b, t, m, h);
        let (yvm, _) = hnet_xread_fwd(&q_b, &k_b, &Buf::from_slice(&vm), &cot, b, t, m, h);
        let num_v: f32 = yvp.to_vec().iter().zip(yvm.to_vec().iter()).zip(dout_v.iter())
            .map(|((&a, &c), &g)| (a - c) * g).sum::<f32>() / (2.0 * eps);
        max_k_err = max_k_err.max((num_v - dv_a[idx]).abs());
    }
    assert!(max_k_err < 1e-3, "Kernel hnet_xread FD gradcheck failed: max_err={:.3e}", max_k_err);
    println!("  [1/3] CUDA Kernel hnet_xread_fwd/bwd FD Gradcheck PASS! (max_abs_err = {:.2e} < 1e-3)", max_k_err);

    // 2. End-to-End Strict Causality on L=256 (mutate byte 100 -> zero leak to t <= 99)
    let xcfg = XReadCfg {
        d_local: 128, d_trunk: 256, n_trunk: 3, n_heads_trunk: 4,
        target_chunk_bytes: 24.0, dec_swa_window: 64, use_cross_read: true,
    };
    let mut tr = HNetXReadTrainer::new(xcfg, 99);
    tr.tau_pi = 18.0;

    let l = 256usize;
    let bytes_a: Vec<usize> = (0..=l).map(|i| (i * 53 + 29) % 256).collect();
    let mut bytes_b = bytes_a.clone();
    bytes_b[100] = (bytes_b[100] + 113) % 256;
    let la = tr.eval_logits(&bytes_a[..l]).to_vec();
    let lb = tr.eval_logits(&bytes_b[..l]).to_vec();
    let max_pre: f32 = la[..100 * 256].iter().zip(lb[..100 * 256].iter()).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
    let max_post: f32 = la[100 * 256..101 * 256].iter().zip(lb[100 * 256..101 * 256].iter()).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
    assert!(max_pre < 1e-5, "CAUSALITY LEAK! max_pre={:.3e}", max_pre);
    assert!(max_post > 1e-4, "Causality sanity fail: max_post={:.3e}", max_post);
    println!("  [2/3] Strict Causality (SWA64 + Write-24B/Read-1B CrossRead) PASS! (max_pre = {:.1e}, max_post = {:.3e})", max_pre, max_post);

    // 3. End-to-End Analytical vs Finite-Difference Gradcheck
    let x = &bytes_a[..l];
    let y = &bytes_a[1..=l];
    let saved_tau = tr.tau_pi;
    tr.zero_grad();
    let _loss0 = tr.forward_backward_batched_accum(x, y, 1, l, 1.0);
    tr.tau_pi = saved_tau;

    let total_obj = |tr: &HNetXReadTrainer| -> f32 {
        let main_l = tr.eval_loss(x, y);
        let dl = tr.cfg.d_local;
        let x0 = backend::embed_lookup(&tr.tok_emb, x, dl);
        let eg_idx4 = hash_byte_engram_flat(x, 1, l, tr.engram_n_slots);
        let eraw = backend::engram4_gather(&tr.engram_tables, &eg_idx4, l, tr.engram_hd);
        let (xe, _) = HNetXReadTrainer::fwd_local(&tr.enc_block, &eraw, &x0, 1, l);
        let h_aux = backend::rmsnorm(&xe, &tr.aux_norm, l, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &tr.w_aux, l, dl, 256);
        let (aux_l, _) = backend::cross_entropy(&aux_logits, y, l, 256);
        main_l + AUX_LOSS_WEIGHT * aux_l
    };

    let eps_e2e = 2e-3f32;
    let mut max_e2e_err = 0.0f32;
    // Check xread.w_kv, xread.w_q, xread.w_out, and dec_block.qkv_w
    let wkv_orig = tr.xread.as_ref().unwrap().w_kv.to_vec();
    let gwkv = tr.g_xread.as_ref().unwrap().w_kv.to_vec();
    for &idx in &[0usize, 137, 2049] {
        let mut p = wkv_orig.clone(); p[idx] += eps_e2e; tr.xread.as_mut().unwrap().w_kv = Buf::from_slice(&p);
        let lp = total_obj(&tr);
        let mut m = wkv_orig.clone(); m[idx] -= eps_e2e; tr.xread.as_mut().unwrap().w_kv = Buf::from_slice(&m);
        let lm = total_obj(&tr);
        let num = (lp - lm) / (2.0 * eps_e2e);
        max_e2e_err = max_e2e_err.max((num - gwkv[idx]).abs());
    }
    tr.xread.as_mut().unwrap().w_kv = Buf::from_slice(&wkv_orig);

    let wq_orig = tr.xread.as_ref().unwrap().w_q.to_vec();
    let gwq = tr.g_xread.as_ref().unwrap().w_q.to_vec();
    for &idx in &[0usize, 211, 1099] {
        let mut p = wq_orig.clone(); p[idx] += eps_e2e; tr.xread.as_mut().unwrap().w_q = Buf::from_slice(&p);
        let lp = total_obj(&tr);
        let mut m = wq_orig.clone(); m[idx] -= eps_e2e; tr.xread.as_mut().unwrap().w_q = Buf::from_slice(&m);
        let lm = total_obj(&tr);
        let num = (lp - lm) / (2.0 * eps_e2e);
        max_e2e_err = max_e2e_err.max((num - gwq[idx]).abs());
    }
    tr.xread.as_mut().unwrap().w_q = Buf::from_slice(&wq_orig);

    let dqkv_orig = tr.dec_block.qkv_w.to_vec();
    let gdqkv = tr.g_dec.qkv_w.to_vec();
    for &idx in &[0usize, 333, 4097] {
        let mut p = dqkv_orig.clone(); p[idx] += eps_e2e; tr.dec_block.qkv_w = Buf::from_slice(&p);
        let lp = total_obj(&tr);
        let mut m = dqkv_orig.clone(); m[idx] -= eps_e2e; tr.dec_block.qkv_w = Buf::from_slice(&m);
        let lm = total_obj(&tr);
        let num = (lp - lm) / (2.0 * eps_e2e);
        max_e2e_err = max_e2e_err.max((num - gdqkv[idx]).abs());
    }
    tr.dec_block.qkv_w = Buf::from_slice(&dqkv_orig);

    assert!(max_e2e_err < 2e-2, "End-to-end FD gradcheck failed: max_err={:.3e}", max_e2e_err);
    println!("  [3/3] End-to-End SWA64 + CrossRead Analytical vs FD Gradcheck PASS! (max_abs_err = {:.2e} < 2e-2)", max_e2e_err);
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

struct ValWindow { raw_bytes: Vec<usize>, utf8_len: usize }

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
        let text = to_valid_utf8(&raw);
        let mut end = text.len().min(win_bytes);
        while end > 0 && !text.is_char_boundary(end) { end -= 1; }
        let text = &text[..end];
        let bytes_u8 = text.as_bytes();
        let raw_bytes: Vec<usize> = bytes_u8.iter().map(|&b| b as usize).collect();
        let bpe_tokens = tok.encode(text);
        if raw_bytes.len() >= 128 && bpe_tokens.len() >= 32 {
            bytes_tot += raw_bytes.len();
            bpe_tot += bpe_tokens.len();
            out.push(ValWindow { utf8_len: raw_bytes.len(), raw_bytes });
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

fn eval_bpb(tr: &HNetXReadTrainer, wins: &[ValWindow]) -> f64 {
    let mut total_nats = 0.0f64;
    let mut total_bytes = 0usize;
    for w in wins {
        let n = ((w.raw_bytes.len() - 1) / 256) * 256;
        if n < 256 { continue; }
        let x = &w.raw_bytes[..n];
        let y = &w.raw_bytes[1..=n];
        let loss_per_byte = tr.eval_loss(x, y) as f64;
        total_nats += loss_per_byte * (n as f64);
        total_bytes += n + 1;
    }
    total_nats / (total_bytes as f64 * LN2)
}

pub fn run_cli(args: &[String]) {
    if args.first().map(|s| s.as_str()) == Some("verify") {
        verify_xread_causality_and_gradcheck();
        return;
    }

    let mut seconds: f64 = 60.0;
    let mut batch: usize = 4;
    let mut byte_seq: usize = 1024;
    let mut lr: f32 = 6e-4;
    let mut pretok_mb: usize = 16;
    let mut train_path = "/home/nixos/.hyph/data/train.bin".to_string();
    let mut val_path = "/home/nixos/.hyph/data/val.bin".to_string();
    let mut tok_path = "data/tokenizer_ja.json".to_string();
    let mut models_csv = "base_24b,swa64_24b,xread_24b,zero_gap_24b".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => { seconds = args[i + 1].parse().unwrap_or(60.0); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--byte-seq" if i + 1 < args.len() => { byte_seq = args[i + 1].parse().unwrap_or(1024); i += 2; }
            "--lr" if i + 1 < args.len() => { lr = args[i + 1].parse().unwrap_or(6e-4); i += 2; }
            "--models" if i + 1 < args.len() => { models_csv = args[i + 1].clone(); i += 2; }
            "--train" if i + 1 < args.len() => { train_path = args[i + 1].clone(); i += 2; }
            "--val" if i + 1 < args.len() => { val_path = args[i + 1].clone(); i += 2; }
            _ => { i += 1; }
        }
    }

    let models: Vec<String> = models_csv.split(',').map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect();
    println!("==========================================================================================");
    println!("  Gate 0: Zero-Blind-Spot 24B H-Net Ablation Arena (Equal Wall-Clock x Exact UTF-8 BPB)");
    println!("  Backend: {} | Wall-Clock: {:.0}s/model | B={} byte_seq={}", backend::backend_name(), seconds, batch, byte_seq);
    println!("==========================================================================================");

    let tok = BpeTokenizer::load_from_json(&tok_path).expect("load tokenizer");
    let (val_wins, val_bytes_tot, b_per_tok) = build_val_windows(&val_path, &tok, 16, 2048);
    println!("  Val: {} windows ({} UTF-8 B, {:.2} B/tok)", val_wins.len(), val_bytes_tot, b_per_tok);

    let raw_train = read_bytes_slice(&train_path, 0, pretok_mb * 1024 * 1024);
    let raw_train_text = to_valid_utf8(&raw_train);
    let raw_train_u8 = raw_train_text.as_bytes();

    struct Row { name: String, params: usize, steps: usize, kb_s: f64, mid: f64, end: f64, chunk: f32, vram: f32 }
    let mut rows = Vec::new();

    for m in &models {
        let (xcfg, label) = match m.as_str() {
            "micro_2b4" => (
                XReadCfg { d_local: 384, d_trunk: 768, n_trunk: 3, n_heads_trunk: 12, target_chunk_bytes: 0.0, dec_swa_window: 0, use_cross_read: false },
                "HNet-Micro+DTPR (~2.45B)",
            ),
            "base_24b" => (
                XReadCfg { d_local: 384, d_trunk: 768, n_trunk: 3, n_heads_trunk: 12, target_chunk_bytes: 24.0, dec_swa_window: 0, use_cross_read: false },
                "HNet-24B-Base (Frozen+C4)",
            ),
            "swa64_24b" => (
                XReadCfg { d_local: 384, d_trunk: 768, n_trunk: 3, n_heads_trunk: 12, target_chunk_bytes: 24.0, dec_swa_window: 64, use_cross_read: false },
                "HNet-24B+LocalSWA64",
            ),
            "xread_24b" => (
                XReadCfg { d_local: 384, d_trunk: 768, n_trunk: 3, n_heads_trunk: 12, target_chunk_bytes: 24.0, dec_swa_window: 0, use_cross_read: true },
                "HNet-24B+CrossRead",
            ),
            "zero_gap_24b" => (
                XReadCfg { d_local: 384, d_trunk: 768, n_trunk: 3, n_heads_trunk: 12, target_chunk_bytes: 24.0, dec_swa_window: 64, use_cross_read: true },
                "HNet-24B+SWA64+CrossRead",
            ),
            other => {
                eprintln!("Unknown model: {}", other);
                continue;
            }
        };

        let mut tr = HNetXReadTrainer::new(xcfg, 42);
        let params = tr.num_params();
        let mut rng = Rng::new(2026);
        let max_start = raw_train_u8.len().saturating_sub(byte_seq + 2);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];

        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut mid_done = false;
        let mut bpb_mid = 0.0;
        let mut bytes_seen = 0usize;

        while t0.elapsed().as_secs_f64() < seconds {
            let el = t0.elapsed().as_secs_f64();
            if !mid_done && el >= seconds * 0.5 {
                mid_done = true;
                bpb_mid = eval_bpb(&tr, &val_wins);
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
            let cur_lr = cosine_lr_time(el / seconds, lr);
            tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
        }
        backend::sync();
        let elapsed = t0.elapsed().as_secs_f64();
        let kb_s = (bytes_seen as f64) / (1024.0 * elapsed);
        let bpb_end = eval_bpb(&tr, &val_wins);
        let vram = backend::vram_used_mb();
        println!(
            "  [{}] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} final={:.4} | tau={:.2} chunk={:.2}B | VRAM={:.0}MB",
            label, params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_end, tr.tau_pi, tr.last_mean_chunk_len, vram
        );
        rows.push(Row { name: label.into(), params, steps, kb_s, mid: bpb_mid, end: bpb_end, chunk: tr.last_mean_chunk_len, vram });
    }

    println!("\n==========================================================================================");
    println!("  SUMMARY ({:.0}s Equal Wall-Clock | Exact Bits-per-Byte on identical raw UTF-8)", seconds);
    println!("  {:<26} | {:>8} | {:>6} | {:>9} | {:>8} | {:>8} | {:>7}", "Model", "Params", "Steps", "KB/s", "BPB@mid", "BPB@end", "Chunk");
    println!("  {:-<26}-+-{:-<8}-+-{:-<6}-+-{:-<9}-+-{:-<8}-+-{:-<8}-+-{:-<7}", "", "", "", "", "", "", "");
    for r in &rows {
        println!(
            "  {:<26} | {:>7.2}M | {:>6} | {:>7.1}KB | {:>8.4} | {:>8.4} | {:>6.2}B (VRAM {:.0}M)",
            r.name, r.params as f64 / 1e6, r.steps, r.kb_s, r.mid, r.end, r.chunk, r.vram
        );
    }
    println!("==========================================================================================");
}
