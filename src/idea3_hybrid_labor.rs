//! Idea 3: Hybrid Labor Division — `ShortConv-2 + Q-Split`, `mu_h` DC-Sink Centering,
//! Pyramidal Funnel-Horizon & Bilateral Ruiz INT8 / Centered Ruiz 4-bit KV Codec.
//!
//! Reference: Cheng et al. (2026-12), "How Do Recurrent and Attention Layers Divide Labor
//! in Hybrid Language Models?" (arXiv:2612.01267).

use crate::backend::{self, Buf};
use crate::data::TokenShard;
use crate::model::Rng;

use std::fs;
use std::path::Path;
use std::time::Instant;

const EPS_NORM: f32 = 1e-5;
const RUIZ_FLOOR: f32 = 1e-12;

// =============================================================================
// 1. Bilateral Ruiz INT8 State Codec & Causal Centered Ruiz 4-bit/2-bit KV Codec
// =============================================================================

#[derive(Clone, Debug)]
pub struct BilateralRuizPacket {
    pub rows: usize,
    pub cols: usize,
    pub s_max: f32,
    pub d_r: Vec<f32>,
    pub d_c: Vec<f32>,
    pub q_i8: Vec<i8>,
}

impl BilateralRuizPacket {
    /// 4-iteration alternating column/row l_infty Bilateral Ruiz Equilibration:
    /// S = s_max * D_r * S_bar * D_c, quantized symmetrically to INT8 (Q_max = 127).
    pub fn encode(mat: &[f32], rows: usize, cols: usize, n_iters: usize) -> Self {
        assert_eq!(mat.len(), rows * cols);
        let mut work = mat.to_vec();
        let mut d_r = vec![1.0f32; rows];
        let mut d_c = vec![1.0f32; cols];

        for _ in 0..n_iters {
            // Step A: Column l_infty equilibration
            for j in 0..cols {
                let mut col_max = 0.0f32;
                for i in 0..rows {
                    let v = work[i * cols + j].abs();
                    if v > col_max {
                        col_max = v;
                    }
                }
                if col_max > RUIZ_FLOOR {
                    let inv = 1.0 / col_max;
                    for i in 0..rows {
                        work[i * cols + j] *= inv;
                    }
                    d_c[j] *= col_max;
                }
            }
            // Step B: Row l_infty equilibration
            for i in 0..rows {
                let row = &mut work[i * cols..(i + 1) * cols];
                let mut row_max = 0.0f32;
                for &v in row.iter() {
                    let a = v.abs();
                    if a > row_max {
                        row_max = a;
                    }
                }
                if row_max > RUIZ_FLOOR {
                    let inv = 1.0 / row_max;
                    for v in row.iter_mut() {
                        *v *= inv;
                    }
                    d_r[i] *= row_max;
                }
            }
        }

        // Normalize D_r, D_c into [0, 1] and absorb global scale into s_max so S_bar in [-1, 1].
        let mut max_r = 0.0f32;
        for &r in &d_r {
            if r > max_r {
                max_r = r;
            }
        }
        let mut max_c = 0.0f32;
        for &c in &d_c {
            if c > max_c {
                max_c = c;
            }
        }
        let mut max_w = 0.0f32;
        for &w in &work {
            let a = w.abs();
            if a > max_w {
                max_w = a;
            }
        }

        if max_w <= RUIZ_FLOOR || max_r <= RUIZ_FLOOR || max_c <= RUIZ_FLOOR {
            return Self {
                rows,
                cols,
                s_max: 0.0,
                d_r: vec![1.0; rows],
                d_c: vec![1.0; cols],
                q_i8: vec![0; rows * cols],
            };
        }

        for r in &mut d_r {
            *r /= max_r;
        }
        for c in &mut d_c {
            *c /= max_c;
        }
        let inv_w = 1.0 / max_w;
        let s_max = max_r * max_c * max_w;

        let mut q_i8 = Vec::with_capacity(rows * cols);
        for &w in &work {
            let s_bar = (w * inv_w).clamp(-1.0, 1.0);
            let q = (s_bar * 127.0).round().clamp(-127.0, 127.0) as i8;
            q_i8.push(q);
        }

        Self {
            rows,
            cols,
            s_max,
            d_r,
            d_c,
            q_i8,
        }
    }

    pub fn decode(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        if self.s_max == 0.0 {
            return out;
        }
        let inv_q = self.s_max / 127.0;
        for i in 0..self.rows {
            let r_scale = inv_q * self.d_r[i];
            for j in 0..self.cols {
                let idx = i * self.cols + j;
                out[idx] = r_scale * (self.q_i8[idx] as f32) * self.d_c[j];
            }
        }
        out
    }

    /// Computes max_{i,j} |(S - S_hat)_{i,j}| / (s_max * D_{r,i} * D_{c,j}) for Theorem 1.
    pub fn max_normalized_rounding_error(&self, orig: &[f32]) -> f32 {
        if self.s_max == 0.0 {
            return 0.0;
        }
        let recon = self.decode();
        let mut max_err = 0.0f32;
        for i in 0..self.rows {
            for j in 0..self.cols {
                let denom = self.s_max * self.d_r[i] * self.d_c[j];
                if denom > RUIZ_FLOOR {
                    let idx = i * self.cols + j;
                    let err = (orig[idx] - recon[idx]).abs() / denom;
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
        }
        max_err
    }
}

pub fn quantize_bilateral_ruiz_int8(mat: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    BilateralRuizPacket::encode(mat, rows, cols, 4).decode()
}

/// Baseline 1: Naive 1D Row-wise Symmetric INT8 Quantization.
pub fn quantize_naive_row_int8(mat: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for i in 0..rows {
        let row = &mat[i * cols..(i + 1) * cols];
        let mut rmax = 0.0f32;
        for &v in row {
            let a = v.abs();
            if a > rmax {
                rmax = a;
            }
        }
        if rmax > RUIZ_FLOOR {
            let scale = rmax / 127.0;
            let inv = 127.0 / rmax;
            for j in 0..cols {
                let q = (row[j] * inv).round().clamp(-127.0, 127.0);
                out[i * cols + j] = q * scale;
            }
        }
    }
    out
}

/// Pure-Rust One-Sided Jacobi SVD for Rank-r Low-Rank State Compression & Spectral Norm.
/// Returns singular values sorted descending, and optionally reconstructs the rank-r matrix.
pub fn svd_jacobi_rank_r(mat: &[f32], rows: usize, cols: usize, rank: Option<usize>) -> (Vec<f32>, Vec<f32>) {
    // Work in f64 for high accuracy under extreme condition numbers kappa = 10^3..10^4.
    let mut u = vec![0.0f64; rows * cols];
    for (idx, &v) in mat.iter().enumerate() {
        u[idx] = v as f64;
    }
    let mut v_mat = vec![0.0f64; cols * cols];
    for j in 0..cols {
        v_mat[j * cols + j] = 1.0;
    }

    for _sweep in 0..12 {
        let mut max_off = 0.0f64;
        for p in 0..cols {
            for q in (p + 1)..cols {
                let mut app = 0.0f64;
                let mut aqq = 0.0f64;
                let mut apq = 0.0f64;
                for i in 0..rows {
                    let up = u[i * cols + p];
                    let uq = u[i * cols + q];
                    app += up * up;
                    aqq += uq * uq;
                    apq += up * uq;
                }
                let denom = (app * aqq).sqrt();
                if denom > 1e-30 && apq.abs() > 1e-13 * denom {
                    let rel = apq.abs() / denom;
                    if rel > max_off {
                        max_off = rel;
                    }
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;
                    for i in 0..rows {
                        let up = u[i * cols + p];
                        let uq = u[i * cols + q];
                        u[i * cols + p] = c * up - s * uq;
                        u[i * cols + q] = s * up + c * uq;
                    }
                    for i in 0..cols {
                        let vp = v_mat[i * cols + p];
                        let vq = v_mat[i * cols + q];
                        v_mat[i * cols + p] = c * vp - s * vq;
                        v_mat[i * cols + q] = s * vp + c * vq;
                    }
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }

    let mut col_norms: Vec<(usize, f64)> = (0..cols)
        .map(|j| {
            let mut s = 0.0f64;
            for i in 0..rows {
                let val = u[i * cols + j];
                s += val * val;
            }
            (j, s.sqrt())
        })
        .collect();
    col_norms.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let svals: Vec<f32> = col_norms.iter().map(|&(_, sv)| sv as f32).collect();
    let mut recon = vec![0.0f32; rows * cols];
    if let Some(r_keep) = rank {
        let r = r_keep.min(cols);
        for &(col_idx, sv) in col_norms.iter().take(r) {
            if sv > 1e-15 {
                // Note: u[:, col_idx] already equals sigma_k * u_hat_k, so u[:, col_idx] * v[:, col_idx]^T
                // directly reconstructs sigma_k * u_hat_k * v_k^T without extra division!
                for i in 0..rows {
                    let ui = u[i * cols + col_idx];
                    for j in 0..cols {
                        recon[i * cols + j] += (ui * v_mat[j * cols + col_idx]) as f32;
                    }
                }
            }
        }
    }
    (svals, recon)
}

pub fn spectral_norm_2(mat: &[f32], rows: usize, cols: usize) -> f32 {
    let (svals, _) = svd_jacobi_rank_r(mat, rows, cols, None);
    svals.first().copied().unwrap_or(0.0)
}

/// Causal Running-Mean-Centered Bilateral Ruiz 4-bit / 2-bit KV Cache Codec.
/// Operates causally block-by-block (or up to current causal prefix) so token t
/// never depends on future tokens tau > t!
pub fn quantize_causal_centered_ruiz_kv_block(
    block_centered: &[f32],
    rows: usize,
    cols: usize,
    bits: u8,
) -> (Vec<f32>, f32) {
    assert!(bits == 4 || bits == 2);
    let mut work = block_centered.to_vec();
    let mut d_r = vec![1.0f32; rows];
    let mut d_c = vec![1.0f32; cols];

    for _ in 0..4 {
        for j in 0..cols {
            let mut cmax = 0.0f32;
            for i in 0..rows {
                let a = work[i * cols + j].abs();
                if a > cmax {
                    cmax = a;
                }
            }
            if cmax > RUIZ_FLOOR {
                for i in 0..rows {
                    work[i * cols + j] /= cmax;
                }
                d_c[j] *= cmax;
            }
        }
        for i in 0..rows {
            let mut rmax = 0.0f32;
            for j in 0..cols {
                let a = work[i * cols + j].abs();
                if a > rmax {
                    rmax = a;
                }
            }
            if rmax > RUIZ_FLOOR {
                for j in 0..cols {
                    work[i * cols + j] /= rmax;
                }
                d_r[i] *= rmax;
            }
        }
    }

    let max_r = d_r.iter().copied().fold(0.0f32, f32::max);
    let max_c = d_c.iter().copied().fold(0.0f32, f32::max);
    let max_w = work.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if max_r <= RUIZ_FLOOR || max_c <= RUIZ_FLOOR || max_w <= RUIZ_FLOOR {
        return (vec![0.0f32; rows * cols], 0.0);
    }
    for r in &mut d_r {
        *r /= max_r;
    }
    for c in &mut d_c {
        *c /= max_c;
    }
    let s_max = max_r * max_c * max_w;

    let mut out = vec![0.0f32; rows * cols];
    let mut max_norm_err = 0.0f32;
    for i in 0..rows {
        for j in 0..cols {
            let idx = i * cols + j;
            let s_bar = (work[idx] / max_w).clamp(-1.0, 1.0);
            let s_hat = if bits == 4 {
                // Symmetric INT4: Q_max = 7 -> {-7..7} / 7, max norm err <= 1/14
                (s_bar * 7.0).round().clamp(-7.0, 7.0) / 7.0
            } else {
                // Symmetric 2-bit (4 uniform levels {-1, -1/3, +1/3, +1}), max norm err <= 1/3
                let bin = ((s_bar + 1.0) * 1.5).round().clamp(0.0, 3.0);
                (2.0 * bin - 3.0) / 3.0
            };
            let n_err = (s_bar - s_hat).abs();
            if n_err > max_norm_err {
                max_norm_err = n_err;
            }
            out[idx] = s_max * d_r[i] * s_hat * d_c[j];
        }
    }
    (out, max_norm_err)
}

/// Causally centers and quantizes completed W-token KV blocks while keeping the active
/// incomplete intra-chunk tail (fewer than W tokens) or causally prefix-quantized tokens strictly causal.
/// Specifically: completed blocks [m*W .. (m+1)*W) before query i are compressed as full W x d
/// centered Ruiz blocks (once completed at t = (m+1)*W - 1, never changing later!), and tokens in
/// the current active chunk [c*W ..= i] remain in local active SRAM registers (just as in
/// Flash/Chunked Attention where KV eviction/quantization occurs at chunk boundaries!).
pub fn causal_chunk_kv_compress_for_seq(
    kv_seq_hd: &[f32], // [T, H, d]
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_w: usize,
    bits: u8,
) -> Vec<f32> {
    let mut out = kv_seq_hd.to_vec();
    let stride_t = n_heads * head_dim;
    for h in 0..n_heads {
        let mut running_sum = vec![0.0f32; head_dim];
        let mut count = 0usize;
        let n_full_chunks = seq_len / chunk_w;
        for c in 0..n_full_chunks {
            let t0 = c * chunk_w;
            let mut centered_blk = vec![0.0f32; chunk_w * head_dim];
            let mut means_blk = vec![0.0f32; chunk_w * head_dim];
            for r in 0..chunk_w {
                let t = t0 + r;
                count += 1;
                let inv_cnt = 1.0 / ((count + 1) as f32);
                let base = t * stride_t + h * head_dim;
                for d in 0..head_dim {
                    running_sum[d] += kv_seq_hd[base + d];
                    let mu = running_sum[d] * inv_cnt;
                    means_blk[r * head_dim + d] = mu;
                    centered_blk[r * head_dim + d] = kv_seq_hd[base + d] - mu;
                }
            }
            let (q_blk, _) = quantize_causal_centered_ruiz_kv_block(&centered_blk, chunk_w, head_dim, bits);
            for r in 0..chunk_w {
                let t = t0 + r;
                let base = t * stride_t + h * head_dim;
                for d in 0..head_dim {
                    out[base + d] = means_blk[r * head_dim + d] + q_blk[r * head_dim + d];
                }
            }
        }
    }
    out
}

// =============================================================================
// 2. Hybrid Labor Division Architecture (3:1 Recurrent:Attention Hybrid)
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftMode {
    NoShift,
    Conv4All,
    ShortConv2QSplit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HorizonSchedule {
    /// Standard full-horizon recurrent state across all 3 recurrent layers in each 3:1 stage.
    FullPersistent,
    /// Uniform chunk reset across all recurrent layers at W boundaries.
    UniformChunkReset { w: usize, splice_lag1: bool },
    /// Pyramidal Funnel: pos=0 stage-entry layer keeps persistent cross-chunk state across W boundaries,
    /// while pos=1, 2 reset recurrent state S at W boundaries and splice local lag-1 shifts.
    PyramidalFunnel { w: usize },
    /// Inverted Anti-Funnel: pos=0, 1 reset at W boundaries while only pos=2 is persistent.
    InvertedAntiFunnel { w: usize },
    /// Stateless SWA control: all layers are causal Sliding-Window Attention with window W (horizon L*(W-1)).
    StatelessSwaAll { w: usize },
}

#[derive(Clone, Copy, Debug)]
pub enum OnlineCodec {
    Fp32Oracle,
    NaiveRowInt8 { w: usize, col_skew: f32 },
    LowRankSvd { w: usize, rank: usize, col_skew: f32 },
    BilateralRuizInt8 { w: usize, kv_bits: Option<u8>, col_skew: f32 },
}

#[derive(Clone, Debug)]
pub struct HybridConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub ffn_hidden: usize,
    pub n_stages: usize, // Each stage has 4 layers: [Rec(0), Rec(1), Rec(2), SWA(3)] (or 4x SWA)
    pub swa_window: usize,
    pub rope_base: f32,
    pub shift_mode: ShiftMode,
    pub use_mu_h_center: bool,
    pub horizon: HorizonSchedule,
    pub rms_dc_skew: f32, // Simulates realistic uncentered pre-norm gamma / activation DC drift
}

impl HybridConfig {
    pub fn n_layers(&self) -> usize {
        self.n_stages * 4
    }

    pub fn is_attn_layer(&self, layer_idx: usize) -> bool {
        match self.horizon {
            HorizonSchedule::StatelessSwaAll { .. } => true,
            _ => (layer_idx % 4) == 3,
        }
    }

    /// Returns (chunk_reset_w, splice_lag1) for a recurrent layer at `pos_in_stage` in {0, 1, 2}.
    pub fn recurrent_boundary_policy(&self, pos_in_stage: usize) -> (Option<usize>, bool) {
        match self.horizon {
            HorizonSchedule::FullPersistent => (None, true),
            HorizonSchedule::UniformChunkReset { w, splice_lag1 } => (Some(w), splice_lag1),
            HorizonSchedule::PyramidalFunnel { w } => {
                if pos_in_stage == 0 {
                    (None, true)
                } else {
                    (Some(w), true)
                }
            }
            HorizonSchedule::InvertedAntiFunnel { w } => {
                if pos_in_stage == 2 {
                    (None, true)
                } else {
                    (Some(w), true)
                }
            }
            HorizonSchedule::StatelessSwaAll { .. } => (None, true),
        }
    }
}

#[derive(Clone)]
pub struct RecurrentLayerParams {
    pub norm1_w: Vec<f32>,    // [dim]
    pub w_qkvg: Vec<f32>,     // [4 * dim, dim] (row-major: out_dim x in_dim)
    pub w_ab: Vec<f32>,       // [2 * n_heads, dim]
    pub b_alpha: Vec<f32>,    // [n_heads]
    pub b_beta: Vec<f32>,     // [n_heads]
    pub q_sc2_w: Vec<f32>,    // [2 * (dim / 2)] for ShortConv-2 + Q-Split
    pub q_conv4_w: Vec<f32>,  // [4 * dim] for Conv4-All
    pub k_conv4_w: Vec<f32>,  // [4 * dim] for Conv4-All
    pub v_conv4_w: Vec<f32>,  // [4 * dim] for Conv4-All
    pub w_out: Vec<f32>,      // [dim, dim]
    pub norm2_w: Vec<f32>,    // [dim]
    pub w12: Vec<f32>,        // [2 * ffn_hidden, dim]
    pub b12_dc: Vec<f32>,     // [2 * ffn_hidden] fixed asymmetric DC offset (non-trainable buffer)
    pub w3: Vec<f32>,         // [dim, ffn_hidden]
}

#[derive(Clone)]
pub struct AttentionLayerParams {
    pub norm1_w: Vec<f32>,      // [dim]
    pub w_qkv: Vec<f32>,        // [3 * dim, dim]
    pub rel_pos_bias: Vec<f32>, // [n_heads * swa_window] causal ALiBi-initialized relative offset bias
    pub w_out: Vec<f32>,        // [dim, dim]
    pub norm2_w: Vec<f32>,      // [dim]
    pub w12: Vec<f32>,          // [2 * ffn_hidden, dim]
    pub b12_dc: Vec<f32>,       // [2 * ffn_hidden] fixed asymmetric DC offset (non-trainable buffer)
    pub w3: Vec<f32>,           // [dim, ffn_hidden]
}

#[derive(Clone)]
pub enum LayerParams {
    Recurrent(RecurrentLayerParams),
    Attention(AttentionLayerParams),
}

#[derive(Clone)]
pub struct HybridModel {
    pub cfg: HybridConfig,
    pub tok_emb: Vec<f32>,    // [vocab * dim]
    pub emb_dc: Vec<f32>,     // [dim] fixed realistic common-mode embedding/pre-norm DC drift
    pub layers: Vec<LayerParams>,
    pub final_norm_w: Vec<f32>, // [dim]
    pub lm_head: Vec<f32>,    // [vocab * dim]
}

impl HybridModel {
    pub fn new(cfg: HybridConfig, rng: &mut Rng) -> Self {
        let d = cfg.dim;
        let h = cfg.n_heads;
        let ffn = cfg.ffn_hidden;
        let v = cfg.vocab_size;
        let std_proj = 1.0 / (d as f32).sqrt();
        let std_out = 0.8 / (d as f32).sqrt();
        let std_ffn_out = 0.8 / (ffn as f32).sqrt();

        let tok_emb = rng.normal_buf(v * d, 0.45).to_vec();
        let lm_head_init: Vec<f32> = tok_emb.iter().map(|&x| x * 0.45).collect();
        let mut emb_dc = vec![0.0f32; d];
        for c in 0..d {
            let sign = if c % 3 == 0 { 1.0 } else if c % 3 == 1 { -0.6 } else { 0.8 };
            emb_dc[c] = cfg.rms_dc_skew * sign * (1.0 + 0.3 * ((c as f32) * 0.37).cos());
        }

        let mut layers = Vec::with_capacity(cfg.n_layers());
        for l in 0..cfg.n_layers() {
            let mut norm1_w = vec![1.0f32; d];
            let mut norm2_w = vec![1.0f32; d];
            for c in 0..d {
                norm1_w[c] = 1.0 + 0.15 * cfg.rms_dc_skew * ((c as f32) * 0.5).sin().abs();
                norm2_w[c] = 1.0 + 0.15 * cfg.rms_dc_skew * ((c as f32) * 0.3).cos().abs();
            }
            let mut b12_dc = vec![0.0f32; 2 * ffn];
            for c in 0..ffn {
                // Positive gate/up bias amplifies asymmetric SiLU DC drift in uncentered streams.
                b12_dc[c] = 0.25 * cfg.rms_dc_skew;
                b12_dc[ffn + c] = 0.20 * cfg.rms_dc_skew * if c % 2 == 0 { 1.0 } else { -0.6 };
            }

            if cfg.is_attn_layer(l) {
                let mut w_qkv = rng.normal_buf(3 * d * d, std_proj).to_vec();
                let mut w_out = rng.normal_buf(d * d, std_out * 0.5).to_vec();
                for c in 0..d {
                    w_qkv[(2 * d + c) * d + c] += 0.45;
                    w_out[c * d + c] += 0.35;
                }
                let win = match cfg.horizon {
                    HorizonSchedule::StatelessSwaAll { w } => w,
                    _ => cfg.swa_window,
                };
                let mut rel_pos_bias = vec![-2.2f32; h * win];
                for hi in 0..h {
                    for dist in 0..win {
                        // Head 0 -> lag-1 shift, Head 1 -> lag-2 shift, Heads 2 & 3 -> broad content attention
                        rel_pos_bias[hi * win + dist] = if hi == 0 {
                            if dist == 1 { 2.2 } else if dist == 0 { -0.2 } else { -2.2 }
                        } else if hi == 1 {
                            if dist == 2 { 2.2 } else if dist == 0 { -0.2 } else { -2.2 }
                        } else {
                            -0.05 * (dist as f32)
                        };
                    }
                }
                layers.push(LayerParams::Attention(AttentionLayerParams {
                    norm1_w,
                    w_qkv,
                    rel_pos_bias,
                    w_out,
                    norm2_w,
                    w12: rng.normal_buf(2 * ffn * d, std_proj).to_vec(),
                    b12_dc,
                    w3: rng.normal_buf(d * ffn, std_ffn_out).to_vec(),
                }));
            } else {
                let half_d = d / 2;
                let mut q_sc2_w = vec![0.0f32; 2 * half_d];
                for c in 0..half_d {
                    q_sc2_w[c] = 0.90;            // lag-0 tap
                    q_sc2_w[half_d + c] = 0.35;   // lag-1 tap for compositional 2-gram query
                }
                let mk_conv4 = |rng_inner: &mut Rng| -> Vec<f32> {
                    // Standard PyTorch / FLA ShortConv-4 Kaiming initialization (std = 1/sqrt(4) = 0.5)
                    rng_inner.normal_buf(4 * d, 0.50).to_vec()
                };
                let q_conv4_w = mk_conv4(rng);
                let k_conv4_w = mk_conv4(rng);
                let v_conv4_w = mk_conv4(rng);

                let mut b_alpha = vec![0.0f32; h];
                let mut b_beta = vec![0.0f32; h];
                let pos_in_stage = l % 4;
                for hi in 0..h {
                    // Pair BOTH Q-Split halves (`hi < h/2` shifted SC-2 and `hi >= h/2` unshifted lag-0)
                    // with matched long- and local-horizon decay timescales!
                    let is_primary_in_half = (hi % (h / 2).max(1)) == 0;
                    if pos_in_stage == 0 {
                        b_alpha[hi] = if is_primary_in_half { 4.5 } else { 2.0 };
                        b_beta[hi] = if is_primary_in_half { -1.1 } else { 0.1 };
                    } else {
                        b_alpha[hi] = if is_primary_in_half { 2.4 } else { -0.4 };
                        b_beta[hi] = if is_primary_in_half { -0.2 } else { 0.7 };
                    }
                }

                let mut w_qkvg = rng.normal_buf(4 * d * d, std_proj).to_vec();
                let mut w_out = rng.normal_buf(d * d, std_out * 0.35).to_vec();
                for c in 0..d {
                    w_qkvg[(2 * d + c) * d + c] += 0.40;
                    w_out[c * d + c] += 0.30;
                }

                layers.push(LayerParams::Recurrent(RecurrentLayerParams {
                    norm1_w,
                    w_qkvg,
                    w_ab: rng.normal_buf(2 * h * d, std_proj * 0.7).to_vec(),
                    b_alpha,
                    b_beta,
                    q_sc2_w,
                    q_conv4_w,
                    k_conv4_w,
                    v_conv4_w,
                    w_out,
                    norm2_w,
                    w12: rng.normal_buf(2 * ffn * d, std_proj).to_vec(),
                    b12_dc,
                    w3: rng.normal_buf(d * ffn, std_ffn_out).to_vec(),
                }));
            }
        }

        Self {
            cfg,
            tok_emb,
            emb_dc,
            layers,
            final_norm_w: vec![1.0f32; d],
            lm_head: lm_head_init,
        }
    }

    pub fn num_trainable_params(&self) -> usize {
        let d = self.cfg.dim;
        let h = self.cfg.n_heads;
        let ffn = self.cfg.ffn_hidden;
        let mut total = self.tok_emb.len() + self.final_norm_w.len() + self.lm_head.len();
        for lp in &self.layers {
            match lp {
                LayerParams::Recurrent(_) => {
                    total += d + 4 * d * d + 2 * h * d + 2 * h + d * d + d + 2 * ffn * d + d * ffn;
                    match self.cfg.shift_mode {
                        ShiftMode::NoShift => {}
                        ShiftMode::ShortConv2QSplit => total += d, // 2 * (d / 2)
                        ShiftMode::Conv4All => total += 12 * d,    // 3 * 4 * d
                    }
                }
                LayerParams::Attention(ap) => {
                    total += d + 3 * d * d + ap.rel_pos_bias.len() + d * d + d + 2 * ffn * d + d * ffn;
                }
            }
        }
        total
    }

    /// Flatten references to all active trainable parameter vectors (for gradient check & AdamW).
    pub fn param_vecs_mut(&mut self) -> Vec<(&'static str, &mut Vec<f32>)> {
        let shift_mode = self.cfg.shift_mode;
        let mut out: Vec<(&'static str, &mut Vec<f32>)> = Vec::new();
        out.push(("tok_emb", &mut self.tok_emb));
        for lp in &mut self.layers {
            match lp {
                LayerParams::Recurrent(rp) => {
                    out.push(("rec.norm1_w", &mut rp.norm1_w));
                    out.push(("rec.w_qkvg", &mut rp.w_qkvg));
                    out.push(("rec.w_ab", &mut rp.w_ab));
                    out.push(("rec.b_alpha", &mut rp.b_alpha));
                    out.push(("rec.b_beta", &mut rp.b_beta));
                    match shift_mode {
                        ShiftMode::NoShift => {}
                        ShiftMode::ShortConv2QSplit => out.push(("rec.q_sc2_w", &mut rp.q_sc2_w)),
                        ShiftMode::Conv4All => {
                            out.push(("rec.q_conv4_w", &mut rp.q_conv4_w));
                            out.push(("rec.k_conv4_w", &mut rp.k_conv4_w));
                            out.push(("rec.v_conv4_w", &mut rp.v_conv4_w));
                        }
                    }
                    out.push(("rec.w_out", &mut rp.w_out));
                    out.push(("rec.norm2_w", &mut rp.norm2_w));
                    out.push(("rec.w12", &mut rp.w12));
                    out.push(("rec.w3", &mut rp.w3));
                }
                LayerParams::Attention(ap) => {
                    out.push(("attn.norm1_w", &mut ap.norm1_w));
                    out.push(("attn.w_qkv", &mut ap.w_qkv));
                    out.push(("attn.rel_pos_bias", &mut ap.rel_pos_bias));
                    out.push(("attn.w_out", &mut ap.w_out));
                    out.push(("attn.norm2_w", &mut ap.norm2_w));
                    out.push(("attn.w12", &mut ap.w12));
                    out.push(("attn.w3", &mut ap.w3));
                }
            }
        }
        out.push(("final_norm_w", &mut self.final_norm_w));
        out.push(("lm_head", &mut self.lm_head));
        out
    }
}

// =============================================================================
// 3. Exact FP32 Primitive Kernels & Register-Folded Delta Recurrence
// =============================================================================

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Linear: y [rows, out_dim] = x [rows, in_dim] @ w^T, where w is [out_dim, in_dim].
fn linear_fwd(x: &[f32], w: &[f32], rows: usize, in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let yr = &mut y[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wo = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f64;
            for i in 0..in_dim {
                acc += (xr[i] as f64) * (wo[i] as f64);
            }
            yr[o] = acc as f32;
        }
    }
    y
}

fn linear_bwd(
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    dw: &mut [f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0f32; rows * in_dim];
    for r in 0..rows {
        let dyr = &dy[r * out_dim..(r + 1) * out_dim];
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let dxr = &mut dx[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let g = dyr[o];
            let wo = &w[o * in_dim..(o + 1) * in_dim];
            let dwo = &mut dw[o * in_dim..(o + 1) * in_dim];
            for i in 0..in_dim {
                dxr[i] += g * wo[i];
                dwo[i] += g * xr[i];
            }
        }
    }
    dx
}

fn rmsnorm_fwd(x: &[f32], w: &[f32], rows: usize, dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut y[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        for &v in xr {
            sq += v * v;
        }
        let inv = 1.0 / (sq / (dim as f32) + EPS_NORM).sqrt();
        for c in 0..dim {
            yr[c] = xr[c] * inv * w[c];
        }
    }
    y
}

fn rmsnorm_bwd(x: &[f32], w: &[f32], dy: &[f32], dw: &mut [f32], rows: usize, dim: usize) -> Vec<f32> {
    let mut dx = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let dyr = &dy[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        let mut dot = 0.0f32;
        for c in 0..dim {
            sq += xr[c] * xr[c];
            dot += dyr[c] * w[c] * xr[c];
        }
        let inv = 1.0 / (sq / (dim as f32) + EPS_NORM).sqrt();
        let coeff = (dot * inv * inv) / (dim as f32);
        for c in 0..dim {
            dxr[c] = inv * (dyr[c] * w[c] - xr[c] * coeff);
            dw[c] += dyr[c] * xr[c] * inv;
        }
    }
    dx
}

/// Zero-parameter strictly causal residual-stream `mu_h` DC-sink subtraction:
/// h_centered[t] = h[t] - (1 / (count + 1)) * sum_{tau = chunk_start}^t h[tau].
/// When `chunk_reset_w = Some(W)`, resets causally at W-token boundaries so chunk-parallel
/// recurrent layers remain 100% independent across chunks with zero cross-chunk leakage!
pub fn causal_mu_h_center_fwd(x: &[f32], seq_len: usize, dim: usize, chunk_reset_w: Option<usize>) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * dim];
    let mut sum = vec![0.0f32; dim];
    let mut count = 0usize;
    for t in 0..seq_len {
        if let Some(w) = chunk_reset_w {
            if t > 0 && (t % w) == 0 {
                sum.fill(0.0);
                count = 0;
            }
        }
        count += 1;
        let inv = 1.0 / ((count + 1) as f32);
        let base = t * dim;
        for c in 0..dim {
            let v = x[base + c];
            sum[c] += v;
            out[base + c] = v - sum[c] * inv;
        }
    }
    out
}

pub fn causal_mu_h_center_bwd(dy: &[f32], seq_len: usize, dim: usize, chunk_reset_w: Option<usize>) -> Vec<f32> {
    let mut dx = vec![0.0f32; seq_len * dim];
    let mut suffix = vec![0.0f32; dim];
    for t in (0..seq_len).rev() {
        let local_idx = match chunk_reset_w {
            Some(w) => t % w,
            None => t,
        };
        let inv = 1.0 / ((local_idx + 2) as f32);
        let base = t * dim;
        for c in 0..dim {
            let g = dy[base + c];
            suffix[c] += g * inv;
            dx[base + c] = g - suffix[c];
        }
        if let Some(w) = chunk_reset_w {
            if (t % w) == 0 {
                suffix.fill(0.0);
            }
        }
    }
    dx
}

fn swiglu_bias_fwd(ab_raw: &[f32], bias: &[f32], rows: usize, hidden: usize) -> (Vec<f32>, Vec<f32>) {
    let mut ab = vec![0.0f32; rows * 2 * hidden];
    let mut out = vec![0.0f32; rows * hidden];
    for r in 0..rows {
        let b2 = r * 2 * hidden;
        let bh = r * hidden;
        for c in 0..hidden {
            let a = ab_raw[b2 + c] + bias[c];
            let b = ab_raw[b2 + hidden + c] + bias[hidden + c];
            ab[b2 + c] = a;
            ab[b2 + hidden + c] = b;
            let sig = sigmoid_scalar(a);
            out[bh + c] = (a * sig) * b;
        }
    }
    (ab, out)
}

fn swiglu_bwd(ab: &[f32], dout: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
    let mut dab = vec![0.0f32; rows * 2 * hidden];
    for r in 0..rows {
        let b2 = r * 2 * hidden;
        let bh = r * hidden;
        for c in 0..hidden {
            let a = ab[b2 + c];
            let b = ab[b2 + hidden + c];
            let g = dout[bh + c];
            let sig = sigmoid_scalar(a);
            let silu = a * sig;
            let dsilu = sig * (1.0 + a * (1.0 - sig));
            dab[b2 + c] = g * b * dsilu;
            dab[b2 + hidden + c] = g * silu;
        }
    }
    dab
}

fn shortconv2_qsplit_fwd(
    q: &[f32],
    w_sc2: &[f32], // [2 * half_dim]
    seq_len: usize,
    dim: usize,
    chunk_reset_w: Option<usize>,
    splice_lag1: bool,
) -> Vec<f32> {
    let half_d = dim / 2;
    let mut q_tilde = vec![0.0f32; seq_len * dim];
    for t in 0..seq_len {
        let base = t * dim;
        let allow_prev = if t == 0 {
            false
        } else if !splice_lag1 {
            match chunk_reset_w {
                Some(w) => (t % w) != 0,
                None => true,
            }
        } else {
            true
        };
        for c in 0..half_d {
            let mut acc = w_sc2[c] * q[base + c];
            if allow_prev {
                acc += w_sc2[half_d + c] * q[(t - 1) * dim + c];
            }
            q_tilde[base + c] = acc;
        }
        // Second half of query heads remain strictly unshifted lag-0!
        q_tilde[base + half_d..base + dim].copy_from_slice(&q[base + half_d..base + dim]);
    }
    q_tilde
}

fn shortconv2_qsplit_bwd(
    q: &[f32],
    w_sc2: &[f32],
    dq_tilde: &[f32],
    dw_sc2: &mut [f32],
    seq_len: usize,
    dim: usize,
    chunk_reset_w: Option<usize>,
    splice_lag1: bool,
) -> Vec<f32> {
    let half_d = dim / 2;
    let mut dq = vec![0.0f32; seq_len * dim];
    for t in 0..seq_len {
        let base = t * dim;
        let allow_prev = if t == 0 {
            false
        } else if !splice_lag1 {
            match chunk_reset_w {
                Some(w) => (t % w) != 0,
                None => true,
            }
        } else {
            true
        };
        let allow_next = if t + 1 >= seq_len {
            false
        } else if !splice_lag1 {
            match chunk_reset_w {
                Some(w) => ((t + 1) % w) != 0,
                None => true,
            }
        } else {
            true
        };
        for c in 0..half_d {
            let dy = dq_tilde[base + c];
            dw_sc2[c] += dy * q[base + c];
            if allow_prev {
                dw_sc2[half_d + c] += dy * q[(t - 1) * dim + c];
            }
            let mut acc = w_sc2[c] * dy;
            if allow_next {
                acc += w_sc2[half_d + c] * dq_tilde[(t + 1) * dim + c];
            }
            dq[base + c] = acc;
        }
        dq[base + half_d..base + dim].copy_from_slice(&dq_tilde[base + half_d..base + dim]);
    }
    dq
}

fn conv4_fwd(x: &[f32], w4: &[f32], seq_len: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * dim];
    for t in 0..seq_len {
        let base = t * dim;
        for c in 0..dim {
            let mut acc = w4[c] * x[base + c];
            for lag in 1..4 {
                if t >= lag {
                    acc += w4[lag * dim + c] * x[(t - lag) * dim + c];
                }
            }
            out[base + c] = acc;
        }
    }
    out
}

fn conv4_bwd(x: &[f32], w4: &[f32], dy: &[f32], dw4: &mut [f32], seq_len: usize, dim: usize) -> Vec<f32> {
    let mut dx = vec![0.0f32; seq_len * dim];
    for t in 0..seq_len {
        let base = t * dim;
        for c in 0..dim {
            let g = dy[base + c];
            for lag in 0..4 {
                if t >= lag {
                    dw4[lag * dim + c] += g * x[(t - lag) * dim + c];
                }
            }
            let mut acc = 0.0f32;
            for lag in 0..4 {
                if t + lag < seq_len {
                    acc += w4[lag * dim + c] * dy[(t + lag) * dim + c];
                }
            }
            dx[base + c] = acc;
        }
    }
    dx
}

fn l2_norm_heads_fwd(x: &[f32], rows: usize, n_heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut x_hat = vec![0.0f32; rows * n_heads * head_dim];
    let mut inv_r = vec![0.0f32; rows * n_heads];
    for r in 0..rows {
        for h in 0..n_heads {
            let rh = r * n_heads + h;
            let base = rh * head_dim;
            let mut sq = 0.0f32;
            for d in 0..head_dim {
                let v = x[base + d];
                sq += v * v;
            }
            let ir = 1.0 / (sq + 1e-6).sqrt();
            inv_r[rh] = ir;
            for d in 0..head_dim {
                x_hat[base + d] = x[base + d] * ir;
            }
        }
    }
    (x_hat, inv_r)
}

fn l2_norm_heads_bwd(
    x_hat: &[f32],
    inv_r: &[f32],
    dx_hat: &[f32],
    rows: usize,
    n_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0f32; rows * n_heads * head_dim];
    for r in 0..rows {
        for h in 0..n_heads {
            let rh = r * n_heads + h;
            let base = rh * head_dim;
            let ir = inv_r[rh];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += dx_hat[base + d] * x_hat[base + d];
            }
            for d in 0..head_dim {
                dx[base + d] = (dx_hat[base + d] - x_hat[base + d] * dot) * ir;
            }
        }
    }
    dx
}

/// Standard Two-Pass Delta Update (Reference baseline for Eq. 16 equivalence check).
pub fn delta_recurrence_two_pass_ref(
    q_hat: &[f32], // [T, H, d]
    k_hat: &[f32], // [T, H, d]
    v: &[f32],     // [T, H, d]
    g: &[f32],     // [T, H, d]
    alpha: &[f32], // [T, H]
    beta: &[f32],  // [T, H]
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_reset_w: Option<usize>,
) -> (Vec<f32>, Vec<f32>) {
    let dim = n_heads * head_dim;
    let d2 = head_dim * head_dim;
    let mut out = vec![0.0f32; seq_len * dim];
    let mut states = vec![0.0f32; n_heads * d2];

    for t in 0..seq_len {
        let do_reset = match chunk_reset_w {
            Some(w) => t > 0 && (t % w) == 0,
            None => false,
        };
        for h in 0..n_heads {
            let s = &mut states[h * d2..(h + 1) * d2];
            if do_reset {
                s.fill(0.0);
            }
            let a = alpha[t * n_heads + h];
            let b = beta[t * n_heads + h];
            let base = t * dim + h * head_dim;
            let qh = &q_hat[base..base + head_dim];
            let kh = &k_hat[base..base + head_dim];
            let vh = &v[base..base + head_dim];
            let gh = &g[base..base + head_dim];

            // Pass 1 over S_{t-1}: decay S' = a * S_{t-1}, read r = S' k_hat, write S_t = S' + beta*(v - r)*k_hat^T
            for i in 0..head_dim {
                let row = &mut s[i * head_dim..(i + 1) * head_dim];
                let mut r_i = 0.0f32;
                for j in 0..head_dim {
                    row[j] *= a;
                    r_i += row[j] * kh[j];
                }
                let delta_i = b * (vh[i] - r_i);
                for j in 0..head_dim {
                    row[j] += delta_i * kh[j];
                }
            }

            // Pass 2 over S_t: read y = S_t q_hat, gate o = g * y
            for i in 0..head_dim {
                let row = &s[i * head_dim..(i + 1) * head_dim];
                let mut y_i = 0.0f32;
                for j in 0..head_dim {
                    y_i += row[j] * qh[j];
                }
                out[base + i] = gh[i] * y_i;
            }
        }
    }
    (out, states)
}

/// Register-Folded Single-Pass Stacked `[q_hat_t; beta_t k_hat_t]` Delta Recurrence (Eq. 16):
/// Reads `S_{t-1}` only ONCE per step:
///   [u_q, u_k] = (alpha_t S_{t-1}) [q_hat_t, beta_t k_hat_t]
///   delta_t    = beta_t v_t - u_k
///   o_t        = g_t * (u_q + (q_hat_t^T k_hat_t) * delta_t)
///   S_t        = alpha_t S_{t-1} + delta_t k_hat_t^T
pub fn delta_recurrence_single_pass_fwd(
    q_hat: &[f32],
    k_hat: &[f32],
    v: &[f32],
    g: &[f32],
    alpha: &[f32],
    beta: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_reset_w: Option<usize>,
    online_codec: OnlineCodec,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let dim = n_heads * head_dim;
    let d2 = head_dim * head_dim;
    let mut out = vec![0.0f32; seq_len * dim];
    // Cache S_{prev, t} [seq_len, n_heads, d, d] for exact O(T d^2) backward pass
    let mut s_prev_hist = vec![0.0f32; seq_len * n_heads * d2];
    let mut states = vec![0.0f32; n_heads * d2];

    for t in 0..seq_len {
        let do_reset = match chunk_reset_w {
            Some(w) => t > 0 && (t % w) == 0,
            None => false,
        };

        // Online chunk-boundary state codec (applied at t > 0, t % W_codec == 0 when persistent)
        if !do_reset && t > 0 {
            let apply_skewed_codec = |states_buf: &mut [f32], col_skew: f32, kind: u8, svd_rank: usize| {
                // Physical key-channel scale D_c spanning [1.0, col_skew] (exact identity if codec is lossless)
                let dc: Vec<f32> = (0..head_dim)
                    .map(|j| {
                        if col_skew <= 1.0 || head_dim <= 1 {
                            1.0
                        } else if j == 0 {
                            col_skew
                        } else {
                            col_skew.powf(0.35 - 0.85 * (j as f32) / ((head_dim - 1) as f32))
                        }
                    })
                    .collect();
                for h in 0..n_heads {
                    let sl = &mut states_buf[h * d2..(h + 1) * d2];
                    let mut phys = vec![0.0f32; d2];
                    for i in 0..head_dim {
                        for j in 0..head_dim {
                            phys[i * head_dim + j] = sl[i * head_dim + j] * dc[j];
                        }
                    }
                    let q_phys = match kind {
                        1 => quantize_naive_row_int8(&phys, head_dim, head_dim),
                        2 => svd_jacobi_rank_r(&phys, head_dim, head_dim, Some(svd_rank)).1,
                        _ => quantize_bilateral_ruiz_int8(&phys, head_dim, head_dim),
                    };
                    for i in 0..head_dim {
                        for j in 0..head_dim {
                            sl[i * head_dim + j] = q_phys[i * head_dim + j] / dc[j];
                        }
                    }
                }
            };

            match online_codec {
                OnlineCodec::Fp32Oracle => {}
                OnlineCodec::NaiveRowInt8 { w, col_skew } if t % w == 0 => {
                    apply_skewed_codec(&mut states, col_skew, 1, 0);
                }
                OnlineCodec::LowRankSvd { w, rank, col_skew } if t % w == 0 => {
                    apply_skewed_codec(&mut states, col_skew, 2, rank);
                }
                OnlineCodec::BilateralRuizInt8 { w, col_skew, .. } if t % w == 0 => {
                    apply_skewed_codec(&mut states, col_skew, 3, 0);
                }
                _ => {}
            }
        }

        for h in 0..n_heads {
            let s = &mut states[h * d2..(h + 1) * d2];
            if do_reset {
                s.fill(0.0);
            }
            let hist_off = (t * n_heads + h) * d2;
            s_prev_hist[hist_off..hist_off + d2].copy_from_slice(s);

            let a = alpha[t * n_heads + h];
            let b = beta[t * n_heads + h];
            let base = t * dim + h * head_dim;
            let qh = &q_hat[base..base + head_dim];
            let kh = &k_hat[base..base + head_dim];
            let vh = &v[base..base + head_dim];
            let gh = &g[base..base + head_dim];

            let mut q_dot_k = 0.0f32;
            for j in 0..head_dim {
                q_dot_k += qh[j] * kh[j];
            }

            // Single streaming pass over S_{t-1} registers!
            for i in 0..head_dim {
                let row = &mut s[i * head_dim..(i + 1) * head_dim];
                let mut dot_q = 0.0f32;
                let mut dot_bk = 0.0f32;
                for j in 0..head_dim {
                    let s_ij = row[j];
                    dot_q += s_ij * qh[j];
                    dot_bk += s_ij * (b * kh[j]);
                }
                let u_q = a * dot_q;
                let u_k = a * dot_bk;
                let delta_i = b * vh[i] - u_k;
                out[base + i] = gh[i] * (u_q + q_dot_k * delta_i);
                for j in 0..head_dim {
                    row[j] = a * row[j] + delta_i * kh[j];
                }
            }
        }
    }

    (out, s_prev_hist, states)
}

#[allow(clippy::too_many_arguments)]
fn delta_recurrence_bwd(
    q_hat: &[f32],
    k_hat: &[f32],
    v: &[f32],
    g: &[f32],
    alpha: &[f32],
    beta: &[f32],
    s_prev_hist: &[f32],
    dout: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    chunk_reset_w: Option<usize>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let dim = n_heads * head_dim;
    let d2 = head_dim * head_dim;
    let mut dq_hat = vec![0.0f32; seq_len * dim];
    let mut dk_hat = vec![0.0f32; seq_len * dim];
    let mut dv = vec![0.0f32; seq_len * dim];
    let mut dg = vec![0.0f32; seq_len * dim];
    let mut dalpha = vec![0.0f32; seq_len * n_heads];
    let mut dbeta = vec![0.0f32; seq_len * n_heads];

    let mut ds_next = vec![0.0f32; n_heads * d2];
    let mut s_prime = vec![0.0f32; d2];
    let mut s_cur = vec![0.0f32; d2];
    let mut r_vec = vec![0.0f32; head_dim];
    let mut delta_vec = vec![0.0f32; head_dim];
    let mut dy_vec = vec![0.0f32; head_dim];
    let mut ddelta_vec = vec![0.0f32; head_dim];

    for t in (0..seq_len).rev() {
        let do_reset = match chunk_reset_w {
            Some(w) => t > 0 && (t % w) == 0,
            None => false,
        };
        for h in 0..n_heads {
            let hist_off = (t * n_heads + h) * d2;
            let s_prev = &s_prev_hist[hist_off..hist_off + d2];
            let ds = &mut ds_next[h * d2..(h + 1) * d2];

            let a = alpha[t * n_heads + h];
            let b = beta[t * n_heads + h];
            let base = t * dim + h * head_dim;
            let qh = &q_hat[base..base + head_dim];
            let kh = &k_hat[base..base + head_dim];
            let vh = &v[base..base + head_dim];
            let gh = &g[base..base + head_dim];
            let doh = &dout[base..base + head_dim];

            for i in 0..head_dim {
                let mut ri = 0.0f32;
                for j in 0..head_dim {
                    let sp = a * s_prev[i * head_dim + j];
                    s_prime[i * head_dim + j] = sp;
                    ri += sp * kh[j];
                }
                r_vec[i] = ri;
                let di = b * (vh[i] - ri);
                delta_vec[i] = di;
                let mut yi = 0.0f32;
                for j in 0..head_dim {
                    let sc = s_prime[i * head_dim + j] + di * kh[j];
                    s_cur[i * head_dim + j] = sc;
                    yi += sc * qh[j];
                }
                dg[base + i] = doh[i] * yi;
                dy_vec[i] = doh[i] * gh[i];
            }

            // dq_hat = S_t^T dy, and G = dS_next + dy q_hat^T
            for j in 0..head_dim {
                let mut acc_q = 0.0f32;
                for i in 0..head_dim {
                    acc_q += s_cur[i * head_dim + j] * dy_vec[i];
                    ds[i * head_dim + j] += dy_vec[i] * qh[j];
                }
                dq_hat[base + j] = acc_q;
            }

            // From S_t = S'_t + delta * k_hat^T
            let mut db_acc = 0.0f32;
            for i in 0..head_dim {
                let mut ddi = 0.0f32;
                for j in 0..head_dim {
                    ddi += ds[i * head_dim + j] * kh[j];
                }
                ddelta_vec[i] = ddi;
                dv[base + i] = b * ddi;
                db_acc += ddi * (vh[i] - r_vec[i]);
            }
            dbeta[t * n_heads + h] = db_acc;

            for j in 0..head_dim {
                let mut dk1 = 0.0f32;
                let mut dk2 = 0.0f32;
                for i in 0..head_dim {
                    let dr_i = -b * ddelta_vec[i];
                    dk1 += ds[i * head_dim + j] * delta_vec[i];
                    dk2 += s_prime[i * head_dim + j] * dr_i;
                }
                dk_hat[base + j] = dk1 + dk2;
            }

            // Complete dS'_t = G + dr * k_hat^T, then dalpha and dS_{prev}
            let mut da_acc = 0.0f32;
            for i in 0..head_dim {
                let dr_i = -b * ddelta_vec[i];
                for j in 0..head_dim {
                    let dsp = ds[i * head_dim + j] + dr_i * kh[j];
                    da_acc += dsp * s_prev[i * head_dim + j];
                    ds[i * head_dim + j] = if do_reset { 0.0 } else { a * dsp };
                }
            }
            dalpha[t * n_heads + h] = da_acc;
        }
    }

    (dq_hat, dk_hat, dv, dg, dalpha, dbeta)
}

fn rope_seq_inplace(x: &mut [f32], seq_len: usize, n_heads: usize, head_dim: usize, rope_base: f32, inverse: bool) {
    let half = head_dim / 2;
    for t in 0..seq_len {
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for p in 0..half {
                let inv_freq = rope_base.powf(-2.0 * (p as f32) / (head_dim as f32));
                let ang = (t as f32) * inv_freq;
                let (sn, cs) = ang.sin_cos();
                let x0 = x[base + 2 * p];
                let x1 = x[base + 2 * p + 1];
                if !inverse {
                    x[base + 2 * p] = x0 * cs - x1 * sn;
                    x[base + 2 * p + 1] = x0 * sn + x1 * cs;
                } else {
                    x[base + 2 * p] = x0 * cs + x1 * sn;
                    x[base + 2 * p + 1] = -x0 * sn + x1 * cs;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn swa_fwd(
    q: &[f32],
    k_active: &[f32],
    v_active: &[f32],
    rel_pos_bias: &[f32],
    k_evicted_opt: Option<(&[f32], usize)>, // (compressed completed KV blocks, kv_block_w)
    v_evicted_opt: Option<&[f32]>,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    window_w: usize,
) -> (Vec<f32>, Vec<f32>) {
    let dim = n_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * dim];
    // Store causal window attention weights [seq_len, n_heads, window_w]
    let mut probs = vec![0.0f32; seq_len * n_heads * window_w];

    for i in 0..seq_len {
        let j_start = i.saturating_sub(window_w - 1);
        let evicted_cutoff = match k_evicted_opt {
            Some((_, blk_w)) => (i / blk_w) * blk_w,
            None => 0,
        };
        for h in 0..n_heads {
            let ibase = i * dim + h * head_dim;
            let pbase = (i * n_heads + h) * window_w;
            let rbase = h * window_w;
            let mut mx = f32::NEG_INFINITY;
            for j in j_start..=i {
                let jbase = j * dim + h * head_dim;
                let k_src = match k_evicted_opt {
                    Some((ke, _)) if j < evicted_cutoff => ke,
                    _ => k_active,
                };
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[ibase + d] * k_src[jbase + d];
                }
                let dist = i - j;
                let s = dot * scale + rel_pos_bias[rbase + dist];
                probs[pbase + (j - j_start)] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sm = 0.0f32;
            for j in j_start..=i {
                let e = (probs[pbase + (j - j_start)] - mx).exp();
                probs[pbase + (j - j_start)] = e;
                sm += e;
            }
            let inv_sm = 1.0 / sm;
            for j in j_start..=i {
                let p = probs[pbase + (j - j_start)] * inv_sm;
                probs[pbase + (j - j_start)] = p;
                let jbase = j * dim + h * head_dim;
                let v_src = match v_evicted_opt {
                    Some(ve) if j < evicted_cutoff => ve,
                    _ => v_active,
                };
                for d in 0..head_dim {
                    out[ibase + d] += p * v_src[jbase + d];
                }
            }
        }
    }
    (out, probs)
}

#[allow(clippy::too_many_arguments)]
fn swa_bwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &[f32],
    probs: &[f32],
    dout: &[f32],
    d_rel_pos_bias: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    window_w: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let dim = n_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut dq = vec![0.0f32; seq_len * dim];
    let mut dk = vec![0.0f32; seq_len * dim];
    let mut dv = vec![0.0f32; seq_len * dim];

    for i in 0..seq_len {
        let j_start = i.saturating_sub(window_w - 1);
        for h in 0..n_heads {
            let ibase = i * dim + h * head_dim;
            let pbase = (i * n_heads + h) * window_w;
            let rbase = h * window_w;
            let mut di = 0.0f32;
            for d in 0..head_dim {
                di += dout[ibase + d] * out[ibase + d];
            }
            for j in j_start..=i {
                let p = probs[pbase + (j - j_start)];
                let jbase = j * dim + h * head_dim;
                let mut dp = 0.0f32;
                for d in 0..head_dim {
                    dp += dout[ibase + d] * v[jbase + d];
                    dv[jbase + d] += p * dout[ibase + d];
                }
                let dscore = p * (dp - di);
                d_rel_pos_bias[rbase + (i - j)] += dscore;
                let ds = dscore * scale;
                for d in 0..head_dim {
                    dq[ibase + d] += ds * k[jbase + d];
                    dk[jbase + d] += ds * q[ibase + d];
                }
            }
        }
    }
    (dq, dk, dv)
}

// =============================================================================
// 4. Full Hybrid Forward, Analytical Backward & AdamW Training Engine
// =============================================================================

enum LayerCache {
    Recurrent {
        x_in: Vec<f32>,
        x_norm1: Vec<f32>,
        x_proj_in: Vec<f32>,
        q_raw: Vec<f32>,
        k_raw: Vec<f32>,
        v_raw: Vec<f32>,
        q_hat: Vec<f32>,
        q_inv_r: Vec<f32>,
        k_hat: Vec<f32>,
        k_inv_r: Vec<f32>,
        v_tilde: Vec<f32>,
        g_sig: Vec<f32>,
        alpha: Vec<f32>,
        beta: Vec<f32>,
        s_prev_hist: Vec<f32>,
        rec_out: Vec<f32>,
        x_mid: Vec<f32>,
        x_norm2: Vec<f32>,
        ffn_ab: Vec<f32>,
        ffn_h: Vec<f32>,
        chunk_reset_w: Option<usize>,
        splice_lag1: bool,
    },
    Attention {
        x_in: Vec<f32>,
        x_norm1: Vec<f32>,
        x_proj_in: Vec<f32>,
        q_rope: Vec<f32>,
        k_rope: Vec<f32>,
        v_raw: Vec<f32>,
        attn_out: Vec<f32>,
        probs: Vec<f32>,
        x_mid: Vec<f32>,
        x_norm2: Vec<f32>,
        ffn_ab: Vec<f32>,
        ffn_h: Vec<f32>,
    },
}

struct ForwardCache {
    tokens: Vec<usize>,
    layer_caches: Vec<LayerCache>,
    x_final_in: Vec<f32>,
    x_final_norm: Vec<f32>,
    logits: Vec<f32>,
    pub last_rec_states: Vec<Vec<f32>>,
}

#[derive(Clone)]
pub struct HybridGrads {
    pub tok_emb: Vec<f32>,
    pub layers: Vec<LayerParams>,
    pub final_norm_w: Vec<f32>,
    pub lm_head: Vec<f32>,
}

impl HybridGrads {
    pub fn zeros_like(model: &HybridModel) -> Self {
        let mut g = Self {
            tok_emb: vec![0.0; model.tok_emb.len()],
            layers: model.layers.clone(),
            final_norm_w: vec![0.0; model.final_norm_w.len()],
            lm_head: vec![0.0; model.lm_head.len()],
        };
        g.zero_fill();
        g
    }

    pub fn zero_fill(&mut self) {
        self.tok_emb.fill(0.0);
        self.final_norm_w.fill(0.0);
        self.lm_head.fill(0.0);
        for lp in &mut self.layers {
            match lp {
                LayerParams::Recurrent(rp) => {
                    rp.norm1_w.fill(0.0);
                    rp.w_qkvg.fill(0.0);
                    rp.w_ab.fill(0.0);
                    rp.b_alpha.fill(0.0);
                    rp.b_beta.fill(0.0);
                    rp.q_sc2_w.fill(0.0);
                    rp.q_conv4_w.fill(0.0);
                    rp.k_conv4_w.fill(0.0);
                    rp.v_conv4_w.fill(0.0);
                    rp.w_out.fill(0.0);
                    rp.norm2_w.fill(0.0);
                    rp.w12.fill(0.0);
                    rp.w3.fill(0.0);
                }
                LayerParams::Attention(ap) => {
                    ap.norm1_w.fill(0.0);
                    ap.w_qkv.fill(0.0);
                    ap.rel_pos_bias.fill(0.0);
                    ap.w_out.fill(0.0);
                    ap.norm2_w.fill(0.0);
                    ap.w12.fill(0.0);
                    ap.w3.fill(0.0);
                }
            }
        }
    }

    pub fn add_from(&mut self, other: &HybridGrads) {
        for (a, &b) in self.tok_emb.iter_mut().zip(&other.tok_emb) {
            *a += b;
        }
        for (a, &b) in self.final_norm_w.iter_mut().zip(&other.final_norm_w) {
            *a += b;
        }
        for (a, &b) in self.lm_head.iter_mut().zip(&other.lm_head) {
            *a += b;
        }
        for (la, lb) in self.layers.iter_mut().zip(&other.layers) {
            match (la, lb) {
                (LayerParams::Recurrent(ra), LayerParams::Recurrent(rb)) => {
                    for (x, &y) in ra.norm1_w.iter_mut().zip(&rb.norm1_w) { *x += y; }
                    for (x, &y) in ra.w_qkvg.iter_mut().zip(&rb.w_qkvg) { *x += y; }
                    for (x, &y) in ra.w_ab.iter_mut().zip(&rb.w_ab) { *x += y; }
                    for (x, &y) in ra.b_alpha.iter_mut().zip(&rb.b_alpha) { *x += y; }
                    for (x, &y) in ra.b_beta.iter_mut().zip(&rb.b_beta) { *x += y; }
                    for (x, &y) in ra.q_sc2_w.iter_mut().zip(&rb.q_sc2_w) { *x += y; }
                    for (x, &y) in ra.q_conv4_w.iter_mut().zip(&rb.q_conv4_w) { *x += y; }
                    for (x, &y) in ra.k_conv4_w.iter_mut().zip(&rb.k_conv4_w) { *x += y; }
                    for (x, &y) in ra.v_conv4_w.iter_mut().zip(&rb.v_conv4_w) { *x += y; }
                    for (x, &y) in ra.w_out.iter_mut().zip(&rb.w_out) { *x += y; }
                    for (x, &y) in ra.norm2_w.iter_mut().zip(&rb.norm2_w) { *x += y; }
                    for (x, &y) in ra.w12.iter_mut().zip(&rb.w12) { *x += y; }
                    for (x, &y) in ra.w3.iter_mut().zip(&rb.w3) { *x += y; }
                }
                (LayerParams::Attention(aa), LayerParams::Attention(ab)) => {
                    for (x, &y) in aa.norm1_w.iter_mut().zip(&ab.norm1_w) { *x += y; }
                    for (x, &y) in aa.w_qkv.iter_mut().zip(&ab.w_qkv) { *x += y; }
                    for (x, &y) in aa.rel_pos_bias.iter_mut().zip(&ab.rel_pos_bias) { *x += y; }
                    for (x, &y) in aa.w_out.iter_mut().zip(&ab.w_out) { *x += y; }
                    for (x, &y) in aa.norm2_w.iter_mut().zip(&ab.norm2_w) { *x += y; }
                    for (x, &y) in aa.w12.iter_mut().zip(&ab.w12) { *x += y; }
                    for (x, &y) in aa.w3.iter_mut().zip(&ab.w3) { *x += y; }
                }
                _ => unreachable!(),
            }
        }
    }

    pub fn grad_vecs(&self, shift_mode: ShiftMode) -> Vec<(&'static str, &Vec<f32>)> {
        let mut out: Vec<(&'static str, &Vec<f32>)> = Vec::new();
        out.push(("tok_emb", &self.tok_emb));
        for lp in &self.layers {
            match lp {
                LayerParams::Recurrent(rp) => {
                    out.push(("rec.norm1_w", &rp.norm1_w));
                    out.push(("rec.w_qkvg", &rp.w_qkvg));
                    out.push(("rec.w_ab", &rp.w_ab));
                    out.push(("rec.b_alpha", &rp.b_alpha));
                    out.push(("rec.b_beta", &rp.b_beta));
                    match shift_mode {
                        ShiftMode::NoShift => {}
                        ShiftMode::ShortConv2QSplit => out.push(("rec.q_sc2_w", &rp.q_sc2_w)),
                        ShiftMode::Conv4All => {
                            out.push(("rec.q_conv4_w", &rp.q_conv4_w));
                            out.push(("rec.k_conv4_w", &rp.k_conv4_w));
                            out.push(("rec.v_conv4_w", &rp.v_conv4_w));
                        }
                    }
                    out.push(("rec.w_out", &rp.w_out));
                    out.push(("rec.norm2_w", &rp.norm2_w));
                    out.push(("rec.w12", &rp.w12));
                    out.push(("rec.w3", &rp.w3));
                }
                LayerParams::Attention(ap) => {
                    out.push(("attn.norm1_w", &ap.norm1_w));
                    out.push(("attn.w_qkv", &ap.w_qkv));
                    out.push(("attn.rel_pos_bias", &ap.rel_pos_bias));
                    out.push(("attn.w_out", &ap.w_out));
                    out.push(("attn.norm2_w", &ap.norm2_w));
                    out.push(("attn.w12", &ap.w12));
                    out.push(("attn.w3", &ap.w3));
                }
            }
        }
        out.push(("final_norm_w", &self.final_norm_w));
        out.push(("lm_head", &self.lm_head));
        out
    }
}

fn forward_sequence(
    model: &HybridModel,
    tokens: &[usize],
    online_codec: OnlineCodec,
) -> ForwardCache {
    let cfg = &model.cfg;
    let seq_len = tokens.len();
    let d = cfg.dim;
    let h = cfg.n_heads;
    let hd = cfg.head_dim;
    let ffn = cfg.ffn_hidden;

    let mut x = vec![0.0f32; seq_len * d];
    for (t, &tok) in tokens.iter().enumerate() {
        let src = &model.tok_emb[tok * d..(tok + 1) * d];
        for c in 0..d {
            x[t * d + c] = src[c] + model.emb_dc[c];
        }
    }

    let mut layer_caches = Vec::with_capacity(model.layers.len());
    let mut last_rec_states = Vec::new();

    for (l_idx, lp) in model.layers.iter().enumerate() {
        match lp {
            LayerParams::Recurrent(rp) => {
                let pos_in_stage = l_idx % 4;
                let (chunk_reset_w, splice_lag1) = cfg.recurrent_boundary_policy(pos_in_stage);

                let x_in = x;
                let x_norm1 = rmsnorm_fwd(&x_in, &rp.norm1_w, seq_len, d);
                let x_proj_in = if cfg.use_mu_h_center {
                    causal_mu_h_center_fwd(&x_norm1, seq_len, d, chunk_reset_w)
                } else {
                    x_norm1.clone()
                };

                let qkvg = linear_fwd(&x_proj_in, &rp.w_qkvg, seq_len, d, 4 * d);
                let mut q_raw = vec![0.0f32; seq_len * d];
                let mut k_raw = vec![0.0f32; seq_len * d];
                let mut v_raw = vec![0.0f32; seq_len * d];
                let mut g_sig = vec![0.0f32; seq_len * d];
                for t in 0..seq_len {
                    let b4 = t * 4 * d;
                    let bd = t * d;
                    q_raw[bd..bd + d].copy_from_slice(&qkvg[b4..b4 + d]);
                    k_raw[bd..bd + d].copy_from_slice(&qkvg[b4 + d..b4 + 2 * d]);
                    v_raw[bd..bd + d].copy_from_slice(&qkvg[b4 + 2 * d..b4 + 3 * d]);
                    for c in 0..d {
                        g_sig[bd + c] = sigmoid_scalar(qkvg[b4 + 3 * d + c]);
                    }
                }

                let ab_raw = linear_fwd(&x_proj_in, &rp.w_ab, seq_len, d, 2 * h);
                let mut alpha = vec![0.0f32; seq_len * h];
                let mut beta = vec![0.0f32; seq_len * h];
                for t in 0..seq_len {
                    for hi in 0..h {
                        alpha[t * h + hi] = sigmoid_scalar(ab_raw[t * 2 * h + hi] + rp.b_alpha[hi]);
                        beta[t * h + hi] = sigmoid_scalar(ab_raw[t * 2 * h + h + hi] + rp.b_beta[hi]);
                    }
                }

                let (q_tilde, k_tilde, v_tilde) = match cfg.shift_mode {
                    ShiftMode::NoShift => (q_raw.clone(), k_raw.clone(), v_raw.clone()),
                    ShiftMode::ShortConv2QSplit => (
                        shortconv2_qsplit_fwd(&q_raw, &rp.q_sc2_w, seq_len, d, chunk_reset_w, splice_lag1),
                        k_raw.clone(),
                        v_raw.clone(),
                    ),
                    ShiftMode::Conv4All => (
                        conv4_fwd(&q_raw, &rp.q_conv4_w, seq_len, d),
                        conv4_fwd(&k_raw, &rp.k_conv4_w, seq_len, d),
                        conv4_fwd(&v_raw, &rp.v_conv4_w, seq_len, d),
                    ),
                };

                let (q_hat, q_inv_r) = l2_norm_heads_fwd(&q_tilde, seq_len, h, hd);
                let (k_hat, k_inv_r) = l2_norm_heads_fwd(&k_tilde, seq_len, h, hd);

                let (rec_out, s_prev_hist, final_s) = delta_recurrence_single_pass_fwd(
                    &q_hat,
                    &k_hat,
                    &v_tilde,
                    &g_sig,
                    &alpha,
                    &beta,
                    seq_len,
                    h,
                    hd,
                    chunk_reset_w,
                    online_codec,
                );
                last_rec_states.push(final_s);

                let attn_proj = linear_fwd(&rec_out, &rp.w_out, seq_len, d, d);
                let mut x_mid = vec![0.0f32; seq_len * d];
                for i in 0..(seq_len * d) {
                    x_mid[i] = x_in[i] + attn_proj[i];
                }

                let x_norm2 = rmsnorm_fwd(&x_mid, &rp.norm2_w, seq_len, d);
                let ffn_ab_raw = linear_fwd(&x_norm2, &rp.w12, seq_len, d, 2 * ffn);
                let (ffn_ab, ffn_h) = swiglu_bias_fwd(&ffn_ab_raw, &rp.b12_dc, seq_len, ffn);
                let ffn_out = linear_fwd(&ffn_h, &rp.w3, seq_len, ffn, d);

                let mut x_next = vec![0.0f32; seq_len * d];
                for i in 0..(seq_len * d) {
                    x_next[i] = x_mid[i] + ffn_out[i];
                }
                x = x_next;

                layer_caches.push(LayerCache::Recurrent {
                    x_in,
                    x_norm1,
                    x_proj_in,
                    q_raw,
                    k_raw,
                    v_raw,
                    q_hat,
                    q_inv_r,
                    k_hat,
                    k_inv_r,
                    v_tilde,
                    g_sig,
                    alpha,
                    beta,
                    s_prev_hist,
                    rec_out,
                    x_mid,
                    x_norm2,
                    ffn_ab,
                    ffn_h,
                    chunk_reset_w,
                    splice_lag1,
                });
            }
            LayerParams::Attention(ap) => {
                let x_in = x;
                let x_norm1 = rmsnorm_fwd(&x_in, &ap.norm1_w, seq_len, d);
                // Softmax attention is translation-invariant on keys; mu_h DC-sink centering
                // specifically targets unnormalized additive recurrent state |S_T|!
                let x_proj_in = x_norm1.clone();

                let qkv = linear_fwd(&x_proj_in, &ap.w_qkv, seq_len, d, 3 * d);
                let mut q_rope = vec![0.0f32; seq_len * d];
                let mut k_rope = vec![0.0f32; seq_len * d];
                let mut v_raw = vec![0.0f32; seq_len * d];
                for t in 0..seq_len {
                    let b3 = t * 3 * d;
                    let bd = t * d;
                    q_rope[bd..bd + d].copy_from_slice(&qkv[b3..b3 + d]);
                    k_rope[bd..bd + d].copy_from_slice(&qkv[b3 + d..b3 + 2 * d]);
                    v_raw[bd..bd + d].copy_from_slice(&qkv[b3 + 2 * d..b3 + 3 * d]);
                }
                rope_seq_inplace(&mut q_rope, seq_len, h, hd, cfg.rope_base, false);
                rope_seq_inplace(&mut k_rope, seq_len, h, hd, cfg.rope_base, false);

                let win = match cfg.horizon {
                    HorizonSchedule::StatelessSwaAll { w } => w,
                    _ => cfg.swa_window,
                };
                let (attn_out, probs) =
                    if let OnlineCodec::BilateralRuizInt8 {
                        w,
                        kv_bits: Some(bits),
                        ..
                    } = online_codec
                    {
                        let kv_blk = (w / 2).max(8);
                        let k_ev = causal_chunk_kv_compress_for_seq(&k_rope, seq_len, h, hd, kv_blk, bits);
                        let v_ev = causal_chunk_kv_compress_for_seq(&v_raw, seq_len, h, hd, kv_blk, bits);
                        swa_fwd(
                            &q_rope,
                            &k_rope,
                            &v_raw,
                            &ap.rel_pos_bias,
                            Some((&k_ev, kv_blk)),
                            Some(&v_ev),
                            seq_len,
                            h,
                            hd,
                            win,
                        )
                    } else {
                        swa_fwd(&q_rope, &k_rope, &v_raw, &ap.rel_pos_bias, None, None, seq_len, h, hd, win)
                    };
                let attn_proj = linear_fwd(&attn_out, &ap.w_out, seq_len, d, d);

                let mut x_mid = vec![0.0f32; seq_len * d];
                for i in 0..(seq_len * d) {
                    x_mid[i] = x_in[i] + attn_proj[i];
                }

                let x_norm2 = rmsnorm_fwd(&x_mid, &ap.norm2_w, seq_len, d);
                let ffn_ab_raw = linear_fwd(&x_norm2, &ap.w12, seq_len, d, 2 * ffn);
                let (ffn_ab, ffn_h) = swiglu_bias_fwd(&ffn_ab_raw, &ap.b12_dc, seq_len, ffn);
                let ffn_out = linear_fwd(&ffn_h, &ap.w3, seq_len, ffn, d);

                let mut x_next = vec![0.0f32; seq_len * d];
                for i in 0..(seq_len * d) {
                    x_next[i] = x_mid[i] + ffn_out[i];
                }
                x = x_next;

                layer_caches.push(LayerCache::Attention {
                    x_in,
                    x_norm1,
                    x_proj_in,
                    q_rope,
                    k_rope,
                    v_raw,
                    attn_out,
                    probs,
                    x_mid,
                    x_norm2,
                    ffn_ab,
                    ffn_h,
                });
            }
        }
    }

    let x_final_in = x;
    let x_final_norm = rmsnorm_fwd(&x_final_in, &model.final_norm_w, seq_len, d);
    let logits = linear_fwd(&x_final_norm, &model.lm_head, seq_len, d, cfg.vocab_size);

    ForwardCache {
        tokens: tokens.to_vec(),
        layer_caches,
        x_final_in,
        x_final_norm,
        logits,
        last_rec_states,
    }
}

/// Computes masked cross-entropy loss (only at supervised positions `(pos, target_tok)`)
/// and runs full analytical backpropagation through all layers.
fn loss_and_backward_sequence(
    model: &HybridModel,
    tokens: &[usize],
    supervised: &[(usize, usize)],
    grads: &mut HybridGrads,
    grad_weight: f32,
) -> f64 {
    let cache = forward_sequence(model, tokens, OnlineCodec::Fp32Oracle);
    let cfg = &model.cfg;
    let seq_len = tokens.len();
    let d = cfg.dim;
    let h = cfg.n_heads;
    let hd = cfg.head_dim;
    let ffn = cfg.ffn_hidden;
    let v = cfg.vocab_size;

    let mut dlogits = vec![0.0f32; seq_len * v];
    let inv_sup = if supervised.is_empty() {
        0.0f32
    } else {
        grad_weight / (supervised.len() as f32)
    };
    let mut loss_sum = 0.0f64;

    for &(pos, tgt) in supervised {
        let row = &cache.logits[pos * v..(pos + 1) * v];
        let mut mx = f32::NEG_INFINITY;
        for &val in row {
            if val > mx {
                mx = val;
            }
        }
        let mut sm = 0.0f64;
        for &val in row {
            sm += ((val - mx) as f64).exp();
        }
        let log_z = (mx as f64) + sm.ln();
        loss_sum += log_z - (row[tgt] as f64);

        let drow = &mut dlogits[pos * v..(pos + 1) * v];
        for tok in 0..v {
            let p = (((row[tok] - mx) as f64).exp() / sm) as f32;
            drow[tok] += (p - if tok == tgt { 1.0 } else { 0.0 }) * inv_sup;
        }
    }
    let mean_loss = if supervised.is_empty() {
        0.0
    } else {
        loss_sum / (supervised.len() as f64)
    };

    let dx_final_norm = linear_bwd(
        &dlogits,
        &cache.x_final_norm,
        &model.lm_head,
        &mut grads.lm_head,
        seq_len,
        d,
        v,
    );
    let mut dx = rmsnorm_bwd(
        &cache.x_final_in,
        &model.final_norm_w,
        &dx_final_norm,
        &mut grads.final_norm_w,
        seq_len,
        d,
    );

    for l_idx in (0..model.layers.len()).rev() {
        match (&model.layers[l_idx], &mut grads.layers[l_idx], &cache.layer_caches[l_idx]) {
            (
                LayerParams::Recurrent(rp),
                LayerParams::Recurrent(gp),
                LayerCache::Recurrent {
                    x_in,
                    x_norm1: _,
                    x_proj_in,
                    q_raw,
                    k_raw,
                    v_raw,
                    q_hat,
                    q_inv_r,
                    k_hat,
                    k_inv_r,
                    v_tilde,
                    g_sig,
                    alpha,
                    beta,
                    s_prev_hist,
                    rec_out,
                    x_mid,
                    x_norm2,
                    ffn_ab,
                    ffn_h,
                    chunk_reset_w,
                    splice_lag1,
                },
            ) => {
                // FFN sub-block backward
                let dffn_h = linear_bwd(&dx, ffn_h, &rp.w3, &mut gp.w3, seq_len, ffn, d);
                let dffn_ab = swiglu_bwd(ffn_ab, &dffn_h, seq_len, ffn);
                let dx_norm2 = linear_bwd(&dffn_ab, x_norm2, &rp.w12, &mut gp.w12, seq_len, d, 2 * ffn);
                let dx_from_ffn = rmsnorm_bwd(x_mid, &rp.norm2_w, &dx_norm2, &mut gp.norm2_w, seq_len, d);

                let mut dx_mid = vec![0.0f32; seq_len * d];
                for i in 0..(seq_len * d) {
                    dx_mid[i] = dx[i] + dx_from_ffn[i];
                }

                // Recurrent sub-block backward
                let drec_out = linear_bwd(&dx_mid, rec_out, &rp.w_out, &mut gp.w_out, seq_len, d, d);
                let (dq_hat, dk_hat, dv_tilde, dg_sig, dalpha, dbeta) = delta_recurrence_bwd(
                    q_hat,
                    k_hat,
                    v_tilde,
                    g_sig,
                    alpha,
                    beta,
                    s_prev_hist,
                    &drec_out,
                    seq_len,
                    h,
                    hd,
                    *chunk_reset_w,
                );

                let dq_tilde = l2_norm_heads_bwd(q_hat, q_inv_r, &dq_hat, seq_len, h, hd);
                let dk_tilde = l2_norm_heads_bwd(k_hat, k_inv_r, &dk_hat, seq_len, h, hd);

                let (dq_raw, dk_raw, dv_raw) = match cfg.shift_mode {
                    ShiftMode::NoShift => (dq_tilde, dk_tilde, dv_tilde),
                    ShiftMode::ShortConv2QSplit => (
                        shortconv2_qsplit_bwd(
                            q_raw,
                            &rp.q_sc2_w,
                            &dq_tilde,
                            &mut gp.q_sc2_w,
                            seq_len,
                            d,
                            *chunk_reset_w,
                            *splice_lag1,
                        ),
                        dk_tilde,
                        dv_tilde,
                    ),
                    ShiftMode::Conv4All => (
                        conv4_bwd(q_raw, &rp.q_conv4_w, &dq_tilde, &mut gp.q_conv4_w, seq_len, d),
                        conv4_bwd(k_raw, &rp.k_conv4_w, &dk_tilde, &mut gp.k_conv4_w, seq_len, d),
                        conv4_bwd(v_raw, &rp.v_conv4_w, &dv_tilde, &mut gp.v_conv4_w, seq_len, d),
                    ),
                };

                let mut dab_raw = vec![0.0f32; seq_len * 2 * h];
                for t in 0..seq_len {
                    for hi in 0..h {
                        let a_val = alpha[t * h + hi];
                        let b_val = beta[t * h + hi];
                        let da_raw = dalpha[t * h + hi] * a_val * (1.0 - a_val);
                        let db_raw = dbeta[t * h + hi] * b_val * (1.0 - b_val);
                        dab_raw[t * 2 * h + hi] = da_raw;
                        dab_raw[t * 2 * h + h + hi] = db_raw;
                        gp.b_alpha[hi] += da_raw;
                        gp.b_beta[hi] += db_raw;
                    }
                }
                let dx_proj_ab = linear_bwd(&dab_raw, x_proj_in, &rp.w_ab, &mut gp.w_ab, seq_len, d, 2 * h);

                let mut dqkvg = vec![0.0f32; seq_len * 4 * d];
                for t in 0..seq_len {
                    let b4 = t * 4 * d;
                    let bd = t * d;
                    dqkvg[b4..b4 + d].copy_from_slice(&dq_raw[bd..bd + d]);
                    dqkvg[b4 + d..b4 + 2 * d].copy_from_slice(&dk_raw[bd..bd + d]);
                    dqkvg[b4 + 2 * d..b4 + 3 * d].copy_from_slice(&dv_raw[bd..bd + d]);
                    for c in 0..d {
                        let gs = g_sig[bd + c];
                        dqkvg[b4 + 3 * d + c] = dg_sig[bd + c] * gs * (1.0 - gs);
                    }
                }
                let mut dx_proj = linear_bwd(&dqkvg, x_proj_in, &rp.w_qkvg, &mut gp.w_qkvg, seq_len, d, 4 * d);
                for i in 0..(seq_len * d) {
                    dx_proj[i] += dx_proj_ab[i];
                }

                let dx_norm1 = if cfg.use_mu_h_center {
                    causal_mu_h_center_bwd(&dx_proj, seq_len, d, *chunk_reset_w)
                } else {
                    dx_proj
                };
                let dx_from_rec = rmsnorm_bwd(x_in, &rp.norm1_w, &dx_norm1, &mut gp.norm1_w, seq_len, d);

                dx = vec![0.0f32; seq_len * d];
                for i in 0..(seq_len * d) {
                    dx[i] = dx_mid[i] + dx_from_rec[i];
                }
            }
            (
                LayerParams::Attention(ap),
                LayerParams::Attention(gp),
                LayerCache::Attention {
                    x_in,
                    x_norm1: _,
                    x_proj_in,
                    q_rope,
                    k_rope,
                    v_raw,
                    attn_out,
                    probs,
                    x_mid,
                    x_norm2,
                    ffn_ab,
                    ffn_h,
                },
            ) => {
                let dffn_h = linear_bwd(&dx, ffn_h, &ap.w3, &mut gp.w3, seq_len, ffn, d);
                let dffn_ab = swiglu_bwd(ffn_ab, &dffn_h, seq_len, ffn);
                let dx_norm2 = linear_bwd(&dffn_ab, x_norm2, &ap.w12, &mut gp.w12, seq_len, d, 2 * ffn);
                let dx_from_ffn = rmsnorm_bwd(x_mid, &ap.norm2_w, &dx_norm2, &mut gp.norm2_w, seq_len, d);

                let mut dx_mid = vec![0.0f32; seq_len * d];
                for i in 0..(seq_len * d) {
                    dx_mid[i] = dx[i] + dx_from_ffn[i];
                }

                let win = match cfg.horizon {
                    HorizonSchedule::StatelessSwaAll { w } => w,
                    _ => cfg.swa_window,
                };
                let dattn_out = linear_bwd(&dx_mid, attn_out, &ap.w_out, &mut gp.w_out, seq_len, d, d);
                let (mut dq_rope, mut dk_rope, dv_raw) = swa_bwd(
                    q_rope,
                    k_rope,
                    v_raw,
                    attn_out,
                    probs,
                    &dattn_out,
                    &mut gp.rel_pos_bias,
                    seq_len,
                    h,
                    hd,
                    win,
                );
                rope_seq_inplace(&mut dq_rope, seq_len, h, hd, cfg.rope_base, true);
                rope_seq_inplace(&mut dk_rope, seq_len, h, hd, cfg.rope_base, true);

                let mut dqkv = vec![0.0f32; seq_len * 3 * d];
                for t in 0..seq_len {
                    let b3 = t * 3 * d;
                    let bd = t * d;
                    dqkv[b3..b3 + d].copy_from_slice(&dq_rope[bd..bd + d]);
                    dqkv[b3 + d..b3 + 2 * d].copy_from_slice(&dk_rope[bd..bd + d]);
                    dqkv[b3 + 2 * d..b3 + 3 * d].copy_from_slice(&dv_raw[bd..bd + d]);
                }
                let dx_norm1 = linear_bwd(&dqkv, x_proj_in, &ap.w_qkv, &mut gp.w_qkv, seq_len, d, 3 * d);
                let dx_from_attn = rmsnorm_bwd(x_in, &ap.norm1_w, &dx_norm1, &mut gp.norm1_w, seq_len, d);

                dx = vec![0.0f32; seq_len * d];
                for i in 0..(seq_len * d) {
                    dx[i] = dx_mid[i] + dx_from_attn[i];
                }
            }
            _ => unreachable!(),
        }
    }

    for (t, &tok) in cache.tokens.iter().enumerate() {
        for c in 0..d {
            grads.tok_emb[tok * d + c] += dx[t * d + c];
        }
    }

    mean_loss
}

struct AdamWState {
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    step: usize,
}

impl AdamWState {
    fn new(model: &mut HybridModel) -> Self {
        let pvecs = model.param_vecs_mut();
        let m = pvecs.iter().map(|(_, p)| vec![0.0f32; p.len()]).collect();
        let v = pvecs.iter().map(|(_, p)| vec![0.0f32; p.len()]).collect();
        Self { m, v, step: 0 }
    }

    fn step_update(&mut self, model: &mut HybridModel, grads: &HybridGrads, lr: f32, wd: f32, max_grad_norm: f32) {
        self.step += 1;
        let shift_mode = model.cfg.shift_mode;
        let gvecs = grads.grad_vecs(shift_mode);
        let mut norm_sq = 0.0f64;
        for (_, g) in &gvecs {
            for &val in *g {
                norm_sq += (val as f64) * (val as f64);
            }
        }
        let gnorm = norm_sq.sqrt() as f32;
        let gscale = if gnorm > max_grad_norm && gnorm > 0.0 {
            max_grad_norm / gnorm
        } else {
            1.0
        };

        let beta1 = 0.9f32;
        let beta2 = 0.99f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powi(self.step as i32);
        let bc2 = 1.0 - beta2.powi(self.step as i32);

        let mut pvecs = model.param_vecs_mut();
        for (idx, ((pname, p), (_, g))) in pvecs.iter_mut().zip(gvecs.iter()).enumerate() {
            let mi = &mut self.m[idx];
            let vi = &mut self.v[idx];
            let use_wd = if pname.contains("norm") || pname.contains("b_") || pname.contains("bias") || pname.contains("sc2") || pname.contains("conv4") {
                0.0
            } else {
                wd
            };
            for k in 0..p.len() {
                let gk = g[k] * gscale;
                mi[k] = beta1 * mi[k] + (1.0 - beta1) * gk;
                vi[k] = beta2 * vi[k] + (1.0 - beta2) * gk * gk;
                let m_hat = mi[k] / bc1;
                let v_hat = vi[k] / bc2;
                p[k] -= lr * (m_hat / (v_hat.sqrt() + eps) + use_wd * p[k]);
            }
        }
    }
}

// =============================================================================
// 5. Mandatory Verification Suite (`verify`)
// =============================================================================

pub fn run_verify() {
    println!("================================================================================");
    println!("  Idea 3 Verification Suite: Hybrid Labor Division (arXiv:2612.01267)");
    println!("  Backend: {} | VRAM: {:.1} MiB", backend::backend_name(), backend::vram_used_mb());
    println!("================================================================================");

    // Ensure strict IEEE-754 FP32 mode when verifying backend ops
    backend::set_tf32(false);

    // -------------------------------------------------------------------------
    // Check 1: Register-Folded Single-Pass Stacked [q_hat; beta k_hat] (Eq. 16)
    //          vs Standard Two-Pass Delta Update (< 1e-6)
    // -------------------------------------------------------------------------
    let mut rng = Rng::new(20261212);
    let seq_len = 64usize;
    let n_heads = 8usize;
    let head_dim = 32usize;
    let dim = n_heads * head_dim;

    let q_raw_buf: Buf = rng.normal_buf(seq_len * dim, 1.0);
    let k_raw_buf: Buf = rng.normal_buf(seq_len * dim, 1.0);
    let v_buf: Buf = rng.normal_buf(seq_len * dim, 0.8);
    let g_raw_buf: Buf = rng.normal_buf(seq_len * dim, 1.0);

    let (q_hat, _) = l2_norm_heads_fwd(&q_raw_buf.to_vec(), seq_len, n_heads, head_dim);
    let (k_hat, _) = l2_norm_heads_fwd(&k_raw_buf.to_vec(), seq_len, n_heads, head_dim);
    let v_vec = v_buf.to_vec();
    let g_vec: Vec<f32> = g_raw_buf.to_vec().into_iter().map(sigmoid_scalar).collect();
    let alpha_vec: Vec<f32> = (0..seq_len * n_heads)
        .map(|_| 0.88 + 0.11 * rng.uniform_f32())
        .collect();
    let beta_vec: Vec<f32> = (0..seq_len * n_heads)
        .map(|_| 0.15 + 0.75 * rng.uniform_f32())
        .collect();

    let (out_two, state_two) = delta_recurrence_two_pass_ref(
        &q_hat,
        &k_hat,
        &v_vec,
        &g_vec,
        &alpha_vec,
        &beta_vec,
        seq_len,
        n_heads,
        head_dim,
        None,
    );
    let (out_one, _, state_one) = delta_recurrence_single_pass_fwd(
        &q_hat,
        &k_hat,
        &v_vec,
        &g_vec,
        &alpha_vec,
        &beta_vec,
        seq_len,
        n_heads,
        head_dim,
        None,
        OnlineCodec::Fp32Oracle,
    );

    let max_out_diff = out_two
        .iter()
        .zip(&out_one)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_state_diff = state_two
        .iter()
        .zip(&state_one)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let eq16_max_diff = max_out_diff.max(max_state_diff);

    println!(
        "[Verify 1/4] Eq. 16 Single-Pass [q_hat; beta*k_hat] vs Two-Pass Delta: max_out_diff = {:.3e}, max_state_diff = {:.3e} (< 1e-6)",
        max_out_diff, max_state_diff
    );
    assert!(
        eq16_max_diff < 1e-6,
        "Eq. 16 single-pass equivalence failed: {:.3e} >= 1e-6",
        eq16_max_diff
    );

    // -------------------------------------------------------------------------
    // Check 2: Theorems 1 & 2 — Bilateral Ruiz Normalized Rounding Bound
    //          <= 1/(2 Q_max) (Q_max = 127) & Closed-Loop Error Contraction
    // -------------------------------------------------------------------------
    let theoretical_int8_bound = 1.0f32 / (2.0 * 127.0); // 0.003937008
    let theoretical_int4_bound = 1.0f32 / (2.0 * 7.0);   // 0.071428575
    let theoretical_int2_bound = 1.0f32 / 3.0;           // 0.33333334

    let mut max_ruiz_norm_err = 0.0f32;
    let d_mat = 64usize;
    for trial in 0..16 {
        let mut skewed = vec![0.0f32; d_mat * d_mat];
        let noise = rng.normal_buf(d_mat * d_mat, 1.0).to_vec();
        for i in 0..d_mat {
            // kappa ~ 10^4 bilateral row/col power-law skew + DC cross sink
            let r_scale = 10.0f32.powf(2.0 - 4.0 * (i as f32) / ((d_mat - 1) as f32));
            for j in 0..d_mat {
                let c_scale = 10.0f32.powf(2.0 - 4.0 * (j as f32) / ((d_mat - 1) as f32));
                let dc_cross = if i < 2 || j < 2 { 25.0 * ((trial + 1) as f32) } else { 0.0 };
                skewed[i * d_mat + j] = r_scale * c_scale * noise[i * d_mat + j]
                    + dc_cross * (r_scale * c_scale).sqrt();
            }
        }
        let pkt = BilateralRuizPacket::encode(&skewed, d_mat, d_mat, 4);
        let n_err = pkt.max_normalized_rounding_error(&skewed);
        if n_err > max_ruiz_norm_err {
            max_ruiz_norm_err = n_err;
        }
    }
    let kv_test = rng.normal_buf(16 * 32, 2.5).to_vec();
    let (_, max_kv4_err) = quantize_causal_centered_ruiz_kv_block(&kv_test, 16, 32, 4);
    let (_, max_kv2_err) = quantize_causal_centered_ruiz_kv_block(&kv_test, 16, 32, 2);

    println!(
        "[Verify 2a/4] Theorem 1 Bilateral Ruiz Rounding Bound: INT8 max_norm_err = {:.6} <= 1/254 ({:.6}) | KV-4bit = {:.6} <= 1/14 ({:.6}) | KV-2bit = {:.6} <= 1/3 ({:.6})",
        max_ruiz_norm_err, theoretical_int8_bound, max_kv4_err, theoretical_int4_bound, max_kv2_err, theoretical_int2_bound
    );
    assert!(
        max_ruiz_norm_err <= theoretical_int8_bound + 1e-6,
        "Theorem 1 INT8 bound violated: {} > {}",
        max_ruiz_norm_err,
        theoretical_int8_bound
    );
    assert!(max_kv4_err <= theoretical_int4_bound + 1e-6);
    assert!(max_kv2_err <= theoretical_int2_bound + 1e-6);

    // Theorem 2: Closed-loop recurrent error propagation over T = 512 steps (32 chunks of W = 16)
    let t_roll = 512usize;
    let w_chunk = 16usize;
    let d_thm = 16usize;
    let alpha_max = 0.94f32;
    let mut s_exact = vec![0.0f32; d_thm * d_thm];
    let mut s_quant = vec![0.0f32; d_thm * d_thm];
    let mut max_inject_e2 = 0.0f32;
    let mut max_rollout_err2 = 0.0f32;
    let mut max_step_ratio = 0.0f32;
    let mut early_err2 = 0.0f32;
    let mut late_err2 = 0.0f32;

    for t in 0..t_roll {
        if t > 0 && t % w_chunk == 0 {
            let s_before = s_quant.clone();
            s_quant = quantize_bilateral_ruiz_int8(&s_quant, d_thm, d_thm);
            let inj_diff: Vec<f32> = s_quant.iter().zip(&s_before).map(|(a, b)| a - b).collect();
            let e2 = spectral_norm_2(&inj_diff, d_thm, d_thm);
            if e2 > max_inject_e2 {
                max_inject_e2 = e2;
            }
        }

        let prev_diff: Vec<f32> = s_quant.iter().zip(&s_exact).map(|(a, b)| a - b).collect();
        let prev_err2 = spectral_norm_2(&prev_diff, d_thm, d_thm);

        let k_raw = rng.normal_buf(d_thm, 1.0).to_vec();
        let mut kn = 0.0f32;
        for &x in &k_raw {
            kn += x * x;
        }
        let inv_kn = 1.0 / (kn + 1e-12).sqrt();
        let kh: Vec<f32> = k_raw.into_iter().map(|x| x * inv_kn).collect();
        let vt: Vec<f32> = (0..d_thm)
            .map(|i| {
                let skew = if i == 0 { 20.0 } else { 0.2 };
                skew * (rng.uniform_f32() - 0.5)
            })
            .collect();
        let a_t = 0.90 + (alpha_max - 0.90) * rng.uniform_f32();
        let b_t = 0.25 + 0.65 * rng.uniform_f32();

        let step_delta = |s: &mut [f32]| {
            for i in 0..d_thm {
                let row = &mut s[i * d_thm..(i + 1) * d_thm];
                let mut r_i = 0.0f32;
                for j in 0..d_thm {
                    row[j] *= a_t;
                    r_i += row[j] * kh[j];
                }
                let d_i = b_t * (vt[i] - r_i);
                for j in 0..d_thm {
                    row[j] += d_i * kh[j];
                }
            }
        };
        step_delta(&mut s_exact);
        step_delta(&mut s_quant);

        let cur_diff: Vec<f32> = s_quant.iter().zip(&s_exact).map(|(a, b)| a - b).collect();
        let cur_err2 = spectral_norm_2(&cur_diff, d_thm, d_thm);
        if prev_err2 > 1e-6 {
            let ratio = cur_err2 / (a_t * prev_err2);
            if ratio > max_step_ratio {
                max_step_ratio = ratio;
            }
        }
        if cur_err2 > max_rollout_err2 {
            max_rollout_err2 = cur_err2;
        }
        if (t + 1) == 8 * w_chunk {
            early_err2 = cur_err2;
        }
        if (t + 1) == 32 * w_chunk {
            late_err2 = cur_err2;
        }
    }
    let thm2_envelope = max_inject_e2 / (1.0 - alpha_max.powi(w_chunk as i32));
    println!(
        "[Verify 2b/4] Theorem 2 Closed-Loop Propagation (T=512, W=16): step_contraction_ratio = {:.6} <= 1.0 | max_err_2 = {:.5} <= bound {:.5} (chunk8={:.5}, chunk32={:.5})",
        max_step_ratio, max_rollout_err2, thm2_envelope, early_err2, late_err2
    );
    assert!(
        max_step_ratio <= 1.0001,
        "Theorem 2 per-step contraction violated: {} > 1.0",
        max_step_ratio
    );
    assert!(
        max_rollout_err2 <= thm2_envelope + 1e-5,
        "Theorem 2 asymptotic envelope violated: {} > {}",
        max_rollout_err2,
        thm2_envelope
    );

    // -------------------------------------------------------------------------
    // Check 3: Strict Future-Perturbation Causality Check (< 1e-6)
    //          Tests ShortConv-2 + Q-Split, causal mu_h centering, Pyramidal Funnel,
    //          Bilateral Ruiz INT8 chunk-boundary state + Centered Ruiz 4-bit KV!
    // -------------------------------------------------------------------------
    let causal_cfg = HybridConfig {
        vocab_size: 32,
        dim: 32,
        n_heads: 4,
        head_dim: 8,
        ffn_hidden: 48,
        n_stages: 2,
        swa_window: 16,
        rope_base: 10000.0,
        shift_mode: ShiftMode::ShortConv2QSplit,
        use_mu_h_center: true,
        horizon: HorizonSchedule::PyramidalFunnel { w: 16 },
        rms_dc_skew: 0.4,
    };
    let causal_model = HybridModel::new(causal_cfg.clone(), &mut rng);
    let t_causal = 48usize;
    let base_tokens: Vec<usize> = (0..t_causal)
        .map(|_| (rng.next_u64() as usize) % causal_cfg.vocab_size)
        .collect();

    let mut max_prefix_diff = 0.0f32;
    for &t_cut in &[7usize, 15, 16, 31, 32, 39] {
        let mut pert_tokens = base_tokens.clone();
        for tok in pert_tokens.iter_mut().skip(t_cut + 1) {
            *tok = (*tok + 13) % causal_cfg.vocab_size;
        }
        let c_base = forward_sequence(
            &causal_model,
            &base_tokens,
            OnlineCodec::BilateralRuizInt8 {
                w: 16,
                kv_bits: Some(4),
                col_skew: 40.0,
            },
        );
        let c_pert = forward_sequence(
            &causal_model,
            &pert_tokens,
            OnlineCodec::BilateralRuizInt8 {
                w: 16,
                kv_bits: Some(4),
                col_skew: 40.0,
            },
        );
        let prefix_elems = (t_cut + 1) * causal_cfg.vocab_size;
        for idx in 0..prefix_elems {
            let diff = (c_base.logits[idx] - c_pert.logits[idx]).abs();
            if diff > max_prefix_diff {
                max_prefix_diff = diff;
            }
        }
    }
    println!(
        "[Verify 3/4] Strict Future-Perturbation Causality (SC-2+Q-Split + mu_h + Pyramidal Funnel + Ruiz Codec): max_prefix_diff = {:.3e} (< 1e-6)",
        max_prefix_diff
    );
    assert!(
        max_prefix_diff < 1e-6,
        "Causality violated: max_prefix_diff = {:.3e}",
        max_prefix_diff
    );

    // -------------------------------------------------------------------------
    // Check 4: Analytical vs Central Finite-Difference Gradient Check (< 2e-2)
    //          Exercises ALL trainable tensors on Pyramidal Funnel + SC-2+Q-Split + mu_h
    //          AND Conv4-All taps!
    // -------------------------------------------------------------------------
    let mut global_max_rel_err = 0.0f32;
    let mut global_max_abs_err = 0.0f32;

    for &mode in &[ShiftMode::ShortConv2QSplit, ShiftMode::Conv4All] {
        let grad_cfg = HybridConfig {
            vocab_size: 16,
            dim: 16,
            n_heads: 4,
            head_dim: 4,
            ffn_hidden: 24,
            n_stages: 1, // 4 layers: [Rec(0 persistent), Rec(1 reset@8), Rec(2 reset@8), SWA(3 W=8)]
            swa_window: 8,
            rope_base: 10000.0,
            shift_mode: mode,
            use_mu_h_center: true,
            horizon: HorizonSchedule::PyramidalFunnel { w: 8 },
            rms_dc_skew: 0.35,
        };
        let mut gmodel = HybridModel::new(grad_cfg.clone(), &mut rng);
        for lp in &mut gmodel.layers {
            if let LayerParams::Recurrent(rp) = lp {
                rp.b_alpha.fill(1.5);
                rp.b_beta.fill(0.2);
            }
        }
        let gseq = 20usize; // Crosses TWO W=8 chunk boundaries (t=8, t=16)!
        let gtokens: Vec<usize> = (0..gseq)
            .map(|_| (rng.next_u64() as usize) % grad_cfg.vocab_size)
            .collect();
        let gsup: Vec<(usize, usize)> = vec![
            (5, 3),
            (8, 7),
            (12, 11),
            (16, 2),
            (19, 14),
        ];

        let mut grads = HybridGrads::zeros_like(&gmodel);
        let _ = loss_and_backward_sequence(&gmodel, &gtokens, &gsup, &mut grads, 1.0);
        let eps_fd = 2.5e-3f32;

        let eval_loss_only = |m: &HybridModel| -> f64 {
            let c = forward_sequence(m, &gtokens, OnlineCodec::Fp32Oracle);
            let v = m.cfg.vocab_size;
            let mut lsum = 0.0f64;
            for &(pos, tgt) in &gsup {
                let row = &c.logits[pos * v..(pos + 1) * v];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sm = 0.0f64;
                for &val in row {
                    sm += ((val - mx) as f64).exp();
                }
                lsum += (mx as f64) + sm.ln() - (row[tgt] as f64);
            }
            lsum / (gsup.len() as f64)
        };

        let analytical_snapshot: Vec<(&'static str, Vec<f32>)> = grads
            .grad_vecs(mode)
            .into_iter()
            .map(|(n, v)| (n, v.clone()))
            .collect();

        let num_groups = analytical_snapshot.len();
        for g_idx in 0..num_groups {
            let (gname, g_ana) = &analytical_snapshot[g_idx];
            let plen = g_ana.len();
            // Check up to 24 evenly strided coordinates per tensor (covers every bias/tap tensor exhaustively!)
            let stride = (plen / 24).max(1);
            let mut idx = 0usize;
            while idx < plen {
                let eval_at = |m: &mut HybridModel, val: f32| -> f64 {
                    {
                        let mut pvecs = m.param_vecs_mut();
                        pvecs[g_idx].1[idx] = val;
                    }
                    eval_loss_only(m)
                };
                let orig_val = {
                    let pvecs = gmodel.param_vecs_mut();
                    pvecs[g_idx].1[idx]
                };
                let lp1 = eval_at(&mut gmodel, orig_val + eps_fd);
                let lm1 = eval_at(&mut gmodel, orig_val - eps_fd);
                {
                    let mut pvecs = gmodel.param_vecs_mut();
                    pvecs[g_idx].1[idx] = orig_val;
                }

                let g_fd = ((lp1 - lm1) / (2.0 * (eps_fd as f64))) as f32;
                let ga = g_ana[idx];
                let abs_err = (ga - g_fd).abs();
                let denom = ga.abs().max(g_fd.abs()).max(1e-2);
                let rel_err = abs_err / denom;

                if abs_err > global_max_abs_err {
                    global_max_abs_err = abs_err;
                }
                if rel_err > global_max_rel_err {
                    global_max_rel_err = rel_err;
                }
                assert!(
                    rel_err < 2e-2,
                    "Gradient mismatch on {:?} {}[{}]: ana={:.6e} fd={:.6e} rel_err={:.4e}",
                    mode,
                    gname,
                    idx,
                    ga,
                    g_fd,
                    rel_err
                );
                idx += stride;
            }
        }
    }

    println!(
        "[Verify 4/4] Analytical vs Finite-Diff Gradients (SC-2+Q-Split, Conv4-All, mu_h, Pyramidal Funnel): max_rel_err = {:.4e} (< 2e-2), max_abs_err = {:.4e}",
        global_max_rel_err, global_max_abs_err
    );
    println!("  ALL 4 VERIFICATION SUITES PASSED!");
}

// =============================================================================
// 6. Empirical Benchmarks (`bench`) -> `galois/experiments/idea3_hybrid_labor.json`
// =============================================================================

/// Synthetic Vocabulary Layout (V = 36):
///   0..8   : Value tokens `v0..v7` (`v0, v1` also used for Distant-Twin binary contrast `y1, y2`)
///   8..10  : Distant Section Declarations `[Header A]` (8), `[Header B]` (9)
///   10..14 : Twin Phrase stems `p0..p3`
///   14..18 : Crowded Entity prefixes `ent_a, ent_b, ent_c, ent_d`
///   18..20 : Shared property suffixes `.x` (18), `.z` (19)
///   20     : Local rule tag `[Case A]`
///   21     : Local rule tag `[Case B]`
///   22     : Query marker `[Query]`
///   23..36 : Background filler tokens
#[derive(Clone)]
struct SyntheticSample {
    tokens: Vec<usize>,
    train_sup: Vec<(usize, usize)>,
    crowded_pos: usize,
    crowded_tgt: usize,
    twin_pos: usize,
    twin_tgt: usize,
    #[allow(dead_code)]
    twin_lag: usize,
}

fn generate_labor_sample(rng: &mut Rng, seq_len: usize, force_distant_twin: Option<bool>) -> SyntheticSample {
    // Seq len = 64 (4 chunks of W_chunk=16); L=8 layers (2 stages of 3:1) with W_swa=7
    // -> Stateless SWA exact mathematical horizon wall L*(W_swa-1) = 8*6 = 48!
    // Disjoint V = 24 vocabulary:
    //   0..4   : Distant-Twin 4-way target tokens (Header A: p0->0, p1->1; Header B: p0->2, p1->3)
    //            -> Without seeing the distant Header, knowing local p0/p1 narrows to 2 choices = 50.0% Wall!
    //   4..8   : Crowded-Pair 4-way value tokens `u0..u3` (4..7)
    //   8, 9   : Section Headers `[Header A]` (8), `[Header B]` (9)
    //   10, 11 : Twin Phrase stems `p0` (10), `p1` (11)
    //   12..15 : Crowded Entity prefixes `ent_a` (12), `ent_b` (13), `ent_c` (14)
    //   15, 16 : Shared property suffixes `.x` (15), `.z` (16)
    //   17     : Binding arrow `->` (17)
    //   18..24 : Background filler tokens (23 = neutral probe pad)
    let mut tokens: Vec<usize> = (0..seq_len)
        .map(|_| 18 + ((rng.next_u64() as usize) % 5))
        .collect();

    let is_distant = match force_distant_twin {
        Some(flag) => flag,
        None => (rng.next_u64() % 10) < 6, // 60% beyond-horizon, 40% within-horizon during training
    };

    // Additively separable header-conditioned phrase semantics:
    // Header A (8): p0->0, p1->1 | Header B (9): p0->2, p1->3
    let twin_rule = |hdr: usize, phr: usize| -> usize {
        2 * (hdr - 8) + (phr - 10)
    };

    let swap_hdr = (rng.next_u64() & 1) == 1;
    let (h_first, h_active) = if swap_hdr { (9usize, 8usize) } else { (8usize, 9usize) };
    let p_demo = 10 + ((rng.next_u64() as usize) & 1);
    let p_query = 10 + ((rng.next_u64() as usize) & 1);

    let mut train_sup = Vec::with_capacity(8);
    let twin_pos = seq_len - 2; // t = 62 when seq_len = 64

    if !is_distant {
        // Within-Horizon Twin sections: double-stale `h_first` overwritten by `h_active` at t = 55 (lag 7 <= 48!)
        tokens[50] = h_first;
        tokens[52] = h_first;
        tokens[55] = h_active;
        tokens[57] = p_demo;
        tokens[58] = 17; // `->`
        tokens[59] = twin_rule(h_active, p_demo);
    } else {
        // Beyond-Horizon Distant-Twin sections in Chunk 0 (`t = 1..10`):
        // Double-stale `h_first` (t=1, 3) overwritten via Delta Rule by single `h_active` (t=6, lag 56 > 48 = L*(W-1)!)
        tokens[1] = h_first;
        tokens[3] = h_first;
        tokens[4] = 12 + ((rng.next_u64() as usize) % 3);
        tokens[5] = 15 + ((rng.next_u64() as usize) & 1);
        tokens[6] = h_active;
        tokens[8] = p_demo;
        tokens[9] = 17; // `->`
        tokens[10] = twin_rule(h_active, p_demo);

        // Non-leaking intermediate section-conditioned phrase probes (strictly disjoint from crowded pairs!)
        for &q_off in &[12usize, 38usize] {
            if q_off + 10 < seq_len {
                let pq = 10 + ((rng.next_u64() as usize) & 1);
                tokens[q_off] = pq;
                tokens[q_off + 1] = 17; // `->`
                tokens[q_off + 2] = 23; // neutral pad
                train_sup.push((q_off + 1, twin_rule(h_active, pq)));
            }
        }
    }

    // Write 3 Crowded Shared-Predecessor Pairs (`a .x u0`, `b .x u1`, `c .x u2`)
    // placed at t = 16..26 (straddling W_chunk=16 boundary at t=16!)
    let shared_prop = 15 + ((rng.next_u64() as usize) & 1); // `.x` or `.z`
    let mut ent_order = [0usize, 1, 2];
    for i in (1..3).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        ent_order.swap(i, j);
    }
    let mut ent_vals = [0usize; 3];
    for e in 0..3 {
        ent_vals[e] = 4 + ((rng.next_u64() as usize) % 4);
    }
    let pair_offsets = [16usize, 20, 24];
    for (slot, &off) in pair_offsets.iter().enumerate() {
        let eid = ent_order[slot];
        tokens[off] = 12 + eid;
        tokens[off + 1] = shared_prop;
        tokens[off + 2] = ent_vals[eid];
    }

    let q_ent = (rng.next_u64() as usize) % 3;
    let aux_e1 = (q_ent + 1) % 3;
    let aux_e2 = (q_ent + 2) % 3;

    // Non-leaking short-lag crowded-pair probe (preceded at lag-3, lag-2 by distractor entities!)
    tokens[30] = 12 + aux_e2;
    tokens[31] = 12 + q_ent;
    tokens[32] = 12 + aux_e1;
    tokens[33] = shared_prop;
    tokens[34] = 23;
    train_sup.push((33, ent_vals[aux_e1]));

    // Eval Query 1 (Crowded Shared-Predecessor Disambiguation) at t = 44..47 (< 50 so zero overlap with Within-Horizon!):
    // Lag from pairs (16..26) to 47 is 21..31 > 2*(W_swa-1) = 12, requiring recurrent state transport!
    let c_off = 44usize;
    tokens[c_off] = 12 + aux_e1;
    tokens[c_off + 1] = 12 + aux_e2;
    tokens[c_off + 2] = 12 + q_ent;
    tokens[c_off + 3] = shared_prop;
    let crowded_pos = c_off + 3;
    let crowded_tgt = ent_vals[q_ent];
    tokens[crowded_pos + 1] = 23;
    train_sup.push((crowded_pos, crowded_tgt));

    // Final Distant-Twin Query (`p_query -> ?` under active distant section `h_active`):
    tokens[twin_pos - 1] = p_query;
    tokens[twin_pos] = 17; // `->`
    let twin_tgt = twin_rule(h_active, p_query);
    tokens[twin_pos + 1] = 23;
    train_sup.push((twin_pos, twin_tgt));

    let hdr_origin = if !is_distant { 55usize } else { 6usize };
    SyntheticSample {
        tokens,
        train_sup,
        crowded_pos,
        crowded_tgt,
        twin_pos,
        twin_tgt,
        twin_lag: twin_pos - hdr_origin,
    }
}

#[derive(Clone, Debug)]
struct ExpAResult {
    name: &'static str,
    params: usize,
    within_horizon_twin_acc: f32,
    distant_twin_acc: f32,
    crowded_pair_acc: f32,
    overall_distant_acc: f32,
    val_loss: f32,
    state_dc_rank1_pct: f32,
    train_ms: u128,
}

fn evaluate_model_exp_a(
    model: &HybridModel,
    eval_distant: &[SyntheticSample],
    eval_within: &[SyntheticSample],
) -> (f32, f32, f32, f32, f32) {
    let v = model.cfg.vocab_size;

    let eval_set = |samples: &[SyntheticSample]| -> (f32, f32, f32, f32) {
        let mut twin_ok = 0usize;
        let mut crowd_ok = 0usize;
        let mut loss_acc = 0.0f64;
        let mut rank1_ratio_acc = 0.0f32;
        let mut rank1_cnt = 0usize;

        for (s_idx, s) in samples.iter().enumerate() {
            let fc = forward_sequence(model, &s.tokens, OnlineCodec::Fp32Oracle);
            for &(pos, tgt, is_twin) in &[
                (s.crowded_pos, s.crowded_tgt, false),
                (s.twin_pos, s.twin_tgt, true),
            ] {
                let row = &fc.logits[pos * v..(pos + 1) * v];
                let mut best_tok = 0usize;
                let mut mx = f32::NEG_INFINITY;
                for (ti, &val) in row.iter().enumerate() {
                    if val > mx {
                        mx = val;
                        best_tok = ti;
                    }
                }
                if best_tok == tgt {
                    if is_twin {
                        twin_ok += 1;
                    } else {
                        crowd_ok += 1;
                    }
                }
                let mut sm = 0.0f64;
                for &val in row {
                    sm += ((val - mx) as f64).exp();
                }
                loss_acc += (mx as f64) + sm.ln() - (row[tgt] as f64);
            }

            if s_idx < 8 && !fc.last_rec_states.is_empty() {
                let hd = model.cfg.head_dim;
                let st = &fc.last_rec_states[0][0..hd * hd];
                let (svals, _) = svd_jacobi_rank_r(st, hd, hd, None);
                let mut e_tot = 0.0f32;
                for &sv in &svals {
                    e_tot += sv * sv;
                }
                if e_tot > 1e-12 {
                    rank1_ratio_acc += (svals[0] * svals[0]) / e_tot;
                    rank1_cnt += 1;
                }
            }
        }
        let n = samples.len() as f32;
        let r1 = if rank1_cnt > 0 {
            100.0 * rank1_ratio_acc / (rank1_cnt as f32)
        } else {
            0.0
        };
        (
            100.0 * (twin_ok as f32) / n,
            100.0 * (crowd_ok as f32) / n,
            (loss_acc / ((2 * samples.len()) as f64)) as f32,
            r1,
        )
    };

    let (distant_twin_acc, crowded_acc, val_loss, dc_r1) = eval_set(eval_distant);
    let (within_twin_acc, _, _, _) = eval_set(eval_within);
    (within_twin_acc, distant_twin_acc, crowded_acc, val_loss, dc_r1)
}

#[derive(Clone, Debug)]
struct ExpBResult {
    codec_name: &'static str,
    bits_per_state_elem: f32,
    weak_tail_err_pct: f32,
    full_frob_err_pct: f32,
    rollout_w16_top1_pct: f32,
    rollout_w16_kl_nats: f32,
    rollout_w32_top1_pct: f32,
    rollout_w32_kl_nats: f32,
}

fn softmax_probs(logits: &[f32]) -> Vec<f64> {
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f64> = logits.iter().map(|&x| ((x - mx) as f64).exp()).collect();
    let sm: f64 = exps.iter().sum();
    for e in &mut exps {
        *e /= sm;
    }
    exps
}

pub fn run_bench() {
    let t_bench_start = Instant::now();
    println!("================================================================================");
    println!("  Idea 3 Empirical Benchmark Suite (arXiv:2612.01267)");
    println!("================================================================================");

    // Optional real byte-shard inspection via `TokenShard` (zero-dependency integration check)
    let shard_path = "/home/nixos/.hyph/data/train.bin";
    let shard_note = match TokenShard::open_u8(shard_path) {
        Ok(mut shard) if shard.num_tokens >= 257 => {
            let (xs, _) = shard.read_window(0, 256).unwrap_or_default();
            let mean_b: f32 = xs.iter().map(|&b| b as f32).sum::<f32>() / (xs.len().max(1) as f32);
            format!(
                "verified TokenShard::open_u8 ({} tokens, sample_256_mean_byte={:.1})",
                shard.num_tokens, mean_b
            )
        }
        _ => "synthetic self-contained generator (TokenShard API linked)".to_string(),
    };
    println!("  Data harness: {}", shard_note);

    // -------------------------------------------------------------------------
    // Experiment A: Stateless SWA Horizon Wall vs Stateful 3:1 Hybrid Labor Division
    // -------------------------------------------------------------------------
    let seq_len = 64usize; // 4 chunks of W_chunk=16; L=8 layers (2 stages) with W_swa=7 -> Stateless SWA horizon wall L*(W-1) = 48 < 55 lag!
    let swa_w = 7usize;
    let chunk_w = 16usize;
    let train_steps = 430usize;
    let batch_size = 8usize;
    let base_lr = 5.0e-3f32;

    // Pre-generate deterministic training batches & validation splits so every architecture
    // sees the EXACT same data stream in identical order!
    let mut data_rng = Rng::new(777_2026);
    let total_train_samples = train_steps * batch_size;
    let train_data: Vec<SyntheticSample> = (0..total_train_samples)
        .map(|_| generate_labor_sample(&mut data_rng, seq_len, None))
        .collect();
    let val_distant: Vec<SyntheticSample> = (0..96)
        .map(|i| {
            let mut s = generate_labor_sample(&mut data_rng, seq_len, Some(true));
            // Stratify validation active header 50/50 across Header A vs Header B so random guessing is exact 50.0%
            let want_b = (i & 1) == 1;
            let cur_b = s.tokens[6] == 9;
            if want_b != cur_b {
                let h_act = if want_b { 9usize } else { 8usize };
                let h_fst = if want_b { 8usize } else { 9usize };
                let p_d = s.tokens[8];
                let p_q = s.tokens[s.twin_pos - 1];
                s.tokens[1] = h_fst;
                s.tokens[3] = h_fst;
                s.tokens[6] = h_act;
                s.tokens[10] = 2 * (h_act - 8) + (p_d - 10);
                s.twin_tgt = 2 * (h_act - 8) + (p_q - 10);
            }
            s
        })
        .collect();
    let val_within: Vec<SyntheticSample> = (0..64)
        .map(|_| generate_labor_sample(&mut data_rng, seq_len, Some(false)))
        .collect();

    let mk_cfg = |shift_mode: ShiftMode, use_mu_h_center: bool, horizon: HorizonSchedule| HybridConfig {
        vocab_size: 24,
        dim: 24,
        n_heads: 4,
        head_dim: 6,
        ffn_hidden: 24,
        n_stages: 2, // 2 stages x 4 layers = 8 layers: 2 x [Rec(0), Rec(1), Rec(2), SWA(3, W=7)]
        swa_window: swa_w,
        rope_base: 16.0,
        shift_mode,
        use_mu_h_center,
        horizon,
        rms_dc_skew: 1.15,
    };

    let variants: Vec<(&'static str, HybridConfig)> = vec![
        (
            "Stateless SWA Hybrid (L=8, W=7, Wall=48)",
            mk_cfg(ShiftMode::NoShift, false, HorizonSchedule::StatelessSwaAll { w: swa_w }),
        ),
        (
            "3:1 Hybrid (Uniform Chunk-Reset W=16)",
            mk_cfg(
                ShiftMode::ShortConv2QSplit,
                true,
                HorizonSchedule::UniformChunkReset { w: chunk_w, splice_lag1: true },
            ),
        ),
        (
            "3:1 Hybrid (No-Shift lag-0, Uncentered)",
            mk_cfg(ShiftMode::NoShift, false, HorizonSchedule::FullPersistent),
        ),
        (
            "3:1 Hybrid (Conv4-All, Uncentered)",
            mk_cfg(ShiftMode::Conv4All, false, HorizonSchedule::FullPersistent),
        ),
        (
            "3:1 Hybrid (SC-2 + Q-Split + mu_h Center)",
            mk_cfg(ShiftMode::ShortConv2QSplit, true, HorizonSchedule::FullPersistent),
        ),
        (
            "Pyramidal Funnel (W=16) + SC-2 + Q-Split",
            mk_cfg(
                ShiftMode::ShortConv2QSplit,
                true,
                HorizonSchedule::PyramidalFunnel { w: chunk_w },
            ),
        ),
        (
            "Inverted Anti-Funnel (pos=2) + SC-2 + Q-Split",
            mk_cfg(
                ShiftMode::ShortConv2QSplit,
                true,
                HorizonSchedule::InvertedAntiFunnel { w: chunk_w },
            ),
        ),
    ];

    println!("\n--- Experiment A: Stateless SWA Horizon Wall (L*(W-1)=48) vs Stateful 3:1 Hybrids (T=64, Funnel W=16) ---");
    println!(
        "{:<45} | {:>7} | {:>10} | {:>11} | {:>11} | {:>8} | {:>7}",
        "Architecture", "Params", "In-Horiz%", "Dist-Twin%", "CrowdPair%", "DC-R1%", "Time"
    );
    println!("{}", "-".repeat(115));

    let mut exp_a_results = Vec::new();
    let mut trained_reference_hybrid: Option<HybridModel> = None;

    for (v_name, cfg) in variants {
        let t0 = Instant::now();
        let mut init_rng = Rng::new(424242);
        let mut model = HybridModel::new(cfg.clone(), &mut init_rng);
        let mut opt = AdamWState::new(&mut model);
        let mut batch_grads = HybridGrads::zeros_like(&model);

        for step in 0..train_steps {
            let progress = (step as f32) / (train_steps as f32);
            let lr = if step < 20 {
                base_lr * ((step + 1) as f32 / 20.0)
            } else {
                let cos_p = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
                base_lr * (0.12 + 0.88 * cos_p)
            };

            let slice = &train_data[step * batch_size..(step + 1) * batch_size];
            let inv_b = 1.0 / (batch_size as f32);

            // Deterministic 4-worker data-parallel batch gradient computation using std::thread::scope
            let chunk_grads: Vec<HybridGrads> = std::thread::scope(|s| {
                let model_ref = &model;
                let handles: Vec<_> = slice
                    .chunks(2)
                    .map(|sub_slice| {
                        s.spawn(move || {
                            let mut g_local = HybridGrads::zeros_like(model_ref);
                            for sample in sub_slice {
                                let _ = loss_and_backward_sequence(
                                    model_ref,
                                    &sample.tokens,
                                    &sample.train_sup,
                                    &mut g_local,
                                    inv_b,
                                );
                            }
                            g_local
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            batch_grads.zero_fill();
            for g_local in &chunk_grads {
                batch_grads.add_from(g_local);
            }
            opt.step_update(&mut model, &batch_grads, lr, 0.01, 1.5);
        }

        let elapsed_ms = t0.elapsed().as_millis();
        let (within_acc, distant_acc, crowded_acc, val_loss, dc_r1) =
            evaluate_model_exp_a(&model, &val_distant, &val_within);
        let overall_distant = 0.5 * (distant_acc + crowded_acc);
        let n_params = model.num_trainable_params();

        println!(
            "{:<45} | {:>7} | {:>9.1}% | {:>10.1}% | {:>10.1}% | {:>7.1}% | {:>5}ms",
            v_name, n_params, within_acc, distant_acc, crowded_acc, dc_r1, elapsed_ms
        );

        if v_name == "3:1 Hybrid (SC-2 + Q-Split + mu_h Center)" {
            trained_reference_hybrid = Some(model);
        }

        exp_a_results.push(ExpAResult {
            name: v_name,
            params: n_params,
            within_horizon_twin_acc: within_acc,
            distant_twin_acc: distant_acc,
            crowded_pair_acc: crowded_acc,
            overall_distant_acc: overall_distant,
            val_loss,
            state_dc_rank1_pct: dc_r1,
            train_ms: elapsed_ms,
        });
    }

    // -------------------------------------------------------------------------
    // Experiment B: Bilateral Ruiz INT8 / Centered Ruiz 4-bit & 2-bit KV Shootout
    // -------------------------------------------------------------------------
    println!("\n--- Experiment B: Bilateral Ruiz INT8 & Centered Ruiz KV Compression Shootout ---");
    let mut skew_rng = Rng::new(2612_01267);
    let d_state = 64usize;
    let n_state_trials = 24usize;
    let iso_svd_rank = 16usize; // FP16 U_r, V_r: 2 * 64 * 16 * 2B = 4096B == 64*64*1B INT8!

    // Part B1: Direct skewed recurrent state reconstruction (`DC cross + weak entity tail`, kappa ~ 3e3..1e4)
    let mut skewed_states = Vec::with_capacity(n_state_trials);
    for trial in 0..n_state_trials {
        let mut s_mat = vec![0.0f32; d_state * d_state];
        // Accumulate 64 outer-product associative bindings across power-law skewed channels + DC cross
        let r_scales: Vec<f32> = (0..d_state)
            .map(|i| {
                if i < 4 {
                    32.0 - 4.0 * (i as f32) // Hot DC/sink value channels
                } else {
                    10.0f32.powf(0.3 - 2.1 * ((i - 4) as f32) / ((d_state - 5) as f32))
                }
            })
            .collect();
        let c_scales: Vec<f32> = (0..d_state)
            .map(|j| {
                if j < 4 {
                    30.0 - 3.5 * (j as f32) // Hot DC/sink key channels
                } else {
                    10.0f32.powf(0.3 - 2.1 * ((j - 4) as f32) / ((d_state - 5) as f32))
                }
            })
            .collect();

        // Full-rank weak entity associative bindings across all 64 dimensions + strong DC cross
        let raw_g = skew_rng.normal_buf(d_state * d_state, 1.0).to_vec();
        for i in 0..d_state {
            for j in 0..d_state {
                let dc_cross = if i < 4 && j < 4 {
                    1.5 * r_scales[i] * c_scales[j]
                } else if i < 4 || j < 4 {
                    0.55 * r_scales[i] * c_scales[j] * (0.6 + 0.4 * ((trial + i + j) as f32).sin())
                } else {
                    0.0
                };
                s_mat[i * d_state + j] = dc_cross + r_scales[i] * raw_g[i * d_state + j] * c_scales[j];
            }
        }
        skewed_states.push(s_mat);
    }

    let eval_state_errors = |codec_kind: u8| -> (f32, f32) {
        let mut weak_rel_sum = 0.0f64;
        let mut full_rel_sum = 0.0f64;
        for s_mat in &skewed_states {
            let recon = match codec_kind {
                0 => s_mat.clone(),
                1 => quantize_naive_row_int8(s_mat, d_state, d_state),
                2 => svd_jacobi_rank_r(s_mat, d_state, d_state, Some(iso_svd_rank)).1,
                _ => quantize_bilateral_ruiz_int8(s_mat, d_state, d_state),
            };
            let mut full_err2 = 0.0f64;
            let mut full_ref2 = 0.0f64;
            let mut weak_err2 = 0.0f64;
            let mut weak_ref2 = 0.0f64;
            for i in 0..d_state {
                for j in 0..d_state {
                    let orig = s_mat[i * d_state + j] as f64;
                    let diff = orig - (recon[i * d_state + j] as f64);
                    full_err2 += diff * diff;
                    full_ref2 += orig * orig;
                    // Weak entity tail: bottom-right 50% x 50% weak channels (i >= 32, j >= 32)
                    if i >= d_state / 2 && j >= d_state / 2 {
                        weak_err2 += diff * diff;
                        weak_ref2 += orig * orig;
                    }
                }
            }
            full_rel_sum += 100.0 * (full_err2.sqrt() / full_ref2.max(1e-30).sqrt());
            weak_rel_sum += 100.0 * (weak_err2.sqrt() / weak_ref2.max(1e-30).sqrt());
        }
        let n = skewed_states.len() as f64;
        ((weak_rel_sum / n) as f32, (full_rel_sum / n) as f32)
    };

    // Part B2: Closed-Loop Hybrid Rollout Top-1 Agreement & KL Drift (W=16 and W=32)
    // Apply channel dynamic-range similarity scaling T_h = diag(s_h) on the trained 3:1 hybrid's
    // recurrent heads (exact FP32 equivalence under oracle: (D_v S D_k)(D_k^{-1} q) = D_v S q,
    // while exposing realistic kappa = 10^3..10^4 channel skew to online state codecs!).
    let mut rollout_model = trained_reference_hybrid.expect("reference hybrid trained");
    let hd = rollout_model.cfg.head_dim;
    let nh = rollout_model.cfg.n_heads;
    let dim = rollout_model.cfg.dim;
    // Skew factors across head_dim channels spanning [1.0, 120.0] -> bilateral skew kappa ~ 1.44e4!
    let k_skew: Vec<f32> = (0..hd)
        .map(|c| {
            if c == 0 {
                120.0
            } else {
                10.0f32.powf(1.0 - 2.0 * (c as f32) / ((hd - 1) as f32))
            }
        })
        .collect();
    let v_skew: Vec<f32> = (0..hd)
        .map(|c| {
            if c == 0 {
                110.0
            } else {
                10.0f32.powf(1.0 - 2.0 * (c as f32) / ((hd - 1) as f32))
            }
        })
        .collect();

    // Fold v_skew into V projection rows and v_skew^{-1} into W_out columns so FP32 Oracle logits
    // are 100% invariant, while physical recurrent state S_t carries realistic 2D dynamic range skew!
    let _ = k_skew;
    for lp in &mut rollout_model.layers {
        if let LayerParams::Recurrent(rp) = lp {
            for h_idx in 0..nh {
                for c in 0..hd {
                    let ch = h_idx * hd + c;
                    let vs = v_skew[c];
                    // V row in w_qkvg is at offset 2*dim + ch
                    let v_row = &mut rp.w_qkvg[(2 * dim + ch) * dim..(2 * dim + ch + 1) * dim];
                    for w in v_row {
                        *w *= vs;
                    }
                    // Corresponding input column in w_out [dim, dim]
                    for out_r in 0..dim {
                        rp.w_out[out_r * dim + ch] /= vs;
                    }
                }
            }
        }
    }

    // Rollout evaluation sequences of length T_roll = 96 (crossing 5 W=16 boundaries and 2 W=32 boundaries!)
    let t_roll_eval = 112usize;
    let rollout_samples: Vec<SyntheticSample> = (0..40)
        .map(|_| generate_labor_sample(&mut skew_rng, t_roll_eval, Some(true)))
        .collect();
    let v_sz = rollout_model.cfg.vocab_size;

    // Precompute FP32 Oracle rollout distributions across all query & sequence positions
    let oracle_rollouts: Vec<Vec<f32>> = rollout_samples
        .iter()
        .map(|s| forward_sequence(&rollout_model, &s.tokens, OnlineCodec::Fp32Oracle).logits)
        .collect();

    let eval_rollout = |codec: OnlineCodec| -> (f32, f32) {
        let mut top1_match = 0usize;
        let mut total_eval_pos = 0usize;
        let mut kl_sum = 0.0f64;

        for (s_idx, s) in rollout_samples.iter().enumerate() {
            let cand_logits = forward_sequence(&rollout_model, &s.tokens, codec).logits;
            let ref_logits = &oracle_rollouts[s_idx];
            // Evaluate across post-compression rollout positions (t >= 32, including distant & crowded queries!)
            for pos in (32..t_roll_eval).step_by(4).chain([s.crowded_pos, s.twin_pos]) {
                let r_row = &ref_logits[pos * v_sz..(pos + 1) * v_sz];
                let c_row = &cand_logits[pos * v_sz..(pos + 1) * v_sz];

                let mut r_top = 0usize;
                let mut r_max = f32::NEG_INFINITY;
                let mut c_top = 0usize;
                let mut c_max = f32::NEG_INFINITY;
                for tok in 0..v_sz {
                    if r_row[tok] > r_max {
                        r_max = r_row[tok];
                        r_top = tok;
                    }
                    if c_row[tok] > c_max {
                        c_max = c_row[tok];
                        c_top = tok;
                    }
                }
                if r_top == c_top {
                    top1_match += 1;
                }
                total_eval_pos += 1;

                let p = softmax_probs(r_row);
                let q = softmax_probs(c_row);
                for tok in 0..v_sz {
                    if p[tok] > 1e-15 {
                        kl_sum += p[tok] * (p[tok] / q[tok].max(1e-15)).ln();
                    }
                }
            }
        }
        (
            100.0 * (top1_match as f32) / (total_eval_pos as f32),
            (kl_sum / (total_eval_pos as f64)).max(0.0) as f32,
        )
    };

    let rollout_col_skew = 85.0f32; // Combined with v_skew ~ 110 -> bilateral state skew kappa ~ 9.35e3!
    let shootout_specs: Vec<(&'static str, f32, u8, OnlineCodec, OnlineCodec)> = vec![
        (
            "FP32 Oracle",
            32.0,
            0,
            OnlineCodec::Fp32Oracle,
            OnlineCodec::Fp32Oracle,
        ),
        (
            "Naive 1D Row-INT8",
            8.25,
            1,
            OnlineCodec::NaiveRowInt8 { w: 16, col_skew: rollout_col_skew },
            OnlineCodec::NaiveRowInt8 { w: 32, col_skew: rollout_col_skew },
        ),
        (
            "Low-Rank SVD (Iso-Byte Rank-r)",
            8.00,
            2,
            OnlineCodec::LowRankSvd { w: 16, rank: (hd / 4).max(1), col_skew: rollout_col_skew },
            OnlineCodec::LowRankSvd { w: 32, rank: (hd / 4).max(1), col_skew: rollout_col_skew },
        ),
        (
            "Bilateral Ruiz INT8 (State Only)",
            8.51,
            3,
            OnlineCodec::BilateralRuizInt8 { w: 16, kv_bits: None, col_skew: rollout_col_skew },
            OnlineCodec::BilateralRuizInt8 { w: 32, kv_bits: None, col_skew: rollout_col_skew },
        ),
        (
            "Bilateral Ruiz INT8 + Centered Ruiz 4-bit KV",
            8.51,
            3,
            OnlineCodec::BilateralRuizInt8 { w: 16, kv_bits: Some(4), col_skew: rollout_col_skew },
            OnlineCodec::BilateralRuizInt8 { w: 32, kv_bits: Some(4), col_skew: rollout_col_skew },
        ),
        (
            "Bilateral Ruiz INT8 + Centered Ruiz 2-bit KV",
            8.51,
            3,
            OnlineCodec::BilateralRuizInt8 { w: 16, kv_bits: Some(2), col_skew: rollout_col_skew },
            OnlineCodec::BilateralRuizInt8 { w: 32, kv_bits: Some(2), col_skew: rollout_col_skew },
        ),
    ];

    println!(
        "{:<45} | {:>9} | {:>9} | {:>11} | {:>10} | {:>11} | {:>10}",
        "Codec", "WeakTail%", "FullFrob%", "W16 Top-1%", "W16 KL", "W32 Top-1%", "W32 KL"
    );
    println!("{}", "-".repeat(123));

    let mut exp_b_results = Vec::new();
    for (cname, bpe, skind, c_w16, c_w32) in shootout_specs {
        let (weak_err, full_err) = eval_state_errors(skind);
        let (w16_top1, w16_kl) = eval_rollout(c_w16);
        let (w32_top1, w32_kl) = eval_rollout(c_w32);

        println!(
            "{:<45} | {:>8.2}% | {:>8.2}% | {:>10.2}% | {:>10.6} | {:>10.2}% | {:>10.6}",
            cname, weak_err, full_err, w16_top1, w16_kl, w32_top1, w32_kl
        );

        exp_b_results.push(ExpBResult {
            codec_name: cname,
            bits_per_state_elem: bpe,
            weak_tail_err_pct: weak_err,
            full_frob_err_pct: full_err,
            rollout_w16_top1_pct: w16_top1,
            rollout_w16_kl_nats: w16_kl,
            rollout_w32_top1_pct: w32_top1,
            rollout_w32_kl_nats: w32_kl,
        });
    }

    let total_bench_sec = t_bench_start.elapsed().as_secs_f32();
    println!("\n  Total Benchmark Runtime: {:.2}s", total_bench_sec);

    // -------------------------------------------------------------------------
    // Export JSON to `galois/experiments/idea3_hybrid_labor.json`
    // -------------------------------------------------------------------------
    let out_path = if Path::new("experiments").is_dir() || Path::new("Cargo.toml").is_file() {
        "experiments/idea3_hybrid_labor.json"
    } else {
        "galois/experiments/idea3_hybrid_labor.json"
    };
    if let Some(parent) = Path::new(out_path).parent() {
        let _ = fs::create_dir_all(parent);
    }

    let mut json = String::with_capacity(8192);
    json.push_str("{\n");
    json.push_str("  \"experiment\": \"idea3_hybrid_labor\",\n");
    json.push_str("  \"paper\": \"Cheng et al. (2026-12), How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models? (arXiv:2612.01267)\",\n");
    json.push_str("  \"date\": \"2026-12-12\",\n");
    json.push_str(&format!("  \"backend\": \"{}\",\n", backend::backend_name()));
    json.push_str(&format!("  \"total_bench_seconds\": {:.3},\n", total_bench_sec));
    json.push_str("  \"experiment_a_config\": {\n");
    json.push_str(&format!(
        "    \"seq_len\": {}, \"swa_window\": {}, \"funnel_chunk_w\": {}, \"layers\": 8, \"stateless_swa_horizon_wall\": {}, \"train_steps\": {}, \"batch_size\": {}\n",
        seq_len,
        swa_w,
        chunk_w,
        8 * (swa_w - 1),
        train_steps,
        batch_size
    ));
    json.push_str("  },\n");
    json.push_str("  \"experiment_a_results\": [\n");
    for (idx, r) in exp_a_results.iter().enumerate() {
        let comma = if idx + 1 < exp_a_results.len() { "," } else { "" };
        json.push_str(&format!(
            "    {{\"model\": \"{}\", \"params\": {}, \"within_horizon_twin_acc_pct\": {:.2}, \"distant_twin_acc_pct\": {:.2}, \"crowded_pair_acc_pct\": {:.2}, \"overall_distant_acc_pct\": {:.2}, \"val_loss\": {:.4}, \"state_dc_rank1_pct\": {:.2}, \"train_ms\": {}}}{}\n",
            r.name,
            r.params,
            r.within_horizon_twin_acc,
            r.distant_twin_acc,
            r.crowded_pair_acc,
            r.overall_distant_acc,
            r.val_loss,
            r.state_dc_rank1_pct,
            r.train_ms,
            comma
        ));
    }
    json.push_str("  ],\n");
    json.push_str("  \"experiment_b_results\": [\n");
    for (idx, r) in exp_b_results.iter().enumerate() {
        let comma = if idx + 1 < exp_b_results.len() { "," } else { "" };
        json.push_str(&format!(
            "    {{\"codec\": \"{}\", \"bits_per_state_elem\": {:.2}, \"weak_tail_err_pct\": {:.4}, \"full_frob_err_pct\": {:.4}, \"rollout_w16_top1_pct\": {:.2}, \"rollout_w16_kl_nats\": {:.6}, \"rollout_w32_top1_pct\": {:.2}, \"rollout_w32_kl_nats\": {:.6}}}{}\n",
            r.codec_name,
            r.bits_per_state_elem,
            r.weak_tail_err_pct,
            r.full_frob_err_pct,
            r.rollout_w16_top1_pct,
            r.rollout_w16_kl_nats,
            r.rollout_w32_top1_pct,
            r.rollout_w32_kl_nats,
            comma
        ));
    }
    json.push_str("  ]\n");
    json.push_str("}\n");

    fs::write(out_path, &json).expect("failed to write experiments/idea3_hybrid_labor.json");
    println!("  Saved benchmark report -> {}", out_path);
}

// =============================================================================
// 7. Public CLI Entry Point (`verify`, `bench`, `all`, `help`)
// =============================================================================

pub fn run_cli(args: &[String]) {
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("all");
    match cmd {
        "verify" => {
            run_verify();
        }
        "bench" => {
            run_bench();
        }
        "all" => {
            run_verify();
            println!();
            run_bench();
        }
        "help" | "--help" | "-h" => {
            println!("Usage: idea3_runner [verify | bench | all | help]");
            println!("  verify : Run Eq.16 single-pass equivalence, Theorems 1&2, causality, and finite-diff gradient checks");
            println!("  bench  : Run Experiment A (Horizon Wall & Hybrid Labor) and Experiment B (Bilateral Ruiz Shootout)");
            println!("  all    : Run verify + bench and write experiments/idea3_hybrid_labor.json (default)");
        }
        other => {
            eprintln!("Unknown subcommand '{}'. Expected: verify | bench | all | help", other);
            std::process::exit(1);
        }
    }
}
