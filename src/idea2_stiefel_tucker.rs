//! Idea 2: Stiefel-Projected Asymmetric 4D Tucker Memory & Dual-Delta Value Reorganization
//!
//! References:
//! - Barmase (2026-11), "Stiefel-Projected 4D Tucker Fast-Weight Memory: Zero-SVD Cubic-Kernel
//!   Linear Attention, Exact Subspace Unlearning, and O(1) Multi-Hop Retrieval" (arXiv:2611.36196)
//! - Qian et al. (2026-10), "Dual DeltaNet: Value-Side Memory Reorganization for Linear Attention"
//!   (arXiv:2610.38578)

use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::model::Rng;

// =============================================================================
// 1. Core Linear Algebra, Stiefel Manifold Retractions & Cholesky Solver
// =============================================================================

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn randn_f64(rng: &mut Rng) -> f64 {
    let u1 = (rng.uniform_f32() as f64).max(1e-7);
    let u2 = rng.uniform_f32() as f64;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn randn_vec_f64(rng: &mut Rng, n: usize, scale: f64) -> Vec<f64> {
    (0..n).map(|_| randn_f64(rng) * scale).collect()
}

fn normalize_f32(v: &[f32], eps: f32) -> Vec<f32> {
    let sq: f32 = v.iter().map(|&x| x * x).sum();
    let inv = 1.0 / (sq + eps).sqrt();
    v.iter().map(|&x| x * inv).collect()
}

fn normalize_f64(v: &[f64], eps: f64) -> (Vec<f64>, f64) {
    let sq: f64 = v.iter().map(|&x| x * x).sum();
    let r = (sq + eps).sqrt();
    let inv = 1.0 / r;
    (v.iter().map(|&x| x * inv).collect(), r)
}

/// Exact reverse-mode Jacobian of y = z / sqrt(||z||^2 + eps).
fn normalize_bwd_f64(y: &[f64], r: f64, dy: &[f64]) -> Vec<f64> {
    let dot: f64 = y.iter().zip(dy.iter()).map(|(&yi, &dyi)| yi * dyi).sum();
    let inv_r = 1.0 / r;
    y.iter()
        .zip(dy.iter())
        .map(|(&yi, &dyi)| (dyi - yi * dot) * inv_r)
        .collect()
}

/// Modified Gram-Schmidt with re-orthogonalization onto St(r, d): W [d, r] -> U [d, r], U^T U = I_r.
pub fn stiefel_retract_qr(w: &[f64], d: usize, r: usize) -> Vec<f64> {
    assert!(r <= d && w.len() == d * r);
    let mut u = w.to_vec();
    for col in 0..r {
        // Two passes of Gram-Schmidt guarantee machine-precision orthogonality
        for _pass in 0..2 {
            for prev in 0..col {
                let mut dot = 0.0;
                for row in 0..d {
                    dot += u[row * r + prev] * u[row * r + col];
                }
                for row in 0..d {
                    u[row * r + col] -= dot * u[row * r + prev];
                }
            }
        }
        let mut norm_sq = 0.0;
        for row in 0..d {
            let val = u[row * r + col];
            norm_sq += val * val;
        }
        let inv = 1.0 / norm_sq.max(1e-30).sqrt();
        for row in 0..d {
            u[row * r + col] *= inv;
        }
    }
    u
}

pub fn stiefel_orthogonality_error(u: &[f64], d: usize, r: usize) -> f64 {
    let mut err_sq = 0.0;
    for i in 0..r {
        for j in 0..r {
            let mut dot = 0.0;
            for row in 0..d {
                dot += u[row * r + i] * u[row * r + j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            let diff = dot - target;
            err_sq += diff * diff;
        }
    }
    err_sq.sqrt()
}

/// Tape for exact reverse-mode differentiation through Coupled Newton-Schulz Stiefel retraction.
#[derive(Clone)]
pub struct StiefelNsTape {
    d: usize,
    r: usize,
    steps: usize,
    w: Vec<f64>,
    g: Vec<f64>,
    s: f64,
    ys: Vec<Vec<f64>>,
    zs: Vec<Vec<f64>>,
    ms: Vec<Vec<f64>>,
    h: Vec<f64>,
}

fn matmul_rr(a: &[f64], b: &[f64], r: usize) -> Vec<f64> {
    let mut c = vec![0.0; r * r];
    for i in 0..r {
        for k in 0..r {
            let aik = a[i * r + k];
            for j in 0..r {
                c[i * r + j] += aik * b[k * r + j];
            }
        }
    }
    c
}

fn matmul_rr_at_b(a: &[f64], b: &[f64], r: usize) -> Vec<f64> {
    let mut c = vec![0.0; r * r];
    for k in 0..r {
        for i in 0..r {
            let aki = a[k * r + i];
            for j in 0..r {
                c[i * r + j] += aki * b[k * r + j];
            }
        }
    }
    c
}

fn matmul_rr_a_bt(a: &[f64], b: &[f64], r: usize) -> Vec<f64> {
    let mut c = vec![0.0; r * r];
    for i in 0..r {
        for j in 0..r {
            let mut sum = 0.0;
            for k in 0..r {
                sum += a[i * r + k] * b[j * r + k];
            }
            c[i * r + j] = sum;
        }
    }
    c
}

/// Differentiable Symmetric Orthogonalization U = W (W^T W)^{-1/2} on St(r, d)
/// via Coupled Newton-Schulz iterations on the r x r Gram matrix.
pub fn stiefel_newton_schulz_fwd(w: &[f64], d: usize, r: usize, steps: usize) -> (Vec<f64>, StiefelNsTape) {
    assert!(r <= d && w.len() == d * r);
    // 1. G = W^T W + eps I_r
    let eps = 1e-8;
    let mut g = vec![0.0; r * r];
    for row in 0..d {
        let wr = &w[row * r..(row + 1) * r];
        for i in 0..r {
            let wi = wr[i];
            for j in 0..r {
                g[i * r + j] += wi * wr[j];
            }
        }
    }
    for i in 0..r {
        g[i * r + i] += eps;
    }

    // 2. Frobenius normalization s = sqrt(||G||_F^2 + 1e-18)
    let g_norm_sq: f64 = g.iter().map(|&v| v * v).sum();
    let s = (g_norm_sq + 1e-18).sqrt();
    let inv_s = 1.0 / s;

    let mut ys = Vec::with_capacity(steps + 1);
    let mut zs = Vec::with_capacity(steps + 1);
    let mut ms = Vec::with_capacity(steps);

    let y0: Vec<f64> = g.iter().map(|&v| v * inv_s).collect();
    let mut z0 = vec![0.0; r * r];
    for i in 0..r {
        z0[i * r + i] = 1.0;
    }
    ys.push(y0);
    zs.push(z0);

    // 3. Coupled Newton-Schulz: Y_{k+1} = 0.5 Y_k (3I - Z_k Y_k), Z_{k+1} = 0.5 (3I - Z_k Y_k) Z_k
    for k in 0..steps {
        let p = matmul_rr(&zs[k], &ys[k], r);
        let mut m = vec![0.0; r * r];
        for idx in 0..r * r {
            m[idx] = -p[idx];
        }
        for i in 0..r {
            m[i * r + i] += 3.0;
        }
        let mut y_next = matmul_rr(&ys[k], &m, r);
        let mut z_next = matmul_rr(&m, &zs[k], r);
        for idx in 0..r * r {
            y_next[idx] *= 0.5;
            z_next[idx] *= 0.5;
        }
        ms.push(m);
        ys.push(y_next);
        zs.push(z_next);
    }

    // 4. H = s^{-1/2} Z_K = G^{-1/2}, U = W H
    let inv_sqrt_s = 1.0 / s.sqrt();
    let zk = &zs[steps];
    let h: Vec<f64> = zk.iter().map(|&v| v * inv_sqrt_s).collect();

    let mut u = vec![0.0; d * r];
    for row in 0..d {
        for j in 0..r {
            let mut sum = 0.0;
            for k in 0..r {
                sum += w[row * r + k] * h[k * r + j];
            }
            u[row * r + j] = sum;
        }
    }

    let tape = StiefelNsTape {
        d,
        r,
        steps,
        w: w.to_vec(),
        g,
        s,
        ys,
        zs,
        ms,
        h,
    };
    (u, tape)
}

/// Exact analytical reverse-mode gradient through `stiefel_newton_schulz_fwd`.
pub fn stiefel_newton_schulz_bwd(tape: &StiefelNsTape, du: &[f64]) -> Vec<f64> {
    let (d, r, steps) = (tape.d, tape.r, tape.steps);
    // U = W H => dW_direct = dU H^T, dH = W^T dU
    let mut dw = vec![0.0; d * r];
    for row in 0..d {
        for k in 0..r {
            let mut sum = 0.0;
            for j in 0..r {
                sum += du[row * r + j] * tape.h[k * r + j];
            }
            dw[row * r + k] = sum;
        }
    }

    let mut dh = vec![0.0; r * r];
    for row in 0..d {
        for i in 0..r {
            let wi = tape.w[row * r + i];
            for j in 0..r {
                dh[i * r + j] += wi * du[row * r + j];
            }
        }
    }

    let inv_sqrt_s = 1.0 / tape.s.sqrt();
    let zk = &tape.zs[steps];
    let mut dzk: Vec<f64> = dh.iter().map(|&v| v * inv_sqrt_s).collect();
    let zk_dot_dh: f64 = zk.iter().zip(dh.iter()).map(|(&a, &b)| a * b).sum();
    let mut ds = -0.5 * inv_sqrt_s / tape.s * zk_dot_dh;
    let mut dyk = vec![0.0; r * r];

    for k in (0..steps).rev() {
        let m = &tape.ms[k];
        let y = &tape.ys[k];
        let z = &tape.zs[k];

        // Y_{k+1} = 0.5 Y_k M_k, Z_{k+1} = 0.5 M_k Z_k
        let mut dy_prev = matmul_rr_a_bt(&dyk, m, r);
        let mut dz_prev = matmul_rr_at_b(m, &dzk, r);
        for idx in 0..r * r {
            dy_prev[idx] *= 0.5;
            dz_prev[idx] *= 0.5;
        }

        let yt_dy = matmul_rr_at_b(y, &dyk, r);
        let dz_zt = matmul_rr_a_bt(&dzk, z, r);
        let mut dp = vec![0.0; r * r];
        for idx in 0..r * r {
            // dM = 0.5 (Y^T dY_next + dZ_next Z^T), M = 3I - P => dP = -dM
            dp[idx] = -0.5 * (yt_dy[idx] + dz_zt[idx]);
        }

        // P = Z Y => dZ += dP Y^T, dY += Z^T dP
        let dp_yt = matmul_rr_a_bt(&dp, y, r);
        let zt_dp = matmul_rr_at_b(z, &dp, r);
        for idx in 0..r * r {
            dz_prev[idx] += dp_yt[idx];
            dy_prev[idx] += zt_dp[idx];
        }
        dyk = dy_prev;
        dzk = dz_prev;
    }

    // Y_0 = G / s
    let inv_s = 1.0 / tape.s;
    let g_dot_dy0: f64 = tape.g.iter().zip(dyk.iter()).map(|(&a, &b)| a * b).sum();
    ds -= g_dot_dy0 * inv_s * inv_s;

    let mut dg = vec![0.0; r * r];
    for idx in 0..r * r {
        dg[idx] = dyk[idx] * inv_s + (ds * inv_s) * tape.g[idx];
    }

    // G = W^T W + eps I => dW += W (dG + dG^T)
    for row in 0..d {
        for j in 0..r {
            let mut sum = 0.0;
            for i in 0..r {
                sum += tape.w[row * r + i] * (dg[i * r + j] + dg[j * r + i]);
            }
            dw[row * r + j] += sum;
        }
    }
    dw
}

/// Cholesky solver for SPD system (G + ridge * I_n) * X = B where G is [n, n] and B is [n, nrhs].
pub fn cholesky_solve_spd(g: &[f64], b: &[f64], n: usize, nrhs: usize, ridge: f64) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = g[i * n + j];
            if i == j {
                sum += ridge;
            }
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + i] = sum.max(1e-15).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    // Forward substitution: L Y = B
    let mut y = vec![0.0; n * nrhs];
    for i in 0..n {
        let inv_lii = 1.0 / l[i * n + i];
        for col in 0..nrhs {
            let mut sum = b[i * nrhs + col];
            for k in 0..i {
                sum -= l[i * n + k] * y[k * nrhs + col];
            }
            y[i * nrhs + col] = sum * inv_lii;
        }
    }

    // Backward substitution: L^T X = Y
    let mut x = vec![0.0; n * nrhs];
    for i in (0..n).rev() {
        let inv_lii = 1.0 / l[i * n + i];
        for col in 0..nrhs {
            let mut sum = y[i * nrhs + col];
            for k in (i + 1)..n {
                sum -= l[k * n + i] * x[k * nrhs + col];
            }
            x[i * nrhs + col] = sum * inv_lii;
        }
    }
    x
}

/// Numerical rank via Gaussian elimination with complete/row pivoting on an n x n symmetric PSD Gram matrix.
pub fn numerical_gram_rank(gram: &[f64], n: usize, tol: f64) -> usize {
    let mut a = gram.to_vec();
    let mut rank = 0;
    for col in 0..n {
        // Pivot on largest remaining diagonal element (PSD property)
        let mut best = col;
        let mut best_val = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + r].abs();
            if v > best_val {
                best_val = v;
                best = r;
            }
        }
        if best_val <= tol {
            break;
        }
        if best != col {
            for j in 0..n {
                a.swap(col * n + j, best * n + j);
            }
            for i in 0..n {
                a.swap(i * n + col, i * n + best);
            }
        }
        let piv = a[col * n + col];
        rank += 1;
        for i in (col + 1)..n {
            let factor = a[i * n + col] / piv;
            if factor.abs() > 0.0 {
                for j in col..n {
                    a[i * n + j] -= factor * a[col * n + j];
                }
            }
        }
    }
    rank
}

// =============================================================================
// 2. Stiefel-Projected Asymmetric 4D Tucker Fast-Weight Memory (arXiv:2611.36196)
// =============================================================================

pub struct StiefelTucker4D {
    pub d: usize,
    pub r_v: usize,
    pub r_k: usize,
    pub shifted: bool,
    pub normalize_modes: bool,
    pub u1: Vec<f32>, // [d, r_v] on St(r_v, d)
    pub u2: Vec<f32>, // [d, r_k] on St(r_k, d)
    pub u3: Vec<f32>, // [d, r_k] on St(r_k, d)
    pub u4: Vec<f32>, // [d, r_k] on St(r_k, d)
    pub core: Vec<f32>, // [r_v, m_dim^3] where m_dim = r_k + 1 if shifted else r_k
}

impl StiefelTucker4D {
    /// Construct an Asymmetric (U2 != U3 != U4) or Symmetric (U2 = U3 = U4) Stiefel-Projected 4D Tucker Memory.
    /// When `mutually_orthogonal_keys` is true and `3 * r_k <= d`, [U2, U3, U4] is drawn from St(3 * r_k, d)
    /// so the three key frames span mutually orthogonal subspaces.
    pub fn new(
        d: usize,
        r_v: usize,
        r_k: usize,
        symmetric_keys: bool,
        shifted: bool,
        normalize_modes: bool,
        mutually_orthogonal_keys: bool,
        rng: &mut Rng,
    ) -> Self {
        let w1 = randn_vec_f64(rng, d * r_v, 1.0);
        let u1_f64 = stiefel_retract_qr(&w1, d, r_v);
        let u1: Vec<f32> = u1_f64.iter().map(|&x| x as f32).collect();

        let (u2, u3, u4) = if symmetric_keys {
            let wk = randn_vec_f64(rng, d * r_k, 1.0);
            let uk: Vec<f32> = stiefel_retract_qr(&wk, d, r_k).iter().map(|&x| x as f32).collect();
            (uk.clone(), uk.clone(), uk)
        } else if mutually_orthogonal_keys && 3 * r_k <= d {
            let w234 = randn_vec_f64(rng, d * (3 * r_k), 1.0);
            let u234 = stiefel_retract_qr(&w234, d, 3 * r_k);
            let mut u2 = vec![0.0f32; d * r_k];
            let mut u3 = vec![0.0f32; d * r_k];
            let mut u4 = vec![0.0f32; d * r_k];
            for row in 0..d {
                for c in 0..r_k {
                    u2[row * r_k + c] = u234[row * (3 * r_k) + c] as f32;
                    u3[row * r_k + c] = u234[row * (3 * r_k) + r_k + c] as f32;
                    u4[row * r_k + c] = u234[row * (3 * r_k) + 2 * r_k + c] as f32;
                }
            }
            (u2, u3, u4)
        } else {
            let w2 = randn_vec_f64(rng, d * r_k, 1.0);
            let w3 = randn_vec_f64(rng, d * r_k, 1.0);
            let w4 = randn_vec_f64(rng, d * r_k, 1.0);
            let (u2_64, _) = stiefel_newton_schulz_fwd(&w2, d, r_k, 8);
            let (u3_64, _) = stiefel_newton_schulz_fwd(&w3, d, r_k, 8);
            let (u4_64, _) = stiefel_newton_schulz_fwd(&w4, d, r_k, 8);
            (
                u2_64.iter().map(|&x| x as f32).collect(),
                u3_64.iter().map(|&x| x as f32).collect(),
                u4_64.iter().map(|&x| x as f32).collect(),
            )
        };

        let m_dim = if shifted { r_k + 1 } else { r_k };
        let f_dim = m_dim * m_dim * m_dim;
        Self {
            d,
            r_v,
            r_k,
            shifted,
            normalize_modes,
            u1,
            u2,
            u3,
            u4,
            core: vec![0.0f32; r_v * f_dim],
        }
    }

    #[inline]
    pub fn mode_dim(&self) -> usize {
        if self.shifted { self.r_k + 1 } else { self.r_k }
    }

    #[inline]
    pub fn feat_dim(&self) -> usize {
        let m = self.mode_dim();
        m * m * m
    }

    pub fn reset_core(&mut self) {
        self.core.fill(0.0);
    }

    /// Align U1 in St(r_v, d) to the top-r_v value subspace via 4 steps of orthogonal subspace iteration.
    pub fn align_value_frame(&mut self, values: &[f32], n: usize) {
        let (d, r_v) = (self.d, self.r_v);
        let mut cov = vec![0.0f64; d * d];
        for idx in 0..n {
            let vr = &values[idx * d..(idx + 1) * d];
            for i in 0..d {
                let vi = vr[i] as f64;
                for j in 0..d {
                    cov[i * d + j] += vi * (vr[j] as f64);
                }
            }
        }
        let mut u: Vec<f64> = self.u1.iter().map(|&x| x as f64).collect();
        for _ in 0..5 {
            let mut next_u = vec![0.0f64; d * r_v];
            for i in 0..d {
                for k in 0..d {
                    let cik = cov[i * d + k];
                    for c in 0..r_v {
                        next_u[i * r_v + c] += cik * u[k * r_v + c];
                    }
                }
            }
            u = stiefel_retract_qr(&next_u, d, r_v);
        }
        self.u1 = u.iter().map(|&x| x as f32).collect();
    }

    fn project_frame(&self, x: &[f32], u: &[f32], r: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; r];
        for row in 0..self.d {
            let xv = x[row];
            let ur = &u[row * r..(row + 1) * r];
            for c in 0..r {
                out[c] += xv * ur[c];
            }
        }
        out
    }

    /// Project a vector x in R^D onto mode frames (U2, U3, U4), optionally sphere-normalizing
    /// and appending sqrt(0.5) for the shifted degree-3 Taylor kernel.
    pub fn project_key_modes(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut m2 = self.project_frame(x, &self.u2, self.r_k);
        let mut m3 = self.project_frame(x, &self.u3, self.r_k);
        let mut m4 = self.project_frame(x, &self.u4, self.r_k);
        if self.normalize_modes {
            m2 = normalize_f32(&m2, 1e-12);
            m3 = normalize_f32(&m3, 1e-12);
            m4 = normalize_f32(&m4, 1e-12);
        }
        if self.shifted {
            let c = (0.5f32).sqrt();
            m2.push(c);
            m3.push(c);
            m4.push(c);
        }
        (m2, m3, m4)
    }

    pub fn cubic_feature(&self, x: &[f32]) -> Vec<f32> {
        let (m2, m3, m4) = self.project_key_modes(x);
        let md = self.mode_dim();
        let mut phi = Vec::with_capacity(md * md * md);
        for i in 0..md {
            for j in 0..md {
                let p23 = m2[i] * m3[j];
                for l in 0..md {
                    phi.push(p23 * m4[l]);
                }
            }
        }
        phi
    }

    /// O(1) 4D Core Readout in r_v space via sequential mode contractions C x_2 q_2 x_3 q_3 x_4 q_4.
    pub fn query_rv(&self, q: &[f32]) -> Vec<f32> {
        let (q2, q3, q4) = self.project_key_modes(q);
        let md = self.mode_dim();
        let md2 = md * md;
        let md3 = md2 * md;
        let mut y1 = vec![0.0f32; self.r_v];

        // Precompute outer product q3 (x) q4 in R^{md^2}
        let mut q34 = vec![0.0f32; md2];
        for j in 0..md {
            for l in 0..md {
                q34[j * md + l] = q3[j] * q4[l];
            }
        }

        for a in 0..self.r_v {
            let ca = &self.core[a * md3..(a + 1) * md3];
            let mut acc_a = 0.0f32;
            for i in 0..md {
                let cai = &ca[i * md2..(i + 1) * md2];
                let mut inner = 0.0f32;
                for jl in 0..md2 {
                    inner += cai[jl] * q34[jl];
                }
                acc_a += q2[i] * inner;
            }
            y1[a] = acc_a;
        }
        y1
    }

    /// Reconstruct full D-dimensional output U_1 y_1.
    pub fn reconstruct_d(&self, y1: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.d];
        for row in 0..self.d {
            let ur = &self.u1[row * self.r_v..(row + 1) * self.r_v];
            let mut sum = 0.0f32;
            for a in 0..self.r_v {
                sum += ur[a] * y1[a];
            }
            out[row] = sum;
        }
        out
    }

    pub fn query(&self, q: &[f32]) -> Vec<f32> {
        let y1 = self.query_rv(q);
        self.reconstruct_d(&y1)
    }

    /// O(1) Multi-Hop Compositional Retrieval: x_0 -> C -> U_1 -> x_1 -> ... -> x_{hops}.
    pub fn query_multihop(&self, q0: &[f32], hops: usize) -> Vec<f32> {
        let mut cur = q0.to_vec();
        for _ in 0..hops {
            cur = self.query(&cur);
        }
        cur
    }

    /// O(1) Recurrent 4D Core update & causal readout over a sequence of T tokens:
    /// C_t = decay_t * C_{t-1} + v_{1,t} (x) phi(k_{2,t}) (x) phi(k_{3,t}) (x) phi(k_{4,t}).
    pub fn recurrent_4d_forward(
        &mut self,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        decays: &[f32],
        seq_len: usize,
    ) -> Vec<f32> {
        assert!(self.shifted, "Theorem 1/2 shifted kernel requires shifted=true");
        self.reset_core();
        let f_dim = self.feat_dim();
        let mut outputs = vec![0.0f32; seq_len * self.d];

        for t in 0..seq_len {
            let gamma = decays[t];
            if (gamma - 1.0).abs() > 1e-8 {
                for v in self.core.iter_mut() {
                    *v *= gamma;
                }
            }
            let kt = &keys[t * self.d..(t + 1) * self.d];
            let vt = &values[t * self.d..(t + 1) * self.d];
            let qt = &queries[t * self.d..(t + 1) * self.d];

            let v1 = self.project_frame(vt, &self.u1, self.r_v);
            let phi_k = self.cubic_feature(kt);
            for a in 0..self.r_v {
                let va = v1[a];
                let ca = &mut self.core[a * f_dim..(a + 1) * f_dim];
                for f in 0..f_dim {
                    ca[f] += va * phi_k[f];
                }
            }

            let yt = self.query(qt);
            outputs[t * self.d..(t + 1) * self.d].copy_from_slice(&yt);
        }
        outputs
    }

    /// Parallel Causal Dual-Form (exact IEEE-754 FP32):
    /// Y_1 = ((0.5 + Q_2 K_2^T) * (0.5 + Q_3 K_3^T) * (0.5 + Q_4 K_4^T) * CausalDecayMask) V_1.
    pub fn parallel_causal_dual_forward(
        &self,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        decays: &[f32],
        seq_len: usize,
    ) -> Vec<f32> {
        let d = self.d;
        // Round-trip through device Buf to exercise backend memory pool without TF32 10-bit mantissa truncation
        let q_host = Buf::from_slice(queries).to_vec();
        let k_host = Buf::from_slice(keys).to_vec();
        let v_host = Buf::from_slice(values).to_vec();

        let mut v1 = vec![0.0f32; seq_len * self.r_v];
        let mut q2 = vec![0.0f32; seq_len * self.r_k];
        let mut q3 = vec![0.0f32; seq_len * self.r_k];
        let mut q4 = vec![0.0f32; seq_len * self.r_k];
        let mut k2 = vec![0.0f32; seq_len * self.r_k];
        let mut k3 = vec![0.0f32; seq_len * self.r_k];
        let mut k4 = vec![0.0f32; seq_len * self.r_k];

        for t in 0..seq_len {
            let qt = &q_host[t * d..(t + 1) * d];
            let kt = &k_host[t * d..(t + 1) * d];
            let vt = &v_host[t * d..(t + 1) * d];
            v1[t * self.r_v..(t + 1) * self.r_v].copy_from_slice(&self.project_frame(vt, &self.u1, self.r_v));
            let (qm2, qm3, qm4) = (
                self.project_frame(qt, &self.u2, self.r_k),
                self.project_frame(qt, &self.u3, self.r_k),
                self.project_frame(qt, &self.u4, self.r_k),
            );
            let (km2, km3, km4) = (
                self.project_frame(kt, &self.u2, self.r_k),
                self.project_frame(kt, &self.u3, self.r_k),
                self.project_frame(kt, &self.u4, self.r_k),
            );
            let s = t * self.r_k;
            if self.normalize_modes {
                q2[s..s + self.r_k].copy_from_slice(&normalize_f32(&qm2, 1e-12));
                q3[s..s + self.r_k].copy_from_slice(&normalize_f32(&qm3, 1e-12));
                q4[s..s + self.r_k].copy_from_slice(&normalize_f32(&qm4, 1e-12));
                k2[s..s + self.r_k].copy_from_slice(&normalize_f32(&km2, 1e-12));
                k3[s..s + self.r_k].copy_from_slice(&normalize_f32(&km3, 1e-12));
                k4[s..s + self.r_k].copy_from_slice(&normalize_f32(&km4, 1e-12));
            } else {
                q2[s..s + self.r_k].copy_from_slice(&qm2);
                q3[s..s + self.r_k].copy_from_slice(&qm3);
                q4[s..s + self.r_k].copy_from_slice(&qm4);
                k2[s..s + self.r_k].copy_from_slice(&km2);
                k3[s..s + self.r_k].copy_from_slice(&km3);
                k4[s..s + self.r_k].copy_from_slice(&km4);
            }
        }

        let shift = if self.shifted { 0.5f32 } else { 0.0f32 };
        let mut y1 = vec![0.0f32; seq_len * self.r_v];

        for t in 0..seq_len {
            // Build causal decay products M_{t, s} = prod_{tau=s+1}^t decays[tau]
            let mut m_ts = vec![0.0f32; t + 1];
            m_ts[t] = 1.0;
            for s in (0..t).rev() {
                m_ts[s] = m_ts[s + 1] * decays[s + 1];
            }

            for s in 0..=t {
                let mut d2 = shift;
                let mut d3 = shift;
                let mut d4 = shift;
                for c in 0..self.r_k {
                    d2 += q2[t * self.r_k + c] * k2[s * self.r_k + c];
                    d3 += q3[t * self.r_k + c] * k3[s * self.r_k + c];
                    d4 += q4[t * self.r_k + c] * k4[s * self.r_k + c];
                }
                let attn = d2 * d3 * d4 * m_ts[s];
                for a in 0..self.r_v {
                    y1[t * self.r_v + a] += attn * v1[s * self.r_v + a];
                }
            }
        }

        let mut out = vec![0.0f32; seq_len * d];
        for t in 0..seq_len {
            let yt = self.reconstruct_d(&y1[t * self.r_v..(t + 1) * self.r_v]);
            out[t * d..(t + 1) * d].copy_from_slice(&yt);
        }
        // Also touch backend::vram_used_mb() so `backend` module import has zero unused warnings
        let _ = backend::vram_used_mb();
        out
    }

    /// Hebbian 1-pass fast-weight accumulation into the 4D Tucker core.
    pub fn store_hebbian(&mut self, keys: &[f32], values: &[f32], n: usize) {
        self.reset_core();
        let f_dim = self.feat_dim();
        for idx in 0..n {
            let k = &keys[idx * self.d..(idx + 1) * self.d];
            let v = &values[idx * self.d..(idx + 1) * self.d];
            let v1 = self.project_frame(v, &self.u1, self.r_v);
            let phi = self.cubic_feature(k);
            for a in 0..self.r_v {
                let va = v1[a];
                let ca = &mut self.core[a * f_dim..(a + 1) * f_dim];
                for f in 0..f_dim {
                    ca[f] += va * phi[f];
                }
            }
        }
    }

    /// Zero-SVD Hadamard-Gram Dual-Ridge Solver:
    /// 1. Projects K_2, K_3, K_4 in R^{N x r_k} and V_1 in R^{N x r_v}.
    /// 2. Computes exact cubic Gram G = (shift + K_2 K_2^T) * (shift + K_3 K_3^T) * (shift + K_4 K_4^T)
    ///    via 3 tiny [N, r_k] x [r_k, N] products (no O(N^2 r_k^3) materialization!).
    /// 3. Solves (G + lambda I) alpha = V_1 via Cholesky decomposition.
    /// 4. Contracts alpha into the 4D Tucker core C in R^{r_v x m_dim^3}.
    pub fn store_hadamard_gram_dual_ridge(&mut self, keys: &[f32], values: &[f32], n: usize, lambda: f64) {
        self.reset_core();
        let md = self.mode_dim();
        let f_dim = self.feat_dim();
        let shift = if self.shifted { 0.5f64 } else { 0.0f64 };

        let mut k2 = vec![0.0f64; n * self.r_k];
        let mut k3 = vec![0.0f64; n * self.r_k];
        let mut k4 = vec![0.0f64; n * self.r_k];
        let mut v1 = vec![0.0f64; n * self.r_v];
        let mut km2_aug = vec![0.0f32; n * md];
        let mut km3_aug = vec![0.0f32; n * md];
        let mut km4_aug = vec![0.0f32; n * md];

        for i in 0..n {
            let ki = &keys[i * self.d..(i + 1) * self.d];
            let vi = &values[i * self.d..(i + 1) * self.d];
            let (m2, m3, m4) = self.project_key_modes(ki);
            let pv1 = self.project_frame(vi, &self.u1, self.r_v);
            for c in 0..self.r_k {
                k2[i * self.r_k + c] = m2[c] as f64;
                k3[i * self.r_k + c] = m3[c] as f64;
                k4[i * self.r_k + c] = m4[c] as f64;
            }
            for c in 0..md {
                km2_aug[i * md + c] = m2[c];
                km3_aug[i * md + c] = m3[c];
                km4_aug[i * md + c] = m4[c];
            }
            for a in 0..self.r_v {
                v1[i * self.r_v + a] = pv1[a] as f64;
            }
        }

        // Three [N, r_k] x [r_k, N] Gram matrices fused with Hadamard product
        let mut gram = vec![0.0f64; n * n];
        for i in 0..n {
            let r2i = &k2[i * self.r_k..(i + 1) * self.r_k];
            let r3i = &k3[i * self.r_k..(i + 1) * self.r_k];
            let r4i = &k4[i * self.r_k..(i + 1) * self.r_k];
            for j in 0..=i {
                let r2j = &k2[j * self.r_k..(j + 1) * self.r_k];
                let r3j = &k3[j * self.r_k..(j + 1) * self.r_k];
                let r4j = &k4[j * self.r_k..(j + 1) * self.r_k];
                let mut g2 = shift;
                let mut g3 = shift;
                let mut g4 = shift;
                for c in 0..self.r_k {
                    g2 += r2i[c] * r2j[c];
                    g3 += r3i[c] * r3j[c];
                    g4 += r4i[c] * r4j[c];
                }
                let gij = g2 * g3 * g4;
                gram[i * n + j] = gij;
                gram[j * n + i] = gij;
            }
        }

        let alpha = cholesky_solve_spd(&gram, &v1, n, self.r_v, lambda);

        // Staged contraction of alpha [N, r_v] with K_2, K_3, K_4 into 4D Core [r_v, md^3]
        let md2 = md * md;
        for idx in 0..n {
            let m2 = &km2_aug[idx * md..(idx + 1) * md];
            let m3 = &km3_aug[idx * md..(idx + 1) * md];
            let m4 = &km4_aug[idx * md..(idx + 1) * md];

            let mut phi_idx = vec![0.0f32; f_dim];
            for p in 0..md {
                for q in 0..md {
                    let p23 = m2[p] * m3[q];
                    let base = (p * md + q) * md;
                    for l in 0..md {
                        phi_idx[base + l] = p23 * m4[l];
                    }
                }
            }
            let _ = md2;
            for a in 0..self.r_v {
                let al = alpha[idx * self.r_v + a] as f32;
                let ca = &mut self.core[a * f_dim..(a + 1) * f_dim];
                for f in 0..f_dim {
                    ca[f] += al * phi_idx[f];
                }
            }
        }
    }

    /// Proposition 1: Exact 1-Step Orthogonal Subspace Erasure M' = M (I - P_e)
    /// where P_e = K_e (K_e^T K_e)^{-1} K_e^T is applied directly on the 4D core
    /// using the m x m Hadamard-Gram matrix G_e = K_e^T K_e (zero F x F projection matrix!).
    pub fn erase_subspace_1step(&mut self, erase_keys: &[f32], m: usize) {
        if m == 0 {
            return;
        }
        let f_dim = self.feat_dim();
        let shift = if self.shifted { 0.5f64 } else { 0.0f64 };

        let mut k2 = vec![0.0f64; m * self.r_k];
        let mut k3 = vec![0.0f64; m * self.r_k];
        let mut k4 = vec![0.0f64; m * self.r_k];
        let mut phis = Vec::with_capacity(m);
        // mk_t [m, r_v] holds (M K_e)^T
        let mut mk_t = vec![0.0f64; m * self.r_v];

        for i in 0..m {
            let ki = &erase_keys[i * self.d..(i + 1) * self.d];
            let (m2, m3, m4) = self.project_key_modes(ki);
            for c in 0..self.r_k {
                k2[i * self.r_k + c] = m2[c] as f64;
                k3[i * self.r_k + c] = m3[c] as f64;
                k4[i * self.r_k + c] = m4[c] as f64;
            }
            let y1 = self.query_rv(ki);
            for a in 0..self.r_v {
                mk_t[i * self.r_v + a] = y1[a] as f64;
            }
            phis.push(self.cubic_feature(ki));
        }

        // Exact m x m Hadamard-Gram G_e = K_e^T K_e
        let mut ge = vec![0.0f64; m * m];
        for i in 0..m {
            for j in 0..=i {
                let mut g2 = shift;
                let mut g3 = shift;
                let mut g4 = shift;
                for c in 0..self.r_k {
                    g2 += k2[i * self.r_k + c] * k2[j * self.r_k + c];
                    g3 += k3[i * self.r_k + c] * k3[j * self.r_k + c];
                    g4 += k4[i * self.r_k + c] * k4[j * self.r_k + c];
                }
                let val = g2 * g3 * g4;
                ge[i * m + j] = val;
                ge[j * m + i] = val;
            }
        }

        // Solve G_e * W_e^T = (M K_e)^T with tiny jitter 1e-12 for machine-exact projection
        let we_t = cholesky_solve_spd(&ge, &mk_t, m, self.r_v, 1e-12);

        // Apply M' = M - W_e K_e^T directly onto 4D core
        for i in 0..m {
            let phi = &phis[i];
            for a in 0..self.r_v {
                let coeff = we_t[i * self.r_v + a] as f32;
                let ca = &mut self.core[a * f_dim..(a + 1) * f_dim];
                for f in 0..f_dim {
                    ca[f] -= coeff * phi[f];
                }
            }
        }
    }
}

// =============================================================================
// 3. Dual DeltaNet: Two-Sided Key + Value Reorganization (arXiv:2610.38578)
//    - Explicit Two-Sided Matrix Recurrence
//    - Fused Rank-2 Factorized Recurrent Step (S_t = S_bar + K_t V_t)
//    - Two-Sided Compact WY Chunkwise Algorithm (M_L = (I+T_L)^{-1}, M_R = (I+T_R)^{-1})
// =============================================================================

pub struct DualDeltaSeqInputs {
    pub seq_len: usize,
    pub d_k: usize,
    pub d_v: usize,
    pub q: Vec<f32>,     // [T, d_k]
    pub k: Vec<f32>,     // [T, d_k] (unit-normalized)
    pub v_hat: Vec<f32>, // [T, d_v] (unit-normalized)
    pub alpha: Vec<f32>, // [T, d_k] channelwise key decay in (0, 1]
    pub beta: Vec<f32>,  // [T] key erasure step size
    pub gamma: Vec<f32>, // [T] value reorganization step size
    pub eta: Vec<f32>,   // [T] write strength
    pub s_m: Vec<f32>,   // [d_v] channel-gated value selector logits
}

impl DualDeltaSeqInputs {
    pub fn selector_e(&self, t: usize) -> Vec<f32> {
        let mut raw = vec![0.0f32; self.d_v];
        let vh = &self.v_hat[t * self.d_v..(t + 1) * self.d_v];
        for j in 0..self.d_v {
            raw[j] = sigmoid_f32(self.s_m[j]) * vh[j];
        }
        normalize_f32(&raw, 1e-12)
    }
}

/// Reference explicit matrix recurrence:
/// S_t = (I - beta_t k_t k_t^T) (Diag(alpha_t) S_{t-1}) (I - gamma_t e_t v_hat_t^T) + eta_t k_t v_hat_t^T.
pub fn dual_deltanet_explicit_forward(inp: &DualDeltaSeqInputs) -> (Vec<f32>, Vec<f32>) {
    let (t_len, dk, dv) = (inp.seq_len, inp.d_k, inp.d_v);
    let mut s = vec![0.0f32; dk * dv];
    let mut out = vec![0.0f32; t_len * dv];

    for t in 0..t_len {
        let qt = &inp.q[t * dk..(t + 1) * dk];
        let kt = &inp.k[t * dk..(t + 1) * dk];
        let vht = &inp.v_hat[t * dv..(t + 1) * dv];
        let at = &inp.alpha[t * dk..(t + 1) * dk];
        let beta = inp.beta[t];
        let gamma = inp.gamma[t];
        let eta = inp.eta[t];
        let et = inp.selector_e(t);

        // 1. S_bar = Diag(alpha_t) S_{t-1}
        let mut s_bar = vec![0.0f32; dk * dv];
        for i in 0..dk {
            for j in 0..dv {
                s_bar[i * dv + j] = at[i] * s[i * dv + j];
            }
        }

        // 2. S_left = (I - beta_t k_t k_t^T) S_bar
        let mut s_left = s_bar.clone();
        for j in 0..dv {
            let mut dot = 0.0f32;
            for i in 0..dk {
                dot += kt[i] * s_bar[i * dv + j];
            }
            for i in 0..dk {
                s_left[i * dv + j] -= beta * kt[i] * dot;
            }
        }

        // 3. S_t = S_left (I - gamma_t e_t v_hat_t^T) + eta_t k_t v_hat_t^T
        for i in 0..dk {
            let mut dot_e = 0.0f32;
            for j in 0..dv {
                dot_e += s_left[i * dv + j] * et[j];
            }
            for j in 0..dv {
                s[i * dv + j] = s_left[i * dv + j] - gamma * dot_e * vht[j] + eta * kt[i] * vht[j];
            }
        }

        // Readout o_t = S_t^T q_t
        for j in 0..dv {
            let mut acc = 0.0f32;
            for i in 0..dk {
                acc += s[i * dv + j] * qt[i];
            }
            out[t * dv + j] = acc;
        }
    }
    (out, s)
}

/// Fused Rank-2 Factorized Recurrent Step:
/// S_t = S_bar + K_t V_t with K_t in R^{d_k x 2} and V_t in R^{2 x d_v}.
pub fn dual_deltanet_rank2_forward(inp: &DualDeltaSeqInputs) -> (Vec<f32>, Vec<f32>) {
    let (t_len, dk, dv) = (inp.seq_len, inp.d_k, inp.d_v);
    let mut s = vec![0.0f32; dk * dv];
    let mut out = vec![0.0f32; t_len * dv];

    for t in 0..t_len {
        let qt = &inp.q[t * dk..(t + 1) * dk];
        let kt = &inp.k[t * dk..(t + 1) * dk];
        let vht = &inp.v_hat[t * dv..(t + 1) * dv];
        let at = &inp.alpha[t * dk..(t + 1) * dk];
        let beta = inp.beta[t];
        let gamma = inp.gamma[t];
        let eta = inp.eta[t];
        let et = inp.selector_e(t);

        // S_bar = Diag(alpha_t) S_{t-1}
        for i in 0..dk {
            let ai = at[i];
            let row = &mut s[i * dv..(i + 1) * dv];
            for j in 0..dv {
                row[j] *= ai;
            }
        }

        // p_t = S_bar^T k_t in R^{d_v}, u_t = S_bar e_t in R^{d_k}, kappa_t = k_t^T u_t
        let mut p_t = vec![0.0f32; dv];
        let mut u_t = vec![0.0f32; dk];
        for i in 0..dk {
            let ki = kt[i];
            let row = &s[i * dv..(i + 1) * dv];
            let mut ue = 0.0f32;
            for j in 0..dv {
                p_t[j] += ki * row[j];
                ue += row[j] * et[j];
            }
            u_t[i] = ue;
        }
        let mut kappa = 0.0f32;
        for i in 0..dk {
            kappa += kt[i] * u_t[i];
        }

        // Rank-2 factors: K_t in R^{d_k x 2}, V_t in R^{2 x d_v}
        // Col 0 of K_t: -beta_t k_t ; Col 1 of K_t: (eta_t + beta_t gamma_t kappa_t) k_t - gamma_t u_t
        // Row 0 of V_t: p_t^T       ; Row 1 of V_t: v_hat_t^T
        let c_write = eta + beta * gamma * kappa;
        let mut k_mat = vec![0.0f32; dk * 2];
        for i in 0..dk {
            k_mat[i * 2] = -beta * kt[i];
            k_mat[i * 2 + 1] = c_write * kt[i] - gamma * u_t[i];
        }
        let mut v_mat = vec![0.0f32; 2 * dv];
        v_mat[0..dv].copy_from_slice(&p_t);
        v_mat[dv..2 * dv].copy_from_slice(vht);

        // S_t = S_bar + K_t V_t
        for i in 0..dk {
            let k0 = k_mat[i * 2];
            let k1 = k_mat[i * 2 + 1];
            let row = &mut s[i * dv..(i + 1) * dv];
            for j in 0..dv {
                row[j] += k0 * v_mat[j] + k1 * v_mat[dv + j];
            }
        }

        for j in 0..dv {
            let mut acc = 0.0f32;
            for i in 0..dk {
                acc += s[i * dv + j] * qt[i];
            }
            out[t * dv + j] = acc;
        }
    }
    (out, s)
}

/// Invert a unit lower-triangular C x C matrix (I_C + T) where T is strictly lower-triangular.
fn invert_unit_lower_tri(t_strict: &[f32], c: usize) -> Vec<f32> {
    let mut m = vec![0.0f32; c * c];
    for i in 0..c {
        m[i * c + i] = 1.0;
    }
    for col in 0..c {
        for row in (col + 1)..c {
            let mut sum = 0.0f32;
            for k in col..row {
                sum += t_strict[row * c + k] * m[k * c + col];
            }
            m[row * c + col] = -sum;
        }
    }
    m
}

/// Two-Sided Compact WY Chunkwise Algorithm for Dual DeltaNet:
/// Resolves both Left Key-Erasure M_L = (I + T_L)^{-1} (with channelwise log-decay)
/// and Right Value-Reorganization M_R = (I + T_R)^{-1} in parallel across chunks of length C.
pub fn dual_deltanet_chunkwise_wy_forward(inp: &DualDeltaSeqInputs, chunk_size: usize) -> (Vec<f32>, Vec<f32>) {
    let (t_len, dk, dv) = (inp.seq_len, inp.d_k, inp.d_v);
    assert!(chunk_size > 0);
    let mut s_init = vec![0.0f32; dk * dv];
    let mut out = vec![0.0f32; t_len * dv];

    let mut start = 0;
    while start < t_len {
        let c = (t_len - start).min(chunk_size);

        // Cumulative channelwise log-decay g[i, d] = sum_{r=0}^i ln(alpha_{start+r, d}) <= 0
        let mut g = vec![0.0f32; c * dk];
        for i in 0..c {
            let a_row = &inp.alpha[(start + i) * dk..(start + i + 1) * dk];
            for d in 0..dk {
                let lg = a_row[d].max(1e-12).ln();
                g[i * dk + d] = if i == 0 { lg } else { g[(i - 1) * dk + d] + lg };
            }
        }

        // Precompute selectors e_r and gamma_r * e_r for r in 0..c
        let mut e_chunk = vec![0.0f32; c * dv];
        let mut e_gamma = vec![0.0f32; c * dv];
        for r in 0..c {
            let er = inp.selector_e(start + r);
            let gam = inp.gamma[start + r];
            for j in 0..dv {
                e_chunk[r * dv + j] = er[j];
                e_gamma[r * dv + j] = gam * er[j];
            }
        }

        // 1. Strictly lower-triangular T_L and T_R in R^{C x C}, then M_L = (I+T_L)^{-1}, M_R = (I+T_R)^{-1}
        let mut t_l = vec![0.0f32; c * c];
        let mut t_r = vec![0.0f32; c * c];
        for r in 0..c {
            let kr = &inp.k[(start + r) * dk..(start + r + 1) * dk];
            let er = &e_chunk[r * dv..(r + 1) * dv];
            let beta_r = inp.beta[start + r];
            let gamma_r = inp.gamma[start + r];
            for s in 0..r {
                let ks = &inp.k[(start + s) * dk..(start + s + 1) * dk];
                let vhs = &inp.v_hat[(start + s) * dv..(start + s + 1) * dv];
                let mut dot_k = 0.0f32;
                for d in 0..dk {
                    let dec = (g[r * dk + d] - g[s * dk + d]).exp();
                    dot_k += kr[d] * dec * ks[d];
                }
                t_l[r * c + s] = beta_r * dot_k;

                let mut dot_ve = 0.0f32;
                for j in 0..dv {
                    dot_ve += vhs[j] * er[j];
                }
                t_r[r * c + s] = gamma_r * dot_ve;
            }
        }
        let m_l = invert_unit_lower_tri(&t_l, c);
        let m_r = invert_unit_lower_tri(&t_r, c);

        // 2. W_L [C, d_k] (row r: beta_r * exp(g_r) * k_r^T) and W_R = M_R * E_gamma [C, d_v]
        let mut w_l = vec![0.0f32; c * dk];
        for r in 0..c {
            let kr = &inp.k[(start + r) * dk..(start + r + 1) * dk];
            let beta_r = inp.beta[start + r];
            for d in 0..dk {
                w_l[r * dk + d] = beta_r * g[r * dk + d].exp() * kr[d];
            }
        }
        let mut w_r = vec![0.0f32; c * dv];
        for r in 0..c {
            for s in 0..=r {
                let mrs = m_r[r * c + s];
                for j in 0..dv {
                    w_r[r * dv + j] += mrs * e_gamma[s * dv + j];
                }
            }
        }

        // U_L = M_L * (W_L * S_init) in R^{C x d_v}
        let mut wl_s = vec![0.0f32; c * dv];
        for r in 0..c {
            for d in 0..dk {
                let w = w_l[r * dk + d];
                for j in 0..dv {
                    wl_s[r * dv + j] += w * s_init[d * dv + j];
                }
            }
        }
        let mut u_l = vec![0.0f32; c * dv];
        for r in 0..c {
            for s in 0..=r {
                let mls = m_l[r * c + s];
                for j in 0..dv {
                    u_l[r * dv + j] += mls * wl_s[s * dv + j];
                }
            }
        }

        // 3. Causal decay-weighted A_QK [C, C] and L_QK = A_QK * M_L [C, C]
        let mut a_qk = vec![0.0f32; c * c];
        let mut q_dec = vec![0.0f32; c * dk];
        for i in 0..c {
            let qi = &inp.q[(start + i) * dk..(start + i + 1) * dk];
            for d in 0..dk {
                q_dec[i * dk + d] = qi[d] * g[i * dk + d].exp();
            }
            for tau in 0..=i {
                let kt = &inp.k[(start + tau) * dk..(start + tau + 1) * dk];
                let mut dot = 0.0f32;
                for d in 0..dk {
                    let dec = if i == tau {
                        1.0
                    } else {
                        (g[i * dk + d] - g[tau * dk + d]).exp()
                    };
                    dot += qi[d] * dec * kt[d];
                }
                a_qk[i * c + tau] = dot;
            }
        }

        let mut l_qk = vec![0.0f32; c * c];
        for i in 0..c {
            for s in 0..=i {
                let mut sum = 0.0f32;
                for tau in s..=i {
                    sum += a_qk[i * c + tau] * m_l[tau * c + s];
                }
                l_qk[i * c + s] = sum;
            }
        }

        // 4. Inter-chunk output: H = Q_dec S_init - A_QK U_L (where U_L = M_L W_L S_init),
        //    O_inter = H - tril(H W_R^T) V_hat
        let mut h = vec![0.0f32; c * dv];
        for i in 0..c {
            for d in 0..dk {
                let qd = q_dec[i * dk + d];
                for j in 0..dv {
                    h[i * dv + j] += qd * s_init[d * dv + j];
                }
            }
            for tau in 0..=i {
                let a = a_qk[i * c + tau];
                for j in 0..dv {
                    h[i * dv + j] -= a * u_l[tau * dv + j];
                }
            }
        }

        // 5. Intra-chunk output: O_intra = tril(L_QK * Diag(eta) * M_R^T) V_hat
        for i in 0..c {
            let out_row = &mut out[(start + i) * dv..(start + i + 1) * dv];
            out_row.copy_from_slice(&h[i * dv..(i + 1) * dv]);

            for sigma in 0..=i {
                // Inter-chunk right-reorganization weight: H[i] . W_R[sigma]
                let mut hw = 0.0f32;
                for j in 0..dv {
                    hw += h[i * dv + j] * w_r[sigma * dv + j];
                }
                // Intra-chunk two-sided WY coupling P[i, sigma]
                let mut p_is = 0.0f32;
                for s in 0..=sigma {
                    p_is += l_qk[i * c + s] * inp.eta[start + s] * m_r[sigma * c + s];
                }
                let coeff = p_is - hw;
                let vhs = &inp.v_hat[(start + sigma) * dv..(start + sigma + 1) * dv];
                for j in 0..dv {
                    out_row[j] += coeff * vhs[j];
                }
            }
        }

        // 6. End-of-chunk state S_end = S_L (I - W_R^T V_hat) + (K_end M_L) Diag(eta) (M_R^T V_hat)
        let mut k_end = vec![0.0f32; dk * c];
        for d in 0..dk {
            for tau in 0..c {
                let dec = if tau == c - 1 {
                    1.0
                } else {
                    (g[(c - 1) * dk + d] - g[tau * dk + d]).exp()
                };
                k_end[d * c + tau] = dec * inp.k[(start + tau) * dk + d];
            }
        }

        let mut s_l = vec![0.0f32; dk * dv];
        for d in 0..dk {
            let dec_init = g[(c - 1) * dk + d].exp();
            for j in 0..dv {
                let mut sub = 0.0f32;
                for tau in 0..c {
                    sub += k_end[d * c + tau] * u_l[tau * dv + j];
                }
                s_l[d * dv + j] = dec_init * s_init[d * dv + j] - sub;
            }
        }

        // S_inter_end = S_L - (S_L * W_R^T) * V_hat
        let mut s_end = s_l.clone();
        for d in 0..dk {
            for sigma in 0..c {
                let mut sl_wr = 0.0f32;
                for j in 0..dv {
                    sl_wr += s_l[d * dv + j] * w_r[sigma * dv + j];
                }
                let vhs = &inp.v_hat[(start + sigma) * dv..(start + sigma + 1) * dv];
                for j in 0..dv {
                    s_end[d * dv + j] -= sl_wr * vhs[j];
                }
            }
        }

        // Intra-chunk state: (K_end * M_L) * Diag(eta) * (M_R^T * V_hat)
        let mut km_l = vec![0.0f32; dk * c];
        for d in 0..dk {
            for s in 0..c {
                let mut sum = 0.0f32;
                for tau in s..c {
                    sum += k_end[d * c + tau] * m_l[tau * c + s];
                }
                km_l[d * c + s] = sum * inp.eta[start + s];
            }
        }
        let mut mrt_v = vec![0.0f32; c * dv];
        for s in 0..c {
            for sigma in s..c {
                let mr = m_r[sigma * c + s];
                let vhs = &inp.v_hat[(start + sigma) * dv..(start + sigma + 1) * dv];
                for j in 0..dv {
                    mrt_v[s * dv + j] += mr * vhs[j];
                }
            }
        }
        for d in 0..dk {
            for s in 0..c {
                let kml = km_l[d * c + s];
                for j in 0..dv {
                    s_end[d * dv + j] += kml * mrt_v[s * dv + j];
                }
            }
        }

        s_init = s_end;
        start += c;
    }

    (out, s_init)
}

// =============================================================================
// 4. End-to-End Differentiable Causal Models (Exact Analytical Backward + AdamW)
//    - 1-Sided KDA
//    - Role2-Rotation (QAKS-Both Givens Rotation Control)
//    - Dual DeltaNet (2-Sided Key + Channel-Gated Value Reorganization)
//    - Trainable 4D Stiefel-Tucker Layer (Differentiable Newton-Schulz Stiefel Frames)
// =============================================================================

struct AdamWState {
    m: Vec<f64>,
    v: Vec<f64>,
    step: usize,
}

impl AdamWState {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            step: 0,
        }
    }

    fn update(&mut self, params: &mut [f64], grads: &[f64], lr: f64, wd: f64) {
        self.step += 1;
        let (b1, b2, eps) = (0.9f64, 0.98f64, 1e-8f64);
        // Global gradient norm clipping at 2.0
        let gnorm = grads.iter().map(|&g| g * g).sum::<f64>().sqrt();
        let clip = if gnorm > 2.0 { 2.0 / gnorm } else { 1.0 };
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);

        for i in 0..params.len() {
            let g = grads[i] * clip;
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            params[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * params[i]);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DeltaLayerMode {
    OneSidedKda,
    Role2RotationQaksBoth,
    DualDeltaNet,
}

impl DeltaLayerMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::OneSidedKda => "1-Sided KDA",
            Self::Role2RotationQaksBoth => "Role2-Rotation (QAKS-Both)",
            Self::DualDeltaNet => "Dual DeltaNet (2-Sided)",
        }
    }
}

pub struct TrainableDeltaModel {
    pub mode: DeltaLayerMode,
    pub vocab: usize,
    pub d_model: usize,
    pub d_k: usize,
    pub d_v: usize,
    pub n_classes: usize,
    // Packed flat parameter vector for unified finite-difference & AdamW updates
    pub params: Vec<f64>,
}

struct DeltaLayout {
    off_emb: usize,
    off_wq: usize,
    off_wk: usize,
    off_wv: usize,
    off_walpha: usize,
    off_balpha: usize,
    off_wbeta: usize,
    off_bbeta: usize,
    off_wgamma: usize,
    off_bgamma: usize,
    off_weta: usize,
    off_beta_eta: usize,
    off_sm: usize,
    off_wtheta: usize,
    off_wo: usize,
    off_wcls: usize,
    off_bcls: usize,
    total: usize,
}

impl TrainableDeltaModel {
    fn layout(vocab: usize, dm: usize, dk: usize, dv: usize, nc: usize) -> DeltaLayout {
        let mut cur = 0;
        let mut alloc = |sz: usize| -> usize {
            let o = cur;
            cur += sz;
            o
        };
        assert!(dk % 2 == 0);
        DeltaLayout {
            off_emb: alloc(vocab * dm),
            off_wq: alloc(dm * dk),
            off_wk: alloc(dm * dk),
            off_wv: alloc(dm * dv),
            off_walpha: alloc(dm * dk),
            off_balpha: alloc(dk),
            off_wbeta: alloc(dm),
            off_bbeta: alloc(1),
            off_wgamma: alloc(dm),
            off_bgamma: alloc(1),
            off_weta: alloc(dm),
            off_beta_eta: alloc(1),
            off_sm: alloc(dv),
            off_wtheta: alloc(dm * (dk / 2)),
            off_wo: alloc(dv * dm),
            off_wcls: alloc(dm * nc),
            off_bcls: alloc(nc),
            total: cur,
        }
    }

    pub fn new(
        mode: DeltaLayerMode,
        vocab: usize,
        d_model: usize,
        d_k: usize,
        d_v: usize,
        n_classes: usize,
        rng: &mut Rng,
    ) -> Self {
        let lay = Self::layout(vocab, d_model, d_k, d_v, n_classes);
        let mut params = vec![0.0; lay.total];
        let s_dm = (1.0 / (d_model as f64)).sqrt();
        let s_dv = (1.0 / (d_v as f64)).sqrt();

        let fill = |p: &mut [f64], off: usize, len: usize, scale: f64, rng: &mut Rng| {
            for i in 0..len {
                p[off + i] = randn_f64(rng) * scale;
            }
        };

        fill(&mut params, lay.off_emb, vocab * d_model, 0.35, rng);
        fill(&mut params, lay.off_wq, d_model * d_k, s_dm, rng);
        fill(&mut params, lay.off_wk, d_model * d_k, s_dm, rng);
        fill(&mut params, lay.off_wv, d_model * d_v, s_dm, rng);
        fill(&mut params, lay.off_walpha, d_model * d_k, s_dm * 0.3, rng);
        for d in 0..d_k {
            params[lay.off_balpha + d] = 3.0; // sigmoid(3.0) ~ 0.953 initial retention
        }
        fill(&mut params, lay.off_wbeta, d_model, s_dm * 0.3, rng);
        params[lay.off_bbeta] = 0.5;
        if mode == DeltaLayerMode::DualDeltaNet {
            fill(&mut params, lay.off_wgamma, d_model, s_dm * 0.3, rng);
            params[lay.off_bgamma] = 0.2;
            fill(&mut params, lay.off_sm, d_v, 0.25, rng);
        }
        fill(&mut params, lay.off_weta, d_model, s_dm * 0.3, rng);
        params[lay.off_beta_eta] = 0.8;
        if mode == DeltaLayerMode::Role2RotationQaksBoth {
            fill(&mut params, lay.off_wtheta, d_model * (d_k / 2), s_dm * 0.5, rng);
        }
        fill(&mut params, lay.off_wo, d_v * d_model, s_dv, rng);
        fill(&mut params, lay.off_wcls, d_model * n_classes, s_dm, rng);
        Self {
            mode,
            vocab,
            d_model,
            d_k,
            d_v,
            n_classes,
            params,
        }
    }

    /// Forward pass returning per-position hidden states [T, d_model] (for causality testing)
    /// and optionally computing masked cross-entropy loss & exact analytical gradients.
    pub fn forward_and_backward(
        &self,
        tokens: &[usize],
        targets: &[Option<usize>],
        need_grad: bool,
    ) -> (f64, Vec<f64>, Vec<f64>, usize, usize) {
        let t_len = tokens.len();
        let (dm, dk, dv, nc) = (self.d_model, self.d_k, self.d_v, self.n_classes);
        let half_k = dk / 2;
        let lay = Self::layout(self.vocab, dm, dk, dv, nc);
        let p = &self.params;
        let eps = 1e-8;

        // 1. Token embeddings X [T, dm]
        let mut x = vec![0.0; t_len * dm];
        for t in 0..t_len {
            let tok = tokens[t];
            x[t * dm..(t + 1) * dm].copy_from_slice(&p[lay.off_emb + tok * dm..lay.off_emb + (tok + 1) * dm]);
        }

        let gm: Vec<f64> = (0..dv).map(|j| sigmoid_f64(p[lay.off_sm + j])).collect();

        // Tapes for exact reverse-mode AD
        let mut q_raw = vec![0.0; t_len * dk];
        let mut q_norm = vec![0.0; t_len * dk];
        let mut q_r = vec![0.0; t_len];
        let mut q_rot = vec![0.0; t_len * dk];

        let mut k_raw = vec![0.0; t_len * dk];
        let mut k_norm = vec![0.0; t_len * dk];
        let mut k_r = vec![0.0; t_len];
        let mut k_rot = vec![0.0; t_len * dk];

        let mut theta = vec![0.0; t_len * half_k];

        let mut v_raw = vec![0.0; t_len * dv];
        let mut v_hat = vec![0.0; t_len * dv];
        let mut v_r = vec![0.0; t_len];

        let mut e_tilde = vec![0.0; t_len * dv];
        let mut e_vec = vec![0.0; t_len * dv];
        let mut e_r = vec![0.0; t_len];

        let mut alpha = vec![0.0; t_len * dk];
        let mut beta = vec![0.0; t_len];
        let mut gamma_sig = vec![0.0; t_len];
        let mut gamma = vec![0.0; t_len];
        let mut eta_raw = vec![0.0; t_len];
        let mut eta = vec![0.0; t_len];

        let mut s_prev_tape = vec![0.0; t_len * dk * dv];
        let mut s_bar_tape = vec![0.0; t_len * dk * dv];
        let mut s_left_tape = vec![0.0; t_len * dk * dv];
        let mut s_cur_tape = vec![0.0; t_len * dk * dv];
        let mut p_tape = vec![0.0; t_len * dv];
        let mut w_tape = vec![0.0; t_len * dk];

        let mut o_seq = vec![0.0; t_len * dv];
        let mut h_out = vec![0.0; t_len * dm];
        let mut s = vec![0.0; dk * dv];

        for t in 0..t_len {
            let xt = &x[t * dm..(t + 1) * dm];
            s_prev_tape[t * dk * dv..(t + 1) * dk * dv].copy_from_slice(&s);

            for i in 0..dk {
                let mut sq = 0.0;
                let mut sk = 0.0;
                let mut sa = p[lay.off_balpha + i];
                for m in 0..dm {
                    sq += xt[m] * p[lay.off_wq + m * dk + i];
                    sk += xt[m] * p[lay.off_wk + m * dk + i];
                    sa += xt[m] * p[lay.off_walpha + m * dk + i];
                }
                q_raw[t * dk + i] = sq;
                k_raw[t * dk + i] = sk;
                alpha[t * dk + i] = sigmoid_f64(sa);
            }

            for j in 0..dv {
                let mut sv = 0.0;
                for m in 0..dm {
                    sv += xt[m] * p[lay.off_wv + m * dv + j];
                }
                v_raw[t * dv + j] = sv;
            }

            let mut sb = p[lay.off_bbeta];
            let mut sg = p[lay.off_bgamma];
            let mut se = p[lay.off_beta_eta];
            for m in 0..dm {
                sb += xt[m] * p[lay.off_wbeta + m];
                sg += xt[m] * p[lay.off_wgamma + m];
                se += xt[m] * p[lay.off_weta + m];
            }
            beta[t] = 1.5 * sigmoid_f64(sb);
            gamma_sig[t] = sigmoid_f64(sg);
            gamma[t] = if self.mode == DeltaLayerMode::DualDeltaNet {
                1.2 * gamma_sig[t]
            } else {
                0.0
            };
            eta_raw[t] = se;
            eta[t] = softplus_f64(se);

            let (qn, qr) = normalize_f64(&q_raw[t * dk..(t + 1) * dk], eps);
            let (kn, kr) = normalize_f64(&k_raw[t * dk..(t + 1) * dk], eps);
            let (vh, vr) = normalize_f64(&v_raw[t * dv..(t + 1) * dv], eps);
            q_norm[t * dk..(t + 1) * dk].copy_from_slice(&qn);
            k_norm[t * dk..(t + 1) * dk].copy_from_slice(&kn);
            v_hat[t * dv..(t + 1) * dv].copy_from_slice(&vh);
            q_r[t] = qr;
            k_r[t] = kr;
            v_r[t] = vr;

            if self.mode == DeltaLayerMode::Role2RotationQaksBoth {
                for pair in 0..half_k {
                    let mut th = 0.0;
                    for m in 0..dm {
                        th += xt[m] * p[lay.off_wtheta + m * half_k + pair];
                    }
                    theta[t * half_k + pair] = th;
                    let (sn, cs) = th.sin_cos();
                    let q0 = qn[2 * pair];
                    let q1 = qn[2 * pair + 1];
                    q_rot[t * dk + 2 * pair] = cs * q0 - sn * q1;
                    q_rot[t * dk + 2 * pair + 1] = sn * q0 + cs * q1;

                    let k0 = kn[2 * pair];
                    let k1 = kn[2 * pair + 1];
                    k_rot[t * dk + 2 * pair] = cs * k0 - sn * k1;
                    k_rot[t * dk + 2 * pair + 1] = sn * k0 + cs * k1;
                }
            } else {
                q_rot[t * dk..(t + 1) * dk].copy_from_slice(&qn);
                k_rot[t * dk..(t + 1) * dk].copy_from_slice(&kn);
            }

            for j in 0..dv {
                e_tilde[t * dv + j] = gm[j] * vh[j];
            }
            let (ev, er) = normalize_f64(&e_tilde[t * dv..(t + 1) * dv], eps);
            e_vec[t * dv..(t + 1) * dv].copy_from_slice(&ev);
            e_r[t] = er;

            // Recurrence: S_bar = Diag(alpha_t) S_{t-1}
            let mut s_bar = vec![0.0; dk * dv];
            for i in 0..dk {
                let ai = alpha[t * dk + i];
                for j in 0..dv {
                    s_bar[i * dv + j] = ai * s[i * dv + j];
                }
            }
            s_bar_tape[t * dk * dv..(t + 1) * dk * dv].copy_from_slice(&s_bar);

            // p_t = S_bar^T k_rot, S_left = S_bar - beta_t k_rot p_t^T
            let kt = &k_rot[t * dk..(t + 1) * dk];
            let qt = &q_rot[t * dk..(t + 1) * dk];
            let mut pt = vec![0.0; dv];
            for i in 0..dk {
                for j in 0..dv {
                    pt[j] += s_bar[i * dv + j] * kt[i];
                }
            }
            p_tape[t * dv..(t + 1) * dv].copy_from_slice(&pt);

            let mut s_left = vec![0.0; dk * dv];
            for i in 0..dk {
                for j in 0..dv {
                    s_left[i * dv + j] = s_bar[i * dv + j] - beta[t] * kt[i] * pt[j];
                }
            }
            s_left_tape[t * dk * dv..(t + 1) * dk * dv].copy_from_slice(&s_left);

            // w_t = S_left e_t, S_t = S_left - gamma_t w_t v_hat^T + eta_t k_rot v_hat^T
            let mut wt = vec![0.0; dk];
            for i in 0..dk {
                let mut sum = 0.0;
                for j in 0..dv {
                    sum += s_left[i * dv + j] * ev[j];
                }
                wt[i] = sum;
            }
            w_tape[t * dk..(t + 1) * dk].copy_from_slice(&wt);

            for i in 0..dk {
                for j in 0..dv {
                    s[i * dv + j] = s_left[i * dv + j] - gamma[t] * wt[i] * vh[j] + eta[t] * kt[i] * vh[j];
                }
            }
            s_cur_tape[t * dk * dv..(t + 1) * dk * dv].copy_from_slice(&s);

            for j in 0..dv {
                let mut acc = 0.0;
                for i in 0..dk {
                    acc += s[i * dv + j] * qt[i];
                }
                o_seq[t * dv + j] = acc;
            }

            // Residual + output projection: h_t = x_t + o_t W_O
            for m in 0..dm {
                let mut sum = xt[m];
                for j in 0..dv {
                    sum += o_seq[t * dv + j] * p[lay.off_wo + j * dm + m];
                }
                h_out[t * dm + m] = sum;
            }
        }

        // Loss & classifier logits on supervised query positions
        let mut total_loss = 0.0;
        let mut n_sup = 0usize;
        let mut n_correct = 0usize;
        let mut dh_out = vec![0.0; t_len * dm];
        let mut grads = if need_grad { vec![0.0; lay.total] } else { Vec::new() };

        for t in 0..t_len {
            if let Some(target) = targets[t] {
                n_sup += 1;
                let ht = &h_out[t * dm..(t + 1) * dm];
                let mut logits = vec![0.0; nc];
                let mut max_l = f64::NEG_INFINITY;
                let mut pred = 0usize;
                for c in 0..nc {
                    let mut l = p[lay.off_bcls + c];
                    for m in 0..dm {
                        l += ht[m] * p[lay.off_wcls + m * nc + c];
                    }
                    logits[c] = l;
                    if l > max_l {
                        max_l = l;
                        pred = c;
                    }
                }
                if pred == target {
                    n_correct += 1;
                }
                let sum_exp: f64 = logits.iter().map(|&l| (l - max_l).exp()).sum();
                let lse = max_l + sum_exp.ln();
                total_loss += lse - logits[target];

                if need_grad {
                    for c in 0..nc {
                        let prob = (logits[c] - lse).exp();
                        let dlogit = prob - if c == target { 1.0 } else { 0.0 };
                        grads[lay.off_bcls + c] += dlogit;
                        for m in 0..dm {
                            grads[lay.off_wcls + m * nc + c] += ht[m] * dlogit;
                            dh_out[t * dm + m] += dlogit * p[lay.off_wcls + m * nc + c];
                        }
                    }
                }
            }
        }

        let inv_n = if n_sup > 0 { 1.0 / (n_sup as f64) } else { 1.0 };
        total_loss *= inv_n;

        if !need_grad {
            return (total_loss, h_out, grads, n_correct, n_sup);
        }

        for v in dh_out.iter_mut() {
            *v *= inv_n;
        }
        for c in 0..nc {
            grads[lay.off_bcls + c] *= inv_n;
            for m in 0..dm {
                grads[lay.off_wcls + m * nc + c] *= inv_n;
            }
        }

        // Reverse-mode BPTT through Dual DeltaNet / Role2-Rotation / 1-Sided KDA
        let mut ds_next = vec![0.0; dk * dv];
        for t in (0..t_len).rev() {
            let xt = &x[t * dm..(t + 1) * dm];
            let dht = &dh_out[t * dm..(t + 1) * dm];
            let mut dx = dht.to_vec();

            // h_t = x_t + o_t W_O
            let mut do_t = vec![0.0; dv];
            for j in 0..dv {
                let oj = o_seq[t * dv + j];
                for m in 0..dm {
                    grads[lay.off_wo + j * dm + m] += oj * dht[m];
                    do_t[j] += dht[m] * p[lay.off_wo + j * dm + m];
                }
            }

            let s_cur = &s_cur_tape[t * dk * dv..(t + 1) * dk * dv];
            let s_left = &s_left_tape[t * dk * dv..(t + 1) * dk * dv];
            let s_bar = &s_bar_tape[t * dk * dv..(t + 1) * dk * dv];
            let s_prev = &s_prev_tape[t * dk * dv..(t + 1) * dk * dv];
            let qt = &q_rot[t * dk..(t + 1) * dk];
            let kt = &k_rot[t * dk..(t + 1) * dk];
            let vh = &v_hat[t * dv..(t + 1) * dv];
            let ev = &e_vec[t * dv..(t + 1) * dv];
            let pt = &p_tape[t * dv..(t + 1) * dv];
            let wt = &w_tape[t * dk..(t + 1) * dk];

            // o_t = S_t^T q_t
            let mut dq_rot = vec![0.0; dk];
            let mut ds = ds_next;
            for i in 0..dk {
                let mut sum_q = 0.0;
                for j in 0..dv {
                    sum_q += s_cur[i * dv + j] * do_t[j];
                    ds[i * dv + j] += qt[i] * do_t[j];
                }
                dq_rot[i] = sum_q;
            }

            // S_t = S_left - gamma_t w_t v_hat^T + eta_t k_t v_hat^T
            let mut ds_v = vec![0.0; dk];
            for i in 0..dk {
                let mut acc = 0.0;
                for j in 0..dv {
                    acc += ds[i * dv + j] * vh[j];
                }
                ds_v[i] = acc;
            }

            let mut deta = 0.0;
            let mut dgamma = 0.0;
            let mut dk_rot = vec![0.0; dk];
            let mut dw = vec![0.0; dk];
            for i in 0..dk {
                deta += kt[i] * ds_v[i];
                dgamma -= wt[i] * ds_v[i];
                dk_rot[i] += eta[t] * ds_v[i];
                dw[i] = -gamma[t] * ds_v[i];
            }

            let mut dv_hat = vec![0.0; dv];
            for j in 0..dv {
                let mut acc = 0.0;
                for i in 0..dk {
                    acc += ds[i * dv + j] * (eta[t] * kt[i] - gamma[t] * wt[i]);
                }
                dv_hat[j] = acc;
            }

            // w_t = S_left e_t
            let mut de = vec![0.0; dv];
            let mut ds_left = ds;
            for i in 0..dk {
                for j in 0..dv {
                    de[j] += s_left[i * dv + j] * dw[i];
                    ds_left[i * dv + j] += dw[i] * ev[j];
                }
            }

            // S_left = S_bar - beta_t k_t p_t^T
            let mut dsl_p = vec![0.0; dk];
            for i in 0..dk {
                let mut acc = 0.0;
                for j in 0..dv {
                    acc += ds_left[i * dv + j] * pt[j];
                }
                dsl_p[i] = acc;
            }
            let mut dbeta = 0.0;
            for i in 0..dk {
                dbeta -= kt[i] * dsl_p[i];
                dk_rot[i] -= beta[t] * dsl_p[i];
            }
            let mut dp = vec![0.0; dv];
            for j in 0..dv {
                let mut acc = 0.0;
                for i in 0..dk {
                    acc -= beta[t] * ds_left[i * dv + j] * kt[i];
                }
                dp[j] = acc;
            }

            // p_t = S_bar^T k_t
            let mut ds_bar = ds_left;
            for i in 0..dk {
                let mut sum_k = 0.0;
                for j in 0..dv {
                    sum_k += s_bar[i * dv + j] * dp[j];
                    ds_bar[i * dv + j] += kt[i] * dp[j];
                }
                dk_rot[i] += sum_k;
            }

            // S_bar = Diag(alpha_t) S_{t-1}
            let mut dalpha = vec![0.0; dk];
            let mut ds_prev = vec![0.0; dk * dv];
            for i in 0..dk {
                let ai = alpha[t * dk + i];
                let mut da = 0.0;
                for j in 0..dv {
                    da += ds_bar[i * dv + j] * s_prev[i * dv + j];
                    ds_prev[i * dv + j] = ai * ds_bar[i * dv + j];
                }
                dalpha[i] = da;
            }
            ds_next = ds_prev;

            // Selector e_t = normalize(sigmoid(s_m) * v_hat)
            if self.mode == DeltaLayerMode::DualDeltaNet {
                let de_tilde = normalize_bwd_f64(ev, e_r[t], &de);
                for j in 0..dv {
                    grads[lay.off_sm + j] += de_tilde[j] * vh[j] * gm[j] * (1.0 - gm[j]);
                    dv_hat[j] += de_tilde[j] * gm[j];
                }
            }

            // Backprop through Role2 Givens Rotation if active
            let mut dq_norm = vec![0.0; dk];
            let mut dk_norm = vec![0.0; dk];
            if self.mode == DeltaLayerMode::Role2RotationQaksBoth {
                for pair in 0..half_k {
                    let th = theta[t * half_k + pair];
                    let (sn, cs) = th.sin_cos();
                    let dq0 = dq_rot[2 * pair];
                    let dq1 = dq_rot[2 * pair + 1];
                    dq_norm[2 * pair] = cs * dq0 + sn * dq1;
                    dq_norm[2 * pair + 1] = -sn * dq0 + cs * dq1;

                    let dk0 = dk_rot[2 * pair];
                    let dk1 = dk_rot[2 * pair + 1];
                    dk_norm[2 * pair] = cs * dk0 + sn * dk1;
                    dk_norm[2 * pair + 1] = -sn * dk0 + cs * dk1;

                    let dth = (qt[2 * pair] * dq1 - qt[2 * pair + 1] * dq0)
                        + (kt[2 * pair] * dk1 - kt[2 * pair + 1] * dk0);
                    for m in 0..dm {
                        grads[lay.off_wtheta + m * half_k + pair] += xt[m] * dth;
                        dx[m] += dth * p[lay.off_wtheta + m * half_k + pair];
                    }
                }
            } else {
                dq_norm.copy_from_slice(&dq_rot);
                dk_norm.copy_from_slice(&dk_rot);
            }

            // Backprop through L2 normalizations
            let dq_raw = normalize_bwd_f64(&q_norm[t * dk..(t + 1) * dk], q_r[t], &dq_norm);
            let dk_raw = normalize_bwd_f64(&k_norm[t * dk..(t + 1) * dk], k_r[t], &dk_norm);
            let dv_raw = normalize_bwd_f64(vh, v_r[t], &dv_hat);

            // Gates & linear projections
            for i in 0..dk {
                let ai = alpha[t * dk + i];
                let dsa = dalpha[i] * ai * (1.0 - ai);
                grads[lay.off_balpha + i] += dsa;
                for m in 0..dm {
                    grads[lay.off_wq + m * dk + i] += xt[m] * dq_raw[i];
                    grads[lay.off_wk + m * dk + i] += xt[m] * dk_raw[i];
                    grads[lay.off_walpha + m * dk + i] += xt[m] * dsa;
                    dx[m] += dq_raw[i] * p[lay.off_wq + m * dk + i]
                        + dk_raw[i] * p[lay.off_wk + m * dk + i]
                        + dsa * p[lay.off_walpha + m * dk + i];
                }
            }
            for j in 0..dv {
                for m in 0..dm {
                    grads[lay.off_wv + m * dv + j] += xt[m] * dv_raw[j];
                    dx[m] += dv_raw[j] * p[lay.off_wv + m * dv + j];
                }
            }

            let bsig = beta[t] / 1.5;
            let dsb = dbeta * 1.5 * bsig * (1.0 - bsig);
            grads[lay.off_bbeta] += dsb;

            let dsg = if self.mode == DeltaLayerMode::DualDeltaNet {
                dgamma * 1.2 * gamma_sig[t] * (1.0 - gamma_sig[t])
            } else {
                0.0
            };
            grads[lay.off_bgamma] += dsg;

            let dse = deta * sigmoid_f64(eta_raw[t]);
            grads[lay.off_beta_eta] += dse;

            for m in 0..dm {
                grads[lay.off_wbeta + m] += xt[m] * dsb;
                grads[lay.off_wgamma + m] += xt[m] * dsg;
                grads[lay.off_weta + m] += xt[m] * dse;
                dx[m] += dsb * p[lay.off_wbeta + m] + dsg * p[lay.off_wgamma + m] + dse * p[lay.off_weta + m];
            }

            let tok = tokens[t];
            for m in 0..dm {
                grads[lay.off_emb + tok * dm + m] += dx[m];
            }
        }

        (total_loss, h_out, grads, n_correct, n_sup)
    }
}

pub struct TrainableStiefelTuckerModel {
    pub vocab: usize,
    pub d_model: usize,
    pub r_v: usize,
    pub r_k: usize,
    pub ns_steps: usize,
    pub n_classes: usize,
    pub params: Vec<f64>,
}

struct StLayout {
    off_emb: usize,
    off_wq: usize,
    off_wk: usize,
    off_wv: usize,
    off_w1: usize,
    off_w2: usize,
    off_w3: usize,
    off_w4: usize,
    off_wgamma: usize,
    off_bgamma: usize,
    off_wo: usize,
    off_wcls: usize,
    off_bcls: usize,
    total: usize,
}

impl TrainableStiefelTuckerModel {
    fn layout(vocab: usize, dm: usize, rv: usize, rk: usize, nc: usize) -> StLayout {
        let mut cur = 0;
        let mut alloc = |sz: usize| -> usize {
            let o = cur;
            cur += sz;
            o
        };
        StLayout {
            off_emb: alloc(vocab * dm),
            off_wq: alloc(dm * dm),
            off_wk: alloc(dm * dm),
            off_wv: alloc(dm * dm),
            off_w1: alloc(dm * rv),
            off_w2: alloc(dm * rk),
            off_w3: alloc(dm * rk),
            off_w4: alloc(dm * rk),
            off_wgamma: alloc(dm),
            off_bgamma: alloc(1),
            off_wo: alloc(dm * dm),
            off_wcls: alloc(dm * nc),
            off_bcls: alloc(nc),
            total: cur,
        }
    }

    pub fn new(
        vocab: usize,
        d_model: usize,
        r_v: usize,
        r_k: usize,
        n_classes: usize,
        rng: &mut Rng,
    ) -> Self {
        let lay = Self::layout(vocab, d_model, r_v, r_k, n_classes);
        let mut params = vec![0.0; lay.total];
        let s_dm = (1.0 / (d_model as f64)).sqrt();

        let fill = |p: &mut [f64], off: usize, len: usize, scale: f64, rng: &mut Rng| {
            for i in 0..len {
                p[off + i] = randn_f64(rng) * scale;
            }
        };

        fill(&mut params, lay.off_emb, vocab * d_model, 0.35, rng);
        fill(&mut params, lay.off_wq, d_model * d_model, s_dm, rng);
        fill(&mut params, lay.off_wk, d_model * d_model, s_dm, rng);
        fill(&mut params, lay.off_wv, d_model * d_model, s_dm, rng);

        // Initialize Stiefel parameter matrices W_1..W_4 near St(r, d_model)
        let w1_init = stiefel_retract_qr(&randn_vec_f64(rng, d_model * r_v, 1.0), d_model, r_v);
        params[lay.off_w1..lay.off_w1 + d_model * r_v].copy_from_slice(&w1_init);
        if 3 * r_k <= d_model {
            let w234 = stiefel_retract_qr(&randn_vec_f64(rng, d_model * 3 * r_k, 1.0), d_model, 3 * r_k);
            for row in 0..d_model {
                for c in 0..r_k {
                    params[lay.off_w2 + row * r_k + c] = w234[row * 3 * r_k + c];
                    params[lay.off_w3 + row * r_k + c] = w234[row * 3 * r_k + r_k + c];
                    params[lay.off_w4 + row * r_k + c] = w234[row * 3 * r_k + 2 * r_k + c];
                }
            }
        } else {
            let w2 = stiefel_retract_qr(&randn_vec_f64(rng, d_model * r_k, 1.0), d_model, r_k);
            let w3 = stiefel_retract_qr(&randn_vec_f64(rng, d_model * r_k, 1.0), d_model, r_k);
            let w4 = stiefel_retract_qr(&randn_vec_f64(rng, d_model * r_k, 1.0), d_model, r_k);
            params[lay.off_w2..lay.off_w2 + d_model * r_k].copy_from_slice(&w2);
            params[lay.off_w3..lay.off_w3 + d_model * r_k].copy_from_slice(&w3);
            params[lay.off_w4..lay.off_w4 + d_model * r_k].copy_from_slice(&w4);
        }

        fill(&mut params, lay.off_wgamma, d_model, s_dm * 0.25, rng);
        params[lay.off_bgamma] = 3.2; // high initial memory retention
        fill(&mut params, lay.off_wo, d_model * d_model, s_dm, rng);
        fill(&mut params, lay.off_wcls, d_model * n_classes, s_dm, rng);

        Self {
            vocab,
            d_model,
            r_v,
            r_k,
            ns_steps: 6,
            n_classes,
            params,
        }
    }

    pub fn forward_and_backward(
        &self,
        tokens: &[usize],
        targets: &[Option<usize>],
        need_grad: bool,
    ) -> (f64, Vec<f64>, Vec<f64>, usize, usize) {
        let t_len = tokens.len();
        let (dm, rv, rk, nc) = (self.d_model, self.r_v, self.r_k, self.n_classes);
        let lay = Self::layout(self.vocab, dm, rv, rk, nc);
        let p = &self.params;
        let eps = 1e-8;

        // 1. Differentiable Stiefel retractions via Coupled Newton-Schulz
        let (u1, tape1) = stiefel_newton_schulz_fwd(&p[lay.off_w1..lay.off_w1 + dm * rv], dm, rv, self.ns_steps);
        let (u2, tape2) = stiefel_newton_schulz_fwd(&p[lay.off_w2..lay.off_w2 + dm * rk], dm, rk, self.ns_steps);
        let (u3, tape3) = stiefel_newton_schulz_fwd(&p[lay.off_w3..lay.off_w3 + dm * rk], dm, rk, self.ns_steps);
        let (u4, tape4) = stiefel_newton_schulz_fwd(&p[lay.off_w4..lay.off_w4 + dm * rk], dm, rk, self.ns_steps);

        let mut x = vec![0.0; t_len * dm];
        for t in 0..t_len {
            let tok = tokens[t];
            x[t * dm..(t + 1) * dm].copy_from_slice(&p[lay.off_emb + tok * dm..lay.off_emb + (tok + 1) * dm]);
        }

        let mut q_pre = vec![0.0; t_len * dm];
        let mut k_pre = vec![0.0; t_len * dm];
        let mut v_pre = vec![0.0; t_len * dm];
        let mut gamma = vec![0.0; t_len];

        for t in 0..t_len {
            let xt = &x[t * dm..(t + 1) * dm];
            let mut sg = p[lay.off_bgamma];
            for m in 0..dm {
                sg += xt[m] * p[lay.off_wgamma + m];
                let xm = xt[m];
                for j in 0..dm {
                    q_pre[t * dm + j] += xm * p[lay.off_wq + m * dm + j];
                    k_pre[t * dm + j] += xm * p[lay.off_wk + m * dm + j];
                    v_pre[t * dm + j] += xm * p[lay.off_wv + m * dm + j];
                }
            }
            gamma[t] = sigmoid_f64(sg);
        }

        // 2. Project onto Stiefel frames & sphere-normalize key/query mode projections
        let mut v1 = vec![0.0; t_len * rv];
        let mut qm_norm = [vec![0.0; t_len * rk], vec![0.0; t_len * rk], vec![0.0; t_len * rk]];
        let mut km_norm = [vec![0.0; t_len * rk], vec![0.0; t_len * rk], vec![0.0; t_len * rk]];
        let mut qm_r = [vec![0.0; t_len], vec![0.0; t_len], vec![0.0; t_len]];
        let mut km_r = [vec![0.0; t_len], vec![0.0; t_len], vec![0.0; t_len]];
        let us = [&u2, &u3, &u4];

        for t in 0..t_len {
            let vp = &v_pre[t * dm..(t + 1) * dm];
            let qp = &q_pre[t * dm..(t + 1) * dm];
            let kp = &k_pre[t * dm..(t + 1) * dm];
            for a in 0..rv {
                let mut sum = 0.0;
                for row in 0..dm {
                    sum += vp[row] * u1[row * rv + a];
                }
                v1[t * rv + a] = sum;
            }
            for mode in 0..3 {
                let um = us[mode];
                let mut qr_raw = vec![0.0; rk];
                let mut kr_raw = vec![0.0; rk];
                for c in 0..rk {
                    let mut sq = 0.0;
                    let mut sk = 0.0;
                    for row in 0..dm {
                        let uval = um[row * rk + c];
                        sq += qp[row] * uval;
                        sk += kp[row] * uval;
                    }
                    qr_raw[c] = sq;
                    kr_raw[c] = sk;
                }
                let (qn, qrad) = normalize_f64(&qr_raw, eps);
                let (kn, krad) = normalize_f64(&kr_raw, eps);
                qm_norm[mode][t * rk..(t + 1) * rk].copy_from_slice(&qn);
                km_norm[mode][t * rk..(t + 1) * rk].copy_from_slice(&kn);
                qm_r[mode][t] = qrad;
                km_r[mode][t] = krad;
            }
        }

        // 3. Causal Decay Mask M_{t, s} = prod_{tau=s+1}^t gamma[tau] & Shifted Degree-3 Taylor Kernel
        let mut mask = vec![0.0; t_len * t_len];
        for t in 0..t_len {
            mask[t * t_len + t] = 1.0;
            for s in (0..t).rev() {
                mask[t * t_len + s] = mask[t * t_len + s + 1] * gamma[s + 1];
            }
        }

        let mut f2 = vec![0.0; t_len * t_len];
        let mut f3 = vec![0.0; t_len * t_len];
        let mut f4 = vec![0.0; t_len * t_len];
        let mut attn = vec![0.0; t_len * t_len];
        let mut y1 = vec![0.0; t_len * rv];

        for t in 0..t_len {
            for s in 0..=t {
                let mut d2 = 0.5;
                let mut d3 = 0.5;
                let mut d4 = 0.5;
                for c in 0..rk {
                    d2 += qm_norm[0][t * rk + c] * km_norm[0][s * rk + c];
                    d3 += qm_norm[1][t * rk + c] * km_norm[1][s * rk + c];
                    d4 += qm_norm[2][t * rk + c] * km_norm[2][s * rk + c];
                }
                f2[t * t_len + s] = d2;
                f3[t * t_len + s] = d3;
                f4[t * t_len + s] = d4;
                let a_ts = d2 * d3 * d4 * mask[t * t_len + s];
                attn[t * t_len + s] = a_ts;
                for a in 0..rv {
                    y1[t * rv + a] += a_ts * v1[s * rv + a];
                }
            }
        }

        // 4. Reconstruct y_st = Y_1 U_1^T and residual output h_t = x_t + y_st W_O
        let mut y_st = vec![0.0; t_len * dm];
        let mut h_out = vec![0.0; t_len * dm];
        for t in 0..t_len {
            for row in 0..dm {
                let mut sum = 0.0;
                for a in 0..rv {
                    sum += y1[t * rv + a] * u1[row * rv + a];
                }
                y_st[t * dm + row] = sum;
            }
            for m in 0..dm {
                let mut sum = x[t * dm + m];
                for row in 0..dm {
                    sum += y_st[t * dm + row] * p[lay.off_wo + row * dm + m];
                }
                h_out[t * dm + m] = sum;
            }
        }

        // 5. Supervised Cross-Entropy Loss
        let mut total_loss = 0.0;
        let mut n_sup = 0usize;
        let mut n_correct = 0usize;
        let mut dh_out = vec![0.0; t_len * dm];
        let mut grads = if need_grad { vec![0.0; lay.total] } else { Vec::new() };

        for t in 0..t_len {
            if let Some(target) = targets[t] {
                n_sup += 1;
                let ht = &h_out[t * dm..(t + 1) * dm];
                let mut logits = vec![0.0; nc];
                let mut max_l = f64::NEG_INFINITY;
                let mut pred = 0usize;
                for c in 0..nc {
                    let mut l = p[lay.off_bcls + c];
                    for m in 0..dm {
                        l += ht[m] * p[lay.off_wcls + m * nc + c];
                    }
                    logits[c] = l;
                    if l > max_l {
                        max_l = l;
                        pred = c;
                    }
                }
                if pred == target {
                    n_correct += 1;
                }
                let sum_exp: f64 = logits.iter().map(|&l| (l - max_l).exp()).sum();
                let lse = max_l + sum_exp.ln();
                total_loss += lse - logits[target];

                if need_grad {
                    for c in 0..nc {
                        let prob = (logits[c] - lse).exp();
                        let dlogit = prob - if c == target { 1.0 } else { 0.0 };
                        grads[lay.off_bcls + c] += dlogit;
                        for m in 0..dm {
                            grads[lay.off_wcls + m * nc + c] += ht[m] * dlogit;
                            dh_out[t * dm + m] += dlogit * p[lay.off_wcls + m * nc + c];
                        }
                    }
                }
            }
        }

        let inv_n = if n_sup > 0 { 1.0 / (n_sup as f64) } else { 1.0 };
        total_loss *= inv_n;

        if !need_grad {
            return (total_loss, h_out, grads, n_correct, n_sup);
        }

        for v in dh_out.iter_mut() {
            *v *= inv_n;
        }
        for c in 0..nc {
            grads[lay.off_bcls + c] *= inv_n;
            for m in 0..dm {
                grads[lay.off_wcls + m * nc + c] *= inv_n;
            }
        }

        // Reverse-mode analytical backward pass
        let mut dx = dh_out.clone();
        let mut dy_st = vec![0.0; t_len * dm];
        for t in 0..t_len {
            let dht = &dh_out[t * dm..(t + 1) * dm];
            for row in 0..dm {
                let yv = y_st[t * dm + row];
                let mut sum = 0.0;
                for m in 0..dm {
                    grads[lay.off_wo + row * dm + m] += yv * dht[m];
                    sum += dht[m] * p[lay.off_wo + row * dm + m];
                }
                dy_st[t * dm + row] = sum;
            }
        }

        // y_st = Y_1 U_1^T
        let mut dy1 = vec![0.0; t_len * rv];
        let mut du1 = vec![0.0; dm * rv];
        for t in 0..t_len {
            for row in 0..dm {
                let dy = dy_st[t * dm + row];
                for a in 0..rv {
                    dy1[t * rv + a] += dy * u1[row * rv + a];
                    du1[row * rv + a] += dy * y1[t * rv + a];
                }
            }
        }

        // Y_1 = A V_1
        let mut dv1 = vec![0.0; t_len * rv];
        let mut dmask = vec![0.0; t_len * t_len];
        let mut dqm = [vec![0.0; t_len * rk], vec![0.0; t_len * rk], vec![0.0; t_len * rk]];
        let mut dkm = [vec![0.0; t_len * rk], vec![0.0; t_len * rk], vec![0.0; t_len * rk]];

        for t in 0..t_len {
            for s in 0..=t {
                let a_ts = attn[t * t_len + s];
                let mut da = 0.0;
                for a in 0..rv {
                    dv1[s * rv + a] += a_ts * dy1[t * rv + a];
                    da += dy1[t * rv + a] * v1[s * rv + a];
                }
                let v2 = f2[t * t_len + s];
                let v3 = f3[t * t_len + s];
                let v4 = f4[t * t_len + s];
                let m_ts = mask[t * t_len + s];

                let df2 = da * v3 * v4 * m_ts;
                let df3 = da * v2 * v4 * m_ts;
                let df4 = da * v2 * v3 * m_ts;
                dmask[t * t_len + s] = da * v2 * v3 * v4;

                for c in 0..rk {
                    dqm[0][t * rk + c] += df2 * km_norm[0][s * rk + c];
                    dkm[0][s * rk + c] += df2 * qm_norm[0][t * rk + c];
                    dqm[1][t * rk + c] += df3 * km_norm[1][s * rk + c];
                    dkm[1][s * rk + c] += df3 * qm_norm[1][t * rk + c];
                    dqm[2][t * rk + c] += df4 * km_norm[2][s * rk + c];
                    dkm[2][s * rk + c] += df4 * qm_norm[2][t * rk + c];
                }
            }
        }

        // Exact division-free decay derivative: M_{t, s} = M_{tau-1, s} * gamma[tau] * M_{t, tau}
        let mut dgamma = vec![0.0; t_len];
        for tau in 1..t_len {
            let mut sum = 0.0;
            for s in 0..tau {
                let m_left = mask[(tau - 1) * t_len + s];
                for t in tau..t_len {
                    sum += dmask[t * t_len + s] * m_left * mask[t * t_len + tau];
                }
            }
            dgamma[tau] = sum;
        }

        // Backprop through sphere normalizations & Stiefel projections
        let mut dq_pre = vec![0.0; t_len * dm];
        let mut dk_pre = vec![0.0; t_len * dm];
        let mut dv_pre = vec![0.0; t_len * dm];
        let mut du_modes = [vec![0.0; dm * rk], vec![0.0; dm * rk], vec![0.0; dm * rk]];

        for t in 0..t_len {
            let vp = &v_pre[t * dm..(t + 1) * dm];
            let qp = &q_pre[t * dm..(t + 1) * dm];
            let kp = &k_pre[t * dm..(t + 1) * dm];

            for row in 0..dm {
                let mut sv = 0.0;
                for a in 0..rv {
                    sv += dv1[t * rv + a] * u1[row * rv + a];
                    du1[row * rv + a] += vp[row] * dv1[t * rv + a];
                }
                dv_pre[t * dm + row] = sv;
            }

            for mode in 0..3 {
                let um = us[mode];
                let dqn_raw = normalize_bwd_f64(
                    &qm_norm[mode][t * rk..(t + 1) * rk],
                    qm_r[mode][t],
                    &dqm[mode][t * rk..(t + 1) * rk],
                );
                let dkn_raw = normalize_bwd_f64(
                    &km_norm[mode][t * rk..(t + 1) * rk],
                    km_r[mode][t],
                    &dkm[mode][t * rk..(t + 1) * rk],
                );
                for row in 0..dm {
                    let mut sq = 0.0;
                    let mut sk = 0.0;
                    for c in 0..rk {
                        let uval = um[row * rk + c];
                        sq += dqn_raw[c] * uval;
                        sk += dkn_raw[c] * uval;
                        du_modes[mode][row * rk + c] += qp[row] * dqn_raw[c] + kp[row] * dkn_raw[c];
                    }
                    dq_pre[t * dm + row] += sq;
                    dk_pre[t * dm + row] += sk;
                }
            }
        }

        // Backprop through Coupled Newton-Schulz Stiefel retractions!
        let dw1 = stiefel_newton_schulz_bwd(&tape1, &du1);
        let dw2 = stiefel_newton_schulz_bwd(&tape2, &du_modes[0]);
        let dw3 = stiefel_newton_schulz_bwd(&tape3, &du_modes[1]);
        let dw4 = stiefel_newton_schulz_bwd(&tape4, &du_modes[2]);
        grads[lay.off_w1..lay.off_w1 + dm * rv].copy_from_slice(&dw1);
        grads[lay.off_w2..lay.off_w2 + dm * rk].copy_from_slice(&dw2);
        grads[lay.off_w3..lay.off_w3 + dm * rk].copy_from_slice(&dw3);
        grads[lay.off_w4..lay.off_w4 + dm * rk].copy_from_slice(&dw4);

        // Backprop through Q/K/V/gamma linear projections and embeddings
        for t in 0..t_len {
            let xt = &x[t * dm..(t + 1) * dm];
            let gt = gamma[t];
            let dsg = dgamma[t] * gt * (1.0 - gt);
            grads[lay.off_bgamma] += dsg;

            for m in 0..dm {
                grads[lay.off_wgamma + m] += xt[m] * dsg;
                let mut dxm = dsg * p[lay.off_wgamma + m];
                let xm = xt[m];
                for j in 0..dm {
                    let dq = dq_pre[t * dm + j];
                    let dk = dk_pre[t * dm + j];
                    let dv = dv_pre[t * dm + j];
                    grads[lay.off_wq + m * dm + j] += xm * dq;
                    grads[lay.off_wk + m * dm + j] += xm * dk;
                    grads[lay.off_wv + m * dm + j] += xm * dv;
                    dxm += dq * p[lay.off_wq + m * dm + j]
                        + dk * p[lay.off_wk + m * dm + j]
                        + dv * p[lay.off_wv + m * dm + j];
                }
                dx[t * dm + m] += dxm;
            }
            let tok = tokens[t];
            for m in 0..dm {
                grads[lay.off_emb + tok * dm + m] += dx[t * dm + m];
            }
        }

        (total_loss, h_out, grads, n_correct, n_sup)
    }
}

// =============================================================================
// 5. Mandatory Verification Suite (`verify`)
// =============================================================================

pub struct VerifySummary {
    pub stiefel_qr_ortho_err: f64,
    pub stiefel_ns_ortho_err: f64,
    pub sym_gram_rank_rk6: usize,
    pub asym_gram_rank_rk6: usize,
    pub thm12_shifted_dual_vs_recurrent_max_diff: f32,
    pub dual_ridge_vs_primal_ridge_max_diff: f64,
    pub prop1_erased_max_norm: f32,
    pub prop1_retained_recall_pct: f64,
    pub multihop_3hop_recall_pct: f64,
    pub dd_explicit_vs_rank2_max_diff: f32,
    pub dd_wy_chunk16_vs_rank2_out_max_diff: f32,
    pub dd_wy_chunk16_vs_rank2_state_max_diff: f32,
    pub causality_stiefel_max_prefix_diff: f64,
    pub causality_dual_delta_max_prefix_diff: f64,
    pub grad_check_stiefel_max_rel_err: f64,
    pub grad_check_dual_delta_max_rel_err: f64,
    pub grad_check_qaks_max_rel_err: f64,
}

pub fn run_verify() -> VerifySummary {
    println!("================================================================================");
    println!("  Idea 2 Verification Suite: Stiefel 4D Tucker & Dual DeltaNet");
    println!("================================================================================");
    let mut rng = Rng::new(20261212);

    // -------------------------------------------------------------------------
    // Check 1: Stiefel Manifold Orthogonality & Symmetric vs Asymmetric Rank
    // -------------------------------------------------------------------------
    let w_test = randn_vec_f64(&mut rng, 64 * 10, 1.0);
    let u_qr = stiefel_retract_qr(&w_test, 64, 10);
    let (u_ns, _) = stiefel_newton_schulz_fwd(&w_test, 64, 10, 8);
    let qr_err = stiefel_orthogonality_error(&u_qr, 64, 10);
    let ns_err = stiefel_orthogonality_error(&u_ns, 64, 10);
    assert!(qr_err < 1e-12, "Stiefel QR retraction orthogonality failed: {qr_err}");
    assert!(ns_err < 1e-7, "Stiefel NS retraction orthogonality failed: {ns_err}");

    // Algebraic Subspace Capacity Theorem: for r_k = 6, Symmetric = binom(6+2, 3) = 56 vs Asymmetric = 6^3 = 216
    let rk_rank = 6usize;
    let n_probe = 300usize;
    let d_probe = 64usize;
    let probe_keys: Vec<f32> = (0..n_probe * d_probe)
        .map(|_| randn_f64(&mut rng) as f32)
        .collect();
    let mem_sym = StiefelTucker4D::new(d_probe, 8, rk_rank, true, false, false, true, &mut rng);
    let mem_asym = StiefelTucker4D::new(d_probe, 8, rk_rank, false, false, false, true, &mut rng);

    let build_cubic_gram = |mem: &StiefelTucker4D| -> Vec<f64> {
        let mut g = vec![0.0f64; n_probe * n_probe];
        let modes: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_probe)
            .map(|i| mem.project_key_modes(&probe_keys[i * d_probe..(i + 1) * d_probe]))
            .collect();
        for i in 0..n_probe {
            for j in 0..=i {
                let mut d2 = 0.0f64;
                let mut d3 = 0.0f64;
                let mut d4 = 0.0f64;
                for c in 0..rk_rank {
                    d2 += (modes[i].0[c] as f64) * (modes[j].0[c] as f64);
                    d3 += (modes[i].1[c] as f64) * (modes[j].1[c] as f64);
                    d4 += (modes[i].2[c] as f64) * (modes[j].2[c] as f64);
                }
                let val = d2 * d3 * d4;
                g[i * n_probe + j] = val;
                g[j * n_probe + i] = val;
            }
        }
        g
    };
    let sym_rank = numerical_gram_rank(&build_cubic_gram(&mem_sym), n_probe, 1e-7);
    let asym_rank = numerical_gram_rank(&build_cubic_gram(&mem_asym), n_probe, 1e-7);
    assert_eq!(sym_rank, 56, "Expected symmetric rank binom(8,3)=56, got {sym_rank}");
    assert_eq!(asym_rank, 216, "Expected asymmetric rank 6^3=216, got {asym_rank}");
    println!(
        "[PASS] Check 1 (Stiefel & Capacity): ||U_qr^T U_qr - I||_F = {:.2e}, ||U_ns^T U_ns - I||_F = {:.2e}, SymRank(r_k=6) = {} == C(8,3), AsymRank(r_k=6) = {} == 6^3",
        qr_err, ns_err, sym_rank, asym_rank
    );

    // -------------------------------------------------------------------------
    // Check 2: Theorem 1 & 2 — Shifted 4D Recurrent Core vs Parallel Dual-Form
    //          + Hadamard-Gram Dual-Ridge vs Primal r_k^3-D Ridge Equivalence
    // -------------------------------------------------------------------------
    let (d_thm, rv_thm, rk_thm, t_thm) = (64usize, 12usize, 6usize, 28usize);
    let mut mem_thm = StiefelTucker4D::new(d_thm, rv_thm, rk_thm, false, true, true, true, &mut rng);
    let q_seq: Vec<f32> = (0..t_thm * d_thm).map(|_| (randn_f64(&mut rng) * 0.5) as f32).collect();
    let k_seq: Vec<f32> = (0..t_thm * d_thm).map(|_| (randn_f64(&mut rng) * 0.5) as f32).collect();
    let v_seq: Vec<f32> = (0..t_thm * d_thm).map(|_| (randn_f64(&mut rng) * 0.5) as f32).collect();
    let decays: Vec<f32> = (0..t_thm).map(|_| 0.85 + 0.14 * rng.uniform_f32()).collect();

    let out_rec = mem_thm.recurrent_4d_forward(&q_seq, &k_seq, &v_seq, &decays, t_thm);
    let out_dual = mem_thm.parallel_causal_dual_forward(&q_seq, &k_seq, &v_seq, &decays, t_thm);
    let thm12_diff = out_rec
        .iter()
        .zip(out_dual.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        thm12_diff < 1e-5,
        "Theorem 1/2 equivalence failed: max_abs_diff = {thm12_diff}"
    );

    // Verify Hadamard-Gram Dual-Ridge vs Primal F x F Woodbury Ridge
    let (d_dr, rv_dr, rk_dr, n_dr, lam_dr) = (48usize, 8usize, 4usize, 24usize, 1e-2f64);
    let mut mem_dr = StiefelTucker4D::new(d_dr, rv_dr, rk_dr, false, false, true, true, &mut rng);
    let k_dr: Vec<f32> = (0..n_dr * d_dr).map(|_| randn_f64(&mut rng) as f32).collect();
    let v_dr: Vec<f32> = (0..n_dr * d_dr).map(|_| randn_f64(&mut rng) as f32).collect();
    mem_dr.store_hadamard_gram_dual_ridge(&k_dr, &v_dr, n_dr, lam_dr);

    // Primal F = r_k^3 = 64 solve: (Phi^T Phi + lambda I_F) M^T = Phi^T V_1
    let f_dr = mem_dr.feat_dim();
    let mut ptp = vec![0.0f64; f_dr * f_dr];
    let mut ptv = vec![0.0f64; f_dr * rv_dr];
    for i in 0..n_dr {
        let phi: Vec<f64> = mem_dr
            .cubic_feature(&k_dr[i * d_dr..(i + 1) * d_dr])
            .iter()
            .map(|&x| x as f64)
            .collect();
        let pv1: Vec<f64> = mem_dr
            .project_frame(&v_dr[i * d_dr..(i + 1) * d_dr], &mem_dr.u1, rv_dr)
            .iter()
            .map(|&x| x as f64)
            .collect();
        for r in 0..f_dr {
            for c in 0..f_dr {
                ptp[r * f_dr + c] += phi[r] * phi[c];
            }
            for a in 0..rv_dr {
                ptv[r * rv_dr + a] += phi[r] * pv1[a];
            }
        }
    }
    let mt_primal = cholesky_solve_spd(&ptp, &ptv, f_dr, rv_dr, lam_dr);
    let mut ridge_diff = 0.0f64;
    for a in 0..rv_dr {
        for f in 0..f_dr {
            let diff = (mem_dr.core[a * f_dr + f] as f64 - mt_primal[f * rv_dr + a]).abs();
            if diff > ridge_diff {
                ridge_diff = diff;
            }
        }
    }
    assert!(ridge_diff < 1e-5, "Dual-Ridge vs Primal-Ridge mismatch: {ridge_diff}");
    println!(
        "[PASS] Check 2 (Theorem 1 & 2): Shifted 4D Recurrent vs Parallel Dual max_abs_diff = {:.3e} (< 1e-5); Hadamard Dual-Ridge vs Primal Ridge diff = {:.3e}",
        thm12_diff, ridge_diff
    );

    // -------------------------------------------------------------------------
    // Check 3: Proposition 1 — Exact 1-Step Orthogonal Subspace Erasure
    //          + O(1) 3-Hop Compositional Retrieval
    // -------------------------------------------------------------------------
    let (d_er, rv_er, rk_er, n_er, m_erase) = (128usize, 24usize, 8usize, 128usize, 16usize);
    let mut mem_er = StiefelTucker4D::new(d_er, rv_er, rk_er, false, false, true, true, &mut rng);
    let mut keys_er = vec![0.0f32; n_er * d_er];
    let mut vals_er = vec![0.0f32; n_er * d_er];
    for i in 0..n_er {
        let kv: Vec<f32> = (0..d_er).map(|_| randn_f64(&mut rng) as f32).collect();
        let vv: Vec<f32> = (0..d_er).map(|_| randn_f64(&mut rng) as f32).collect();
        keys_er[i * d_er..(i + 1) * d_er].copy_from_slice(&normalize_f32(&kv, 1e-12));
        vals_er[i * d_er..(i + 1) * d_er].copy_from_slice(&normalize_f32(&vv, 1e-12));
    }
    mem_er.align_value_frame(&vals_er, n_er);
    mem_er.store_hadamard_gram_dual_ridge(&keys_er, &vals_er, n_er, 1e-7);

    // Erase the first m_erase = 16 target keys in 1 step
    mem_er.erase_subspace_1step(&keys_er[0..m_erase * d_er], m_erase);

    let mut max_erased_norm = 0.0f32;
    for i in 0..m_erase {
        let y1 = mem_er.query_rv(&keys_er[i * d_er..(i + 1) * d_er]);
        let norm = y1.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if norm > max_erased_norm {
            max_erased_norm = norm;
        }
    }
    assert!(
        max_erased_norm < 1e-6,
        "Proposition 1 erasure residual too high: {max_erased_norm}"
    );

    let mut retained_hits = 0usize;
    let n_retained = n_er - m_erase;
    for i in m_erase..n_er {
        let pred_v1 = mem_er.query_rv(&keys_er[i * d_er..(i + 1) * d_er]);
        let pred_n = normalize_f32(&pred_v1, 1e-12);
        let mut best_j = 0usize;
        let mut best_cos = f32::NEG_INFINITY;
        for j in 0..n_er {
            let cand_v1 = normalize_f32(
                &mem_er.project_frame(&vals_er[j * d_er..(j + 1) * d_er], &mem_er.u1, rv_er),
                1e-12,
            );
            let cos: f32 = pred_n.iter().zip(cand_v1.iter()).map(|(&a, &b)| a * b).sum();
            if cos > best_cos {
                best_cos = cos;
                best_j = j;
            }
        }
        if best_j == i {
            retained_hits += 1;
        }
    }
    let retained_pct = 100.0 * (retained_hits as f64) / (n_retained as f64);
    assert!(
        (retained_pct - 100.0).abs() < 1e-9,
        "Proposition 1 retained recall < 100%: {retained_pct}%"
    );

    // O(1) 3-Hop Compositional Chain Retrieval: 24 disjoint 3-hop chains (72 directed edges in single 4D core!)
    let n_chains = 24usize;
    let n_nodes = n_chains * 4;
    let mut mem_hop = StiefelTucker4D::new(128, 32, 8, false, false, true, true, &mut rng);
    // Construct nodes inside span(U_1) so multi-hop outputs land cleanly on intermediate keys!
    let mut nodes = vec![0.0f32; n_nodes * 128];
    for idx in 0..n_nodes {
        let z: Vec<f32> = (0..32).map(|_| randn_f64(&mut rng) as f32).collect();
        let zn = normalize_f32(&z, 1e-12);
        let emb = mem_hop.reconstruct_d(&zn);
        nodes[idx * 128..(idx + 1) * 128].copy_from_slice(&emb);
    }
    let n_edges = n_chains * 3;
    let mut edge_k = vec![0.0f32; n_edges * 128];
    let mut edge_v = vec![0.0f32; n_edges * 128];
    for c in 0..n_chains {
        for h in 0..3 {
            let e = c * 3 + h;
            let src = c * 4 + h;
            let dst = c * 4 + h + 1;
            edge_k[e * 128..(e + 1) * 128].copy_from_slice(&nodes[src * 128..(src + 1) * 128]);
            edge_v[e * 128..(e + 1) * 128].copy_from_slice(&nodes[dst * 128..(dst + 1) * 128]);
        }
    }
    mem_hop.store_hadamard_gram_dual_ridge(&edge_k, &edge_v, n_edges, 1e-7);
    let mut hop_hits = 0usize;
    for c in 0..n_chains {
        let q0 = &nodes[(c * 4) * 128..(c * 4 + 1) * 128];
        let y_3hop = mem_hop.query_multihop(q0, 3);
        let yn = normalize_f32(&y_3hop, 1e-12);
        let mut best_node = 0usize;
        let mut best_sim = f32::NEG_INFINITY;
        for cand in 0..n_nodes {
            let cn = &nodes[cand * 128..(cand + 1) * 128];
            let sim: f32 = yn.iter().zip(cn.iter()).map(|(&a, &b)| a * b).sum();
            if sim > best_sim {
                best_sim = sim;
                best_node = cand;
            }
        }
        if best_node == c * 4 + 3 {
            hop_hits += 1;
        }
    }
    let hop_pct = 100.0 * (hop_hits as f64) / (n_chains as f64);
    assert!((hop_pct - 100.0).abs() < 1e-9, "3-hop recall < 100%: {hop_pct}%");
    println!(
        "[PASS] Check 3 (Proposition 1 & Multi-Hop): max_erased_norm ||M' phi(k_e)|| = {:.3e} (< 1e-6), Retained Recall = {:.1}% ({}/{}), O(1) 3-Hop Recall = {:.1}%",
        max_erased_norm, retained_pct, retained_hits, n_retained, hop_pct
    );

    // -------------------------------------------------------------------------
    // Check 4: Dual DeltaNet Two-Sided Compact WY (C=16) vs Rank-2 Recurrence
    // -------------------------------------------------------------------------
    let (t_dd, dk_dd, dv_dd) = (48usize, 16usize, 20usize);
    let mut q_dd = vec![0.0f32; t_dd * dk_dd];
    let mut k_dd = vec![0.0f32; t_dd * dk_dd];
    let mut vh_dd = vec![0.0f32; t_dd * dv_dd];
    let mut alpha_dd = vec![0.0f32; t_dd * dk_dd];
    let mut beta_dd = vec![0.0f32; t_dd];
    let mut gamma_dd = vec![0.0f32; t_dd];
    let mut eta_dd = vec![0.0f32; t_dd];
    for t in 0..t_dd {
        let qr: Vec<f32> = (0..dk_dd).map(|_| randn_f64(&mut rng) as f32).collect();
        let kr: Vec<f32> = (0..dk_dd).map(|_| randn_f64(&mut rng) as f32).collect();
        let vr: Vec<f32> = (0..dv_dd).map(|_| randn_f64(&mut rng) as f32).collect();
        q_dd[t * dk_dd..(t + 1) * dk_dd].copy_from_slice(&normalize_f32(&qr, 1e-12));
        k_dd[t * dk_dd..(t + 1) * dk_dd].copy_from_slice(&normalize_f32(&kr, 1e-12));
        vh_dd[t * dv_dd..(t + 1) * dv_dd].copy_from_slice(&normalize_f32(&vr, 1e-12));
        for d in 0..dk_dd {
            alpha_dd[t * dk_dd + d] = 0.82 + 0.17 * rng.uniform_f32();
        }
        beta_dd[t] = 0.3 + 0.9 * rng.uniform_f32();
        gamma_dd[t] = 0.2 + 0.7 * rng.uniform_f32();
        eta_dd[t] = 0.4 + 0.8 * rng.uniform_f32();
    }
    let s_m_dd: Vec<f32> = (0..dv_dd).map(|_| randn_f64(&mut rng) as f32).collect();
    let dd_inp = DualDeltaSeqInputs {
        seq_len: t_dd,
        d_k: dk_dd,
        d_v: dv_dd,
        q: q_dd,
        k: k_dd,
        v_hat: vh_dd,
        alpha: alpha_dd,
        beta: beta_dd,
        gamma: gamma_dd,
        eta: eta_dd,
        s_m: s_m_dd,
    };

    let (out_exp, st_exp) = dual_deltanet_explicit_forward(&dd_inp);
    let (out_r2, st_r2) = dual_deltanet_rank2_forward(&dd_inp);
    let (out_wy, st_wy) = dual_deltanet_chunkwise_wy_forward(&dd_inp, 16);

    let max_diff_slice = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let exp_vs_r2 = max_diff_slice(&out_exp, &out_r2).max(max_diff_slice(&st_exp, &st_r2));
    let wy_vs_r2_out = max_diff_slice(&out_wy, &out_r2);
    let wy_vs_r2_state = max_diff_slice(&st_wy, &st_r2);
    assert!(exp_vs_r2 < 1e-5, "Explicit vs Rank-2 mismatch: {exp_vs_r2}");
    assert!(wy_vs_r2_out < 1e-5, "Compact WY (C=16) vs Rank-2 output mismatch: {wy_vs_r2_out}");
    assert!(wy_vs_r2_state < 1e-5, "Compact WY (C=16) vs Rank-2 state mismatch: {wy_vs_r2_state}");
    println!(
        "[PASS] Check 4 (Dual DeltaNet WY C=16): Explicit vs Rank-2 = {:.3e}, WY(C=16) vs Rank-2 out = {:.3e}, state = {:.3e} (< 1e-5)",
        exp_vs_r2, wy_vs_r2_out, wy_vs_r2_state
    );

    // -------------------------------------------------------------------------
    // Check 5: Strict Future-Perturbation Causality Check (< 1e-6)
    // -------------------------------------------------------------------------
    let vocab_c = 24usize;
    let t_caus = 20usize;
    let split = t_caus / 2;
    let toks_a: Vec<usize> = (0..t_caus).map(|i| (i * 7 + 3) % vocab_c).collect();
    let mut toks_b = toks_a.clone();
    for i in split..t_caus {
        toks_b[i] = (toks_a[i] + 11) % vocab_c;
    }
    let dummy_targets = vec![None; t_caus];

    let st_model_c = TrainableStiefelTuckerModel::new(vocab_c, 16, 4, 3, 8, &mut rng);
    let (_, h_st_a, _, _, _) = st_model_c.forward_and_backward(&toks_a, &dummy_targets, false);
    let (_, h_st_b, _, _, _) = st_model_c.forward_and_backward(&toks_b, &dummy_targets, false);
    let caus_st = h_st_a[0..split * 16]
        .iter()
        .zip(h_st_b[0..split * 16].iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    let dd_model_c = TrainableDeltaModel::new(DeltaLayerMode::DualDeltaNet, vocab_c, 16, 6, 8, 8, &mut rng);
    let (_, h_dd_a, _, _, _) = dd_model_c.forward_and_backward(&toks_a, &dummy_targets, false);
    let (_, h_dd_b, _, _, _) = dd_model_c.forward_and_backward(&toks_b, &dummy_targets, false);
    let caus_dd = h_dd_a[0..split * 16]
        .iter()
        .zip(h_dd_b[0..split * 16].iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    assert!(caus_st < 1e-6, "Stiefel-Tucker causality violated: {caus_st}");
    assert!(caus_dd < 1e-6, "Dual DeltaNet causality violated: {caus_dd}");
    println!(
        "[PASS] Check 5 (Strict Causality): Stiefel-Tucker max_prefix_diff = {:.3e}, Dual DeltaNet max_prefix_diff = {:.3e} (< 1e-6)",
        caus_st, caus_dd
    );

    // -------------------------------------------------------------------------
    // Check 6: Analytical vs Central Finite-Difference Gradient Check (< 2e-2)
    // -------------------------------------------------------------------------
    let toks_g = vec![1usize, 4, 2, 7, 3, 5, 0, 6];
    let targs_g = vec![None, None, Some(2), None, Some(4), None, Some(1), Some(3)];
    let eps_fd = 1e-6f64;

    // 6a. Trainable 4D Stiefel-Tucker (including backprop through Coupled Newton-Schulz!)
    let mut st_g = TrainableStiefelTuckerModel::new(10, 8, 3, 2, 5, &mut rng);
    let (_, _, grads_st, _, _) = st_g.forward_and_backward(&toks_g, &targs_g, true);
    let mut max_rel_st = 0.0f64;
    for idx in 0..st_g.params.len() {
        let orig = st_g.params[idx];
        st_g.params[idx] = orig + eps_fd;
        let (lp, _, _, _, _) = st_g.forward_and_backward(&toks_g, &targs_g, false);
        st_g.params[idx] = orig - eps_fd;
        let (lm, _, _, _, _) = st_g.forward_and_backward(&toks_g, &targs_g, false);
        st_g.params[idx] = orig;

        let g_fd = (lp - lm) / (2.0 * eps_fd);
        let g_an = grads_st[idx];
        let denom = g_an.abs().max(g_fd.abs()).max(1e-5);
        let rel = (g_an - g_fd).abs() / denom;
        if rel > max_rel_st {
            max_rel_st = rel;
        }
    }

    // 6b. Trainable Dual DeltaNet (2-sided A_t + B_t + channel-gated selector s_m)
    let mut dd_g = TrainableDeltaModel::new(DeltaLayerMode::DualDeltaNet, 10, 8, 4, 6, 5, &mut rng);
    let (_, _, grads_dd, _, _) = dd_g.forward_and_backward(&toks_g, &targs_g, true);
    let mut max_rel_dd = 0.0f64;
    for idx in 0..dd_g.params.len() {
        let orig = dd_g.params[idx];
        dd_g.params[idx] = orig + eps_fd;
        let (lp, _, _, _, _) = dd_g.forward_and_backward(&toks_g, &targs_g, false);
        dd_g.params[idx] = orig - eps_fd;
        let (lm, _, _, _, _) = dd_g.forward_and_backward(&toks_g, &targs_g, false);
        dd_g.params[idx] = orig;

        let g_fd = (lp - lm) / (2.0 * eps_fd);
        let g_an = grads_dd[idx];
        let denom = g_an.abs().max(g_fd.abs()).max(1e-5);
        let rel = (g_an - g_fd).abs() / denom;
        if rel > max_rel_dd {
            max_rel_dd = rel;
        }
    }

    // 6c. Trainable Role2-Rotation (QAKS-Both Givens control)
    let mut qaks_g = TrainableDeltaModel::new(DeltaLayerMode::Role2RotationQaksBoth, 10, 8, 4, 6, 5, &mut rng);
    let (_, _, grads_qaks, _, _) = qaks_g.forward_and_backward(&toks_g, &targs_g, true);
    let mut max_rel_qaks = 0.0f64;
    for idx in 0..qaks_g.params.len() {
        let orig = qaks_g.params[idx];
        qaks_g.params[idx] = orig + eps_fd;
        let (lp, _, _, _, _) = qaks_g.forward_and_backward(&toks_g, &targs_g, false);
        qaks_g.params[idx] = orig - eps_fd;
        let (lm, _, _, _, _) = qaks_g.forward_and_backward(&toks_g, &targs_g, false);
        qaks_g.params[idx] = orig;

        let g_fd = (lp - lm) / (2.0 * eps_fd);
        let g_an = grads_qaks[idx];
        let denom = g_an.abs().max(g_fd.abs()).max(1e-5);
        let rel = (g_an - g_fd).abs() / denom;
        if rel > max_rel_qaks {
            max_rel_qaks = rel;
        }
    }

    assert!(max_rel_st < 2e-2, "Stiefel-Tucker gradient check failed: {max_rel_st}");
    assert!(max_rel_dd < 2e-2, "Dual DeltaNet gradient check failed: {max_rel_dd}");
    assert!(max_rel_qaks < 2e-2, "QAKS-Both gradient check failed: {max_rel_qaks}");
    println!(
        "[PASS] Check 6 (Analytical vs FD Gradients): Stiefel-Tucker (w/ NS) max_rel_err = {:.3e}, Dual DeltaNet = {:.3e}, QAKS-Both = {:.3e} (< 2e-2)",
        max_rel_st, max_rel_dd, max_rel_qaks
    );

    VerifySummary {
        stiefel_qr_ortho_err: qr_err,
        stiefel_ns_ortho_err: ns_err,
        sym_gram_rank_rk6: sym_rank,
        asym_gram_rank_rk6: asym_rank,
        thm12_shifted_dual_vs_recurrent_max_diff: thm12_diff,
        dual_ridge_vs_primal_ridge_max_diff: ridge_diff,
        prop1_erased_max_norm: max_erased_norm,
        prop1_retained_recall_pct: retained_pct,
        multihop_3hop_recall_pct: hop_pct,
        dd_explicit_vs_rank2_max_diff: exp_vs_r2,
        dd_wy_chunk16_vs_rank2_out_max_diff: wy_vs_r2_out,
        dd_wy_chunk16_vs_rank2_state_max_diff: wy_vs_r2_state,
        causality_stiefel_max_prefix_diff: caus_st,
        causality_dual_delta_max_prefix_diff: caus_dd,
        grad_check_stiefel_max_rel_err: max_rel_st,
        grad_check_dual_delta_max_rel_err: max_rel_dd,
        grad_check_qaks_max_rel_err: max_rel_qaks,
    }
}

// =============================================================================
// 6. Empirical Benchmarks (`bench`)
//    - Experiment A: Equal-Memory Correlated Embedding Recall Shootout (D=128)
//    - Experiment B: Trainable Over-Saturated & Multi-Overwrite Recall Shootout
// =============================================================================

pub struct ExpARow {
    pub n_needles: usize,
    pub mean_key_cos: f64,
    pub linear_attn_2d_pct: f64,
    pub deltanet_2d_pct: f64,
    pub sym_tucker_4d_hebb_pct: f64,
    pub sym_tucker_4d_ridge_pct: f64,
    pub asym_stiefel_4d_hebb_pct: f64,
    pub asym_stiefel_4d_dual_ridge_pct: f64,
}

pub struct ExpBModelResult {
    pub task_name: &'static str,
    pub model_name: &'static str,
    pub n_params: usize,
    pub state_floats: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub test_recall_pct: f64,
    pub secondary_metric_pct: f64,
}

pub struct BenchSummary {
    pub exp_a_d: usize,
    pub exp_a_2d_state_floats: usize,
    pub exp_a_4d_rv: usize,
    pub exp_a_4d_rk: usize,
    pub exp_a_4d_state_floats: usize,
    pub exp_a_rows: Vec<ExpARow>,
    pub exp_b_results: Vec<ExpBModelResult>,
    pub elapsed_secs: f64,
}

fn nearest_neighbor_recall_d128(preds: &[f32], values: &[f32], n: usize, d: usize) -> f64 {
    // Normalize candidate values once
    let mut v_norm = vec![0.0f32; n * d];
    for j in 0..n {
        let vn = normalize_f32(&values[j * d..(j + 1) * d], 1e-12);
        v_norm[j * d..(j + 1) * d].copy_from_slice(&vn);
    }
    let mut hits = 0usize;
    for i in 0..n {
        let pn = normalize_f32(&preds[i * d..(i + 1) * d], 1e-12);
        let mut best_j = 0usize;
        let mut best_cos = f32::NEG_INFINITY;
        for j in 0..n {
            let vj = &v_norm[j * d..(j + 1) * d];
            let mut dot = 0.0f32;
            for c in 0..d {
                dot += pn[c] * vj[c];
            }
            if dot > best_cos {
                best_cos = dot;
                best_j = j;
            }
        }
        if best_j == i {
            hits += 1;
        }
    }
    100.0 * (hits as f64) / (n as f64)
}

fn run_experiment_a(rng: &mut Rng) -> (usize, usize, usize, usize, usize, Vec<ExpARow>) {
    let d = 128usize;
    let state_2d = d * d; // 16,384 floats
    // Equal/strictly-smaller 4D Tucker state: r_v = 22, r_k = 9 => 22 * 9^3 = 16,038 <= 16,384 floats!
    // Symmetric subspace cap: binom(9+2, 3) = 165 vs Asymmetric capacity: 9^3 = 729 (> 512 = 4x D!)
    let (r_v, r_k) = (22usize, 9usize);
    let state_4d = r_v * r_k * r_k * r_k;
    let needles_list = [64usize, 128, 256, 512];
    let n_trials = 12usize;

    println!("\n--------------------------------------------------------------------------------");
    println!(
        "  Experiment A: Equal-Memory Anisotropic Cone Recall Shootout (D={}, 2D={} floats vs 4D={}x{}^3={} floats)",
        d, state_2d, r_v, r_k, state_4d
    );
    println!("--------------------------------------------------------------------------------");
    println!(
        "{:<8} | {:<9} | {:<11} | {:<11} | {:<13} | {:<13} | {:<14} | {:<15}",
        "Needles", "MeanCos", "2D LinAttn", "2D DeltaNet", "Sym4D Hebb", "Sym4D Ridge", "Asym4D Hebb", "Asym4D DualRidge"
    );

    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    let mut rows = Vec::new();
    for &n in &needles_list {
        let mut acc_cos = 0.0;
        let mut acc_lin2d = 0.0;
        let mut acc_delta2d = 0.0;
        let mut acc_sym_hebb = 0.0;
        let mut acc_sym_ridge = 0.0;
        let mut acc_asym_hebb = 0.0;
        let mut acc_asym_ridge = 0.0;

        for _trial in 0..n_trials {
            // Random orthogonal basis Q_env in O(128) for power-law anisotropic key cone
            let q_env = stiefel_retract_qr(&randn_vec_f64(rng, d * d, 1.0), d, d);
            let q_val = stiefel_retract_qr(&randn_vec_f64(rng, d * d, 1.0), d, d);
            let mu_raw: Vec<f32> = (0..d).map(|_| randn_f64(rng) as f32).collect();
            let mu = normalize_f32(&mu_raw, 1e-12);

            let key_spec: Vec<f64> = (0..d).map(|i| ((i + 1) as f64).powf(-0.70)).collect();
            let ks_rms = (key_spec.iter().map(|&s| s * s).sum::<f64>() / (d as f64)).sqrt();
            let val_spec: Vec<f64> = (0..d).map(|i| ((i + 1) as f64).powf(-0.55)).collect();
            let vs_rms = (val_spec.iter().map(|&s| s * s).sum::<f64>() / (d as f64)).sqrt();

            let mut keys = vec![0.0f32; n * d];
            let mut values = vec![0.0f32; n * d];
            for idx in 0..n {
                let zk = randn_vec_f64(rng, d, 1.0);
                let zv = randn_vec_f64(rng, d, 1.0);
                let mut k_vec = vec![0.0f32; d];
                let mut v_vec = vec![0.0f32; d];
                for row in 0..d {
                    let mut sk = 0.0f64;
                    let mut sv = 0.0f64;
                    for c in 0..d {
                        sk += q_env[row * d + c] * (key_spec[c] / ks_rms) * zk[c];
                        sv += q_val[row * d + c] * (val_spec[c] / vs_rms) * zv[c];
                    }
                    // Unit-variance anisotropic perturbation + 0.65 cone bias => MeanCos ~ 0.30
                    k_vec[row] = 0.65 * mu[row] + ((sk * inv_sqrt_d) as f32);
                    v_vec[row] = (sv * inv_sqrt_d) as f32;
                }
                keys[idx * d..(idx + 1) * d].copy_from_slice(&normalize_f32(&k_vec, 1e-12));
                values[idx * d..(idx + 1) * d].copy_from_slice(&normalize_f32(&v_vec, 1e-12));
            }

            // Sample mean pairwise key cosine
            let mut cos_sum = 0.0f64;
            let mut cos_cnt = 0usize;
            for i in 0..n.min(48) {
                for j in (i + 1)..n.min(48) {
                    let mut dot = 0.0f32;
                    for c in 0..d {
                        dot += keys[i * d + c] * keys[j * d + c];
                    }
                    cos_sum += dot as f64;
                    cos_cnt += 1;
                }
            }
            acc_cos += cos_sum / (cos_cnt as f64);

            // 1. 2D Linear Attention (S = sum_i v_i k_i^T, 16,384 floats)
            let mut s_lin = vec![0.0f32; d * d];
            for idx in 0..n {
                let ki = &keys[idx * d..(idx + 1) * d];
                let vi = &values[idx * d..(idx + 1) * d];
                for r in 0..d {
                    let vr = vi[r];
                    let srow = &mut s_lin[r * d..(r + 1) * d];
                    for c in 0..d {
                        srow[c] += vr * ki[c];
                    }
                }
            }
            let mut preds_lin = vec![0.0f32; n * d];
            for idx in 0..n {
                let qi = &keys[idx * d..(idx + 1) * d];
                for r in 0..d {
                    let srow = &s_lin[r * d..(r + 1) * d];
                    let mut sum = 0.0f32;
                    for c in 0..d {
                        sum += srow[c] * qi[c];
                    }
                    preds_lin[idx * d + r] = sum;
                }
            }
            acc_lin2d += nearest_neighbor_recall_d128(&preds_lin, &values, n, d);

            // 2. 2D DeltaNet (S_i = S_{i-1}(I - beta k_i k_i^T) + beta v_i k_i^T, beta = 1.0, 16,384 floats)
            let mut s_delta = vec![0.0f32; d * d];
            for idx in 0..n {
                let ki = &keys[idx * d..(idx + 1) * d];
                let vi = &values[idx * d..(idx + 1) * d];
                for r in 0..d {
                    let srow = &mut s_delta[r * d..(r + 1) * d];
                    let mut sk = 0.0f32;
                    for c in 0..d {
                        sk += srow[c] * ki[c];
                    }
                    let diff = vi[r] - sk;
                    for c in 0..d {
                        srow[c] += diff * ki[c];
                    }
                }
            }
            let mut preds_delta = vec![0.0f32; n * d];
            for idx in 0..n {
                let qi = &keys[idx * d..(idx + 1) * d];
                for r in 0..d {
                    let srow = &s_delta[r * d..(r + 1) * d];
                    let mut sum = 0.0f32;
                    for c in 0..d {
                        sum += srow[c] * qi[c];
                    }
                    preds_delta[idx * d + r] = sum;
                }
            }
            acc_delta2d += nearest_neighbor_recall_d128(&preds_delta, &values, n, d);

            // 3 & 4. Symmetric 4D Tucker (U2 = U3 = U4, 16,038 floats) — Hebbian & Dual-Ridge
            let mut sym_mem = StiefelTucker4D::new(d, r_v, r_k, true, false, true, true, rng);
            sym_mem.align_value_frame(&values, n);
            sym_mem.store_hebbian(&keys, &values, n);
            let mut preds_sym_hebb = vec![0.0f32; n * d];
            for idx in 0..n {
                let y = sym_mem.query(&keys[idx * d..(idx + 1) * d]);
                preds_sym_hebb[idx * d..(idx + 1) * d].copy_from_slice(&y);
            }
            acc_sym_hebb += nearest_neighbor_recall_d128(&preds_sym_hebb, &values, n, d);

            sym_mem.store_hadamard_gram_dual_ridge(&keys, &values, n, 1e-4);
            let mut preds_sym_ridge = vec![0.0f32; n * d];
            for idx in 0..n {
                let y = sym_mem.query(&keys[idx * d..(idx + 1) * d]);
                preds_sym_ridge[idx * d..(idx + 1) * d].copy_from_slice(&y);
            }
            acc_sym_ridge += nearest_neighbor_recall_d128(&preds_sym_ridge, &values, n, d);

            // 5 & 6. Asymmetric 4D Stiefel-Tucker (U2 != U3 != U4, 16,038 floats) — Hebbian & Hadamard Dual-Ridge
            let mut asym_mem = StiefelTucker4D::new(d, r_v, r_k, false, false, true, true, rng);
            asym_mem.u1.copy_from_slice(&sym_mem.u1);
            asym_mem.store_hebbian(&keys, &values, n);
            let mut preds_asym_hebb = vec![0.0f32; n * d];
            for idx in 0..n {
                let y = asym_mem.query(&keys[idx * d..(idx + 1) * d]);
                preds_asym_hebb[idx * d..(idx + 1) * d].copy_from_slice(&y);
            }
            acc_asym_hebb += nearest_neighbor_recall_d128(&preds_asym_hebb, &values, n, d);

            asym_mem.store_hadamard_gram_dual_ridge(&keys, &values, n, 1e-5);
            let mut preds_asym_ridge = vec![0.0f32; n * d];
            for idx in 0..n {
                let y = asym_mem.query(&keys[idx * d..(idx + 1) * d]);
                preds_asym_ridge[idx * d..(idx + 1) * d].copy_from_slice(&y);
            }
            acc_asym_ridge += nearest_neighbor_recall_d128(&preds_asym_ridge, &values, n, d);
        }

        let inv_t = 1.0 / (n_trials as f64);
        let row = ExpARow {
            n_needles: n,
            mean_key_cos: acc_cos * inv_t,
            linear_attn_2d_pct: acc_lin2d * inv_t,
            deltanet_2d_pct: acc_delta2d * inv_t,
            sym_tucker_4d_hebb_pct: acc_sym_hebb * inv_t,
            sym_tucker_4d_ridge_pct: acc_sym_ridge * inv_t,
            asym_stiefel_4d_hebb_pct: acc_asym_hebb * inv_t,
            asym_stiefel_4d_dual_ridge_pct: acc_asym_ridge * inv_t,
        };
        println!(
            "{:<8} | {:<9.3} | {:>10.1}% | {:>10.1}% | {:>12.1}% | {:>12.1}% | {:>13.1}% | {:>14.1}%",
            row.n_needles,
            row.mean_key_cos,
            row.linear_attn_2d_pct,
            row.deltanet_2d_pct,
            row.sym_tucker_4d_hebb_pct,
            row.sym_tucker_4d_ridge_pct,
            row.asym_stiefel_4d_hebb_pct,
            row.asym_stiefel_4d_dual_ridge_pct
        );
        rows.push(row);
    }

    (d, state_2d, r_v, r_k, state_4d, rows)
}

/// Generate a batch item for Experiment B1: Over-Saturated Multi-Query Associative Recall.
/// Vocabulary: keys 0..n_keys, values n_keys..(n_keys + n_vals).
/// Sequence: n_pairs distinct key-value pairs [k_1, v_1, ..., k_P, v_P] followed by n_queries prompts [q_1, DUMMY, ...],
/// where target at DUMMY position (immediately after q_m) is v(q_m) in 0..n_vals!
/// Wait: even cleaner causal next-token prediction: at token q_m itself, the model sees q_m and predicts v(q_m) directly!
fn sample_oversaturated_mqar(
    n_keys: usize,
    n_vals: usize,
    n_pairs: usize,
    n_queries: usize,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<Option<usize>>) {
    // Fisher-Yates shuffle of keys 0..n_keys
    let mut perm: Vec<usize> = (0..n_keys).collect();
    for i in (1..n_keys).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let chosen_keys = &perm[0..n_pairs];
    let mut vals = vec![0usize; n_pairs];
    let mut tokens = Vec::with_capacity(2 * n_pairs + n_queries);
    let mut targets = Vec::with_capacity(2 * n_pairs + n_queries);

    for i in 0..n_pairs {
        let v = (rng.next_u64() as usize) % n_vals;
        vals[i] = v;
        tokens.push(chosen_keys[i]);
        targets.push(None);
        tokens.push(n_keys + v);
        targets.push(None);
    }

    // Query tokens: model receives key token (shifted by +n_keys+n_vals so query role is distinct from write role!)
    //Wait: using distinct query tokens Q_k = n_keys + n_vals + k vs raw key token k:
    //wait - if the token is just k itself, at write step [k_i, v_i], k_i arrives BEFORE v_i!
    //Aha!! Look at causal ordering: if stream is [k_i, v_i], when v_i arrives at step 2i+1,
    //a 1-layer causal token-level model without ShortConv only sees v_i at step 2i+1, NOT k_i, UNLESS:
    //  either each binding is a fused (key, val) token OR a 2-tap causal conv / key-value pair token, OR
    //  write token is compound token `BIND(k, v)` (or embedding e(k) + e(v))!
    //WAIT A SECOND! What a crucial observation! Let's check that!
    //In a 1-layer attention/RNN without causal conv1d (where x_t = Emb[tok_t]), if k_i is at t=2i and v_i is at t=2i+1,
    //then at t=2i+1, x_{2i+1} ONLY depends on v_i — it has ZERO information about which key k_i preceded it!
    //Whereas if write tokens encode the `(k, v)` binding (vocab index `k * n_vals + v`, and query tokens are `n_keys * n_vals + k`),
    //then a 1-layer sequence mixer directly projects `W_K x_t -> k_i` and `W_V x_t -> v_i` on write tokens,
    //and `W_Q x_t -> q_k` (with `beta_t, eta_t -> 0`!) on query tokens!
    let query_offset = n_keys * n_vals;
    tokens.clear();
    targets.clear();
    for i in 0..n_pairs {
        tokens.push(chosen_keys[i] * n_vals + vals[i]);
        targets.push(None);
    }
    for q in 0..n_queries {
        let idx = (q * 3 + (rng.next_u64() as usize)) % n_pairs;
        tokens.push(query_offset + chosen_keys[idx]);
        targets.push(Some(vals[idx]));
    }
    (tokens, targets)
}

/// Generate a sequence for Experiment B2: Exclusive-Role Multi-Overwrite / Value-Reorganization Recall.
/// Entities: K = 6 keys (`0..6`), Exclusive Roles: R = 4 (`1..=4`, while `0` means `UNASSIGNED`).
/// Events in stream:
/// - Write `(key, role)`: `key` claims exclusive `role` in `1..=4`:
///   1) If `key` previously held another role, `key`'s role is overwritten to `role` (Key-side overwrite!).
///   2) Crucially, if ANY OTHER key `k_prev != key` currently holds `role`, `k_prev` LOSES `role` and becomes `0 (UNASSIGNED)`
///      (Value-side address reorganization / exclusive-role eviction!).
/// Queries at the end ask for the current role `0..=4` of ALL K keys (tracking both active holders and evicted keys!).
fn sample_exclusive_role_overwrite_mqar(
    n_keys: usize,
    n_roles: usize, // excluding 0 = UNASSIGNED, so classes = n_roles + 1
    n_events: usize,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<Option<usize>>, Vec<bool>) {
    let mut current_role = vec![0usize; n_keys]; // 0 = unassigned, 1..=n_roles = active exclusive role
    let mut was_evicted = vec![false; n_keys];
    let mut tokens = Vec::with_capacity(n_events + n_keys);
    let mut targets = Vec::with_capacity(n_events + n_keys);

    for _e in 0..n_events {
        let k = (rng.next_u64() as usize) % n_keys;
        let r = 1 + ((rng.next_u64() as usize) % n_roles); // 1..=n_roles
        for other in 0..n_keys {
            if other != k && current_role[other] == r {
                current_role[other] = 0;
                was_evicted[other] = true;
            }
        }
        current_role[k] = r;
        was_evicted[k] = false;
        tokens.push(k * n_roles + (r - 1));
        targets.push(None);
    }

    let query_offset = n_keys * n_roles;
    let mut evicted_flags = Vec::new();
    for k in 0..n_keys {
        tokens.push(query_offset + k);
        targets.push(Some(current_role[k]));
        evicted_flags.push(was_evicted[k] && current_role[k] == 0);
    }
    (tokens, targets, evicted_flags)
}

fn run_experiment_b(rng: &mut Rng) -> Vec<ExpBModelResult> {
    let mut results = Vec::new();

    // =========================================================================
    // Experiment B1: Strict Iso-State (256 floats!) Over-Saturated MQAR
    //   n_keys = 20, n_vals = 6, n_pairs = 16 bindings (2x over-saturated vs d_k = 8!)
    //   - 1-Sided KDA, Role2-Rotation (QAKS-Both), Dual DeltaNet: d_k = 8, d_v = 32 -> 256 state floats
    //   - 4D Stiefel-Tucker: r_v = 4, r_k = 3 (shifted m = 4) -> 4 * 4^3 = 256 state floats (exact 1:1!)
    // =========================================================================
    let (n_keys_b1, n_vals_b1, n_pairs_b1, n_queries_b1) = (20usize, 6usize, 16usize, 8usize);
    let vocab_b1 = n_keys_b1 * n_vals_b1 + n_keys_b1;
    let dm_b1 = 28usize;
    let steps_b1 = 850usize;
    let batch_b1 = 8usize;

    let mut train_b1 = Vec::with_capacity(steps_b1 * batch_b1);
    for _ in 0..steps_b1 * batch_b1 {
        train_b1.push(sample_oversaturated_mqar(n_keys_b1, n_vals_b1, n_pairs_b1, n_queries_b1, rng));
    }
    let mut test_b1 = Vec::with_capacity(200);
    for _ in 0..200 {
        test_b1.push(sample_oversaturated_mqar(n_keys_b1, n_vals_b1, n_pairs_b1, n_queries_b1, rng));
    }

    for mode in [
        DeltaLayerMode::OneSidedKda,
        DeltaLayerMode::Role2RotationQaksBoth,
        DeltaLayerMode::DualDeltaNet,
    ] {
        let mut model_rng = Rng::new(777);
        let mut model = TrainableDeltaModel::new(mode, vocab_b1, dm_b1, 8, 32, n_vals_b1, &mut model_rng);
        let mut opt = AdamWState::new(model.params.len());
        let mut init_loss = 0.0;
        let mut final_loss = 0.0;

        for step in 0..steps_b1 {
            let mut batch_grad = vec![0.0; model.params.len()];
            let mut step_loss = 0.0;
            for b in 0..batch_b1 {
                let (toks, targs) = &train_b1[step * batch_b1 + b];
                let (loss, _, g, _, _) = model.forward_and_backward(toks, targs, true);
                step_loss += loss;
                for i in 0..batch_grad.len() {
                    batch_grad[i] += g[i] / (batch_b1 as f64);
                }
            }
            step_loss /= batch_b1 as f64;
            if step == 0 {
                init_loss = step_loss;
            }
            if step + 25 >= steps_b1 {
                final_loss += step_loss / 25.0;
            }
            let lr = 0.012 * (0.5 * (1.0 + (std::f64::consts::PI * (step as f64) / (steps_b1 as f64)).cos())).max(0.1);
            opt.update(&mut model.params, &batch_grad, lr, 1e-4);
        }

        let mut hits = 0usize;
        let mut tot = 0usize;
        for (toks, targs) in &test_b1 {
            let (_, _, _, c, s) = model.forward_and_backward(toks, targs, false);
            hits += c;
            tot += s;
        }
        results.push(ExpBModelResult {
            task_name: "B1: Iso-State MQAR (16 pairs, 256 state)",
            model_name: mode.name(),
            n_params: model.params.len(),
            state_floats: 8 * 32,
            initial_loss: init_loss,
            final_loss,
            test_recall_pct: 100.0 * (hits as f64) / (tot as f64),
            secondary_metric_pct: 100.0 * (hits as f64) / (tot as f64),
        });
    }

    // 4D Stiefel-Tucker on B1: r_v = 4, r_k = 3 (shifted mode dim 4 => 4 * 4^3 = 256 state floats, exact match!)
    {
        let mut model_rng = Rng::new(777);
        let mut model = TrainableStiefelTuckerModel::new(vocab_b1, dm_b1, 4, 3, n_vals_b1, &mut model_rng);
        let mut opt = AdamWState::new(model.params.len());
        let mut init_loss = 0.0;
        let mut final_loss = 0.0;

        for step in 0..steps_b1 {
            let mut batch_grad = vec![0.0; model.params.len()];
            let mut step_loss = 0.0;
            for b in 0..batch_b1 {
                let (toks, targs) = &train_b1[step * batch_b1 + b];
                let (loss, _, g, _, _) = model.forward_and_backward(toks, targs, true);
                step_loss += loss;
                for i in 0..batch_grad.len() {
                    batch_grad[i] += g[i] / (batch_b1 as f64);
                }
            }
            step_loss /= batch_b1 as f64;
            if step == 0 {
                init_loss = step_loss;
            }
            if step + 25 >= steps_b1 {
                final_loss += step_loss / 25.0;
            }
            let lr = 0.012 * (0.5 * (1.0 + (std::f64::consts::PI * (step as f64) / (steps_b1 as f64)).cos())).max(0.1);
            opt.update(&mut model.params, &batch_grad, lr, 1e-4);
        }

        let mut hits = 0usize;
        let mut tot = 0usize;
        for (toks, targs) in &test_b1 {
            let (_, _, _, c, s) = model.forward_and_backward(toks, targs, false);
            hits += c;
            tot += s;
        }
        results.push(ExpBModelResult {
            task_name: "B1: Iso-State MQAR (16 pairs, 256 state)",
            model_name: "4D Stiefel-Tucker (r_v=4, r_k=3)",
            n_params: model.params.len(),
            state_floats: 4 * 4 * 4 * 4,
            initial_loss: init_loss,
            final_loss,
            test_recall_pct: 100.0 * (hits as f64) / (tot as f64),
            secondary_metric_pct: 100.0 * (hits as f64) / (tot as f64),
        });
    }

    // =========================================================================
    // Experiment B2: Exclusive-Role Multi-Overwrite / Value-Reorganization Recall
    //   10 keys competing for 6 exclusive roles across 18 overwrite/steal events!
    //   Tests value-side address reorganization B_t = I - gamma_t e_t v_hat_t^T.
    // =========================================================================
    let (n_keys_b2, n_roles_b2, n_events_b2) = (10usize, 6usize, 18usize);
    let vocab_b2 = n_keys_b2 * n_roles_b2 + n_keys_b2;
    let n_cls_b2 = n_roles_b2 + 1;
    let dm_b2 = 28usize;
    let steps_b2 = 600usize;
    let batch_b2 = 8usize;

    let mut train_b2 = Vec::with_capacity(steps_b2 * batch_b2);
    for _ in 0..steps_b2 * batch_b2 {
        train_b2.push(sample_exclusive_role_overwrite_mqar(n_keys_b2, n_roles_b2, n_events_b2, rng));
    }
    let mut test_b2 = Vec::with_capacity(200);
    for _ in 0..200 {
        test_b2.push(sample_exclusive_role_overwrite_mqar(n_keys_b2, n_roles_b2, n_events_b2, rng));
    }

    for mode in [
        DeltaLayerMode::OneSidedKda,
        DeltaLayerMode::Role2RotationQaksBoth,
        DeltaLayerMode::DualDeltaNet,
    ] {
        let mut model_rng = Rng::new(2026);
        let mut model = TrainableDeltaModel::new(mode, vocab_b2, dm_b2, 12, 16, n_cls_b2, &mut model_rng);
        let mut opt = AdamWState::new(model.params.len());
        let mut init_loss = 0.0;
        let mut final_loss = 0.0;

        for step in 0..steps_b2 {
            let mut batch_grad = vec![0.0; model.params.len()];
            let mut step_loss = 0.0;
            for b in 0..batch_b2 {
                let (toks, targs, _) = &train_b2[step * batch_b2 + b];
                let (loss, _, g, _, _) = model.forward_and_backward(toks, targs, true);
                step_loss += loss;
                for i in 0..batch_grad.len() {
                    batch_grad[i] += g[i] / (batch_b2 as f64);
                }
            }
            step_loss /= batch_b2 as f64;
            if step == 0 {
                init_loss = step_loss;
            }
            if step + 25 >= steps_b2 {
                final_loss += step_loss / 25.0;
            }
            let lr = 0.012 * (0.5 * (1.0 + (std::f64::consts::PI * (step as f64) / (steps_b2 as f64)).cos())).max(0.1);
            opt.update(&mut model.params, &batch_grad, lr, 1e-4);
        }

        let lay = TrainableDeltaModel::layout(vocab_b2, dm_b2, 12, 16, n_cls_b2);
        let mut hits = 0usize;
        let mut tot = 0usize;
        let mut ev_hits = 0usize;
        let mut ev_tot = 0usize;
        for (toks, targs, ev_flags) in &test_b2 {
            let (_, h_out, _, c, s) = model.forward_and_backward(toks, targs, false);
            hits += c;
            tot += s;
            for q_idx in 0..n_keys_b2 {
                if ev_flags[q_idx] {
                    ev_tot += 1;
                    let t_pos = n_events_b2 + q_idx;
                    let ht = &h_out[t_pos * dm_b2..(t_pos + 1) * dm_b2];
                    let mut best_c = 0usize;
                    let mut best_l = f64::NEG_INFINITY;
                    for cls in 0..n_cls_b2 {
                        let mut l = model.params[lay.off_bcls + cls];
                        for m in 0..dm_b2 {
                            l += ht[m] * model.params[lay.off_wcls + m * n_cls_b2 + cls];
                        }
                        if l > best_l {
                            best_l = l;
                            best_c = cls;
                        }
                    }
                    if Some(best_c) == targs[t_pos] {
                        ev_hits += 1;
                    }
                }
            }
        }
        results.push(ExpBModelResult {
            task_name: "B2: Exclusive-Role Multi-Overwrite Recall",
            model_name: mode.name(),
            n_params: model.params.len(),
            state_floats: 12 * 16,
            initial_loss: init_loss,
            final_loss,
            test_recall_pct: 100.0 * (hits as f64) / (tot as f64),
            secondary_metric_pct: 100.0 * (ev_hits as f64) / (ev_tot.max(1) as f64),
        });
    }

    // 4D Stiefel-Tucker at matched 192 state floats (r_v = 3, r_k = 3 => 3 * 4^3 = 192 state floats!)
    {
        let mut model_rng = Rng::new(2026);
        let mut model = TrainableStiefelTuckerModel::new(vocab_b2, dm_b2, 3, 3, n_cls_b2, &mut model_rng);
        let mut opt = AdamWState::new(model.params.len());
        let mut init_loss = 0.0;
        let mut final_loss = 0.0;

        for step in 0..steps_b2 {
            let mut batch_grad = vec![0.0; model.params.len()];
            let mut step_loss = 0.0;
            for b in 0..batch_b2 {
                let (toks, targs, _) = &train_b2[step * batch_b2 + b];
                let (loss, _, g, _, _) = model.forward_and_backward(toks, targs, true);
                step_loss += loss;
                for i in 0..batch_grad.len() {
                    batch_grad[i] += g[i] / (batch_b2 as f64);
                }
            }
            step_loss /= batch_b2 as f64;
            if step == 0 {
                init_loss = step_loss;
            }
            if step + 25 >= steps_b2 {
                final_loss += step_loss / 25.0;
            }
            let lr = 0.012 * (0.5 * (1.0 + (std::f64::consts::PI * (step as f64) / (steps_b2 as f64)).cos())).max(0.1);
            opt.update(&mut model.params, &batch_grad, lr, 1e-4);
        }

        let lay = TrainableStiefelTuckerModel::layout(vocab_b2, dm_b2, 3, 3, n_cls_b2);
        let mut hits = 0usize;
        let mut tot = 0usize;
        let mut ev_hits = 0usize;
        let mut ev_tot = 0usize;
        for (toks, targs, ev_flags) in &test_b2 {
            let (_, h_out, _, c, s) = model.forward_and_backward(toks, targs, false);
            hits += c;
            tot += s;
            for q_idx in 0..n_keys_b2 {
                if ev_flags[q_idx] {
                    ev_tot += 1;
                    let t_pos = n_events_b2 + q_idx;
                    let ht = &h_out[t_pos * dm_b2..(t_pos + 1) * dm_b2];
                    let mut best_c = 0usize;
                    let mut best_l = f64::NEG_INFINITY;
                    for cls in 0..n_cls_b2 {
                        let mut l = model.params[lay.off_bcls + cls];
                        for m in 0..dm_b2 {
                            l += ht[m] * model.params[lay.off_wcls + m * n_cls_b2 + cls];
                        }
                        if l > best_l {
                            best_l = l;
                            best_c = cls;
                        }
                    }
                    if Some(best_c) == targs[t_pos] {
                        ev_hits += 1;
                    }
                }
            }
        }
        results.push(ExpBModelResult {
            task_name: "B2: Exclusive-Role Multi-Overwrite Recall",
            model_name: "4D Stiefel-Tucker (Additive Decay)",
            n_params: model.params.len(),
            state_floats: 3 * 4 * 4 * 4,
            initial_loss: init_loss,
            final_loss,
            test_recall_pct: 100.0 * (hits as f64) / (tot as f64),
            secondary_metric_pct: 100.0 * (ev_hits as f64) / (ev_tot.max(1) as f64),
        });
    }

    println!("\n--------------------------------------------------------------------------------");
    println!("  Experiment B: Trainable Over-Saturated MQAR & Exclusive-Role Overwrite Shootout");
    println!("--------------------------------------------------------------------------------");
    println!(
        "{:<41} | {:<32} | {:<6} | {:<9} | {:<9} | {:<10} | {:<10}",
        "Task", "Model", "State", "InitLoss", "FinalLoss", "TestAcc", "SubMetric"
    );
    for r in &results {
        println!(
            "{:<41} | {:<32} | {:<6} | {:<9.4} | {:<9.4} | {:>9.1}% | {:>9.1}%",
            r.task_name,
            r.model_name,
            r.state_floats,
            r.initial_loss,
            r.final_loss,
            r.test_recall_pct,
            r.secondary_metric_pct
        );
    }

    results
}

pub fn run_bench(verify_opt: Option<&VerifySummary>) -> BenchSummary {
    let t0 = Instant::now();
    let mut rng = Rng::new(20261110);

    let (d, s2d, rv, rk, s4d, exp_a_rows) = run_experiment_a(&mut rng);
    let exp_b_results = run_experiment_b(&mut rng);
    let elapsed_secs = t0.elapsed().as_secs_f64();

    let summary = BenchSummary {
        exp_a_d: d,
        exp_a_2d_state_floats: s2d,
        exp_a_4d_rv: rv,
        exp_a_4d_rk: rk,
        exp_a_4d_state_floats: s4d,
        exp_a_rows,
        exp_b_results,
        elapsed_secs,
    };
    save_results_json(verify_opt, &summary);
    println!(
        "\n[BENCH COMPLETE] Total benchmark time: {:.2}s | Saved JSON -> experiments/idea2_stiefel_tucker.json",
        elapsed_secs
    );
    summary
}

fn save_results_json(verify_opt: Option<&VerifySummary>, bench: &BenchSummary) {
    let out_dir = if Path::new("Cargo.toml").exists() {
        "experiments"
    } else {
        "galois/experiments"
    };
    let _ = fs::create_dir_all(out_dir);
    let out_path = format!("{out_dir}/idea2_stiefel_tucker.json");

    let mut j = String::with_capacity(8192);
    j.push_str("{\n");
    j.push_str("  \"experiment\": \"idea2_stiefel_tucker_and_dual_deltanet\",\n");
    j.push_str("  \"date\": \"2026-12-12\",\n");
    j.push_str("  \"papers\": [\n");
    j.push_str("    \"arXiv:2611.36196 - Stiefel-Projected 4D Tucker Fast-Weight Memory (Barmase, 2026-11)\",\n");
    j.push_str("    \"arXiv:2610.38578 - Dual DeltaNet: Value-Side Memory Reorganization for Linear Attention (Qian et al., 2026-10)\"\n");
    j.push_str("  ],\n");

    if let Some(v) = verify_opt {
        j.push_str("  \"verification\": {\n");
        j.push_str("    \"all_passed\": true,\n");
        j.push_str(&format!("    \"stiefel_qr_ortho_err\": {:.6e},\n", v.stiefel_qr_ortho_err));
        j.push_str(&format!("    \"stiefel_ns_ortho_err\": {:.6e},\n", v.stiefel_ns_ortho_err));
        j.push_str(&format!("    \"symmetric_gram_rank_rk6\": {},\n", v.sym_gram_rank_rk6));
        j.push_str(&format!("    \"asymmetric_gram_rank_rk6\": {},\n", v.asym_gram_rank_rk6));
        j.push_str(&format!(
            "    \"thm12_shifted_dual_vs_recurrent_max_abs_diff\": {:.6e},\n",
            v.thm12_shifted_dual_vs_recurrent_max_diff
        ));
        j.push_str(&format!(
            "    \"hadamard_dual_ridge_vs_primal_ridge_max_abs_diff\": {:.6e},\n",
            v.dual_ridge_vs_primal_ridge_max_diff
        ));
        j.push_str(&format!("    \"prop1_erased_max_l2_norm\": {:.6e},\n", v.prop1_erased_max_norm));
        j.push_str(&format!("    \"prop1_retained_recall_pct\": {:.2},\n", v.prop1_retained_recall_pct));
        j.push_str(&format!("    \"multihop_3hop_recall_pct\": {:.2},\n", v.multihop_3hop_recall_pct));
        j.push_str(&format!(
            "    \"dual_deltanet_explicit_vs_rank2_max_abs_diff\": {:.6e},\n",
            v.dd_explicit_vs_rank2_max_diff
        ));
        j.push_str(&format!(
            "    \"dual_deltanet_wy_c16_vs_rank2_out_max_abs_diff\": {:.6e},\n",
            v.dd_wy_chunk16_vs_rank2_out_max_diff
        ));
        j.push_str(&format!(
            "    \"dual_deltanet_wy_c16_vs_rank2_state_max_abs_diff\": {:.6e},\n",
            v.dd_wy_chunk16_vs_rank2_state_max_diff
        ));
        j.push_str(&format!(
            "    \"causality_stiefel_max_prefix_diff\": {:.6e},\n",
            v.causality_stiefel_max_prefix_diff
        ));
        j.push_str(&format!(
            "    \"causality_dual_delta_max_prefix_diff\": {:.6e},\n",
            v.causality_dual_delta_max_prefix_diff
        ));
        j.push_str(&format!(
            "    \"grad_check_stiefel_ns_max_rel_err\": {:.6e},\n",
            v.grad_check_stiefel_max_rel_err
        ));
        j.push_str(&format!(
            "    \"grad_check_dual_delta_max_rel_err\": {:.6e},\n",
            v.grad_check_dual_delta_max_rel_err
        ));
        j.push_str(&format!(
            "    \"grad_check_qaks_both_max_rel_err\": {:.6e}\n",
            v.grad_check_qaks_max_rel_err
        ));
        j.push_str("  },\n");
    }

    j.push_str("  \"experiment_a_equal_memory_correlated_recall\": {\n");
    j.push_str(&format!("    \"d_model\": {},\n", bench.exp_a_d));
    j.push_str(&format!("    \"state_floats_2d\": {},\n", bench.exp_a_2d_state_floats));
    j.push_str(&format!("    \"r_v\": {},\n", bench.exp_a_4d_rv));
    j.push_str(&format!("    \"r_k\": {},\n", bench.exp_a_4d_rk));
    j.push_str(&format!("    \"state_floats_4d\": {},\n", bench.exp_a_4d_state_floats));
    j.push_str(&format!(
        "    \"symmetric_subspace_cap\": {},\n",
        (bench.exp_a_4d_rk * (bench.exp_a_4d_rk + 1) * (bench.exp_a_4d_rk + 2)) / 6
    ));
    j.push_str(&format!(
        "    \"asymmetric_subspace_cap\": {},\n",
        bench.exp_a_4d_rk * bench.exp_a_4d_rk * bench.exp_a_4d_rk
    ));
    j.push_str("    \"rows\": [\n");
    for (idx, r) in bench.exp_a_rows.iter().enumerate() {
        let comma = if idx + 1 < bench.exp_a_rows.len() { "," } else { "" };
        j.push_str(&format!(
            "      {{ \"n_needles\": {}, \"mean_key_cos\": {:.4}, \"linear_attn_2d_pct\": {:.2}, \"deltanet_2d_pct\": {:.2}, \"sym_tucker_4d_hebb_pct\": {:.2}, \"sym_tucker_4d_ridge_pct\": {:.2}, \"asym_stiefel_4d_hebb_pct\": {:.2}, \"asym_stiefel_4d_dual_ridge_pct\": {:.2} }}{}\n",
            r.n_needles,
            r.mean_key_cos,
            r.linear_attn_2d_pct,
            r.deltanet_2d_pct,
            r.sym_tucker_4d_hebb_pct,
            r.sym_tucker_4d_ridge_pct,
            r.asym_stiefel_4d_hebb_pct,
            r.asym_stiefel_4d_dual_ridge_pct,
            comma
        ));
    }
    j.push_str("    ]\n");
    j.push_str("  },\n");

    j.push_str("  \"experiment_b_trainable_mqar_and_value_reorganization\": [\n");
    for (idx, r) in bench.exp_b_results.iter().enumerate() {
        let comma = if idx + 1 < bench.exp_b_results.len() { "," } else { "" };
        j.push_str(&format!(
            "    {{ \"task\": \"{}\", \"model\": \"{}\", \"n_params\": {}, \"state_floats\": {}, \"initial_loss\": {:.4}, \"final_loss\": {:.4}, \"test_recall_pct\": {:.2}, \"sub_metric_evicted_or_recall_pct\": {:.2} }}{}\n",
            r.task_name,
            r.model_name,
            r.n_params,
            r.state_floats,
            r.initial_loss,
            r.final_loss,
            r.test_recall_pct,
            r.secondary_metric_pct,
            comma
        ));
    }
    j.push_str("  ],\n");
    j.push_str(&format!("  \"bench_elapsed_secs\": {:.3}\n", bench.elapsed_secs));
    j.push_str("}\n");

    fs::write(&out_path, j).expect("Failed to write experiments/idea2_stiefel_tucker.json");
}

// =============================================================================
// 7. Public CLI Entry Point (`verify`, `bench`, `all`, `help`)
// =============================================================================

pub fn run_cli(args: &[String]) {
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("all");
    match cmd {
        "verify" => {
            let _ = run_verify();
        }
        "bench" => {
            let _ = run_bench(None);
        }
        "all" => {
            let v = run_verify();
            let _ = run_bench(Some(&v));
        }
        "help" | "--help" | "-h" => {
            println!("Usage: idea2_runner [verify | bench | all | help]");
            println!("  verify : Run algebraic, causality, erasure & finite-difference gradient checks");
            println!("  bench  : Run Equal-Memory Correlated Recall & Trainable Dual-Delta/Tucker shootouts");
            println!("  all    : Run verify followed by bench and save experiments/idea2_stiefel_tucker.json");
        }
        other => {
            eprintln!("Unknown subcommand '{other}'. Use 'verify', 'bench', 'all', or 'help'.");
            std::process::exit(1);
        }
    }
}
