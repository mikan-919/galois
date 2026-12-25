//! Zero-EMA Isotropic Non-Collapse Regularizer (`SIGReg`):
//!   - Projects clause fibers `e_M, \hat{e}_M in (S^3_2)^B` onto `D_u = 128` unit directions
//!     `u_j in S^{d_3 - 1}` and matches empirical 1D characteristic functions against `N(0, 1)`
//!     via Epps-Pulley 17-point Gaussian-weighted quadrature (`kernels/next/gopa/sigreg.cuh`).
//!   - Includes representation health diagnostics (Effective Rank & Pairwise Cosine Similarity)
//!     to directly audit centroid collapse (`C1`) vs multi-mode preservation (`C2`).

use crate::backend::Buf;
use crate::model::Rng;

use super::ffi;

pub const SIGREG_NUM_DIRS: usize = 128;

/// Generates `d_u` unit-norm random projection vectors `[d_u, d3]` on `S^{d3 - 1}`.
pub fn sample_unit_directions(d_u: usize, d3: usize, seed: u64) -> Buf {
    let mut rng = Rng::new(seed);
    let mut mat = vec![0.0f32; d_u * d3];
    for j in 0..d_u {
        let row = &mut mat[j * d3..(j + 1) * d3];
        let mut sq = 0.0f64;
        for v in row.iter_mut() {
            // Box-Muller / normal sample via Rng
            let u1 = rng.uniform_f32().clamp(1e-7, 1.0 - 1e-7) as f64;
            let u2 = rng.uniform_f32() as f64;
            let g = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            *v = g as f32;
            sq += g * g;
        }
        let inv = (1.0 / sq.max(1e-12).sqrt()) as f32;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    Buf::from_slice(&mat)
}

/// Computes `L_SIGReg(e, e_hat) = 0.5 * (L_SIGReg(e) + L_SIGReg(e_hat))` and optionally
/// accumulates `0.5 * lambda_sig * dL_SIGReg` into `de_inout` and `de_hat_inout`.
#[allow(clippy::too_many_arguments)]
pub fn compute_dual_sigreg_loss(
    e_true: &Buf,
    e_pred: &Buf,
    u_mat: &Buf,
    valid_mask: Option<&Buf>,
    lambda_sig: f32,
    de_true_inout: Option<&mut Buf>,
    de_pred_inout: Option<&mut Buf>,
    n_rows: usize,
    d3: usize,
    d_u: usize,
) -> f64 {
    compute_dual_sigreg_loss_ex(
        e_true,
        e_pred,
        u_mat,
        valid_mask,
        lambda_sig,
        de_true_inout,
        de_pred_inout,
        true,
        n_rows,
        d3,
        d_u,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compute_dual_sigreg_loss_ex(
    e_true: &Buf,
    e_pred: &Buf,
    u_mat: &Buf,
    valid_mask: Option<&Buf>,
    lambda_sig: f32,
    de_true_inout: Option<&mut Buf>,
    de_pred_inout: Option<&mut Buf>,
    read_loss: bool,
    n_rows: usize,
    d3: usize,
    d_u: usize,
) -> f64 {
    if lambda_sig == 0.0 && de_true_inout.is_none() && de_pred_inout.is_none() {
        if !read_loss {
            return 0.0;
        }
        let l1 = ffi::sigreg_ep17_fwd_bwd_ex(
            e_true, u_mat, valid_mask, 0.0, None, true, n_rows, d3, d_u,
        );
        let l2 = ffi::sigreg_ep17_fwd_bwd_ex(
            e_pred, u_mat, valid_mask, 0.0, None, true, n_rows, d3, d_u,
        );
        return 0.5 * (l1 + l2);
    }
    let half_scale = 0.5 * lambda_sig;
    let l_enc = ffi::sigreg_ep17_fwd_bwd_ex(
        e_true,
        u_mat,
        valid_mask,
        half_scale,
        de_true_inout,
        read_loss,
        n_rows,
        d3,
        d_u,
    );
    let l_pred = ffi::sigreg_ep17_fwd_bwd_ex(
        e_pred,
        u_mat,
        valid_mask,
        half_scale,
        de_pred_inout,
        read_loss,
        n_rows,
        d3,
        d_u,
    );
    0.5 * (l_enc + l_pred)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RepresentationHealth {
    pub effective_rank: f64,
    pub mean_pairwise_cos: f64,
    pub mean_block_norm: f64,
}

/// Computes Effective Rank (`exp(H(eigenvalues of Gram/Covariance))`) and Mean Pairwise Cosine
/// Similarity on a batch of clause fibers `[n_rows, d3]` to quantify centroid collapse vs isotropy.
pub fn audit_representation_health(fibers: &Buf, n_rows: usize, d3: usize) -> RepresentationHealth {
    let cap_n = n_rows.min(96);
    if cap_n <= 1 || d3 == 0 {
        return RepresentationHealth {
            effective_rank: 1.0,
            mean_pairwise_cos: 1.0,
            mean_block_norm: 2.0,
        };
    }
    let host = fibers.to_vec();
    let n_blocks = d3 / 4;

    // 1. Mean quaternion-block L2 norm (target = 2.0 on S^3_2)
    let mut blk_norm_sum = 0.0f64;
    for n in 0..cap_n {
        for b in 0..n_blocks {
            let off = (n * n_blocks + b) * 4;
            let sq = (host[off] as f64).powi(2)
                + (host[off + 1] as f64).powi(2)
                + (host[off + 2] as f64).powi(2)
                + (host[off + 3] as f64).powi(2);
            blk_norm_sum += sq.sqrt();
        }
    }
    let mean_block_norm = blk_norm_sum / ((cap_n * n_blocks.max(1)) as f64);

    // 2. Mean pairwise cosine similarity & centered Gram matrix G in R^{cap_n x cap_n}
    let mut norms = vec![0.0f64; cap_n];
    let mut mean_vec = vec![0.0f64; d3];
    for n in 0..cap_n {
        let mut sq = 0.0f64;
        for d in 0..d3 {
            let v = host[n * d3 + d] as f64;
            sq += v * v;
            mean_vec[d] += v / (cap_n as f64);
        }
        norms[n] = sq.max(1e-12).sqrt();
    }

    let mut cos_sum = 0.0f64;
    let mut cos_cnt = 0usize;
    let mut gram = vec![0.0f64; cap_n * cap_n];
    for i in 0..cap_n {
        for j in i..cap_n {
            let mut dot_raw = 0.0f64;
            let mut dot_cen = 0.0f64;
            for d in 0..d3 {
                let xi = host[i * d3 + d] as f64;
                let xj = host[j * d3 + d] as f64;
                dot_raw += xi * xj;
                dot_cen += (xi - mean_vec[d]) * (xj - mean_vec[d]);
            }
            if j > i {
                cos_sum += dot_raw / (norms[i] * norms[j]);
                cos_cnt += 1;
            }
            gram[i * cap_n + j] = dot_cen;
            gram[j * cap_n + i] = dot_cen;
        }
    }
    let mean_pairwise_cos = if cos_cnt > 0 {
        cos_sum / (cos_cnt as f64)
    } else {
        0.0
    };

    // 3. Symmetric Jacobi eigensolver on `gram` (`cap_n <= 96` -> < 0.3 ms on CPU)
    let eigs = symmetric_eigenvalues_jacobi(&mut gram, cap_n);
    let pos_sum: f64 = eigs.iter().map(|&v| v.max(0.0)).sum();
    let effective_rank = if pos_sum <= 1e-12 {
        1.0
    } else {
        let mut h = 0.0f64;
        for &ev in &eigs {
            let p = ev.max(0.0) / pos_sum;
            if p > 1e-12 {
                h -= p * p.ln();
            }
        }
        h.exp()
    };

    RepresentationHealth {
        effective_rank,
        mean_pairwise_cos,
        mean_block_norm,
    }
}

fn symmetric_eigenvalues_jacobi(a: &mut [f64], n: usize) -> Vec<f64> {
    for _sweep in 0..24 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() < 1e-11 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                }
            }
        }
        if max_off < 1e-10 {
            break;
        }
    }
    (0..n).map(|i| a[i * n + i]).collect()
}
