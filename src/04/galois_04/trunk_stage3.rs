//! Trunk Stage 3: Key-Addressed Sparse-Slot `ZBT` in `null(P^T)` (`100%` Zero-Backprop, `0.0%` Grammar Drift)
//! & `ARL` (`Amortized Residual Looping`) Strict `R >= 2` (`0.000% R = 1`) Commit & Physical Row-Compaction.

use std::time::Instant;

use crate::backend::{self, Buf, Rng};

use super::spec::Galois04Config;
use super::types::{clone_buf_d2d, GateReport, ParamGradRef, ParamKind};

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn g04_zbt_nullspace_delta_write_f32(
        p_basis: *const f32,
        v_write: *const f32,
        slot_vals: *mut f32,
        slot_idx: i32,
        dim: i32,
        r_prot: i32,
        alpha: f32,
        beta: f32,
    );
    fn g04_arl_gather_rows_f32(
        src: *const f32,
        indices_host: *const i32,
        dst: *mut f32,
        n_idx: i32,
        dim: i32,
    );
    fn g04_arl_scatter_add_rows_f32(
        src: *const f32,
        indices_host: *const i32,
        dst: *mut f32,
        n_idx: i32,
        dim: i32,
    );
    fn g04_arl_scale_rows_f32(
        src: *const f32,
        row_scales: *const f32,
        dst: *mut f32,
        rows: i32,
        dim: i32,
    );
    fn g04_arl_gate_bwd_rows_f32(
        d_out: *const f32,
        raw_delta: *const f32,
        row_scales: *const f32,
        d_raw_delta_out: *mut f32,
        d_scales_out: *mut f32,
        rows: i32,
        dim: i32,
    );
    fn g04_arl_toll_surprise_grad_f32(
        d_commit_active: *const f32,
        arl_raw_logits: *const f32,
        row_norms_scratch: *mut f32,
        d_arl_toll_out: *mut f32,
        rows: i32,
        dim: i32,
        toll_scale: f32,
    );
}

pub fn compact_rows(src: &Buf, indices: &[i32], dim: usize) -> Buf {
    let n = indices.len();
    let mut dst = Buf::zeros(n * dim);
    if n == 0 {
        return dst;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_arl_gather_rows_f32(
            src.as_ptr(),
            indices.as_ptr(),
            dst.as_mut_ptr(),
            n as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let sv = src.to_vec();
        let mut out = vec![0.0f32; n * dim];
        for (row, &src_i) in indices.iter().enumerate() {
            let si = src_i as usize;
            out[row * dim..(row + 1) * dim].copy_from_slice(&sv[si * dim..(si + 1) * dim]);
        }
        dst = Buf::from_slice(&out);
    }
    dst
}

pub fn scatter_add_rows(src: &Buf, indices: &[i32], dst: &mut Buf, dim: usize) {
    let n = indices.len();
    if n == 0 {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_arl_scatter_add_rows_f32(
            src.as_ptr(),
            indices.as_ptr(),
            dst.as_mut_ptr(),
            n as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let sv = src.to_vec();
        let mut dv = dst.to_vec();
        for (row, &dst_i) in indices.iter().enumerate() {
            let di = dst_i as usize;
            for d in 0..dim {
                dv[di * dim + d] += sv[row * dim + d];
            }
        }
        *dst = Buf::from_slice(&dv);
    }
}

/// Builds an orthonormal protected basis `P` (`[dim, r_prot]`, row-major `[d, c]` with `P^T P = I_{r_prot}`)
/// via Modified Gram-Schmidt so `I - P P^T` is an exact orthogonal projector onto `null(P^T)`.
fn build_orthonormal_protected_basis(dim: usize, r_prot: usize, rng: &mut Rng) -> Buf {
    let raw = rng.normal_buf(dim * r_prot, 1.0).to_vec();
    let mut cols: Vec<Vec<f64>> = (0..r_prot)
        .map(|c| (0..dim).map(|d| raw[d * r_prot + c] as f64).collect())
        .collect();

    for c in 0..r_prot {
        for prev in 0..c {
            let dot: f64 = (0..dim).map(|d| cols[prev][d] * cols[c][d]).sum();
            for d in 0..dim {
                cols[c][d] -= dot * cols[prev][d];
            }
        }
        let norm = cols[c].iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for d in 0..dim {
            cols[c][d] /= norm;
        }
    }

    let mut p_flat = vec![0.0f32; dim * r_prot];
    for d in 0..dim {
        for c in 0..r_prot {
            p_flat[d * r_prot + c] = cols[c][d] as f32;
        }
    }
    Buf::from_slice(&p_flat)
}

pub fn scale_rows(
    src: &Buf,
    row_scales_dev: &Buf,
    row_scales_host: &[f32],
    rows: usize,
    dim: usize,
) -> Buf {
    if rows == 0 || dim == 0 {
        return Buf::zeros(0);
    }
    #[cfg(feature = "cuda")]
    {
        let _ = row_scales_host;
        let mut dst = Buf::uninit(rows * dim);
        unsafe {
            g04_arl_scale_rows_f32(
                src.as_ptr(),
                row_scales_dev.as_ptr(),
                dst.as_mut_ptr(),
                rows as i32,
                dim as i32,
            );
        }
        dst
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = row_scales_dev;
        let sv = src.to_vec();
        let mut out = vec![0.0f32; rows * dim];
        for (r, &alpha) in row_scales_host.iter().enumerate().take(rows) {
            for d in 0..dim {
                out[r * dim + d] = alpha * sv[r * dim + d];
            }
        }
        Buf::from_slice(&out)
    }
}

fn arl_gate_bwd_rows(
    d_out: &Buf,
    raw_delta: &Buf,
    row_scales_dev: &Buf,
    row_scales_host: &[f32],
    rows: usize,
    dim: usize,
) -> (Buf, Vec<f32>) {
    if rows == 0 || dim == 0 {
        return (Buf::zeros(0), Vec::new());
    }
    #[cfg(feature = "cuda")]
    {
        let _ = row_scales_host;
        let mut d_raw = Buf::uninit(rows * dim);
        let mut d_scales_dev = Buf::uninit(rows);
        unsafe {
            g04_arl_gate_bwd_rows_f32(
                d_out.as_ptr(),
                raw_delta.as_ptr(),
                row_scales_dev.as_ptr(),
                d_raw.as_mut_ptr(),
                d_scales_dev.as_mut_ptr(),
                rows as i32,
                dim as i32,
            );
        }
        (d_raw, d_scales_dev.to_vec())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = row_scales_dev;
        let dy = d_out.to_vec();
        let rd = raw_delta.to_vec();
        let mut d_raw = vec![0.0f32; rows * dim];
        let mut d_scales = vec![0.0f32; rows];
        for (r, &alpha) in row_scales_host.iter().enumerate().take(rows) {
            let mut dot = 0.0f32;
            for d in 0..dim {
                let g = dy[r * dim + d];
                d_raw[r * dim + d] = alpha * g;
                dot += g * rd[r * dim + d];
            }
            d_scales[r] = dot;
        }
        (Buf::from_slice(&d_raw), d_scales)
    }
}

fn arl_toll_surprise_grad(
    d_commit_active: &Buf,
    arl_raw_logits_dev: &Buf,
    rows: usize,
    dim: usize,
    toll_scale: f32,
) -> Buf {
    if rows < 2 || dim == 0 || toll_scale <= 0.0 {
        return Buf::zeros(rows);
    }
    #[cfg(feature = "cuda")]
    {
        let mut row_norms = Buf::uninit(rows);
        let mut d_toll = Buf::uninit(rows);
        unsafe {
            g04_arl_toll_surprise_grad_f32(
                d_commit_active.as_ptr(),
                arl_raw_logits_dev.as_ptr(),
                row_norms.as_mut_ptr(),
                d_toll.as_mut_ptr(),
                rows as i32,
                dim as i32,
                toll_scale,
            );
        }
        d_toll
    }
    #[cfg(not(feature = "cuda"))]
    {
        let dy = d_commit_active.to_vec();
        let raw_u = arl_raw_logits_dev.to_vec();
        let mut norms = vec![0.0f32; rows];
        let mut sum1 = 0.0f32;
        for r in 0..rows {
            let mut sq = 0.0f32;
            for d in 0..dim {
                let v = dy[r * dim + d];
                sq += v * v;
            }
            let n = (sq + 1e-20).sqrt();
            norms[r] = n;
            sum1 += n;
        }
        let mu = sum1 / (rows as f32);
        let mut sum2 = 0.0f32;
        for &n in &norms {
            let diff = n - mu;
            sum2 += diff * diff;
        }
        let var = sum2 / (rows as f32);
        if var <= 1e-20 {
            return Buf::zeros(rows);
        }
        let inv_std = 1.0 / (var + 1e-16).sqrt();
        let scale = toll_scale / (rows as f32);
        let mut out = vec![0.0f32; rows];
        for r in 0..rows {
            let z = ((norms[r] - mu) * inv_std).clamp(-4.0, 4.0);
            let target_cont = 1.0 / (1.0 + (-1.25 * z).exp());
            let u = raw_u[r].clamp(-15.0, 15.0);
            let p_raw = 1.0 / (1.0 + (-u).exp());
            out[r] = scale * (p_raw - target_cont);
        }
        Buf::from_slice(&out)
    }
}

pub struct Stage3Cache {
    pub active_indices: Vec<i32>,
    pub survivor_pos_in_active: Vec<i32>,
    pub z_after_zbt: Buf,
    pub z_norm: Buf,
    pub entry_alphas: Option<Vec<f32>>,
    pub entry_alphas_dev: Option<Buf>,
    pub raw_commit_delta: Option<Buf>,
    pub arl_raw_logits_dev: Option<Buf>,
    pub survivor_step_gammas: Vec<f32>,
    pub survivor_dalpha_dlogit: Vec<f32>,
}

pub struct TrunkStage3ZbtArl {
    pub d3: usize,
    pub n_slots: usize,
    pub r_prot: usize,
    pub min_arl_loops: usize,
    pub arl_bias: f32,
    pub arl_toll_scale: f32,
    // Protected grammar subspace basis `P` [d3, r_prot] + Sparse key-value plastic slots (`M = 0, V = 0`)
    pub p_basis: Buf,
    pub slot_keys: Vec<Vec<f32>>, // unit-normalized slot address keys `[n_slots][d3]`
    pub slot_vals_perp: Buf,      // device `[n_slots, d3]` strictly inside `null(P^T)`
    pub plastic_write_count: usize,
    // ARL residual commit & reducible-loss exit estimator
    pub rms_commit: Buf,
    pub g_rms_commit: Buf,
    pub w_commit: Buf, // [d3, d3]
    pub g_w_commit: Buf,
    pub w_arl_gate: Buf, // [1, d3]
    pub g_w_arl_gate: Buf,
}

impl TrunkStage3ZbtArl {
    pub fn new(cfg: &Galois04Config, rng: &mut Rng) -> Self {
        assert!(
            cfg.min_arl_loops >= 2,
            "Galois-04 invariant: min_arl_loops must be >= 2 (0.000% R=1)"
        );
        let d3 = cfg.d3_phrase;
        let ns = cfg.zbt_slots;
        let rp = cfg.zbt_protected_rank.min(d3 / 2);
        let p_basis = build_orthonormal_protected_basis(d3, rp, rng);

        let mut slot_keys = Vec::with_capacity(ns);
        let raw_keys = rng.normal_buf(ns * d3, 1.0).to_vec();
        for s in 0..ns {
            let mut kv = raw_keys[s * d3..(s + 1) * d3].to_vec();
            let inv = 1.0 / (kv.iter().map(|x| x * x).sum::<f32>() + 1e-8).sqrt();
            for x in &mut kv {
                *x *= inv;
            }
            slot_keys.push(kv);
        }

        let std_d3 = (1.0 / (d3 as f32)).sqrt() * 0.5;
        Self {
            d3,
            n_slots: ns,
            r_prot: rp,
            min_arl_loops: cfg.min_arl_loops,
            arl_bias: -0.15,
            arl_toll_scale: 0.04,
            p_basis,
            slot_keys,
            slot_vals_perp: Buf::zeros(ns * d3),
            plastic_write_count: 0,
            rms_commit: Buf::from_slice(&vec![1.0; d3]),
            g_rms_commit: Buf::zeros(d3),
            w_commit: rng.normal_buf(d3 * d3, std_d3),
            g_w_commit: Buf::zeros(d3 * d3),
            w_arl_gate: rng.normal_buf(d3, std_d3),
            g_w_arl_gate: Buf::zeros(d3),
        }
    }

    fn nearest_slot(&self, key_query: &[f32]) -> (usize, f32) {
        let q_inv = 1.0 / (key_query.iter().map(|x| x * x).sum::<f32>() + 1e-8).sqrt();
        let mut best_s = 0usize;
        let mut best_cos = f32::NEG_INFINITY;
        for (s, sk) in self.slot_keys.iter().enumerate() {
            let dot: f32 = sk
                .iter()
                .zip(key_query.iter())
                .map(|(a, b)| a * (b * q_inv))
                .sum();
            if dot > best_cos {
                best_cos = dot;
                best_s = s;
            }
        }
        (best_s, best_cos)
    }

    /// Online Zero-Backprop (`M=0, V=0`) Delta Erasure-and-Write into Sparse-Slot `ZBT` inside `null(P^T)`.
    /// Strictly gated by `pi_prov` (`ProvenanceGate`): untrusted inputs (`pi_prov == false`) perform 0 writes.
    pub fn online_zbt_delta_write(
        &mut self,
        key: &[f32],
        v_target: &[f32],
        alpha: f32,
        beta: f32,
        pi_prov: bool,
    ) -> Option<usize> {
        if !pi_prov {
            return None;
        }
        assert_eq!(key.len(), self.d3);
        assert_eq!(v_target.len(), self.d3);
        let (slot_idx, cos_match) = self.nearest_slot(key);
        // Bind slot key tightly if slot was fresh or near-matching
        if cos_match < 0.95 {
            let mut kn = key.to_vec();
            let inv = 1.0 / (kn.iter().map(|x| x * x).sum::<f32>() + 1e-8).sqrt();
            for x in &mut kn {
                *x *= inv;
            }
            self.slot_keys[slot_idx] = kn;
        }

        let v_buf = Buf::from_slice(v_target);
        #[cfg(feature = "cuda")]
        unsafe {
            g04_zbt_nullspace_delta_write_f32(
                self.p_basis.as_ptr(),
                v_buf.as_ptr(),
                self.slot_vals_perp.as_mut_ptr(),
                slot_idx as i32,
                self.d3 as i32,
                self.r_prot as i32,
                alpha,
                beta,
            );
        }
        #[cfg(not(feature = "cuda"))]
        {
            let pv = self.p_basis.to_vec();
            let mut sv = self.slot_vals_perp.to_vec();
            let mut coeffs = vec![0.0f32; self.r_prot];
            for c in 0..self.r_prot {
                let mut dot = 0.0f32;
                for d in 0..self.d3 {
                    dot += pv[d * self.r_prot + c] * v_target[d];
                }
                coeffs[c] = dot;
            }
            for d in 0..self.d3 {
                let mut proj = 0.0f32;
                for c in 0..self.r_prot {
                    proj += pv[d * self.r_prot + c] * coeffs[c];
                }
                let v_perp = v_target[d] - proj;
                let old_s = sv[slot_idx * self.d3 + d];
                sv[slot_idx * self.d3 + d] = alpha * old_s + beta * (v_perp - alpha * old_s);
            }
            self.slot_vals_perp = Buf::from_slice(&sv);
        }
        self.plastic_write_count += 1;
        Some(slot_idx)
    }

    /// Queries Sparse-Slot `ZBT` for a single key (`z + val_perp` when cosine affinity `> 0.55`).
    pub fn query_zbt_slot(&self, key: &[f32]) -> Vec<f32> {
        let (slot_idx, cos_sim) = self.nearest_slot(key);
        if cos_sim < 0.55 || self.plastic_write_count == 0 {
            return vec![0.0; self.d3];
        }
        let sv = self.slot_vals_perp.to_vec();
        sv[slot_idx * self.d3..(slot_idx + 1) * self.d3]
            .iter()
            .map(|&v| v * cos_sim)
            .collect()
    }

    /// Computes Frobenius norm `||slot_vals_perp @ P||_F` verifying `0.0%` protected core grammar drift!
    pub fn protected_drift_frobenius(&self) -> f32 {
        let pv = self.p_basis.to_vec();
        let sv = self.slot_vals_perp.to_vec();
        let mut sq_err = 0.0f64;
        for s in 0..self.n_slots {
            let row = &sv[s * self.d3..(s + 1) * self.d3];
            if row.iter().all(|&x| x == 0.0) {
                continue;
            }
            for c in 0..self.r_prot {
                let mut dot = 0.0f64;
                for d in 0..self.d3 {
                    dot += (row[d] as f64) * (pv[d * self.r_prot + c] as f64);
                }
                sq_err += dot * dot;
            }
        }
        sq_err.sqrt() as f32
    }

    /// Executes Stage 3 at the end of `loop_idx`:
    /// 1. Applies Sparse-Slot `ZBT` plastic readout (if any slots are active),
    /// 2. Scatter-adds residual commit (`1.0 * delta` for mandatory `R <= min_arl_loops`,
    ///    and `C^0` threshold-continuous `alpha_s * delta` for adaptive `Loop 3+`),
    /// 3. Strictly enforces `R >= 2` (`loop_idx + 1 < min_arl_loops` => 100% survival, `0.000% R = 1`),
    ///    and for `loop_idx + 1 >= min_arl_loops` compacts hard chunks (`delta_hat > tau_exit`) for Loop 3+!
    pub fn forward_loop_end(
        &self,
        z_in: &Buf,
        committed_y: &mut Buf,
        active_indices: &[i32],
        entry_alphas: Option<&[f32]>,
        loop_idx: usize,
        tau_exit: f32,
    ) -> (Vec<i32>, Vec<i32>, Option<Vec<f32>>, Stage3Cache) {
        let rows = active_indices.len();
        let z_after_zbt = if self.plastic_write_count == 0 {
            clone_buf_d2d(z_in)
        } else {
            let mut zv = z_in.to_vec();
            for r in 0..rows {
                let delta = self.query_zbt_slot(&zv[r * self.d3..(r + 1) * self.d3]);
                for d in 0..self.d3 {
                    zv[r * self.d3 + d] += delta[d];
                }
            }
            Buf::from_slice(&zv)
        };

        let z_norm = backend::rmsnorm(&z_after_zbt, &self.rms_commit, rows, self.d3, 1e-5);
        let raw_delta = backend::linear(&z_norm, &self.w_commit, rows, self.d3, self.d3);
        let is_uninit_loop0 = loop_idx == 0
            && committed_y.len() == 0
            && rows > 0
            && active_indices
                .iter()
                .enumerate()
                .all(|(i, &g)| g == i as i32);
        let is_identity_all = is_uninit_loop0
            || (rows * self.d3 == committed_y.len()
                && active_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &g)| g == i as i32));

        let (entry_alphas_saved, entry_alphas_dev, raw_commit_delta) =
            if let Some(alphas) = entry_alphas {
                assert_eq!(alphas.len(), rows);
                let alphas_dev = Buf::from_slice(alphas);
                let gated_delta = scale_rows(&raw_delta, &alphas_dev, alphas, rows, self.d3);
                if is_uninit_loop0 {
                    *committed_y = gated_delta;
                } else if is_identity_all {
                    *committed_y = backend::axpy(committed_y, &gated_delta, 1.0);
                } else {
                    scatter_add_rows(&gated_delta, active_indices, committed_y, self.d3);
                }
                (Some(alphas.to_vec()), Some(alphas_dev), Some(raw_delta))
            } else {
                if is_uninit_loop0 {
                    *committed_y = raw_delta;
                } else if is_identity_all {
                    *committed_y = backend::axpy(committed_y, &raw_delta, 1.0);
                } else {
                    scatter_add_rows(&raw_delta, active_indices, committed_y, self.d3);
                }
                (None, None, None)
            };

        // HARD ARCHITECTURAL GUARDRAIL: `0.000% R = 1`!
        // When `loop_idx + 1 < self.min_arl_loops` (e.g. Loop 1, `loop_idx == 0`), 100% of phrases MUST continue!
        let mut next_global_indices = Vec::with_capacity(rows);
        let mut survivor_pos_in_active = Vec::with_capacity(rows);
        let mut survivor_step_gammas = Vec::new();
        let mut survivor_dalpha_dlogit = Vec::new();
        let mut next_alphas = None;
        let mut arl_raw_logits_dev = None;

        if loop_idx + 1 < self.min_arl_loops {
            for (pos, &g_idx) in active_indices.iter().enumerate() {
                next_global_indices.push(g_idx);
                survivor_pos_in_active.push(pos as i32);
            }
        } else if tau_exit < 1.0 && rows > 0 {
            let raw_logits_buf = backend::linear(&z_norm, &self.w_arl_gate, rows, self.d3, 1);
            let raw_logits = raw_logits_buf.to_vec();
            let denom = (1.0 - tau_exit).max(1e-4);
            let mut next_alphas_vec = Vec::with_capacity(rows);
            for (pos, &g_idx) in active_indices.iter().enumerate() {
                let logit = (raw_logits[pos] + self.arl_bias).clamp(-15.0, 15.0);
                let delta_hat = 1.0 / (1.0 + (-logit).exp());
                if delta_hat > tau_exit {
                    let step_gamma = ((delta_hat - tau_exit) / denom).clamp(0.0, 1.0);
                    let prev_a = entry_alphas.map(|a| a[pos]).unwrap_or(1.0);
                    next_global_indices.push(g_idx);
                    survivor_pos_in_active.push(pos as i32);
                    next_alphas_vec.push(prev_a * step_gamma);
                    survivor_step_gammas.push(step_gamma);
                    survivor_dalpha_dlogit.push(prev_a * delta_hat * (1.0 - delta_hat) / denom);
                }
            }
            if !next_alphas_vec.is_empty() {
                next_alphas = Some(next_alphas_vec);
            }
            arl_raw_logits_dev = Some(raw_logits_buf);
        }

        (
            next_global_indices,
            survivor_pos_in_active.clone(),
            next_alphas,
            Stage3Cache {
                active_indices: active_indices.to_vec(),
                survivor_pos_in_active,
                z_after_zbt,
                z_norm,
                entry_alphas: entry_alphas_saved,
                entry_alphas_dev,
                raw_commit_delta,
                arl_raw_logits_dev,
                survivor_step_gammas,
                survivor_dalpha_dlogit,
            },
        )
    }

    pub fn backward_loop_end(
        &mut self,
        cache: &Stage3Cache,
        d_committed_y_full: &Buf,
        d_z_next_survivors: Option<&Buf>,
        d_alpha_next_survivors: Option<&[f32]>,
    ) -> (Buf, Option<Vec<f32>>) {
        let rows = cache.active_indices.len();
        let is_identity_all = rows * self.d3 == d_committed_y_full.len()
            && cache
                .active_indices
                .iter()
                .enumerate()
                .all(|(i, &g)| g == i as i32);

        let compacted_dy;
        let d_commit_active: &Buf = if is_identity_all {
            d_committed_y_full
        } else {
            compacted_dy = compact_rows(d_committed_y_full, &cache.active_indices, self.d3);
            &compacted_dy
        };

        let (mut dz_norm, d_alpha_to_prev) =
            if let (Some(ref alphas_dev), Some(ref alphas_host), Some(ref raw_delta)) = (
                &cache.entry_alphas_dev,
                &cache.entry_alphas,
                &cache.raw_commit_delta,
            ) {
                let (d_raw_delta, mut d_entry_alpha) = arl_gate_bwd_rows(
                    d_commit_active,
                    raw_delta,
                    alphas_dev,
                    alphas_host,
                    rows,
                    self.d3,
                );
                if let Some(d_a_next) = d_alpha_next_survivors {
                    for (s, &pos_i32) in cache.survivor_pos_in_active.iter().enumerate() {
                        d_entry_alpha[pos_i32 as usize] +=
                            d_a_next[s] * cache.survivor_step_gammas[s];
                    }
                }
                let dzn = backend::linear_backward(
                    &d_raw_delta,
                    &cache.z_norm,
                    &self.w_commit,
                    &mut self.g_w_commit,
                    rows,
                    self.d3,
                    self.d3,
                );
                (dzn, Some(d_entry_alpha))
            } else {
                let dzn = backend::linear_backward(
                    d_commit_active,
                    &cache.z_norm,
                    &self.w_commit,
                    &mut self.g_w_commit,
                    rows,
                    self.d3,
                    self.d3,
                );
                (dzn, None)
            };

        if let Some(ref arl_raw_logits_dev) = cache.arl_raw_logits_dev {
            // 1. Exact analytical Byte-NLL utility gradient from Loop (r+1) survivors (updates w_arl_gate + z_norm):
            if let Some(d_a_next) = d_alpha_next_survivors {
                if !d_a_next.is_empty() {
                    let mut d_logit_util = vec![0.0f32; rows];
                    for (s, &pos_i32) in cache.survivor_pos_in_active.iter().enumerate() {
                        d_logit_util[pos_i32 as usize] +=
                            d_a_next[s] * cache.survivor_dalpha_dlogit[s];
                    }
                    let d_util_dev = Buf::from_slice(&d_logit_util);
                    let dz_norm_util = backend::linear_backward(
                        &d_util_dev,
                        &cache.z_norm,
                        &self.w_arl_gate,
                        &mut self.g_w_arl_gate,
                        rows,
                        self.d3,
                        1,
                    );
                    dz_norm = backend::axpy(&dz_norm, &dz_norm_util, 1.0);
                }
            }
            // 2. All-phrase ARL-Toll post-commit surprise ranking supervision (stop-grad wrt z_norm):
            if self.arl_toll_scale > 0.0 && rows >= 2 {
                let d_toll_dev = arl_toll_surprise_grad(
                    d_commit_active,
                    arl_raw_logits_dev,
                    rows,
                    self.d3,
                    self.arl_toll_scale,
                );
                let _stop_grad_dz = backend::linear_backward(
                    &d_toll_dev,
                    &cache.z_norm,
                    &self.w_arl_gate,
                    &mut self.g_w_arl_gate,
                    rows,
                    self.d3,
                    1,
                );
            }
        }

        let mut dz = backend::rmsnorm_backward(
            &cache.z_after_zbt,
            &self.rms_commit,
            &dz_norm,
            &mut self.g_rms_commit,
            rows,
            self.d3,
            1e-5,
        );
        if let Some(d_surv) = d_z_next_survivors {
            if !cache.survivor_pos_in_active.is_empty() {
                let surv_all = cache.survivor_pos_in_active.len() == rows
                    && cache
                        .survivor_pos_in_active
                        .iter()
                        .enumerate()
                        .all(|(i, &p)| p == i as i32);
                if surv_all {
                    dz = backend::axpy(&dz, d_surv, 1.0);
                } else {
                    scatter_add_rows(d_surv, &cache.survivor_pos_in_active, &mut dz, self.d3);
                }
            }
        }
        (dz, d_alpha_to_prev)
    }

    pub fn zero_grad(&mut self) {
        self.g_rms_commit.zero_fill();
        self.g_w_commit.zero_fill();
        self.g_w_arl_gate.zero_fill();
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<ParamGradRef<'a>>) {
        let d3 = self.d3;
        out.push(ParamGradRef {
            w: &mut self.w_commit,
            g: &mut self.g_w_commit,
            rows: d3,
            cols: d3,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_arl_gate,
            g: &mut self.g_w_arl_gate,
            rows: 1,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.rms_commit,
            g: &mut self.g_rms_commit,
            rows: 1,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
    }
}

pub fn run_gate_g4_4(cfg: &Galois04Config) -> GateReport {
    let t0 = Instant::now();
    let mut rng = Rng::new(0x0404_2026);
    let mut st3 = TrunkStage3ZbtArl::new(cfg, &mut rng);
    let n_phrases = 48usize;
    let z = rng.normal_buf(n_phrases * cfg.d3_phrase, 0.8);
    let mut y = Buf::zeros(n_phrases * cfg.d3_phrase);
    let all_idx: Vec<i32> = (0..n_phrases as i32).collect();

    // 1. Test Loop 1 (`loop_idx == 0`) with extreme `tau_exit = 0.9999`: MUST STILL SURVIVE 100.0% (`0.000% R=1`)!
    let (surv_loop1, _, alphas1, cache0) =
        st3.forward_loop_end(&z, &mut y, &all_idx, None, 0, 0.9999);
    let r1_exit_pct = (1.0 - (surv_loop1.len() as f32 / n_phrases as f32)) * 100.0;

    // 2. Test Loop 2 (`loop_idx == 1`) with `tau_exit = 0.50`: selective physical row compaction + soft gates
    let (surv_loop2, _, alphas2, cache1) =
        st3.forward_loop_end(&z, &mut y, &surv_loop1, alphas1.as_deref(), 1, 0.50);
    let z_compacted = compact_rows(&z, &surv_loop2, cfg.d3_phrase);
    let (_, _, _, cache2) = st3.forward_loop_end(
        &z_compacted,
        &mut y,
        &surv_loop2,
        alphas2.as_deref(),
        2,
        2.0,
    );

    // 3. Test ProvenanceGate (`pi_prov == false` blocked) & 24 online Delta writes (`pi_prov == true`) in `null(P^T)`
    let k_untrusted = rng.normal_buf(cfg.d3_phrase, 1.0).to_vec();
    let v_untrusted = rng.normal_buf(cfg.d3_phrase, 1.0).to_vec();
    let blocked_res = st3.online_zbt_delta_write(&k_untrusted, &v_untrusted, 0.9, 0.8, false);

    let k_fact = rng.normal_buf(cfg.d3_phrase, 1.0).to_vec();
    let v_fact_old = rng.normal_buf(cfg.d3_phrase, 1.0).to_vec();
    let v_fact_new = rng.normal_buf(cfg.d3_phrase, 1.0).to_vec();
    st3.online_zbt_delta_write(&k_fact, &v_fact_old, 0.9, 0.9, true);
    for _ in 0..22 {
        let kd = rng.normal_buf(cfg.d3_phrase, 1.0).to_vec();
        let vd = rng.normal_buf(cfg.d3_phrase, 1.0).to_vec();
        st3.online_zbt_delta_write(&kd, &vd, 0.92, 0.65, true);
    }
    // Overwrite `k_fact` with `v_fact_new` via Delta erasure-and-write!
    st3.online_zbt_delta_write(&k_fact, &v_fact_new, 0.95, 0.98, true);

    let drift_frob = st3.protected_drift_frobenius();
    let recalled_perp = st3.query_zbt_slot(&k_fact);
    let recall_norm = recalled_perp.iter().map(|x| x * x).sum::<f32>().sqrt();

    // 4. Backward gradient flow across compacted ARL loops + verify non-zero `g_w_arl_gate`!
    st3.zero_grad();
    let dy_full = rng.normal_buf(n_phrases * cfg.d3_phrase, 0.1);
    let (dz2, d_alpha2) = st3.backward_loop_end(&cache2, &dy_full, None, None);
    let (dz1, d_alpha1) = st3.backward_loop_end(&cache1, &dy_full, Some(&dz2), d_alpha2.as_deref());
    let (dz0, _) = st3.backward_loop_end(&cache0, &dy_full, Some(&dz1), d_alpha1.as_deref());
    backend::sync();
    let g_arl_norm = st3
        .g_w_arl_gate
        .to_vec()
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();

    let passed = surv_loop1.len() == n_phrases
        && r1_exit_pct == 0.0
        && !surv_loop2.is_empty()
        && surv_loop2.len() < n_phrases
        && z_compacted.len() == surv_loop2.len() * cfg.d3_phrase
        && blocked_res.is_none()
        && drift_frob < 1e-4
        && recall_norm > 0.1
        && g_arl_norm > 1e-6
        && g_arl_norm.is_finite()
        && dz0.to_vec().iter().all(|x| x.is_finite());

    GateReport {
        gate_id: "G4-4",
        title: "Sparse-Slot ZBT Zero-Drift & ARL R>=2",
        passed,
        metrics_summary: format!(
            "R=1 exit={:.3}% (0.000% enforced), Loop2 compacted {}/{} phrases, |g_arl|={:.2e}, ||Delta_W P||_F={:.2e}, ZBT writes={}",
            r1_exit_pct,
            surv_loop2.len(),
            n_phrases,
            g_arl_norm,
            drift_frob,
            st3.plastic_write_count
        ),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arl_soft_gate_analytical_grad_matches_finite_diff_and_toll_supervises_all() {
        #[cfg(feature = "cuda")]
        let _guard = backend::cuda_test_lock();

        let mut cfg = Galois04Config::from_preset("mini").unwrap();
        cfg.d3_phrase = 32;
        cfg.zbt_protected_rank = 8;
        cfg.zbt_slots = 16;

        let mut rng = Rng::new(0xA410_2026);
        let mut st3 = TrunkStage3ZbtArl::new(&cfg, &mut rng);
        st3.arl_toll_scale = 0.0; // Isolate pure NLL utility chain rule first
        st3.arl_bias = 0.10;

        let np = 12usize;
        let d3 = cfg.d3_phrase;
        let z0 = rng.normal_buf(np * d3, 0.9);
        let z1 = rng.normal_buf(np * d3, 0.9);
        let target = rng.normal_buf(np * d3, 0.7).to_vec();
        let all_idx: Vec<i32> = (0..np as i32).collect();

        // Pick `tau` at the midpoint of the widest interior gap in `delta_hat` so `±eps` never crosses the ReLU kink
        let z1_norm = backend::rmsnorm(&z1, &st3.rms_commit, np, d3, 1e-5);
        let mut probs: Vec<f32> = backend::linear(&z1_norm, &st3.w_arl_gate, np, d3, 1)
            .to_vec()
            .into_iter()
            .map(|u| 1.0 / (1.0 + (-(u + st3.arl_bias)).exp()))
            .collect();
        probs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut best_gap = 0.0f32;
        let mut tau = 0.45f32;
        for i in 2..(np - 2) {
            let gap = probs[i + 1] - probs[i];
            if gap > best_gap {
                best_gap = gap;
                tau = 0.5 * (probs[i] + probs[i + 1]);
            }
        }
        assert!(best_gap > 1e-2, "interior gap must separate kink");

        let eval_loss = |model: &TrunkStage3ZbtArl| -> f64 {
            let mut y = Buf::zeros(np * d3);
            let (s1, _, a1, _) = model.forward_loop_end(&z0, &mut y, &all_idx, None, 0, tau);
            let (s2, surv_pos, a2, _) =
                model.forward_loop_end(&z1, &mut y, &s1, a1.as_deref(), 1, tau);
            if !s2.is_empty() {
                let z2 = compact_rows(&z1, &surv_pos, d3);
                let _ = model.forward_loop_end(&z2, &mut y, &s2, a2.as_deref(), 2, 2.0);
            }
            let yv = y.to_vec();
            yv.iter()
                .zip(target.iter())
                .map(|(&yi, &ti)| {
                    let diff = (yi - ti) as f64;
                    0.5 * diff * diff
                })
                .sum()
        };

        let mut y = Buf::zeros(np * d3);
        let (s1, _, a1, c0) = st3.forward_loop_end(&z0, &mut y, &all_idx, None, 0, tau);
        let (s2, surv_pos, a2, c1) = st3.forward_loop_end(&z1, &mut y, &s1, a1.as_deref(), 1, tau);
        assert!(!s2.is_empty(), "must have survivors for utility grad test");
        let z2 = compact_rows(&z1, &surv_pos, d3);
        let (_, _, _, c2) = st3.forward_loop_end(&z2, &mut y, &s2, a2.as_deref(), 2, 2.0);

        let dy_vec: Vec<f32> = y
            .to_vec()
            .iter()
            .zip(target.iter())
            .map(|(&yi, &ti)| yi - ti)
            .collect();
        let dy = Buf::from_slice(&dy_vec);

        st3.zero_grad();
        let (dz2, da2) = st3.backward_loop_end(&c2, &dy, None, None);
        let (dz1, da1) = st3.backward_loop_end(&c1, &dy, Some(&dz2), da2.as_deref());
        let _ = st3.backward_loop_end(&c0, &dy, Some(&dz1), da1.as_deref());
        let g_analytical = st3.g_w_arl_gate.to_vec();

        let eps = 1e-3f32;
        let w_orig = st3.w_arl_gate.to_vec();
        let mut max_abs_err = 0.0f64;
        let mut grad_norm_sq = 0.0f64;
        for j in 0..d3 {
            let mut wp = w_orig.clone();
            wp[j] += eps;
            st3.w_arl_gate = Buf::from_slice(&wp);
            let lp = eval_loss(&st3);

            let mut wm = w_orig.clone();
            wm[j] -= eps;
            st3.w_arl_gate = Buf::from_slice(&wm);
            let lm = eval_loss(&st3);

            let fd = (lp - lm) / (2.0 * eps as f64);
            let ana = g_analytical[j] as f64;
            max_abs_err = max_abs_err.max((ana - fd).abs());
            grad_norm_sq += ana * ana;
        }
        st3.w_arl_gate = Buf::from_slice(&w_orig);
        let gnorm = grad_norm_sq.sqrt();
        assert!(gnorm > 1e-4, "utility grad must be non-zero");
        assert!(
            max_abs_err < 1e-3 * gnorm.max(1.0),
            "ARL utility grad FD mismatch: max_abs_err={max_abs_err:.3e}, gnorm={gnorm:.3e}"
        );

        // Also verify ARL-Toll surprise supervision produces non-zero `g_w_arl_gate` even when 0 phrases survive!
        st3.arl_toll_scale = 0.04;
        st3.zero_grad();
        let mut y_ns = Buf::zeros(np * d3);
        let (s_ns, _, _, c_ns) = st3.forward_loop_end(&z1, &mut y_ns, &all_idx, None, 1, 0.999);
        assert!(s_ns.is_empty());
        let _ = st3.backward_loop_end(&c_ns, &dy, None, None);
        let toll_gnorm: f32 = st3
            .g_w_arl_gate
            .to_vec()
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt();
        assert!(
            toll_gnorm > 1e-5,
            "ARL-Toll must supervise w_arl_gate even when 0 phrases survive"
        );
    }
}
