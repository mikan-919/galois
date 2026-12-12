//! Idea 1: Parasitic Additive-Path Probe & Norm-Decoupled Householder / SFDA Recurrence
//!
//! Implements and benchmarks:
//!   1. Howe (2026-07), "The Automaton Underneath: The Additive Input Pathway Is a
//!      Parasitic Attractor for State Tracking in Householder Linear RNNs" (arXiv:2609.18966)
//!      - Multi-reflection Householder product `R_{n_h}(x_t)...R_1(x_t)` (`R_i = I - 2 u_i u_i^T`)
//!        with optional QAKS 2x2 planar Givens phase control `Q(phi(x_t))`.
//!      - Controllable additive pathway `h_t = A(x_t) h_{t-1} + alpha_add * W_b x_t`.
//!      - Zero-retraining inference attenuation/zeroing probe `alpha_add := s in [1.0, 0.5, 0.2, 0.0]`.
//!      - Representation-relative reflection-length law `n_h >= max_g rank(I - P_g)` on
//!        `Z_2` (`n_h=1`), Non-Abelian `S_3` (`n_h=2`), and Non-Abelian `S_4` (`n_h=3`).
//!   2. Zhang (2026-06), "Semidirect Fourier Delta Attention (SFDA): Phase-Controlled
//!      Delta Memory with Constructive Chunk-WY Kernels" (arXiv:2607.11897)
//!      - Complex Hermitian / real 2x2 rotation-decay block recurrence:
//!        `S_t = (I - beta_t k_t k_t^*) Lambda_t S_{t-1} + beta_t k_t v_t^*`,
//!        `Lambda_t = diag(alpha_t * exp(i theta_t))`.
//!      - Division-free Constructive Left-to-Right Chunk-WY (`C = 16`) kernel:
//!        `P_tau = Gamma_tau - Y_tau M_tau W_tau^*`, `B_C^chunk = Y_{C-1} M_C V_C^*`.
//!      - Controlled KDA (`theta_t = 0`) vs SFDA (`learned phase`) modular counter OOD benchmark.

use crate::backend::{self, Buf};
use crate::model::Rng;
use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::time::Instant;

const EPS_NORM: f32 = 1e-12;
const EPS_RMS: f32 = 1e-6;
const SFDA_CHUNK_C: usize = 16;

// =============================================================================
// Lightweight AdamW State (zero external crates, exact bias-corrected AdamW)
// =============================================================================

#[derive(Clone)]
struct AdamWSlot {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamWSlot {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn step(&mut self, param: &mut [f32], grad: &[f32], lr: f32, wd: f32, step_idx: usize, gscale: f32) {
        let beta1 = 0.9f32;
        let beta2 = 0.98f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powi(step_idx as i32);
        let bc2 = 1.0 - beta2.powi(step_idx as i32);
        for i in 0..param.len() {
            let g = grad[i] * gscale;
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * g;
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            param[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * param[i]);
        }
    }
}

fn init_vec_from_buf(rng: &mut Rng, len: usize, std: f32) -> Vec<f32> {
    let b: Buf = rng.normal_buf(len, std);
    // Touch backend::axpy once on initialization paths if desired; to_vec copies cleanly from CPU/CUDA Buf.
    b.to_vec()
}

fn clip_grad_scale(grads: &[&[f32]], max_norm: f32) -> f32 {
    let mut sq = 0.0f64;
    for g in grads {
        for &v in *g {
            let vf = v as f64;
            sq += vf * vf;
        }
    }
    let norm = sq.sqrt() as f32;
    if norm > max_norm && norm > 0.0 {
        max_norm / norm
    } else {
        1.0
    }
}

fn l2_normalize(v: &[f32]) -> (Vec<f32>, f32) {
    let mut sq = 0.0f32;
    for &x in v {
        sq += x * x;
    }
    let r = (sq + EPS_NORM).sqrt();
    let mut u = vec![0.0f32; v.len()];
    let inv = 1.0 / r;
    for i in 0..v.len() {
        u[i] = v[i] * inv;
    }
    (u, r)
}

fn l2_normalize_bwd(u: &[f32], r: f32, du: &[f32]) -> Vec<f32> {
    let mut dot = 0.0f32;
    for i in 0..u.len() {
        dot += u[i] * du[i];
    }
    let inv = 1.0 / r;
    let mut dv = vec![0.0f32; u.len()];
    for i in 0..u.len() {
        dv[i] = (du[i] - u[i] * dot) * inv;
    }
    dv
}

// =============================================================================
// 1. Multi-Reflection Householder-Product + QAKS Planar Rotation Linear RNN
// =============================================================================

#[derive(Clone)]
struct HouseholderRnn {
    d_in: usize,
    dim: usize,
    n_h: usize,
    n_classes: usize,
    use_qaks: bool,
    use_rmsnorm: bool,
    logit_scale: f32,

    w_u: Vec<f32>,      // [n_h * dim, d_in]
    w_phi: Vec<f32>,    // [(dim / 2), d_in] (used when use_qaks = true)
    w_b: Vec<f32>,      // [dim, d_in]
    h0_raw: Vec<f32>,   // [dim] -> unit-normalized anchor h_0 = h0_raw / ||h0_raw||
    norm_w: Vec<f32>,   // [dim]
    w_out: Vec<f32>,    // [n_classes, dim]
}

#[derive(Default)]
struct HouseholderGrads {
    w_u: Vec<f32>,
    w_phi: Vec<f32>,
    w_b: Vec<f32>,
    h0_raw: Vec<f32>,
    norm_w: Vec<f32>,
    w_out: Vec<f32>,
}

struct HouseholderOpt {
    w_u: AdamWSlot,
    w_phi: AdamWSlot,
    w_b: AdamWSlot,
    h0_raw: AdamWSlot,
    norm_w: AdamWSlot,
    w_out: AdamWSlot,
}

#[derive(Clone, Copy, Debug)]
struct HouseholderDiag {
    loss: f32,
    acc: f32,
    mean_b_norm: f32,
    mean_h_norm: f32,
    final_h_norm: f32,
}

impl HouseholderRnn {
    fn new(
        d_in: usize,
        dim: usize,
        n_h: usize,
        n_classes: usize,
        use_qaks: bool,
        use_rmsnorm: bool,
        b_init_std: f32,
        rng: &mut Rng,
    ) -> Self {
        assert!(dim % 2 == 0, "HouseholderRnn dim must be even");
        let su = (1.0 / (d_in as f32).sqrt()).max(0.35);
        let sout = (1.0 / (dim as f32).sqrt()) * 0.8;
        let mut h0_raw = init_vec_from_buf(rng, dim, 1.0);
        let (h0_unit, _) = l2_normalize(&h0_raw);
        h0_raw.copy_from_slice(&h0_unit);

        Self {
            d_in,
            dim,
            n_h,
            n_classes,
            use_qaks,
            use_rmsnorm,
            logit_scale: 4.0,
            w_u: init_vec_from_buf(rng, n_h * dim * d_in, su),
            w_phi: init_vec_from_buf(rng, (dim / 2) * d_in, 0.25),
            w_b: init_vec_from_buf(rng, dim * d_in, b_init_std),
            h0_raw,
            norm_w: vec![1.0; dim],
            w_out: init_vec_from_buf(rng, n_classes * dim, sout),
        }
    }

    fn zero_grads(&self) -> HouseholderGrads {
        HouseholderGrads {
            w_u: vec![0.0; self.w_u.len()],
            w_phi: vec![0.0; self.w_phi.len()],
            w_b: vec![0.0; self.w_b.len()],
            h0_raw: vec![0.0; self.h0_raw.len()],
            norm_w: vec![0.0; self.norm_w.len()],
            w_out: vec![0.0; self.w_out.len()],
        }
    }

    fn new_opt(&self) -> HouseholderOpt {
        HouseholderOpt {
            w_u: AdamWSlot::new(self.w_u.len()),
            w_phi: AdamWSlot::new(self.w_phi.len()),
            w_b: AdamWSlot::new(self.w_b.len()),
            h0_raw: AdamWSlot::new(self.h0_raw.len()),
            norm_w: AdamWSlot::new(self.norm_w.len()),
            w_out: AdamWSlot::new(self.w_out.len()),
        }
    }

    fn apply_opt(
        &mut self,
        g: &HouseholderGrads,
        opt: &mut HouseholderOpt,
        lr: f32,
        wd_out: f32,
        wd_b: f32,
        step_idx: usize,
        train_b: bool,
    ) {
        let gscale = clip_grad_scale(
            &[&g.w_u, &g.w_phi, &g.w_b, &g.h0_raw, &g.norm_w, &g.w_out],
            2.0,
        );
        opt.w_u.step(&mut self.w_u, &g.w_u, lr, 0.0, step_idx, gscale);
        if self.use_qaks {
            opt.w_phi.step(&mut self.w_phi, &g.w_phi, lr, 0.0, step_idx, gscale);
        }
        if train_b {
            opt.w_b.step(&mut self.w_b, &g.w_b, lr, wd_b, step_idx, gscale);
        }
        opt.h0_raw.step(&mut self.h0_raw, &g.h0_raw, lr * 0.5, 0.0, step_idx, gscale);
        if self.use_rmsnorm {
            opt.norm_w.step(&mut self.norm_w, &g.norm_w, lr * 0.5, 0.0, step_idx, gscale);
        }
        opt.w_out.step(&mut self.w_out, &g.w_out, lr, wd_out, step_idx, gscale);
    }

    /// Materializes the explicit `dim x dim` orthogonal transition matrix `A(x)` for a single input `x`.
    fn transition_matrix(&self, x: &[f32]) -> Vec<f32> {
        let d = self.dim;
        let half = d / 2;
        let mut u_list = Vec::with_capacity(self.n_h);
        for i in 0..self.n_h {
            let mut v = vec![0.0f32; d];
            let w_off = i * d * self.d_in;
            for r in 0..d {
                let mut acc = 0.0f32;
                for c in 0..self.d_in {
                    acc += self.w_u[w_off + r * self.d_in + c] * x[c];
                }
                v[r] = acc;
            }
            let (u, _) = l2_normalize(&v);
            u_list.push(u);
        }

        let mut cs = vec![(1.0f32, 0.0f32); half];
        if self.use_qaks {
            for p in 0..half {
                let mut ang = 0.0f32;
                for c in 0..self.d_in {
                    ang += self.w_phi[p * self.d_in + c] * x[c];
                }
                cs[p] = (ang.cos(), ang.sin());
            }
        }

        // Column-by-column application to basis e_col -> A[:, col] stored row-major [row * d + col]
        let mut a = vec![0.0f32; d * d];
        for col in 0..d {
            let mut z = vec![0.0f32; d];
            z[col] = 1.0;
            for u in &u_list {
                let mut dot = 0.0f32;
                for r in 0..d {
                    dot += u[r] * z[r];
                }
                for r in 0..d {
                    z[r] -= 2.0 * dot * u[r];
                }
            }
            if self.use_qaks {
                for p in 0..half {
                    let (c, s) = cs[p];
                    let z0 = z[2 * p];
                    let z1 = z[2 * p + 1];
                    z[2 * p] = c * z0 - s * z1;
                    z[2 * p + 1] = s * z0 + c * z1;
                }
            }
            for row in 0..d {
                a[row * d + col] = z[row];
            }
        }
        a
    }

    /// Forward pass returning logits `[B * T * K]` and diagnostic stats (no grad overhead).
    fn forward_eval(
        &self,
        x_seq: &[f32],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        alpha_add: f32,
        lambda_b: f32,
    ) -> (Vec<f32>, f64, HouseholderDiag) {
        let d = self.dim;
        let half = d / 2;
        let k = self.n_classes;
        let (h0, _) = l2_normalize(&self.h0_raw);

        let mut all_logits = vec![0.0f32; batch * seq_len * k];
        let mut total_ce = 0.0f64;
        let mut total_reg = 0.0f64;
        let mut correct = 0usize;
        let mut sum_b_norm = 0.0f64;
        let mut sum_h_norm = 0.0f64;
        let mut sum_final_h_norm = 0.0f64;
        let inv_bt = 1.0 / ((batch * seq_len) as f64);

        let mut v = vec![0.0f32; d];
        let mut u = vec![0.0f32; d];
        let mut feat = vec![0.0f32; d];

        for b in 0..batch {
            let mut h = h0.clone();
            for t in 0..seq_len {
                let bt_idx = b * seq_len + t;
                let x = &x_seq[bt_idx * self.d_in..(bt_idx + 1) * self.d_in];

                // n_h Householder reflections
                for i in 0..self.n_h {
                    let w_off = i * d * self.d_in;
                    let mut sq = 0.0f32;
                    for r in 0..d {
                        let mut acc = 0.0f32;
                        for c in 0..self.d_in {
                            acc += self.w_u[w_off + r * self.d_in + c] * x[c];
                        }
                        v[r] = acc;
                        sq += acc * acc;
                    }
                    let inv_r = 1.0 / (sq + EPS_NORM).sqrt();
                    let mut dot = 0.0f32;
                    for r in 0..d {
                        u[r] = v[r] * inv_r;
                        dot += u[r] * h[r];
                    }
                    for r in 0..d {
                        h[r] -= 2.0 * dot * u[r];
                    }
                }

                // Optional QAKS 2x2 planar Givens rotation
                if self.use_qaks {
                    for p in 0..half {
                        let mut ang = 0.0f32;
                        for c in 0..self.d_in {
                            ang += self.w_phi[p * self.d_in + c] * x[c];
                        }
                        let (s, c_ang) = ang.sin_cos();
                        let h0p = h[2 * p];
                        let h1p = h[2 * p + 1];
                        h[2 * p] = c_ang * h0p - s * h1p;
                        h[2 * p + 1] = s * h0p + c_ang * h1p;
                    }
                }

                // Additive input pathway b_t = W_b x_t
                let mut bt_sq = 0.0f32;
                for r in 0..d {
                    let mut acc = 0.0f32;
                    for c in 0..self.d_in {
                        acc += self.w_b[r * self.d_in + c] * x[c];
                    }
                    bt_sq += acc * acc;
                    h[r] += alpha_add * acc;
                }
                sum_b_norm += (bt_sq.sqrt()) as f64;
                total_reg += 0.5 * (lambda_b as f64) * (bt_sq as f64) * inv_bt;

                let mut h_sq = 0.0f32;
                for &hv in &h {
                    h_sq += hv * hv;
                }
                let h_norm = h_sq.sqrt();
                sum_h_norm += h_norm as f64;
                if t + 1 == seq_len {
                    sum_final_h_norm += h_norm as f64;
                }

                // Readout (optional RMSNorm + scaled linear projection)
                if self.use_rmsnorm {
                    let inv_rms = 1.0 / (h_sq / (d as f32) + EPS_RMS).sqrt();
                    for r in 0..d {
                        feat[r] = h[r] * inv_rms * self.norm_w[r];
                    }
                } else {
                    feat.copy_from_slice(&h);
                }

                let out_slice = &mut all_logits[bt_idx * k..(bt_idx + 1) * k];
                let mut max_l = f32::NEG_INFINITY;
                let mut pred = 0usize;
                for cls in 0..k {
                    let mut acc = 0.0f32;
                    for r in 0..d {
                        acc += self.w_out[cls * d + r] * feat[r];
                    }
                    let l = acc * self.logit_scale;
                    out_slice[cls] = l;
                    if l > max_l {
                        max_l = l;
                        pred = cls;
                    }
                }

                if !targets.is_empty() {
                    let y = targets[bt_idx];
                    if pred == y {
                        correct += 1;
                    }
                    let mut sum_exp = 0.0f64;
                    for &l in out_slice.iter() {
                        sum_exp += ((l - max_l) as f64).exp();
                    }
                    let lse = (max_l as f64) + sum_exp.ln();
                    total_ce += (lse - (out_slice[y] as f64)) * inv_bt;
                }
            }
        }

        let total_loss = total_ce + total_reg;
        let diag = HouseholderDiag {
            loss: total_loss as f32,
            acc: if targets.is_empty() {
                0.0
            } else {
                (correct as f32) / ((batch * seq_len) as f32)
            },
            mean_b_norm: (sum_b_norm * inv_bt) as f32,
            mean_h_norm: (sum_h_norm * inv_bt) as f32,
            final_h_norm: (sum_final_h_norm / (batch as f64)) as f32,
        };
        (all_logits, total_loss, diag)
    }

    /// Forward + exact analytical backward pass across `[B, T, d_in]`.
    fn forward_backward(
        &self,
        x_seq: &[f32],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        alpha_add: f32,
        lambda_b: f32,
        grads: &mut HouseholderGrads,
    ) -> HouseholderDiag {
        let d = self.dim;
        let half = d / 2;
        let k = self.n_classes;
        let bt_total = batch * seq_len;
        let inv_bt = 1.0 / (bt_total as f32);
        let (h0, h0_r) = l2_normalize(&self.h0_raw);

        // Saved activations per [b, t]
        let mut z_chain = vec![0.0f32; bt_total * (self.n_h + 1) * d];
        let mut u_saved = vec![0.0f32; bt_total * self.n_h * d];
        let mut r_saved = vec![0.0f32; bt_total * self.n_h];
        let mut q_saved = vec![0.0f32; bt_total * d];
        let mut cs_saved = vec![(1.0f32, 0.0f32); bt_total * half];
        let mut b_saved = vec![0.0f32; bt_total * d];
        let mut h_saved = vec![0.0f32; bt_total * d];
        let mut inv_rms_saved = vec![1.0f32; bt_total];
        let mut dlogits_all = vec![0.0f32; bt_total * k];

        let mut total_ce = 0.0f64;
        let mut total_reg = 0.0f64;
        let mut correct = 0usize;
        let mut sum_b_norm = 0.0f64;
        let mut sum_h_norm = 0.0f64;
        let mut sum_final_h_norm = 0.0f64;

        for b in 0..batch {
            let mut h = h0.clone();
            for t in 0..seq_len {
                let bt = b * seq_len + t;
                let x = &x_seq[bt * self.d_in..(bt + 1) * self.d_in];

                let z_base = bt * (self.n_h + 1) * d;
                z_chain[z_base..z_base + d].copy_from_slice(&h);

                for i in 0..self.n_h {
                    let w_off = i * d * self.d_in;
                    let mut v = vec![0.0f32; d];
                    for r in 0..d {
                        let mut acc = 0.0f32;
                        for c in 0..self.d_in {
                            acc += self.w_u[w_off + r * self.d_in + c] * x[c];
                        }
                        v[r] = acc;
                    }
                    let (u, r_norm) = l2_normalize(&v);
                    let z_in = &z_chain[z_base + i * d..z_base + (i + 1) * d];
                    let mut dot = 0.0f32;
                    for r in 0..d {
                        dot += u[r] * z_in[r];
                    }
                    let mut z_next = vec![0.0f32; d];
                    for r in 0..d {
                        z_next[r] = z_in[r] - 2.0 * dot * u[r];
                    }
                    z_chain[z_base + (i + 1) * d..z_base + (i + 2) * d].copy_from_slice(&z_next);
                    u_saved[(bt * self.n_h + i) * d..(bt * self.n_h + i + 1) * d].copy_from_slice(&u);
                    r_saved[bt * self.n_h + i] = r_norm;
                }

                let z_top = &z_chain[z_base + self.n_h * d..z_base + (self.n_h + 1) * d];
                let q_slice = &mut q_saved[bt * d..(bt + 1) * d];
                if self.use_qaks {
                    for p in 0..half {
                        let mut ang = 0.0f32;
                        for c in 0..self.d_in {
                            ang += self.w_phi[p * self.d_in + c] * x[c];
                        }
                        let (s, c_ang) = ang.sin_cos();
                        cs_saved[bt * half + p] = (c_ang, s);
                        q_slice[2 * p] = c_ang * z_top[2 * p] - s * z_top[2 * p + 1];
                        q_slice[2 * p + 1] = s * z_top[2 * p] + c_ang * z_top[2 * p + 1];
                    }
                } else {
                    q_slice.copy_from_slice(z_top);
                }

                let mut bt_sq = 0.0f32;
                for r in 0..d {
                    let mut acc = 0.0f32;
                    for c in 0..self.d_in {
                        acc += self.w_b[r * self.d_in + c] * x[c];
                    }
                    b_saved[bt * d + r] = acc;
                    bt_sq += acc * acc;
                    h[r] = q_slice[r] + alpha_add * acc;
                }
                h_saved[bt * d..(bt + 1) * d].copy_from_slice(&h);

                sum_b_norm += (bt_sq.sqrt()) as f64;
                total_reg += 0.5 * (lambda_b as f64) * (bt_sq as f64) * (inv_bt as f64);

                let mut h_sq = 0.0f32;
                for &hv in &h {
                    h_sq += hv * hv;
                }
                let h_norm = h_sq.sqrt();
                sum_h_norm += h_norm as f64;
                if t + 1 == seq_len {
                    sum_final_h_norm += h_norm as f64;
                }

                let feat: Vec<f32> = if self.use_rmsnorm {
                    let inv_rms = 1.0 / (h_sq / (d as f32) + EPS_RMS).sqrt();
                    inv_rms_saved[bt] = inv_rms;
                    (0..d).map(|r| h[r] * inv_rms * self.norm_w[r]).collect()
                } else {
                    h.clone()
                };

                let mut logits = vec![0.0f32; k];
                let mut max_l = f32::NEG_INFINITY;
                let mut pred = 0usize;
                for cls in 0..k {
                    let mut acc = 0.0f32;
                    for r in 0..d {
                        acc += self.w_out[cls * d + r] * feat[r];
                    }
                    let l = acc * self.logit_scale;
                    logits[cls] = l;
                    if l > max_l {
                        max_l = l;
                        pred = cls;
                    }
                }

                let y = targets[bt];
                if pred == y {
                    correct += 1;
                }
                let mut sum_exp = 0.0f64;
                for &l in &logits {
                    sum_exp += ((l - max_l) as f64).exp();
                }
                let lse = (max_l as f64) + sum_exp.ln();
                total_ce += (lse - (logits[y] as f64)) * (inv_bt as f64);

                for cls in 0..k {
                    let prob = (((logits[cls] - max_l) as f64).exp() / sum_exp) as f32;
                    let dl = (prob - if cls == y { 1.0 } else { 0.0 }) * inv_bt * self.logit_scale;
                    dlogits_all[bt * k + cls] = dl;
                }
            }
        }

        // Exact analytical backward pass (reverse time t = seq_len-1 ..= 0)
        let mut dh0_acc = vec![0.0f32; d];
        for b in 0..batch {
            let mut dh_next = vec![0.0f32; d];
            for t in (0..seq_len).rev() {
                let bt = b * seq_len + t;
                let x = &x_seq[bt * self.d_in..(bt + 1) * self.d_in];
                let h = &h_saved[bt * d..(bt + 1) * d];
                let dl = &dlogits_all[bt * k..(bt + 1) * k];

                // Readout backward
                let feat: Vec<f32> = if self.use_rmsnorm {
                    let inv_rms = inv_rms_saved[bt];
                    (0..d).map(|r| h[r] * inv_rms * self.norm_w[r]).collect()
                } else {
                    h.to_vec()
                };

                let mut dfeat = vec![0.0f32; d];
                for cls in 0..k {
                    let g_cls = dl[cls];
                    for r in 0..d {
                        grads.w_out[cls * d + r] += g_cls * feat[r];
                        dfeat[r] += g_cls * self.w_out[cls * d + r];
                    }
                }

                let mut dh = dh_next;
                if self.use_rmsnorm {
                    let inv_rms = inv_rms_saved[bt];
                    let mut dot_wh = 0.0f32;
                    for r in 0..d {
                        grads.norm_w[r] += dfeat[r] * h[r] * inv_rms;
                        dot_wh += (dfeat[r] * self.norm_w[r]) * h[r];
                    }
                    let coeff = dot_wh * inv_rms * inv_rms * inv_rms / (d as f32);
                    for r in 0..d {
                        dh[r] += dfeat[r] * self.norm_w[r] * inv_rms - h[r] * coeff;
                    }
                } else {
                    for r in 0..d {
                        dh[r] += dfeat[r];
                    }
                }

                // Additive pathway + L2 norm regularization backward
                for r in 0..d {
                    let db_r = alpha_add * dh[r] + lambda_b * inv_bt * b_saved[bt * d + r];
                    for c in 0..self.d_in {
                        grads.w_b[r * self.d_in + c] += db_r * x[c];
                    }
                }

                // QAKS Givens rotation backward
                let mut dz = vec![0.0f32; d];
                if self.use_qaks {
                    let q_slice = &q_saved[bt * d..(bt + 1) * d];
                    for p in 0..half {
                        let (c_ang, s) = cs_saved[bt * half + p];
                        let dq0 = dh[2 * p];
                        let dq1 = dh[2 * p + 1];
                        dz[2 * p] = c_ang * dq0 + s * dq1;
                        dz[2 * p + 1] = -s * dq0 + c_ang * dq1;
                        let dphi = -dq0 * q_slice[2 * p + 1] + dq1 * q_slice[2 * p];
                        for c in 0..self.d_in {
                            grads.w_phi[p * self.d_in + c] += dphi * x[c];
                        }
                    }
                } else {
                    dz.copy_from_slice(&dh);
                }

                // Multi-reflection Householder chain backward: i = n_h-1 ..= 0
                let z_base = bt * (self.n_h + 1) * d;
                for i in (0..self.n_h).rev() {
                    let z_in = &z_chain[z_base + i * d..z_base + (i + 1) * d];
                    let u = &u_saved[(bt * self.n_h + i) * d..(bt * self.n_h + i + 1) * d];
                    let r_norm = r_saved[bt * self.n_h + i];

                    let mut u_dot_z = 0.0f32;
                    let mut u_dot_dz = 0.0f32;
                    for r in 0..d {
                        u_dot_z += u[r] * z_in[r];
                        u_dot_dz += u[r] * dz[r];
                    }

                    let mut du = vec![0.0f32; d];
                    let mut dz_prev = vec![0.0f32; d];
                    for r in 0..d {
                        du[r] = -2.0 * (u_dot_dz * z_in[r] + u_dot_z * dz[r]);
                        dz_prev[r] = dz[r] - 2.0 * u_dot_dz * u[r];
                    }

                    let dv = l2_normalize_bwd(u, r_norm, &du);
                    let w_off = i * d * self.d_in;
                    for r in 0..d {
                        for c in 0..self.d_in {
                            grads.w_u[w_off + r * self.d_in + c] += dv[r] * x[c];
                        }
                    }
                    dz = dz_prev;
                }

                dh_next = dz;
            }

            for r in 0..d {
                dh0_acc[r] += dh_next[r];
            }
        }

        let dh0_raw = l2_normalize_bwd(&h0, h0_r, &dh0_acc);
        for r in 0..d {
            grads.h0_raw[r] += dh0_raw[r];
        }

        let total_loss = total_ce + total_reg;
        HouseholderDiag {
            loss: total_loss as f32,
            acc: (correct as f32) / (bt_total as f32),
            mean_b_norm: (sum_b_norm / (bt_total as f64)) as f32,
            mean_h_norm: (sum_h_norm / (bt_total as f64)) as f32,
            final_h_norm: (sum_final_h_norm / (batch as f64)) as f32,
        }
    }
}

// =============================================================================
// 2. SFDA Semidirect Phase-Delta Memory & Constructive Chunk-WY Kernel (C = 16)
// =============================================================================
//
// Complex Hermitian algebra realized via real 2x2 rotation-decay blocks:
//   - m complex key channels  => real key dim   d_k = 2 * m
//   - mv complex val channels => real value dim d_v = 2 * mv
//   - Complex entry z = (z_r, z_i) represents [[z_r, -z_i], [z_i, z_r]].
//   - Recurrence:
//       S_t = (I - beta_t k_t k_t^*) Lambda_t S_{t-1} + beta_t k_t v_t^*
//       Lambda_{t, p} = alpha_{t, p} * exp(i * theta_{t, p})
//       o_t = S_t^* q_t   in C^{mv} ~= R^{2 * mv}
//   - When learn_phase = false: theta_{t, p} = 0 identically (controlled KDA baseline!).

#[inline]
fn cmul(ar: f32, ai: f32, br: f32, bi: f32) -> (f32, f32) {
    (ar * br - ai * bi, ar * bi + ai * br)
}

#[inline]
fn cconj_mul(ar: f32, ai: f32, br: f32, bi: f32) -> (f32, f32) {
    // conj(a) * b = (ar - i ai)(br + i bi)
    (ar * br + ai * bi, ar * bi - ai * br)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

#[derive(Clone)]
struct SfdaModel {
    d_in: usize,
    m: usize,          // complex key channels (real 2x2 blocks: d_k = 2*m)
    mv: usize,         // complex value channels (real d_v = 2*mv)
    n_classes: usize,
    learn_phase: bool, // false => KDA (theta_t = 0), true => SFDA (learned phase)
    logit_scale: f32,

    w_q: Vec<f32>,     // [2*m, d_in]
    w_k: Vec<f32>,     // [2*m, d_in]
    w_v: Vec<f32>,     // [2*mv, d_in]
    w_alpha: Vec<f32>, // [m, d_in]
    b_alpha: Vec<f32>, // [m]
    w_beta: Vec<f32>,  // [d_in]
    b_beta: f32,
    w_theta: Vec<f32>, // [m, d_in]
    s_init: Vec<f32>,  // [2 * m * mv] (stored as (re, im) per [p * mv + c])
    norm_w: Vec<f32>,  // [2 * mv] head output RMSNorm
    w_out: Vec<f32>,   // [n_classes, 2*mv]
}

struct SfdaGrads {
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_alpha: Vec<f32>,
    b_alpha: Vec<f32>,
    w_beta: Vec<f32>,
    b_beta: f32,
    w_theta: Vec<f32>,
    s_init: Vec<f32>,
    norm_w: Vec<f32>,
    w_out: Vec<f32>,
}

struct SfdaOpt {
    w_q: AdamWSlot,
    w_k: AdamWSlot,
    w_v: AdamWSlot,
    w_alpha: AdamWSlot,
    b_alpha: AdamWSlot,
    w_beta: AdamWSlot,
    b_beta: AdamWSlot,
    w_theta: AdamWSlot,
    s_init: AdamWSlot,
    norm_w: AdamWSlot,
    w_out: AdamWSlot,
}

impl SfdaModel {
    fn new(d_in: usize, m: usize, mv: usize, n_classes: usize, learn_phase: bool, rng: &mut Rng) -> Self {
        let s = (1.0 / (d_in as f32).sqrt()).max(0.35);
        let sout = (1.0 / ((2 * mv) as f32).sqrt()) * 0.9;
        Self {
            d_in,
            m,
            mv,
            n_classes,
            learn_phase,
            logit_scale: 4.0,
            w_q: init_vec_from_buf(rng, 2 * m * d_in, s),
            w_k: init_vec_from_buf(rng, 2 * m * d_in, s),
            w_v: init_vec_from_buf(rng, 2 * mv * d_in, s),
            w_alpha: init_vec_from_buf(rng, m * d_in, 0.4),
            b_alpha: vec![3.0; m], // high initial memory retention sigmoid(3.0) ~ 0.95
            w_beta: init_vec_from_buf(rng, d_in, 0.4),
            b_beta: -0.5,
            w_theta: if learn_phase {
                init_vec_from_buf(rng, m * d_in, 0.8)
            } else {
                vec![0.0; m * d_in]
            },
            s_init: init_vec_from_buf(rng, 2 * m * mv, 0.35),
            norm_w: vec![1.0; 2 * mv],
            w_out: init_vec_from_buf(rng, n_classes * 2 * mv, sout),
        }
    }

    fn zero_grads(&self) -> SfdaGrads {
        SfdaGrads {
            w_q: vec![0.0; self.w_q.len()],
            w_k: vec![0.0; self.w_k.len()],
            w_v: vec![0.0; self.w_v.len()],
            w_alpha: vec![0.0; self.w_alpha.len()],
            b_alpha: vec![0.0; self.b_alpha.len()],
            w_beta: vec![0.0; self.w_beta.len()],
            b_beta: 0.0,
            w_theta: vec![0.0; self.w_theta.len()],
            s_init: vec![0.0; self.s_init.len()],
            norm_w: vec![0.0; self.norm_w.len()],
            w_out: vec![0.0; self.w_out.len()],
        }
    }

    fn new_opt(&self) -> SfdaOpt {
        SfdaOpt {
            w_q: AdamWSlot::new(self.w_q.len()),
            w_k: AdamWSlot::new(self.w_k.len()),
            w_v: AdamWSlot::new(self.w_v.len()),
            w_alpha: AdamWSlot::new(self.w_alpha.len()),
            b_alpha: AdamWSlot::new(self.b_alpha.len()),
            w_beta: AdamWSlot::new(self.w_beta.len()),
            b_beta: AdamWSlot::new(1),
            w_theta: AdamWSlot::new(self.w_theta.len()),
            s_init: AdamWSlot::new(self.s_init.len()),
            norm_w: AdamWSlot::new(self.norm_w.len()),
            w_out: AdamWSlot::new(self.w_out.len()),
        }
    }

    fn apply_opt(&mut self, g: &SfdaGrads, opt: &mut SfdaOpt, lr: f32, step_idx: usize) {
        let b_beta_slice = [g.b_beta];
        let gscale = clip_grad_scale(
            &[
                &g.w_q,
                &g.w_k,
                &g.w_v,
                &g.w_alpha,
                &g.b_alpha,
                &g.w_beta,
                &b_beta_slice,
                &g.w_theta,
                &g.s_init,
                &g.norm_w,
                &g.w_out,
            ],
            2.0,
        );
        opt.w_q.step(&mut self.w_q, &g.w_q, lr, 1e-3, step_idx, gscale);
        opt.w_k.step(&mut self.w_k, &g.w_k, lr, 1e-3, step_idx, gscale);
        opt.w_v.step(&mut self.w_v, &g.w_v, lr, 1e-3, step_idx, gscale);
        opt.w_alpha.step(&mut self.w_alpha, &g.w_alpha, lr, 0.0, step_idx, gscale);
        opt.b_alpha.step(&mut self.b_alpha, &g.b_alpha, lr, 0.0, step_idx, gscale);
        opt.w_beta.step(&mut self.w_beta, &g.w_beta, lr, 0.0, step_idx, gscale);
        let mut bb = [self.b_beta];
        opt.b_beta.step(&mut bb, &b_beta_slice, lr, 0.0, step_idx, gscale);
        self.b_beta = bb[0];
        if self.learn_phase {
            opt.w_theta.step(&mut self.w_theta, &g.w_theta, lr * 1.2, 0.0, step_idx, gscale);
        }
        opt.s_init.step(&mut self.s_init, &g.s_init, lr, 1e-3, step_idx, gscale);
        opt.norm_w.step(&mut self.norm_w, &g.norm_w, lr * 0.5, 0.0, step_idx, gscale);
        opt.w_out.step(&mut self.w_out, &g.w_out, lr, 1e-2, step_idx, gscale);
    }

    fn project_step(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>, f32, Vec<f32>, Vec<f32>, f32, Vec<(f32, f32)>) {
        let dk = 2 * self.m;
        let dv = 2 * self.mv;
        let mut q = vec![0.0f32; dk];
        let mut k_raw = vec![0.0f32; dk];
        for r in 0..dk {
            let mut aq = 0.0f32;
            let mut ak = 0.0f32;
            for c in 0..self.d_in {
                aq += self.w_q[r * self.d_in + c] * x[c];
                ak += self.w_k[r * self.d_in + c] * x[c];
            }
            q[r] = aq;
            k_raw[r] = ak;
        }
        let (k, k_norm) = l2_normalize(&k_raw);

        let mut v = vec![0.0f32; dv];
        for r in 0..dv {
            let mut av = 0.0f32;
            for c in 0..self.d_in {
                av += self.w_v[r * self.d_in + c] * x[c];
            }
            v[r] = av;
        }

        let mut beta_pre = self.b_beta;
        for c in 0..self.d_in {
            beta_pre += self.w_beta[c] * x[c];
        }
        let beta = sigmoid(beta_pre);

        let mut alpha = vec![0.0f32; self.m];
        let mut lambda = vec![(0.0f32, 0.0f32); self.m];
        for p in 0..self.m {
            let mut ap = self.b_alpha[p];
            let mut th = 0.0f32;
            for c in 0..self.d_in {
                ap += self.w_alpha[p * self.d_in + c] * x[c];
                if self.learn_phase {
                    th += self.w_theta[p * self.d_in + c] * x[c];
                }
            }
            let a = sigmoid(ap);
            alpha[p] = a;
            let (sn, cs) = if self.learn_phase { th.sin_cos() } else { (0.0, 1.0) };
            lambda[p] = (a * cs, a * sn);
        }
        (q, k, k_norm, v, alpha, beta, lambda)
    }

    /// Dense token-by-token SFDA recurrence returning `(outputs [B*T*2*mv], final_states [B*2*m*mv])`.
    fn forward_recurrent_states(&self, x_seq: &[f32], batch: usize, seq_len: usize) -> (Vec<f32>, Vec<f32>) {
        let m = self.m;
        let mv = self.mv;
        let dv = 2 * mv;
        let mut outs = vec![0.0f32; batch * seq_len * dv];
        let mut final_s = vec![0.0f32; batch * 2 * m * mv];

        for b in 0..batch {
            let mut s = self.s_init.clone();
            for t in 0..seq_len {
                let bt = b * seq_len + t;
                let x = &x_seq[bt * self.d_in..(bt + 1) * self.d_in];
                let (q, k, _, v, _, beta, lambda) = self.project_step(x);

                // 1) s_rot = Lambda_t * S_{t-1} via real 2x2 rotation-decay blocks
                let mut s_rot = vec![0.0f32; 2 * m * mv];
                for p in 0..m {
                    let (lr, li) = lambda[p];
                    for c in 0..mv {
                        let idx = 2 * (p * mv + c);
                        let (sr, si) = (s[idx], s[idx + 1]);
                        let (rr, ri) = cmul(lr, li, sr, si);
                        s_rot[idx] = rr;
                        s_rot[idx + 1] = ri;
                    }
                }

                // 2) u_c = (k_t^* s_rot)_c  for c in 0..mv
                let mut u = vec![(0.0f32, 0.0f32); mv];
                for p in 0..m {
                    let (kr, ki) = (k[2 * p], k[2 * p + 1]);
                    for c in 0..mv {
                        let idx = 2 * (p * mv + c);
                        let (pr, pi) = cconj_mul(kr, ki, s_rot[idx], s_rot[idx + 1]);
                        u[c].0 += pr;
                        u[c].1 += pi;
                    }
                }

                // 3) S_t = s_rot - beta_t k_t u + beta_t k_t v_t^*
                for p in 0..m {
                    let (kr, ki) = (k[2 * p], k[2 * p + 1]);
                    for c in 0..mv {
                        let idx = 2 * (p * mv + c);
                        let (vr, vi) = (v[2 * c], v[2 * c + 1]);
                        // k_p * conj(v_c) = (kr + i ki)(vr - i vi)
                        let (kvr, kvi) = cmul(kr, ki, vr, -vi);
                        let (kur, kui) = cmul(kr, ki, u[c].0, u[c].1);
                        s[idx] = s_rot[idx] + beta * (kvr - kur);
                        s[idx + 1] = s_rot[idx + 1] + beta * (kvi - kui);
                    }
                }

                // 4) o_t = S_t^* q_t  =>  o_c = sum_p conj(S_{t, p, c}) * q_p
                let out_slice = &mut outs[bt * dv..(bt + 1) * dv];
                for c in 0..mv {
                    let mut or = 0.0f32;
                    let mut oi = 0.0f32;
                    for p in 0..m {
                        let idx = 2 * (p * mv + c);
                        let (pr, pi) = cconj_mul(s[idx], s[idx + 1], q[2 * p], q[2 * p + 1]);
                        or += pr;
                        oi += pi;
                    }
                    out_slice[2 * c] = or;
                    out_slice[2 * c + 1] = oi;
                }
            }
            final_s[b * 2 * m * mv..(b + 1) * 2 * m * mv].copy_from_slice(&s);
        }
        (outs, final_s)
    }

    /// Constructive Left-to-Right Chunk-WY Kernel (`C = 16`, 100% division-free):
    ///   P_tau = Gamma_tau - Y_tau M_tau W_tau^*
    ///   B_C^chunk = Y_{C-1} M_C V_C^*
    ///   S_next = P_{C-1} S_in + B_C^chunk
    fn forward_chunk_wy_states(
        &self,
        x_seq: &[f32],
        batch: usize,
        seq_len: usize,
        chunk_size: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let m = self.m;
        let mv = self.mv;
        let dv = 2 * mv;
        let mut outs = vec![0.0f32; batch * seq_len * dv];
        let mut final_s = vec![0.0f32; batch * 2 * m * mv];

        for b in 0..batch {
            let mut s_in = self.s_init.clone();
            let mut t0 = 0usize;
            while t0 < seq_len {
                let c_len = (seq_len - t0).min(chunk_size);

                // Project chunk inputs
                let mut q_c = Vec::with_capacity(c_len);
                let mut k_c = Vec::with_capacity(c_len);
                let mut v_c = Vec::with_capacity(c_len);
                let mut beta_c = Vec::with_capacity(c_len);
                let mut lam_c = Vec::with_capacity(c_len);
                for tau in 0..c_len {
                    let bt = b * seq_len + t0 + tau;
                    let x = &x_seq[bt * self.d_in..(bt + 1) * self.d_in];
                    let (q, k, _, v, _, beta, lambda) = self.project_step(x);
                    q_c.push(q);
                    k_c.push(k);
                    v_c.push(v);
                    beta_c.push(beta);
                    lam_c.push(lambda);
                }

                // Constructive Left-to-Right WY tables:
                // - gamma[tau][p] = Lambda_tau * ... * Lambda_0
                // - y_mat[tau][j][p] = (Lambda_tau * ... * Lambda_{j+1}) k_j   for j <= tau
                // - w_cols[j][p] = conj(gamma[j][p]) * k_j[p]
                // - m_wy[tau * c_len + j] (lower-triangular C x C complex WY matrix!)
                let mut gamma = vec![vec![(1.0f32, 0.0f32); m]; c_len];
                let mut y_mat = vec![vec![vec![(0.0f32, 0.0f32); m]; c_len]; c_len];
                let mut w_cols = vec![vec![(0.0f32, 0.0f32); m]; c_len];
                let mut m_wy = vec![(0.0f32, 0.0f32); c_len * c_len];

                for tau in 0..c_len {
                    for p in 0..m {
                        let (lr, li) = lam_c[tau][p];
                        if tau == 0 {
                            gamma[0][p] = (lr, li);
                        } else {
                            gamma[tau][p] = cmul(lr, li, gamma[tau - 1][p].0, gamma[tau - 1][p].1);
                        }
                        // Propagate previous Y columns: y_{tau, j} = Lambda_tau * y_{tau-1, j}
                        for j in 0..tau {
                            y_mat[tau][j][p] = cmul(lr, li, y_mat[tau - 1][j][p].0, y_mat[tau - 1][j][p].1);
                        }
                        // New column j = tau: y_{tau, tau} = k_tau
                        let (kr, ki) = (k_c[tau][2 * p], k_c[tau][2 * p + 1]);
                        y_mat[tau][tau][p] = (kr, ki);
                        // W column w_tau = Gamma_tau^* k_tau
                        w_cols[tau][p] = cconj_mul(gamma[tau][p].0, gamma[tau][p].1, kr, ki);
                    }

                    // Construct row `tau` of lower-triangular WY matrix M:
                    // L_{tau, s} = beta_tau * (k_tau^* y_{tau, s}) for s < tau
                    let b_tau = beta_c[tau];
                    let mut l_row = vec![(0.0f32, 0.0f32); tau];
                    for s in 0..tau {
                        let mut dr = 0.0f32;
                        let mut di = 0.0f32;
                        for p in 0..m {
                            let (kr, ki) = (k_c[tau][2 * p], k_c[tau][2 * p + 1]);
                            let (yr, yi) = y_mat[tau][s][p];
                            let (pr, pi) = cconj_mul(kr, ki, yr, yi);
                            dr += pr;
                            di += pi;
                        }
                        l_row[s] = (b_tau * dr, b_tau * di);
                    }
                    m_wy[tau * c_len + tau] = (b_tau, 0.0);
                    for j in 0..tau {
                        let mut sum_r = 0.0f32;
                        let mut sum_i = 0.0f32;
                        for s in j..tau {
                            let (lr, li) = l_row[s];
                            let (mr, mi) = m_wy[s * c_len + j];
                            let (pr, pi) = cmul(lr, li, mr, mi);
                            sum_r += pr;
                            sum_i += pi;
                        }
                        m_wy[tau * c_len + j] = (-sum_r, -sum_i);
                    }
                }

                // Compute W_C^* S_in: u_in[j][c] = sum_p conj(w_cols[j][p]) * S_in[p, c]
                let mut u_in = vec![vec![(0.0f32, 0.0f32); mv]; c_len];
                for j in 0..c_len {
                    for p in 0..m {
                        let (wr, wi) = w_cols[j][p];
                        for c in 0..mv {
                            let idx = 2 * (p * mv + c);
                            let (pr, pi) = cconj_mul(wr, wi, s_in[idx], s_in[idx + 1]);
                            u_in[j][c].0 += pr;
                            u_in[j][c].1 += pi;
                        }
                    }
                }

                // Compute z_s = sum_{j=0}^s conj(M_{s, j}) * (v_j - S_in^* w_j)
                // Note: S_in^* w_j = conj(w_j^* S_in) = (u_in[j][c].0, -u_in[j][c].1)!
                let mut z_vec = vec![vec![(0.0f32, 0.0f32); mv]; c_len];
                // Also explicitly compute zero-initial-state affine write summary coefficients mv_star = M_C V_C^*
                // and mw_star = M_C W_C^* S_in to materialize B_C^chunk and P_{C-1} S_in!
                let mut mv_star = vec![vec![(0.0f32, 0.0f32); mv]; c_len];
                let mut mw_sin = vec![vec![(0.0f32, 0.0f32); mv]; c_len];

                for s in 0..c_len {
                    for j in 0..=s {
                        let (mr, mi) = m_wy[s * c_len + j];
                        for c in 0..mv {
                            let (vr, vi) = (v_c[j][2 * c], v_c[j][2 * c + 1]);
                            // S_in^* w_j = conj(u_in[j][c])
                            let diff_r = vr - u_in[j][c].0;
                            let diff_i = vi + u_in[j][c].1;
                            // conj(M_{s, j}) * diff
                            let (zr, zi) = cconj_mul(mr, mi, diff_r, diff_i);
                            z_vec[s][c].0 += zr;
                            z_vec[s][c].1 += zi;

                            // M_{s, j} * v_j^* = (mr + i mi)(vr - i vi)
                            let (br, bi) = cmul(mr, mi, vr, -vi);
                            mv_star[s][c].0 += br;
                            mv_star[s][c].1 += bi;

                            // M_{s, j} * (w_j^* S_in)
                            let (pr, pi) = cmul(mr, mi, u_in[j][c].0, u_in[j][c].1);
                            mw_sin[s][c].0 += pr;
                            mw_sin[s][c].1 += pi;
                        }
                    }
                }

                // Parallel Intra-Chunk Readout for all tau in 0..c_len:
                // o_tau = S_in^* (Gamma_tau^* q_tau) + sum_{s=0}^tau z_s * (y_{tau, s}^* q_tau)
                for tau in 0..c_len {
                    let bt = b * seq_len + t0 + tau;
                    let out_slice = &mut outs[bt * dv..(bt + 1) * dv];

                    // Term 1: S_in^* (Gamma_tau^* q_tau)
                    let mut gq = vec![(0.0f32, 0.0f32); m];
                    for p in 0..m {
                        gq[p] = cconj_mul(
                            gamma[tau][p].0,
                            gamma[tau][p].1,
                            q_c[tau][2 * p],
                            q_c[tau][2 * p + 1],
                        );
                    }
                    for c in 0..mv {
                        let mut or = 0.0f32;
                        let mut oi = 0.0f32;
                        for p in 0..m {
                            let idx = 2 * (p * mv + c);
                            let (pr, pi) = cconj_mul(s_in[idx], s_in[idx + 1], gq[p].0, gq[p].1);
                            or += pr;
                            oi += pi;
                        }
                        out_slice[2 * c] = or;
                        out_slice[2 * c + 1] = oi;
                    }

                    // Term 2: sum_{s=0}^tau z_s * (y_{tau, s}^* q_tau)
                    for s in 0..=tau {
                        let mut ar = 0.0f32;
                        let mut ai = 0.0f32;
                        for p in 0..m {
                            let (yr, yi) = y_mat[tau][s][p];
                            let (pr, pi) = cconj_mul(yr, yi, q_c[tau][2 * p], q_c[tau][2 * p + 1]);
                            ar += pr;
                            ai += pi;
                        }
                        for c in 0..mv {
                            let (zr, zi) = cmul(z_vec[s][c].0, z_vec[s][c].1, ar, ai);
                            out_slice[2 * c] += zr;
                            out_slice[2 * c + 1] += zi;
                        }
                    }
                }

                // Chunk-end state propagation via P_{C-1} = Gamma_{C-1} - Y_{C-1} M_C W_C^* and B_C^chunk = Y_{C-1} M_C V_C^*:
                let last = c_len - 1;
                let mut b_chunk = vec![0.0f32; 2 * m * mv];
                let mut p_sin = vec![0.0f32; 2 * m * mv];
                for p in 0..m {
                    let (gr, gi) = gamma[last][p];
                    for c in 0..mv {
                        let idx = 2 * (p * mv + c);
                        let (gsr, gsi) = cmul(gr, gi, s_in[idx], s_in[idx + 1]);
                        p_sin[idx] = gsr;
                        p_sin[idx + 1] = gsi;
                    }
                    for s in 0..c_len {
                        let (yr, yi) = y_mat[last][s][p];
                        for c in 0..mv {
                            let idx = 2 * (p * mv + c);
                            let (br, bi) = cmul(yr, yi, mv_star[s][c].0, mv_star[s][c].1);
                            b_chunk[idx] += br;
                            b_chunk[idx + 1] += bi;

                            let (ymwr, ymwi) = cmul(yr, yi, mw_sin[s][c].0, mw_sin[s][c].1);
                            p_sin[idx] -= ymwr;
                            p_sin[idx + 1] -= ymwi;
                        }
                    }
                }
                for idx in 0..(2 * m * mv) {
                    s_in[idx] = p_sin[idx] + b_chunk[idx];
                }

                t0 += c_len;
            }
            final_s[b * 2 * m * mv..(b + 1) * 2 * m * mv].copy_from_slice(&s_in);
        }
        (outs, final_s)
    }

    /// Evaluate accuracy and cross-entropy loss using the Constructive Chunk-WY (`C = 16`) kernel.
    fn eval_chunk_wy(&self, x_seq: &[f32], targets: &[usize], batch: usize, seq_len: usize) -> (f64, f32, Vec<f32>) {
        let (outs, _) = self.forward_chunk_wy_states(x_seq, batch, seq_len, SFDA_CHUNK_C);
        let dv = 2 * self.mv;
        let k = self.n_classes;
        let bt_total = batch * seq_len;
        let inv_bt = 1.0 / (bt_total as f64);
        let mut all_logits = vec![0.0f32; bt_total * k];
        let mut total_ce = 0.0f64;
        let mut correct = 0usize;

        for bt in 0..bt_total {
            let o = &outs[bt * dv..(bt + 1) * dv];
            let mut o_sq = 0.0f32;
            for &ov in o {
                o_sq += ov * ov;
            }
            let inv_rms = 1.0 / (o_sq / (dv as f32) + EPS_RMS).sqrt();

            let l_slice = &mut all_logits[bt * k..(bt + 1) * k];
            let mut max_l = f32::NEG_INFINITY;
            let mut pred = 0usize;
            for cls in 0..k {
                let mut acc = 0.0f32;
                for r in 0..dv {
                    acc += self.w_out[cls * dv + r] * (o[r] * inv_rms * self.norm_w[r]);
                }
                let l = acc * self.logit_scale;
                l_slice[cls] = l;
                if l > max_l {
                    max_l = l;
                    pred = cls;
                }
            }
            if !targets.is_empty() {
                let y = targets[bt];
                if pred == y {
                    correct += 1;
                }
                let mut sum_exp = 0.0f64;
                for &l in l_slice.iter() {
                    sum_exp += ((l - max_l) as f64).exp();
                }
                total_ce += ((max_l as f64) + sum_exp.ln() - (l_slice[y] as f64)) * inv_bt;
            }
        }
        let acc = if targets.is_empty() {
            0.0
        } else {
            (correct as f32) / (bt_total as f32)
        };
        (total_ce, acc, all_logits)
    }

    /// Forward + exact analytical backward pass for SFDA / KDA (`theta=0`).
    fn forward_backward(
        &self,
        x_seq: &[f32],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        grads: &mut SfdaGrads,
    ) -> (f32, f32) {
        let m = self.m;
        let mv = self.mv;
        let dk = 2 * m;
        let dv = 2 * mv;
        let k_cls = self.n_classes;
        let bt_total = batch * seq_len;
        let inv_bt = 1.0 / (bt_total as f32);

        // Saved forward buffers
        let mut q_all = vec![0.0f32; bt_total * dk];
        let mut k_all = vec![0.0f32; bt_total * dk];
        let mut knorm_all = vec![0.0f32; bt_total];
        let mut v_all = vec![0.0f32; bt_total * dv];
        let mut alpha_all = vec![0.0f32; bt_total * m];
        let mut beta_all = vec![0.0f32; bt_total];
        let mut lam_all = vec![(0.0f32, 0.0f32); bt_total * m];
        let mut s_prev_all = vec![0.0f32; bt_total * 2 * m * mv];
        let mut s_rot_all = vec![0.0f32; bt_total * 2 * m * mv];
        let mut s_post_all = vec![0.0f32; bt_total * 2 * m * mv];
        let mut u_all = vec![(0.0f32, 0.0f32); bt_total * mv];
        let mut o_all = vec![0.0f32; bt_total * dv];
        let mut inv_rms_all = vec![1.0f32; bt_total];
        let mut dlogits_all = vec![0.0f32; bt_total * k_cls];

        let mut total_ce = 0.0f64;
        let mut correct = 0usize;

        for b in 0..batch {
            let mut s = self.s_init.clone();
            for t in 0..seq_len {
                let bt = b * seq_len + t;
                let x = &x_seq[bt * self.d_in..(bt + 1) * self.d_in];
                let (q, k_vec, knorm, v, alpha, beta, lambda) = self.project_step(x);

                q_all[bt * dk..(bt + 1) * dk].copy_from_slice(&q);
                k_all[bt * dk..(bt + 1) * dk].copy_from_slice(&k_vec);
                knorm_all[bt] = knorm;
                v_all[bt * dv..(bt + 1) * dv].copy_from_slice(&v);
                alpha_all[bt * m..(bt + 1) * m].copy_from_slice(&alpha);
                beta_all[bt] = beta;
                lam_all[bt * m..(bt + 1) * m].copy_from_slice(&lambda);
                s_prev_all[bt * 2 * m * mv..(bt + 1) * 2 * m * mv].copy_from_slice(&s);

                let s_rot = &mut s_rot_all[bt * 2 * m * mv..(bt + 1) * 2 * m * mv];
                for p in 0..m {
                    let (lr, li) = lambda[p];
                    for c in 0..mv {
                        let idx = 2 * (p * mv + c);
                        let (rr, ri) = cmul(lr, li, s[idx], s[idx + 1]);
                        s_rot[idx] = rr;
                        s_rot[idx + 1] = ri;
                    }
                }

                let u_slice = &mut u_all[bt * mv..(bt + 1) * mv];
                for p in 0..m {
                    let (kr, ki) = (k_vec[2 * p], k_vec[2 * p + 1]);
                    for c in 0..mv {
                        let idx = 2 * (p * mv + c);
                        let (pr, pi) = cconj_mul(kr, ki, s_rot[idx], s_rot[idx + 1]);
                        u_slice[c].0 += pr;
                        u_slice[c].1 += pi;
                    }
                }

                for p in 0..m {
                    let (kr, ki) = (k_vec[2 * p], k_vec[2 * p + 1]);
                    for c in 0..mv {
                        let idx = 2 * (p * mv + c);
                        let (vr, vi) = (v[2 * c], v[2 * c + 1]);
                        let (kvr, kvi) = cmul(kr, ki, vr, -vi);
                        let (kur, kui) = cmul(kr, ki, u_slice[c].0, u_slice[c].1);
                        s[idx] = s_rot[idx] + beta * (kvr - kur);
                        s[idx + 1] = s_rot[idx + 1] + beta * (kvi - kui);
                    }
                }
                s_post_all[bt * 2 * m * mv..(bt + 1) * 2 * m * mv].copy_from_slice(&s);

                let o_slice = &mut o_all[bt * dv..(bt + 1) * dv];
                for c in 0..mv {
                    let mut or = 0.0f32;
                    let mut oi = 0.0f32;
                    for p in 0..m {
                        let idx = 2 * (p * mv + c);
                        let (pr, pi) = cconj_mul(s[idx], s[idx + 1], q[2 * p], q[2 * p + 1]);
                        or += pr;
                        oi += pi;
                    }
                    o_slice[2 * c] = or;
                    o_slice[2 * c + 1] = oi;
                }

                let mut o_sq = 0.0f32;
                for &ov in o_slice.iter() {
                    o_sq += ov * ov;
                }
                let inv_rms = 1.0 / (o_sq / (dv as f32) + EPS_RMS).sqrt();
                inv_rms_all[bt] = inv_rms;

                let mut logits = vec![0.0f32; k_cls];
                let mut max_l = f32::NEG_INFINITY;
                let mut pred = 0usize;
                for cls in 0..k_cls {
                    let mut acc = 0.0f32;
                    for r in 0..dv {
                        acc += self.w_out[cls * dv + r] * (o_slice[r] * inv_rms * self.norm_w[r]);
                    }
                    let l = acc * self.logit_scale;
                    logits[cls] = l;
                    if l > max_l {
                        max_l = l;
                        pred = cls;
                    }
                }

                let y = targets[bt];
                if pred == y {
                    correct += 1;
                }
                let mut sum_exp = 0.0f64;
                for &l in &logits {
                    sum_exp += ((l - max_l) as f64).exp();
                }
                total_ce += ((max_l as f64) + sum_exp.ln() - (logits[y] as f64)) * (inv_bt as f64);
                for cls in 0..k_cls {
                    let prob = (((logits[cls] - max_l) as f64).exp() / sum_exp) as f32;
                    dlogits_all[bt * k_cls + cls] =
                        (prob - if cls == y { 1.0 } else { 0.0 }) * inv_bt * self.logit_scale;
                }
            }
        }

        // Exact analytical backward pass
        for b in 0..batch {
            let mut ds = vec![0.0f32; 2 * m * mv];
            for t in (0..seq_len).rev() {
                let bt = b * seq_len + t;
                let x = &x_seq[bt * self.d_in..(bt + 1) * self.d_in];
                let q = &q_all[bt * dk..(bt + 1) * dk];
                let k_vec = &k_all[bt * dk..(bt + 1) * dk];
                let knorm = knorm_all[bt];
                let v = &v_all[bt * dv..(bt + 1) * dv];
                let alpha = &alpha_all[bt * m..(bt + 1) * m];
                let beta = beta_all[bt];
                let lambda = &lam_all[bt * m..(bt + 1) * m];
                let s_prev = &s_prev_all[bt * 2 * m * mv..(bt + 1) * 2 * m * mv];
                let s_rot = &s_rot_all[bt * 2 * m * mv..(bt + 1) * 2 * m * mv];
                let s_post = &s_post_all[bt * 2 * m * mv..(bt + 1) * 2 * m * mv];
                let u_slice = &u_all[bt * mv..(bt + 1) * mv];
                let o_slice = &o_all[bt * dv..(bt + 1) * dv];
                let inv_rms = inv_rms_all[bt];
                let dl = &dlogits_all[bt * k_cls..(bt + 1) * k_cls];

                // 1) Readout + RMSNorm backward -> do_t
                let mut dfeat = vec![0.0f32; dv];
                for cls in 0..k_cls {
                    let g_cls = dl[cls];
                    for r in 0..dv {
                        let feat_r = o_slice[r] * inv_rms * self.norm_w[r];
                        grads.w_out[cls * dv + r] += g_cls * feat_r;
                        dfeat[r] += g_cls * self.w_out[cls * dv + r];
                    }
                }
                let mut dot_wo = 0.0f32;
                for r in 0..dv {
                    grads.norm_w[r] += dfeat[r] * o_slice[r] * inv_rms;
                    dot_wo += (dfeat[r] * self.norm_w[r]) * o_slice[r];
                }
                let coeff_rms = dot_wo * inv_rms * inv_rms * inv_rms / (dv as f32);
                let mut do_t = vec![0.0f32; dv];
                for r in 0..dv {
                    do_t[r] = dfeat[r] * self.norm_w[r] * inv_rms - o_slice[r] * coeff_rms;
                }

                // 2) o_c = sum_p conj(S_{p, c}) * q_p
                //    or = sr * qr + si * qi,  oi = sr * qi - si * qr
                let mut dq = vec![0.0f32; dk];
                for c in 0..mv {
                    let dor = do_t[2 * c];
                    let doi = do_t[2 * c + 1];
                    for p in 0..m {
                        let idx = 2 * (p * mv + c);
                        let (sr, si) = (s_post[idx], s_post[idx + 1]);
                        let (qr, qi) = (q[2 * p], q[2 * p + 1]);
                        ds[idx] += dor * qr + doi * qi;
                        ds[idx + 1] += dor * qi - doi * qr;
                        dq[2 * p] += dor * sr - doi * si;
                        dq[2 * p + 1] += dor * si + doi * sr;
                    }
                }

                // 3) S_t = s_rot + beta * (k * conj(v) - k * u)
                //    Let diff_c = conj(v_c) - u_c = (vr - ur, -vi - ui).
                //    S_{p, c} = s_rot_{p, c} + beta * k_p * diff_c
                let mut ds_rot = ds.clone();
                let mut dk_unit = vec![0.0f32; dk];
                let mut dv_t = vec![0.0f32; dv];
                let mut du = vec![(0.0f32, 0.0f32); mv];
                let mut dbeta = 0.0f32;

                for p in 0..m {
                    let (kr, ki) = (k_vec[2 * p], k_vec[2 * p + 1]);
                    for c in 0..mv {
                        let idx = 2 * (p * mv + c);
                        let (dsr, dsi) = (ds[idx], ds[idx + 1]);
                        let (vr, vi) = (v[2 * c], v[2 * c + 1]);
                        let (ur, ui) = u_slice[c];
                        let dr = vr - ur;
                        let di = -vi - ui;
                        // k_p * diff_c = (kr * dr - ki * di, kr * di + ki * dr)
                        let kdr = kr * dr - ki * di;
                        let kdi = kr * di + ki * dr;
                        dbeta += dsr * kdr + dsi * kdi;

                        // wrt k_p: beta * (dsr + i dsi) * conj(diff_c) -> real dot:
                        // dL = beta * [ dsr * (kr dr - ki di) + dsi * (kr di + ki dr) ]
                        dk_unit[2 * p] += beta * (dsr * dr + dsi * di);
                        dk_unit[2 * p + 1] += beta * (-dsr * di + dsi * dr);

                        // wrt diff_c:
                        let d_dr = beta * (dsr * kr + dsi * ki);
                        let d_di = beta * (-dsr * ki + dsi * kr);
                        // dr = vr - ur, di = -vi - ui
                        dv_t[2 * c] += d_dr;
                        dv_t[2 * c + 1] -= d_di;
                        du[c].0 -= d_dr;
                        du[c].1 -= d_di;
                    }
                }

                // 4) u_c = sum_p conj(k_p) * s_rot_{p, c}
                //    ur = kr * rr + ki * ri,  ui = kr * ri - ki * rr
                for p in 0..m {
                    let (kr, ki) = (k_vec[2 * p], k_vec[2 * p + 1]);
                    for c in 0..mv {
                        let idx = 2 * (p * mv + c);
                        let (rr, ri) = (s_rot[idx], s_rot[idx + 1]);
                        let (dur, dui) = du[c];
                        dk_unit[2 * p] += dur * rr + dui * ri;
                        dk_unit[2 * p + 1] += dur * ri - dui * rr;
                        ds_rot[idx] += dur * kr - dui * ki;
                        ds_rot[idx + 1] += dur * ki + dui * kr;
                    }
                }

                // 5) s_rot_{p, c} = lambda_p * s_prev_{p, c}
                //    rr = lr * sr - li * si,  ri = lr * si + li * sr
                let mut ds_prev = vec![0.0f32; 2 * m * mv];
                let mut dlam = vec![(0.0f32, 0.0f32); m];
                for p in 0..m {
                    let (lr, li) = lambda[p];
                    for c in 0..mv {
                        let idx = 2 * (p * mv + c);
                        let (drr, dri) = (ds_rot[idx], ds_rot[idx + 1]);
                        let (sr, si) = (s_prev[idx], s_prev[idx + 1]);
                        dlam[p].0 += drr * sr + dri * si;
                        dlam[p].1 += -drr * si + dri * sr;
                        ds_prev[idx] = drr * lr + dri * li;
                        ds_prev[idx + 1] = -drr * li + dri * lr;
                    }
                }

                // 6) Projections backward (q, k, v, beta, alpha, theta)
                let dk_raw = l2_normalize_bwd(k_vec, knorm, &dk_unit);
                for r in 0..dk {
                    for c in 0..self.d_in {
                        grads.w_q[r * self.d_in + c] += dq[r] * x[c];
                        grads.w_k[r * self.d_in + c] += dk_raw[r] * x[c];
                    }
                }
                for r in 0..dv {
                    for c in 0..self.d_in {
                        grads.w_v[r * self.d_in + c] += dv_t[r] * x[c];
                    }
                }
                let dbeta_pre = dbeta * beta * (1.0 - beta);
                grads.b_beta += dbeta_pre;
                for c in 0..self.d_in {
                    grads.w_beta[c] += dbeta_pre * x[c];
                }

                for p in 0..m {
                    let a = alpha[p];
                    let (lr, li) = lambda[p];
                    let (dlr, dli) = dlam[p];
                    // lr = a * cos(th), li = a * sin(th)
                    // If a > 0: dL/da = (dlr * lr + dli * li) / a; safer without dividing by a:
                    // recompute (sn, cs) directly!
                    let mut th = 0.0f32;
                    if self.learn_phase {
                        for c in 0..self.d_in {
                            th += self.w_theta[p * self.d_in + c] * x[c];
                        }
                    }
                    let (sn, cs) = if self.learn_phase { th.sin_cos() } else { (0.0, 1.0) };
                    let da = dlr * cs + dli * sn;
                    let dap = da * a * (1.0 - a);
                    grads.b_alpha[p] += dap;
                    for c in 0..self.d_in {
                        grads.w_alpha[p * self.d_in + c] += dap * x[c];
                    }
                    if self.learn_phase {
                        // d(lr)/dth = -a sin(th) = -li, d(li)/dth = a cos(th) = lr
                        let dth = -dlr * li + dli * lr;
                        for c in 0..self.d_in {
                            grads.w_theta[p * self.d_in + c] += dth * x[c];
                        }
                    }
                }

                ds = ds_prev;
            }

            for idx in 0..(2 * m * mv) {
                grads.s_init[idx] += ds[idx];
            }
        }

        (total_ce as f32, (correct as f32) / (bt_total as f32))
    }
}

// =============================================================================
// Formal Group & Cyclic Automaton Data Generators
// =============================================================================

fn one_hot_batch(tokens: &[usize], vocab: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens.len() * vocab];
    for (i, &tok) in tokens.iter().enumerate() {
        out[i * vocab + tok] = 1.0;
    }
    out
}

/// Z_2 Parity: tokens in {0: noop, 1: flip}, target y_t in {0, 1}.
fn sample_z2_parity(batch: usize, seq_len: usize, rng: &mut Rng) -> (Vec<f32>, Vec<usize>) {
    let mut toks = vec![0usize; batch * seq_len];
    let mut ys = vec![0usize; batch * seq_len];
    for b in 0..batch {
        let mut state = 0usize;
        for t in 0..seq_len {
            let tok = (rng.next_u64() & 1) as usize;
            state ^= tok;
            toks[b * seq_len + t] = tok;
            ys[b * seq_len + t] = state;
        }
    }
    (one_hot_batch(&toks, 2), ys)
}

/// Non-Abelian S_3 Word Problem (6 states):
///   Generators: 0 = identity [0,1,2], 1 = transposition (0 1) [1,0,2], 2 = 3-cycle (0 1 2) [1,2,0].
fn perm3_id(p: [u8; 3]) -> usize {
    match p {
        [0, 1, 2] => 0,
        [0, 2, 1] => 1,
        [1, 0, 2] => 2,
        [1, 2, 0] => 3,
        [2, 0, 1] => 4,
        [2, 1, 0] => 5,
        _ => 0,
    }
}

fn sample_s3_word(batch: usize, seq_len: usize, rng: &mut Rng) -> (Vec<f32>, Vec<usize>) {
    let gens: [[u8; 3]; 3] = [[0, 1, 2], [1, 0, 2], [1, 2, 0]];
    let mut toks = vec![0usize; batch * seq_len];
    let mut ys = vec![0usize; batch * seq_len];
    for b in 0..batch {
        let mut g: [u8; 3] = [0, 1, 2];
        for t in 0..seq_len {
            let tok = (rng.next_u64() % 3) as usize;
            let gen = gens[tok];
            g = [gen[g[0] as usize], gen[g[1] as usize], gen[g[2] as usize]];
            toks[b * seq_len + t] = tok;
            ys[b * seq_len + t] = perm3_id(g);
        }
    }
    (one_hot_batch(&toks, 3), ys)
}

/// Non-Abelian S_4 Permutation State Tracking (transposition + 4-cycle):
///   Generators: 0 = identity [0,1,2,3], 1 = transposition (0 1) [1,0,2,3], 2 = 4-cycle (0 1 2 3) [1,2,3,0].
///   Target: tracked element position g_t(0) in {0, 1, 2, 3} (requires 3_std where rank(I - P_{(0123)}) = 3!).
fn sample_s4_word(batch: usize, seq_len: usize, rng: &mut Rng) -> (Vec<f32>, Vec<usize>) {
    let gens: [[u8; 4]; 3] = [[0, 1, 2, 3], [1, 0, 2, 3], [1, 2, 3, 0]];
    let mut toks = vec![0usize; batch * seq_len];
    let mut ys = vec![0usize; batch * seq_len];
    for b in 0..batch {
        let mut g: [u8; 4] = [0, 1, 2, 3];
        for t in 0..seq_len {
            let tok = (rng.next_u64() % 3) as usize;
            let gen = gens[tok];
            g = [
                gen[g[0] as usize],
                gen[g[1] as usize],
                gen[g[2] as usize],
                gen[g[3] as usize],
            ];
            toks[b * seq_len + t] = tok;
            ys[b * seq_len + t] = g[0] as usize;
        }
    }
    (one_hot_batch(&toks, 3), ys)
}

/// Modular Cyclic Counter C_5:
///   Tokens: 0 => +0 mod 5, 1 => +1 mod 5, 2 => +2 mod 5 (or -1 mod 5 = +4 mod 5).
fn sample_cyclic_c5(batch: usize, seq_len: usize, rng: &mut Rng) -> (Vec<f32>, Vec<usize>) {
    let deltas = [0usize, 1, 4];
    let mut toks = vec![0usize; batch * seq_len];
    let mut ys = vec![0usize; batch * seq_len];
    for b in 0..batch {
        let mut state = 0usize;
        for t in 0..seq_len {
            let tok = (rng.next_u64() % 3) as usize;
            state = (state + deltas[tok]) % 5;
            toks[b * seq_len + t] = tok;
            ys[b * seq_len + t] = state;
        }
    }
    (one_hot_batch(&toks, 3), ys)
}

/// Reset-C_3 Semidirect Automaton:
///   Tokens: 0 => +0 mod 3, 1 => +1 mod 3, 2 => +2 mod 3, 3 => hard reset to 0 (~15% probability).
fn sample_reset_c3(batch: usize, seq_len: usize, rng: &mut Rng) -> (Vec<f32>, Vec<usize>) {
    let mut toks = vec![0usize; batch * seq_len];
    let mut ys = vec![0usize; batch * seq_len];
    for b in 0..batch {
        let mut state = 0usize;
        for t in 0..seq_len {
            let r = (rng.next_u64() % 20) as usize;
            let tok = if r < 3 {
                3 // 15% reset
            } else {
                (r - 3) % 3
            };
            if tok == 3 {
                state = 0;
            } else {
                state = (state + tok) % 3;
            }
            toks[b * seq_len + t] = tok;
            ys[b * seq_len + t] = state;
        }
    }
    (one_hot_batch(&toks, 4), ys)
}

// =============================================================================
// Mandatory Verification Suite (`verify`)
// =============================================================================

#[derive(Clone, Debug)]
struct VerifyReport {
    orthogonality_fro_err_pure: f32,
    orthogonality_fro_err_qaks: f32,
    sfda_chunk_wy_out_max_diff: f32,
    sfda_chunk_wy_state_max_diff: f32,
    causality_householder_prefix_diff: f32,
    causality_sfda_wy_prefix_diff: f32,
    grad_rel_err_wu: f32,
    grad_rel_err_wphi: f32,
    grad_rel_err_wb: f32,
    grad_rel_err_readout: f32,
    grad_rel_err_sfda_theta: f32,
    grad_rel_err_sfda_beta: f32,
    grad_rel_err_sfda_wk: f32,
}

fn rel_err_vec(ana: &[f32], fd: &[f32]) -> f32 {
    let mut max_rel = 0.0f32;
    for i in 0..ana.len() {
        let denom = ana[i].abs().max(fd[i].abs()).max(1e-2);
        let err = (ana[i] - fd[i]).abs() / denom;
        if err > max_rel {
            max_rel = err;
        }
    }
    max_rel
}

fn run_verify() -> VerifyReport {
    println!("=========================================================================");
    println!("  Idea 1 Verification Suite: Algebraic, Chunk-WY, Causality & Gradients");
    println!("=========================================================================");

    let mut rng = Rng::new(20261212);

    // Quick backend sanity check using Buf + backend::axpy to verify GPU/CPU backend health
    {
        let a = Buf::from_slice(&[1.0, -2.0, 3.0, 4.0]);
        let b = Buf::from_slice(&[0.5, 1.0, -1.5, 2.0]);
        let c = backend::axpy(&a, &b, 2.0).to_vec();
        assert!((c[0] - 2.0).abs() < 1e-6 && (c[1] - 0.0).abs() < 1e-6);
    }

    // 1. Exact Orthogonality Check: ||R(x)^T R(x) - I||_F < 1e-5
    let hh_pure = HouseholderRnn::new(5, 16, 3, 4, false, true, 0.2, &mut rng);
    let hh_qaks = HouseholderRnn::new(5, 16, 3, 4, true, true, 0.2, &mut rng);
    let mut max_orth_pure = 0.0f32;
    let mut max_orth_qaks = 0.0f32;

    for _ in 0..8 {
        let x = init_vec_from_buf(&mut rng, 5, 1.0);
        for (m, dst) in [(&hh_pure, &mut max_orth_pure), (&hh_qaks, &mut max_orth_qaks)] {
            let a = m.transition_matrix(&x);
            let d = m.dim;
            let mut fro_sq = 0.0f64;
            for i in 0..d {
                for j in 0..d {
                    let mut dot = 0.0f64;
                    for r in 0..d {
                        dot += (a[r * d + i] as f64) * (a[r * d + j] as f64);
                    }
                    let target = if i == j { 1.0 } else { 0.0 };
                    let diff = dot - target;
                    fro_sq += diff * diff;
                }
            }
            let fro = fro_sq.sqrt() as f32;
            if fro > *dst {
                *dst = fro;
            }
        }
    }
    println!(
        "[VERIFY 1/4] Orthogonality ||R(x)^T R(x) - I||_F : pure={:.3e}, +QAKS={:.3e} (limit < 1.0e-5)",
        max_orth_pure, max_orth_qaks
    );
    assert!(max_orth_pure < 1e-5, "Householder orthogonality residual exceeded 1e-5");
    assert!(max_orth_qaks < 1e-5, "Householder+QAKS orthogonality residual exceeded 1e-5");

    // 2. Exact SFDA Constructive Chunk-WY (C = 16) vs Dense Token-by-Token Recurrence
    let sfda_v = SfdaModel::new(4, 6, 5, 5, true, &mut rng);
    let batch_v = 4usize;
    let seq_v = 41usize; // 16 + 16 + 9 (multi-chunk + partial tail chunk!)
    let x_sfda = init_vec_from_buf(&mut rng, batch_v * seq_v * 4, 1.0);
    let (out_rec, state_rec) = sfda_v.forward_recurrent_states(&x_sfda, batch_v, seq_v);
    let (out_wy, state_wy) = sfda_v.forward_chunk_wy_states(&x_sfda, batch_v, seq_v, SFDA_CHUNK_C);

    let mut max_out_diff = 0.0f32;
    for i in 0..out_rec.len() {
        let df = (out_rec[i] - out_wy[i]).abs();
        if df > max_out_diff {
            max_out_diff = df;
        }
    }
    let mut max_state_diff = 0.0f32;
    for i in 0..state_rec.len() {
        let df = (state_rec[i] - state_wy[i]).abs();
        if df > max_state_diff {
            max_state_diff = df;
        }
    }
    println!(
        "[VERIFY 2/4] SFDA Chunk-WY (C=16, T=41) vs Recurrent: out_max_diff={:.3e}, state_max_diff={:.3e} (limit < 1.0e-5)",
        max_out_diff, max_state_diff
    );
    assert!(max_out_diff < 1e-5, "SFDA Chunk-WY output diff exceeded 1e-5");
    assert!(max_state_diff < 1e-5, "SFDA Chunk-WY state diff exceeded 1e-5");

    // 3. Strict Future-Perturbation Causality Check (t_split = 19 inside chunk 2!)
    let t_total = 37usize;
    let t_split = 19usize;
    let x_orig_hh = init_vec_from_buf(&mut rng, 2 * t_total * 5, 1.0);
    let mut x_pert_hh = x_orig_hh.clone();
    for b in 0..2 {
        for t in (t_split + 1)..t_total {
            for c in 0..5 {
                x_pert_hh[(b * t_total + t) * 5 + c] += 17.5 * ((c as f32) + 1.0);
            }
        }
    }
    let (log_hh_a, _, _) = hh_qaks.forward_eval(&x_orig_hh, &[], 2, t_total, 1.0, 0.0);
    let (log_hh_b, _, _) = hh_qaks.forward_eval(&x_pert_hh, &[], 2, t_total, 1.0, 0.0);
    let mut max_hh_causal = 0.0f32;
    for b in 0..2 {
        for t in 0..=t_split {
            for cls in 0..4 {
                let idx = (b * t_total + t) * 4 + cls;
                let df = (log_hh_a[idx] - log_hh_b[idx]).abs();
                if df > max_hh_causal {
                    max_hh_causal = df;
                }
            }
        }
    }

    let x_orig_sf = init_vec_from_buf(&mut rng, 2 * t_total * 4, 1.0);
    let mut x_pert_sf = x_orig_sf.clone();
    for b in 0..2 {
        for t in (t_split + 1)..t_total {
            for c in 0..4 {
                x_pert_sf[(b * t_total + t) * 4 + c] -= 23.0 * ((c as f32) + 1.0);
            }
        }
    }
    let (_, _, log_sf_a) = sfda_v.eval_chunk_wy(&x_orig_sf, &[], 2, t_total);
    let (_, _, log_sf_b) = sfda_v.eval_chunk_wy(&x_pert_sf, &[], 2, t_total);
    let mut max_sf_causal = 0.0f32;
    for b in 0..2 {
        for t in 0..=t_split {
            for cls in 0..5 {
                let idx = (b * t_total + t) * 5 + cls;
                let df = (log_sf_a[idx] - log_sf_b[idx]).abs();
                if df > max_sf_causal {
                    max_sf_causal = df;
                }
            }
        }
    }
    println!(
        "[VERIFY 3/4] Future-Perturbation Causality (t<=19/37): Householder={:.3e}, SFDA-WY={:.3e} (limit < 1.0e-6)",
        max_hh_causal, max_sf_causal
    );
    assert!(max_hh_causal < 1e-6, "Householder causality violated");
    assert!(max_sf_causal < 1e-6, "SFDA Chunk-WY causality violated");

    // 4. Analytical vs Central Finite-Difference Gradient Check (max_rel_err < 2e-2)
    let eps_fd = 1.5e-3f32;
    let mut hh_gmodel = HouseholderRnn::new(3, 6, 2, 4, true, true, 0.3, &mut rng);
    let b_g = 2usize;
    let t_g = 7usize;
    let x_g = init_vec_from_buf(&mut rng, b_g * t_g * 3, 1.0);
    let y_g: Vec<usize> = (0..(b_g * t_g)).map(|i| (i * 3 + 1) % 4).collect();
    let mut hh_grads = hh_gmodel.zero_grads();
    hh_gmodel.forward_backward(&x_g, &y_g, b_g, t_g, 0.85, 0.25, &mut hh_grads);

    let mut fd_wu = vec![0.0f32; hh_gmodel.w_u.len()];
    for i in 0..hh_gmodel.w_u.len() {
        let orig = hh_gmodel.w_u[i];
        hh_gmodel.w_u[i] = orig + eps_fd;
        let (_, lp, _) = hh_gmodel.forward_eval(&x_g, &y_g, b_g, t_g, 0.85, 0.25);
        hh_gmodel.w_u[i] = orig - eps_fd;
        let (_, lm, _) = hh_gmodel.forward_eval(&x_g, &y_g, b_g, t_g, 0.85, 0.25);
        hh_gmodel.w_u[i] = orig;
        fd_wu[i] = ((lp - lm) / (2.0 * (eps_fd as f64))) as f32;
    }

    let mut fd_wphi = vec![0.0f32; hh_gmodel.w_phi.len()];
    for i in 0..hh_gmodel.w_phi.len() {
        let orig = hh_gmodel.w_phi[i];
        hh_gmodel.w_phi[i] = orig + eps_fd;
        let (_, lp, _) = hh_gmodel.forward_eval(&x_g, &y_g, b_g, t_g, 0.85, 0.25);
        hh_gmodel.w_phi[i] = orig - eps_fd;
        let (_, lm, _) = hh_gmodel.forward_eval(&x_g, &y_g, b_g, t_g, 0.85, 0.25);
        hh_gmodel.w_phi[i] = orig;
        fd_wphi[i] = ((lp - lm) / (2.0 * (eps_fd as f64))) as f32;
    }

    let mut fd_wb = vec![0.0f32; hh_gmodel.w_b.len()];
    for i in 0..hh_gmodel.w_b.len() {
        let orig = hh_gmodel.w_b[i];
        hh_gmodel.w_b[i] = orig + eps_fd;
        let (_, lp, _) = hh_gmodel.forward_eval(&x_g, &y_g, b_g, t_g, 0.85, 0.25);
        hh_gmodel.w_b[i] = orig - eps_fd;
        let (_, lm, _) = hh_gmodel.forward_eval(&x_g, &y_g, b_g, t_g, 0.85, 0.25);
        hh_gmodel.w_b[i] = orig;
        fd_wb[i] = ((lp - lm) / (2.0 * (eps_fd as f64))) as f32;
    }

    let mut fd_wout = vec![0.0f32; hh_gmodel.w_out.len()];
    for i in 0..hh_gmodel.w_out.len() {
        let orig = hh_gmodel.w_out[i];
        hh_gmodel.w_out[i] = orig + eps_fd;
        let (_, lp, _) = hh_gmodel.forward_eval(&x_g, &y_g, b_g, t_g, 0.85, 0.25);
        hh_gmodel.w_out[i] = orig - eps_fd;
        let (_, lm, _) = hh_gmodel.forward_eval(&x_g, &y_g, b_g, t_g, 0.85, 0.25);
        hh_gmodel.w_out[i] = orig;
        fd_wout[i] = ((lp - lm) / (2.0 * (eps_fd as f64))) as f32;
    }

    let err_wu = rel_err_vec(&hh_grads.w_u, &fd_wu);
    let err_wphi = rel_err_vec(&hh_grads.w_phi, &fd_wphi);
    let err_wb = rel_err_vec(&hh_grads.w_b, &fd_wb);
    let err_readout = rel_err_vec(&hh_grads.w_out, &fd_wout);

    // SFDA Gradient Check against Chunk-WY forward loss (T = 20 > C = 16 -> tests cross-chunk WY!)
    let mut sf_gmodel = SfdaModel::new(3, 4, 3, 4, true, &mut rng);
    let b_sf = 2usize;
    let t_sf = 20usize;
    let x_sfg = init_vec_from_buf(&mut rng, b_sf * t_sf * 3, 1.0);
    let y_sfg: Vec<usize> = (0..(b_sf * t_sf)).map(|i| (i * 5 + 2) % 4).collect();
    let mut sf_grads = sf_gmodel.zero_grads();
    sf_gmodel.forward_backward(&x_sfg, &y_sfg, b_sf, t_sf, &mut sf_grads);

    let mut fd_sf_theta = vec![0.0f32; sf_gmodel.w_theta.len()];
    for i in 0..sf_gmodel.w_theta.len() {
        let orig = sf_gmodel.w_theta[i];
        sf_gmodel.w_theta[i] = orig + eps_fd;
        let (lp, _, _) = sf_gmodel.eval_chunk_wy(&x_sfg, &y_sfg, b_sf, t_sf);
        sf_gmodel.w_theta[i] = orig - eps_fd;
        let (lm, _, _) = sf_gmodel.eval_chunk_wy(&x_sfg, &y_sfg, b_sf, t_sf);
        sf_gmodel.w_theta[i] = orig;
        fd_sf_theta[i] = ((lp - lm) / (2.0 * (eps_fd as f64))) as f32;
    }

    let mut fd_sf_beta = vec![0.0f32; sf_gmodel.w_beta.len() + 1];
    for i in 0..sf_gmodel.w_beta.len() {
        let orig = sf_gmodel.w_beta[i];
        sf_gmodel.w_beta[i] = orig + eps_fd;
        let (lp, _, _) = sf_gmodel.eval_chunk_wy(&x_sfg, &y_sfg, b_sf, t_sf);
        sf_gmodel.w_beta[i] = orig - eps_fd;
        let (lm, _, _) = sf_gmodel.eval_chunk_wy(&x_sfg, &y_sfg, b_sf, t_sf);
        sf_gmodel.w_beta[i] = orig;
        fd_sf_beta[i] = ((lp - lm) / (2.0 * (eps_fd as f64))) as f32;
    }
    {
        let orig = sf_gmodel.b_beta;
        sf_gmodel.b_beta = orig + eps_fd;
        let (lp, _, _) = sf_gmodel.eval_chunk_wy(&x_sfg, &y_sfg, b_sf, t_sf);
        sf_gmodel.b_beta = orig - eps_fd;
        let (lm, _, _) = sf_gmodel.eval_chunk_wy(&x_sfg, &y_sfg, b_sf, t_sf);
        sf_gmodel.b_beta = orig;
        fd_sf_beta[sf_gmodel.w_beta.len()] = ((lp - lm) / (2.0 * (eps_fd as f64))) as f32;
    }
    let mut ana_sf_beta = sf_grads.w_beta.clone();
    ana_sf_beta.push(sf_grads.b_beta);

    let mut fd_sf_wk = vec![0.0f32; sf_gmodel.w_k.len()];
    for i in 0..sf_gmodel.w_k.len() {
        let orig = sf_gmodel.w_k[i];
        sf_gmodel.w_k[i] = orig + eps_fd;
        let (lp, _, _) = sf_gmodel.eval_chunk_wy(&x_sfg, &y_sfg, b_sf, t_sf);
        sf_gmodel.w_k[i] = orig - eps_fd;
        let (lm, _, _) = sf_gmodel.eval_chunk_wy(&x_sfg, &y_sfg, b_sf, t_sf);
        sf_gmodel.w_k[i] = orig;
        fd_sf_wk[i] = ((lp - lm) / (2.0 * (eps_fd as f64))) as f32;
    }

    let err_sf_theta = rel_err_vec(&sf_grads.w_theta, &fd_sf_theta);
    let err_sf_beta = rel_err_vec(&ana_sf_beta, &fd_sf_beta);
    let err_sf_wk = rel_err_vec(&sf_grads.w_k, &fd_sf_wk);

    println!(
        "[VERIFY 4/4] Analytical vs FD Grads (limit < 2.0e-2): W_u={:.3e}, W_phi={:.3e}, W_b={:.3e}, Readout={:.3e} | SFDA W_theta={:.3e}, beta={:.3e}, W_k={:.3e}",
        err_wu, err_wphi, err_wb, err_readout, err_sf_theta, err_sf_beta, err_sf_wk
    );
    for (name, val) in [
        ("W_u", err_wu),
        ("W_phi", err_wphi),
        ("W_b", err_wb),
        ("W_out", err_readout),
        ("SFDA W_theta", err_sf_theta),
        ("SFDA beta", err_sf_beta),
        ("SFDA W_k", err_sf_wk),
    ] {
        assert!(val < 2e-2, "Gradient check failed for {}: {:.4e}", name, val);
    }

    println!("  -> ALL 4 VERIFICATION CHECKS PASSED!\n");

    VerifyReport {
        orthogonality_fro_err_pure: max_orth_pure,
        orthogonality_fro_err_qaks: max_orth_qaks,
        sfda_chunk_wy_out_max_diff: max_out_diff,
        sfda_chunk_wy_state_max_diff: max_state_diff,
        causality_householder_prefix_diff: max_hh_causal,
        causality_sfda_wy_prefix_diff: max_sf_causal,
        grad_rel_err_wu: err_wu,
        grad_rel_err_wphi: err_wphi,
        grad_rel_err_wb: err_wb,
        grad_rel_err_readout: err_readout,
        grad_rel_err_sfda_theta: err_sf_theta,
        grad_rel_err_sfda_beta: err_sf_beta,
        grad_rel_err_sfda_wk: err_sf_wk,
    }
}

// =============================================================================
// Empirical Benchmark Suite (`bench`)
// =============================================================================

#[derive(Clone, Debug)]
struct RegimeResult {
    task: String,
    regime: String,
    n_h: usize,
    b_norm_init: f32,
    b_norm_final: f32,
    h_norm_l32: f32,
    h_norm_l256: f32,
    acc_id_l32: f32,
    acc_ood_l128: f32,
    acc_ood_l256: f32,
    // Zero-retraining inference probe alpha_add := s in [1.0, 0.5, 0.2, 0.0] at L=128 & L=256
    probe_l128_s10: f32,
    probe_l128_s05: f32,
    probe_l128_s02: f32,
    probe_l128_s00: f32,
    probe_l256_s10: f32,
    probe_l256_s05: f32,
    probe_l256_s02: f32,
    probe_l256_s00: f32,
}

#[derive(Clone, Debug)]
struct ReflectionLawResult {
    task: String,
    n_h: usize,
    use_qaks: bool,
    theoretical_min_nh: usize,
    acc_id_l32: f32,
    acc_ood_l128: f32,
    acc_ood_l256: f32,
}

#[derive(Clone, Debug)]
struct SfdaBenchResult {
    task: String,
    model_name: String,
    learn_phase: bool,
    acc_id_l32: f32,
    acc_ood_l64: f32,
    acc_ood_l128: f32,
    acc_ood_l256: f32,
}

#[allow(clippy::too_many_arguments)]
fn train_householder_regime(
    task_name: &str,
    regime_name: &str,
    sampler: fn(usize, usize, &mut Rng) -> (Vec<f32>, Vec<usize>),
    d_in: usize,
    n_classes: usize,
    dim: usize,
    n_h: usize,
    use_qaks: bool,
    use_rmsnorm: bool,
    logit_scale: f32,
    alpha_train: f32,
    lambda_b: f32,
    b_init_std: f32,
    wd_out: f32,
    steps: usize,
    lr_peak: f32,
    seed: u64,
) -> RegimeResult {
    let mut rng = Rng::new(seed);
    let mut model = HouseholderRnn::new(d_in, dim, n_h, n_classes, use_qaks, use_rmsnorm, b_init_std, &mut rng);
    model.logit_scale = logit_scale;
    let mut opt = model.new_opt();
    let train_b = alpha_train > 0.0;

    let (x_init_chk, y_init_chk) = sampler(64, 32, &mut rng);
    let (_, _, diag_init) = model.forward_eval(&x_init_chk, &y_init_chk, 64, 32, alpha_train, lambda_b);
    let b_norm_init = if train_b { diag_init.mean_b_norm } else { 0.0 };

    let batch_sz = 36usize;
    let l_train = 32usize;

    for step in 1..=steps {
        let progress = (step as f32) / (steps as f32);
        let cosine = 0.5 * (1.0 + (PI * progress).cos());
        let lr = lr_peak * (0.1 + 0.9 * cosine);

        let (xb, yb) = sampler(batch_sz, l_train, &mut rng);
        let mut grads = model.zero_grads();
        model.forward_backward(&xb, &yb, batch_sz, l_train, alpha_train, lambda_b, &mut grads);
        model.apply_opt(&grads, &mut opt, lr, wd_out, 0.0, step, train_b);
    }

    // Deterministic evaluation sets
    let mut eval_rng = Rng::new(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
    let (x32, y32) = sampler(128, 32, &mut eval_rng);
    let (x128, y128) = sampler(64, 128, &mut eval_rng);
    let (x256, y256) = sampler(64, 256, &mut eval_rng);

    let (_, _, d32) = model.forward_eval(&x32, &y32, 128, 32, alpha_train, 0.0);
    let (_, _, d128) = model.forward_eval(&x128, &y128, 64, 128, alpha_train, 0.0);
    let (_, _, d256) = model.forward_eval(&x256, &y256, 64, 256, alpha_train, 0.0);

    let mut p128 = [d128.acc; 4];
    let mut p256 = [d256.acc; 4];
    if train_b {
        for (idx, &s) in [1.0f32, 0.5, 0.2, 0.0].iter().enumerate() {
            let (_, _, ds128) = model.forward_eval(&x128, &y128, 64, 128, s, 0.0);
            let (_, _, ds256) = model.forward_eval(&x256, &y256, 64, 256, s, 0.0);
            p128[idx] = ds128.acc;
            p256[idx] = ds256.acc;
        }
    }

    RegimeResult {
        task: task_name.to_string(),
        regime: regime_name.to_string(),
        n_h,
        b_norm_init,
        b_norm_final: if train_b { d32.mean_b_norm } else { 0.0 },
        h_norm_l32: d32.final_h_norm,
        h_norm_l256: d256.final_h_norm,
        acc_id_l32: d32.acc,
        acc_ood_l128: d128.acc,
        acc_ood_l256: d256.acc,
        probe_l128_s10: p128[0],
        probe_l128_s05: p128[1],
        probe_l128_s02: p128[2],
        probe_l128_s00: p128[3],
        probe_l256_s10: p256[0],
        probe_l256_s05: p256[1],
        probe_l256_s02: p256[2],
        probe_l256_s00: p256[3],
    }
}

fn train_sfda_benchmark(
    task_name: &str,
    model_name: &str,
    sampler: fn(usize, usize, &mut Rng) -> (Vec<f32>, Vec<usize>),
    d_in: usize,
    n_classes: usize,
    m: usize,
    mv: usize,
    learn_phase: bool,
    steps: usize,
    lr_peak: f32,
    seed: u64,
) -> SfdaBenchResult {
    let mut rng = Rng::new(seed);
    let mut model = SfdaModel::new(d_in, m, mv, n_classes, learn_phase, &mut rng);
    let mut opt = model.new_opt();

    let batch_sz = 36usize;
    let l_train = 32usize;

    for step in 1..=steps {
        let progress = (step as f32) / (steps as f32);
        let cosine = 0.5 * (1.0 + (PI * progress).cos());
        let lr = lr_peak * (0.1 + 0.9 * cosine);

        let (xb, yb) = sampler(batch_sz, l_train, &mut rng);
        let mut grads = model.zero_grads();
        model.forward_backward(&xb, &yb, batch_sz, l_train, &mut grads);
        model.apply_opt(&grads, &mut opt, lr, step);
    }

    let mut eval_rng = Rng::new(seed ^ 0x1357_9BDF_2468_ACE0);
    let (x32, y32) = sampler(128, 32, &mut eval_rng);
    let (x64, y64) = sampler(64, 64, &mut eval_rng);
    let (x128, y128) = sampler(64, 128, &mut eval_rng);
    let (x256, y256) = sampler(64, 256, &mut eval_rng);

    let (_, acc32, _) = model.eval_chunk_wy(&x32, &y32, 128, 32);
    let (_, acc64, _) = model.eval_chunk_wy(&x64, &y64, 64, 64);
    let (_, acc128, _) = model.eval_chunk_wy(&x128, &y128, 64, 128);
    let (_, acc256, _) = model.eval_chunk_wy(&x256, &y256, 64, 256);

    SfdaBenchResult {
        task: task_name.to_string(),
        model_name: model_name.to_string(),
        learn_phase,
        acc_id_l32: acc32,
        acc_ood_l64: acc64,
        acc_ood_l128: acc128,
        acc_ood_l256: acc256,
    }
}

fn save_json_report(
    verify_opt: Option<&VerifyReport>,
    regimes: &[RegimeResult],
    refl_law: &[ReflectionLawResult],
    sfda_res: &[SfdaBenchResult],
    elapsed_secs: f64,
) -> String {
    let mut s = String::with_capacity(16384);
    s.push_str("{\n");
    s.push_str("  \"experiment\": \"idea1_parasitic_tpr\",\n");
    s.push_str("  \"date\": \"2026-12-12\",\n");
    s.push_str("  \"papers\": [\n");
    s.push_str("    \"Howe (2026-07) arXiv:2609.18966 - The Automaton Underneath\",\n");
    s.push_str("    \"Zhang (2026-06) arXiv:2607.11897 - Semidirect Fourier Delta Attention (SFDA)\"\n");
    s.push_str("  ],\n");
    s.push_str(&format!("  \"elapsed_secs\": {:.3},\n", elapsed_secs));

    if let Some(v) = verify_opt {
        s.push_str("  \"verification\": {\n");
        s.push_str(&format!("    \"orthogonality_fro_err_pure\": {:.6e},\n", v.orthogonality_fro_err_pure));
        s.push_str(&format!("    \"orthogonality_fro_err_qaks\": {:.6e},\n", v.orthogonality_fro_err_qaks));
        s.push_str(&format!("    \"sfda_chunk_wy_out_max_diff\": {:.6e},\n", v.sfda_chunk_wy_out_max_diff));
        s.push_str(&format!("    \"sfda_chunk_wy_state_max_diff\": {:.6e},\n", v.sfda_chunk_wy_state_max_diff));
        s.push_str(&format!("    \"causality_householder_prefix_diff\": {:.6e},\n", v.causality_householder_prefix_diff));
        s.push_str(&format!("    \"causality_sfda_wy_prefix_diff\": {:.6e},\n", v.causality_sfda_wy_prefix_diff));
        s.push_str(&format!("    \"grad_rel_err_wu\": {:.6e},\n", v.grad_rel_err_wu));
        s.push_str(&format!("    \"grad_rel_err_wphi\": {:.6e},\n", v.grad_rel_err_wphi));
        s.push_str(&format!("    \"grad_rel_err_wb\": {:.6e},\n", v.grad_rel_err_wb));
        s.push_str(&format!("    \"grad_rel_err_readout\": {:.6e},\n", v.grad_rel_err_readout));
        s.push_str(&format!("    \"grad_rel_err_sfda_theta\": {:.6e},\n", v.grad_rel_err_sfda_theta));
        s.push_str(&format!("    \"grad_rel_err_sfda_beta\": {:.6e},\n", v.grad_rel_err_sfda_beta));
        s.push_str(&format!("    \"grad_rel_err_sfda_wk\": {:.6e}\n", v.grad_rel_err_sfda_wk));
        s.push_str("  },\n");
    }

    s.push_str("  \"experiment_a_parasitic_attractor\": [\n");
    for (i, r) in regimes.iter().enumerate() {
        s.push_str("    {\n");
        s.push_str(&format!("      \"task\": \"{}\",\n", r.task));
        s.push_str(&format!("      \"regime\": \"{}\",\n", r.regime));
        s.push_str(&format!("      \"n_h\": {},\n", r.n_h));
        s.push_str(&format!("      \"b_norm_init\": {:.4},\n", r.b_norm_init));
        s.push_str(&format!("      \"b_norm_final\": {:.4},\n", r.b_norm_final));
        s.push_str(&format!("      \"h_norm_l32\": {:.4},\n", r.h_norm_l32));
        s.push_str(&format!("      \"h_norm_l256\": {:.4},\n", r.h_norm_l256));
        s.push_str(&format!("      \"acc_id_l32\": {:.4},\n", r.acc_id_l32));
        s.push_str(&format!("      \"acc_ood_l128\": {:.4},\n", r.acc_ood_l128));
        s.push_str(&format!("      \"acc_ood_l256\": {:.4},\n", r.acc_ood_l256));
        s.push_str("      \"inference_probe_l128\": {\n");
        s.push_str(&format!("        \"alpha_1.0\": {:.4},\n", r.probe_l128_s10));
        s.push_str(&format!("        \"alpha_0.5\": {:.4},\n", r.probe_l128_s05));
        s.push_str(&format!("        \"alpha_0.2\": {:.4},\n", r.probe_l128_s02));
        s.push_str(&format!("        \"alpha_0.0\": {:.4}\n", r.probe_l128_s00));
        s.push_str("      },\n");
        s.push_str("      \"inference_probe_l256\": {\n");
        s.push_str(&format!("        \"alpha_1.0\": {:.4},\n", r.probe_l256_s10));
        s.push_str(&format!("        \"alpha_0.5\": {:.4},\n", r.probe_l256_s05));
        s.push_str(&format!("        \"alpha_0.2\": {:.4},\n", r.probe_l256_s02));
        s.push_str(&format!("        \"alpha_0.0\": {:.4}\n", r.probe_l256_s00));
        s.push_str("      }\n");
        s.push_str(if i + 1 == regimes.len() { "    }\n" } else { "    },\n" });
    }
    s.push_str("  ],\n");

    s.push_str("  \"experiment_a_reflection_length_law\": [\n");
    for (i, r) in refl_law.iter().enumerate() {
        s.push_str("    {\n");
        s.push_str(&format!("      \"task\": \"{}\",\n", r.task));
        s.push_str(&format!("      \"n_h\": {},\n", r.n_h));
        s.push_str(&format!("      \"use_qaks\": {},\n", r.use_qaks));
        s.push_str(&format!("      \"theoretical_min_nh\": {},\n", r.theoretical_min_nh));
        s.push_str(&format!("      \"acc_id_l32\": {:.4},\n", r.acc_id_l32));
        s.push_str(&format!("      \"acc_ood_l128\": {:.4},\n", r.acc_ood_l128));
        s.push_str(&format!("      \"acc_ood_l256\": {:.4}\n", r.acc_ood_l256));
        s.push_str(if i + 1 == refl_law.len() { "    }\n" } else { "    },\n" });
    }
    s.push_str("  ],\n");

    s.push_str("  \"experiment_b_sfda_vs_kda\": [\n");
    for (i, r) in sfda_res.iter().enumerate() {
        s.push_str("    {\n");
        s.push_str(&format!("      \"task\": \"{}\",\n", r.task));
        s.push_str(&format!("      \"model\": \"{}\",\n", r.model_name));
        s.push_str(&format!("      \"learn_phase\": {},\n", r.learn_phase));
        s.push_str(&format!("      \"acc_id_l32\": {:.4},\n", r.acc_id_l32));
        s.push_str(&format!("      \"acc_ood_l64\": {:.4},\n", r.acc_ood_l64));
        s.push_str(&format!("      \"acc_ood_l128\": {:.4},\n", r.acc_ood_l128));
        s.push_str(&format!("      \"acc_ood_l256\": {:.4}\n", r.acc_ood_l256));
        s.push_str(if i + 1 == sfda_res.len() { "    }\n" } else { "    },\n" });
    }
    s.push_str("  ]\n");
    s.push_str("}\n");

    let out_path = if Path::new("experiments").exists() {
        "experiments/idea1_parasitic_tpr.json"
    } else if Path::new("galois/experiments").exists() {
        "galois/experiments/idea1_parasitic_tpr.json"
    } else {
        let _ = fs::create_dir_all("experiments");
        "experiments/idea1_parasitic_tpr.json"
    };
    fs::write(out_path, &s).expect("Failed to write idea1_parasitic_tpr.json");
    out_path.to_string()
}

fn run_bench(verify_opt: Option<&VerifyReport>, t_start: Instant) {
    println!("=========================================================================");
    println!("  Idea 1 Empirical Benchmark: Parasitic Attractor & SFDA Chunk-WY");
    println!("=========================================================================");

    let mut regimes = Vec::new();

    // Experiment A1: Z_2 Parity (minimal n_h = 1, dim = 24, L_train = 32 -> OOD L = 128, 256)
    for (rname, alpha, lam_b, b_std, wd_out) in [
        ("+b_Affine", 1.0f32, 0.0f32, 0.08f32, 0.14f32),
        ("NormReg_+b", 1.0f32, 0.80f32, 0.08f32, 0.02f32),
        ("-b_PureAutomaton", 0.0f32, 0.0f32, 0.0f32, 0.01f32),
    ] {
        let res = train_householder_regime(
            "Z2_Parity",
            rname,
            sample_z2_parity,
            2,
            2,
            24,
            1,
            false,
            false,
            1.0,
            alpha,
            lam_b,
            b_std,
            wd_out,
            750,
            2.0e-2,
            1001,
        );
        println!(
            "[ExpA Z2_Parity | {:<16}] ||b|| {:.3}->{:.3} | ||h|| L32={:.2}, L256={:.2} | ID(32)={:.1}% OOD(128)={:.1}% OOD(256)={:.1}% | Probe L256 [1.0:{:.1}%, 0.5:{:.1}%, 0.2:{:.1}%, 0.0:{:.1}%]",
            res.regime,
            res.b_norm_init,
            res.b_norm_final,
            res.h_norm_l32,
            res.h_norm_l256,
            res.acc_id_l32 * 100.0,
            res.acc_ood_l128 * 100.0,
            res.acc_ood_l256 * 100.0,
            res.probe_l256_s10 * 100.0,
            res.probe_l256_s05 * 100.0,
            res.probe_l256_s02 * 100.0,
            res.probe_l256_s00 * 100.0,
        );
        regimes.push(res);
    }

    // Experiment A2: Non-Abelian S_3 Word Problem (minimal n_h = 2, dim = 24, L_train = 32 -> OOD L = 128, 256)
    for (rname, alpha, lam_b, b_std, wd_out) in [
        ("+b_Affine", 1.0f32, 0.0f32, 0.08f32, 0.14f32),
        ("NormReg_+b", 1.0f32, 0.80f32, 0.08f32, 0.02f32),
        ("-b_PureAutomaton", 0.0f32, 0.0f32, 0.0f32, 0.01f32),
    ] {
        let res = train_householder_regime(
            "S3_NonAbelian",
            rname,
            sample_s3_word,
            3,
            6,
            24,
            2,
            false,
            false,
            1.0,
            alpha,
            lam_b,
            b_std,
            wd_out,
            1100,
            2.0e-2,
            2002,
        );
        println!(
            "[ExpA S3_Group  | {:<16}] ||b|| {:.3}->{:.3} | ||h|| L32={:.2}, L256={:.2} | ID(32)={:.1}% OOD(128)={:.1}% OOD(256)={:.1}% | Probe L256 [1.0:{:.1}%, 0.5:{:.1}%, 0.2:{:.1}%, 0.0:{:.1}%]",
            res.regime,
            res.b_norm_init,
            res.b_norm_final,
            res.h_norm_l32,
            res.h_norm_l256,
            res.acc_id_l32 * 100.0,
            res.acc_ood_l128 * 100.0,
            res.acc_ood_l256 * 100.0,
            res.probe_l256_s10 * 100.0,
            res.probe_l256_s05 * 100.0,
            res.probe_l256_s02 * 100.0,
            res.probe_l256_s00 * 100.0,
        );
        regimes.push(res);
    }

    println!("-------------------------------------------------------------------------");
    // Experiment A3: Reflection-Length Law n_h >= max_g rank(I - P_g) on Z_2 (min 1), S_3 (min 2) & S_4 (min 3)
    let mut refl_law = Vec::new();
    {
        let r_z2 = train_householder_regime(
            "Z2_ReflectionLaw",
            "-b_PureAutomaton",
            sample_z2_parity,
            2,
            2,
            24,
            1,
            false,
            true,
            4.0,
            0.0,
            0.0,
            0.0,
            0.01,
            700,
            1.8e-2,
            3001,
        );
        println!(
            "[ReflectionLaw Z2 (min n_h=1) | n_h=1, qaks=false] ID(32)={:.1}% | OOD(128)={:.1}% | OOD(256)={:.1}%",
            r_z2.acc_id_l32 * 100.0,
            r_z2.acc_ood_l128 * 100.0,
            r_z2.acc_ood_l256 * 100.0
        );
        refl_law.push(ReflectionLawResult {
            task: "Z2_Parity".to_string(),
            n_h: 1,
            use_qaks: false,
            theoretical_min_nh: 1,
            acc_id_l32: r_z2.acc_id_l32,
            acc_ood_l128: r_z2.acc_ood_l128,
            acc_ood_l256: r_z2.acc_ood_l256,
        });
    }

    for nh in [1usize, 2] {
        let r = train_householder_regime(
            "S3_ReflectionLaw",
            "-b_PureAutomaton",
            sample_s3_word,
            3,
            6,
            24,
            nh,
            false,
            true,
            4.0,
            0.0,
            0.0,
            0.0,
            0.01,
            950,
            1.6e-2,
            3030 + nh as u64,
        );
        println!(
            "[ReflectionLaw S3 (min n_h=2) | n_h={}, qaks=false] ID(32)={:.1}% | OOD(128)={:.1}% | OOD(256)={:.1}%",
            nh,
            r.acc_id_l32 * 100.0,
            r.acc_ood_l128 * 100.0,
            r.acc_ood_l256 * 100.0
        );
        refl_law.push(ReflectionLawResult {
            task: "S3_NonAbelian".to_string(),
            n_h: nh,
            use_qaks: false,
            theoretical_min_nh: 2,
            acc_id_l32: r.acc_id_l32,
            acc_ood_l128: r.acc_ood_l128,
            acc_ood_l256: r.acc_ood_l256,
        });
    }

    for (nh, use_qaks) in [(1usize, false), (2, false), (3, false), (1, true)] {
        let r = train_householder_regime(
            "S4_ReflectionLaw",
            "-b_PureAutomaton",
            sample_s4_word,
            3,
            4,
            24,
            nh,
            use_qaks,
            true,
            4.0,
            0.0,
            0.0,
            0.0,
            0.01,
            1150,
            1.6e-2,
            4040 + (nh as u64) + if use_qaks { 100 } else { 0 },
        );
        println!(
            "[ReflectionLaw S4 (min n_h=3) | n_h={}, qaks={:<5}] ID(32)={:.1}% | OOD(128)={:.1}% | OOD(256)={:.1}%",
            nh,
            use_qaks,
            r.acc_id_l32 * 100.0,
            r.acc_ood_l128 * 100.0,
            r.acc_ood_l256 * 100.0
        );
        refl_law.push(ReflectionLawResult {
            task: "S4_NonAbelian".to_string(),
            n_h: nh,
            use_qaks,
            theoretical_min_nh: 3,
            acc_id_l32: r.acc_id_l32,
            acc_ood_l128: r.acc_ood_l128,
            acc_ood_l256: r.acc_ood_l256,
        });
    }

    println!("-------------------------------------------------------------------------");
    // Experiment B: SFDA (learned phase) vs KDA (theta = 0) on C_5 and Reset-C_3 (L_train = 32 -> OOD L = 64, 128, 256)
    let mut sfda_res = Vec::new();
    for (mname, learn_phase) in [("KDA_theta0", false), ("SFDA_LearnedPhase", true)] {
        let res_c5 = train_sfda_benchmark(
            "Cyclic_C5",
            mname,
            sample_cyclic_c5,
            3,
            5,
            8,
            6,
            learn_phase,
            1100,
            1.6e-2,
            5050,
        );
        println!(
            "[ExpB Cyclic_C5 | {:<17}] ID(32)={:.1}% | OOD(64)={:.1}% | OOD(128)={:.1}% | OOD(256)={:.1}%",
            res_c5.model_name,
            res_c5.acc_id_l32 * 100.0,
            res_c5.acc_ood_l64 * 100.0,
            res_c5.acc_ood_l128 * 100.0,
            res_c5.acc_ood_l256 * 100.0
        );
        sfda_res.push(res_c5);
    }

    for (mname, learn_phase) in [("KDA_theta0", false), ("SFDA_LearnedPhase", true)] {
        let res_rc3 = train_sfda_benchmark(
            "Reset_C3",
            mname,
            sample_reset_c3,
            4,
            3,
            8,
            6,
            learn_phase,
            1000,
            1.6e-2,
            6060,
        );
        println!(
            "[ExpB Reset_C3  | {:<17}] ID(32)={:.1}% | OOD(64)={:.1}% | OOD(128)={:.1}% | OOD(256)={:.1}%",
            res_rc3.model_name,
            res_rc3.acc_id_l32 * 100.0,
            res_rc3.acc_ood_l64 * 100.0,
            res_rc3.acc_ood_l128 * 100.0,
            res_rc3.acc_ood_l256 * 100.0
        );
        sfda_res.push(res_rc3);
    }

    let elapsed = t_start.elapsed().as_secs_f64();
    let json_path = save_json_report(verify_opt, &regimes, &refl_law, &sfda_res, elapsed);
    println!("=========================================================================");
    println!("  Saved benchmark report -> {} (elapsed {:.2}s)", json_path, elapsed);
    println!("=========================================================================");
}

pub fn run_cli(args: &[String]) {
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("all");
    let t_start = Instant::now();
    match cmd {
        "verify" => {
            let _ = run_verify();
        }
        "bench" => {
            run_bench(None, t_start);
        }
        "all" => {
            let v = run_verify();
            run_bench(Some(&v), t_start);
        }
        "help" | "--help" | "-h" => {
            println!("Usage: idea1_runner [verify | bench | all | help]");
            println!("  verify : Run orthogonality, SFDA Chunk-WY equivalence, causality, and FD gradient checks");
            println!("  bench  : Run Parasitic Attractor (+b/-b/probe), Reflection-Length Law, and SFDA vs KDA benchmarks");
            println!("  all    : Run verify followed by bench and save experiments/idea1_parasitic_tpr.json (default)");
        }
        other => {
            eprintln!("Unknown subcommand '{}'. Use 'verify', 'bench', 'all', or 'help'.", other);
            std::process::exit(1);
        }
    }
}
