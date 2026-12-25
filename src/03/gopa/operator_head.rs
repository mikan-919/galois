//! GOPA Quaternion-Block Clause Fiber Encoder `E_cl` & Multi-Mode `Spin(4)` Gauge-Operator Head:
//!   - `ClauseFiberEncoder`: Causal attention pooling `{w_{M,1}..w_{M,L_M}} -> u_M = W_cl sum_j alpha_{M,j} w_{M,j}`
//!     projected onto radius-2 quaternion-block spheres `(S^3_2)^B subset H^B` (`||e_{M,b}||_2 = 2`, `||e_M||_2 = sqrt(d_3)`).
//!   - `GaugeOperatorHead`: Predicts `K_hyp` Lie-algebra bivectors `(omega_L^{(k)}, omega_R^{(k)}) in su(2)_L + su(2)_R`,
//!     tangent innovation `gamma_b^{(k)} delta_v_b^{(k)}`, and mode routing logits `ell_M^{(k)}`.
//!     Initialized at exact identity (`omega_L = omega_R = 0, gamma = 0 => \hat{e}_M^{(k)} = z_{M-1}`).

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::super::galois_02::blocks::clone_buf;
use super::super::galois_02::cutter::TreeBatch;
use super::super::galois_02::ffi::TreeBatchDev;
use super::super::galois_02::spec::{G02Param, MAX_W_PER_MACRO};
use super::ffi;

pub struct ClauseFiberEncoder {
    pub d2: usize,
    pub d3: usize,
    pub n_blocks: usize,

    pub q_pool: G02Param, // [1, d2]
    pub b_slot: G02Param, // [1, 5]
    pub w_cl: G02Param,   // [d3, d2] (RC-Muon)
}

pub struct ClauseEncoderTape {
    pub alpha: Buf,
    pub pooled: Buf,
    pub u_macro: Buf,
}

impl ClauseFiberEncoder {
    pub fn new(d2: usize, d3: usize, rng: &mut Rng) -> Self {
        assert_eq!(d3 % 4, 0, "GOPA requires d3 divisible by 4 (H^B)");
        let n_blocks = d3 / 4;
        let std_d2 = 1.0 / (d2 as f32).sqrt();
        Self {
            d2,
            d3,
            n_blocks,
            q_pool: G02Param::vector_normal(d2, 0.5 * std_d2, rng),
            b_slot: G02Param::vector_fill(MAX_W_PER_MACRO, 0.0),
            w_cl: G02Param::matrix(d3, d2, std_d2, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([&self.q_pool, &self.b_slot, &self.w_cl]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([&mut self.q_pool, &mut self.b_slot, &mut self.w_cl]);
    }

    pub fn forward(
        &self,
        w_left: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        keep_tape: bool,
    ) -> (Buf, Option<ClauseEncoderTape>) {
        let nm = tb.total_macros;
        let nw = tb.total_words;
        let (pooled, alpha) = ffi::clause_attn_pool_fwd(
            w_left,
            &self.q_pool.w,
            &self.b_slot.w,
            tdev,
            nm,
            nw,
            self.d2,
        );
        let u_macro = backend::linear(&pooled, &self.w_cl.w, nm, self.d2, self.d3);
        let e_macro = ffi::sphere2_norm_fwd(&u_macro, nm * self.n_blocks);

        let tape = if keep_tape {
            Some(ClauseEncoderTape {
                alpha,
                pooled,
                u_macro,
            })
        } else {
            None
        };
        (e_macro, tape)
    }

    pub fn backward(
        &mut self,
        de_macro: &Buf,
        w_left: &Buf,
        tp: &ClauseEncoderTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        let nm = tb.total_macros;
        let nw = tb.total_words;
        let du_macro = ffi::sphere2_norm_bwd(&tp.u_macro, de_macro, nm * self.n_blocks);
        let dpooled = backend::linear_backward(
            &du_macro,
            &tp.pooled,
            &self.w_cl.w,
            &mut self.w_cl.g,
            nm,
            self.d2,
            self.d3,
        );
        ffi::clause_attn_pool_bwd(
            &dpooled,
            w_left,
            &self.q_pool.w,
            &tp.alpha,
            tdev,
            &mut self.q_pool.g,
            &mut self.b_slot.g,
            nm,
            nw,
            self.d2,
        )
    }
}

pub struct GaugeOperatorHead {
    pub d3: usize,
    pub n_blocks: usize,
    pub k_hyp: usize,
    pub op_out_dim: usize, // K_hyp * 10 * B

    /// Operator generator `[K_hyp * 10 * B, d3]` (2D RC-Muon matrix).
    /// Bivector rows `(omega_L, omega_R)` start at `0.0`; tangent innovation `delta_v` rows break mode symmetry.
    pub w_op: G02Param,
    /// Per-(hypothesis, block) tangent innovation gate `gamma_b^{(k)}` `[1, K_hyp * B]`, initialized to `0.0`.
    pub gamma: G02Param,
    /// Mode selection router `W_pi` `[K_hyp, d3]`.
    pub w_pi: G02Param,
    /// GOPA v0.2 Bilinear / Contrastive Transition-Consistency Verifier `W_ver` `[d3, d3]` (2D RC-Muon matrix).
    pub w_ver: G02Param,
}

pub struct OperatorStepTape {
    pub n_rows: usize,
    pub z_prev: Buf,
    pub h_trk: Buf,
    pub op_raw: Buf,
    pub e_hat: Buf,
    pub mode_logits: Buf,
}

pub struct ModeSelectTape {
    pub u_mix: Buf,
    pub weights: Buf,
    pub is_posterior: bool,
    pub tau_op: f32,
}

impl GaugeOperatorHead {
    pub fn new(d3: usize, k_hyp: usize, rng: &mut Rng) -> Self {
        assert_eq!(d3 % 4, 0);
        assert!((1..=8).contains(&k_hyp));
        let n_blocks = d3 / 4;
        let op_out_dim = k_hyp * n_blocks * 10;
        let std_d3 = 1.0 / (d3 as f32).sqrt();

        // Step-0 exact identity initialization:
        //   slot 0..6 (omega_L, omega_R) = 0.0
        //   slot 6..10 (delta_v)         ~ N(0, 1/d3) (gated by gamma = 0.0 at Step 0!)
        let mut w_op = G02Param::matrix(op_out_dim, d3, std_d3, rng);
        let mut w_op_init = w_op.w.to_vec();
        for row in 0..op_out_dim {
            if (row % 10) < 6 {
                w_op_init[row * d3..(row + 1) * d3].fill(0.0);
            }
        }
        w_op.w = Buf::from_slice(&w_op_init);

        let gamma = G02Param::vector_fill(k_hyp * n_blocks, 0.0);
        let w_pi = if k_hyp > 1 {
            G02Param::embed_or_head(k_hyp, d3, 0.25 * std_d3, rng)
        } else {
            G02Param {
                w: Buf::zeros(d3),
                g: Buf::zeros(d3),
                m: Buf::zeros(d3),
                v: Buf::zeros(d3),
                rows: 1,
                cols: d3,
                use_rc_muon: false,
                wd_mult: 0.0,
                muon_chunks: 1,
            }
        };

        let w_ver = G02Param::matrix(d3, d3, std_d3, rng);

        Self {
            d3,
            n_blocks,
            k_hyp,
            op_out_dim,
            w_op,
            gamma,
            w_pi,
            w_ver,
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([&self.w_op, &self.gamma, &self.w_pi, &self.w_ver]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.w_op,
            &mut self.gamma,
            &mut self.w_pi,
            &mut self.w_ver,
        ]);
    }

    /// Generates `K_hyp` candidate next-clause fibers `\hat{e}_M^{(k)} in (S^3_2)^B` (`[n_rows, K_hyp * d3]`)
    /// and mode selection logits `ell_M^{(k)}` (`[n_rows, K_hyp]`).
    pub fn forward_operators(
        &self,
        z_prev: &Buf,
        h_trk: &Buf,
        n_rows: usize,
        keep_tape: bool,
    ) -> (Buf, Buf, Option<OperatorStepTape>) {
        let fast = backend::is_fast_gemm()
            && n_rows > 0
            && (self.d3 % 8 == 0)
            && (self.op_out_dim % 8 == 0);
        let (op_raw, mode_logits) = if fast {
            let mut op_r = Buf::uninit(n_rows * self.op_out_dim);
            let mut m_lg = Buf::uninit(n_rows * self.k_hyp);
            backend::multi_linear_fwd_bf16(
                h_trk,
                &[(&self.w_op.w, self.op_out_dim), (&self.w_pi.w, self.k_hyp)],
                &mut [(&mut op_r, self.op_out_dim), (&mut m_lg, self.k_hyp)],
                n_rows,
                self.d3,
            );
            (op_r, m_lg)
        } else {
            let op_r = backend::linear(h_trk, &self.w_op.w, n_rows, self.d3, self.op_out_dim);
            let m_lg = backend::linear(h_trk, &self.w_pi.w, n_rows, self.d3, self.k_hyp);
            (op_r, m_lg)
        };
        let e_hat = ffi::spin4_operator_fwd(
            z_prev,
            &op_raw,
            &self.gamma.w,
            n_rows,
            self.k_hyp,
            self.n_blocks,
        );

        let tape = if keep_tape {
            Some(OperatorStepTape {
                n_rows,
                z_prev: clone_buf(z_prev),
                h_trk: clone_buf(h_trk),
                op_raw,
                e_hat: clone_buf(&e_hat),
                mode_logits: clone_buf(&mode_logits),
            })
        } else {
            None
        };
        (e_hat, mode_logits, tape)
    }

    /// Backpropagates `(de_hat [N, K*d3], dmode_logits [N, K])` into `(dz_prev [N, d3], dh_trk [N, d3])`
    /// while accumulating parameter gradients into `(w_op.g, gamma.g, w_pi.g)`.
    pub fn backward_operators(
        &mut self,
        de_hat: &Buf,
        dmode_logits: &Buf,
        tp: &OperatorStepTape,
    ) -> (Buf, Buf) {
        let n_rows = tp.n_rows;
        let (dz_prev, dop_raw) = ffi::spin4_operator_bwd(
            &tp.z_prev,
            &tp.op_raw,
            &self.gamma.w,
            de_hat,
            &mut self.gamma.g,
            n_rows,
            self.k_hyp,
            self.n_blocks,
        );
        let fast = backend::is_fast_gemm()
            && n_rows > 0
            && (self.d3 % 8 == 0)
            && (self.op_out_dim % 8 == 0);
        let dh_trk = if fast {
            let mut dh = Buf::uninit(n_rows * self.d3);
            backend::multi_linear_bwd_bf16(
                &tp.h_trk,
                &mut [
                    (&self.w_op.w, &mut self.w_op.g, self.op_out_dim),
                    (&self.w_pi.w, &mut self.w_pi.g, self.k_hyp),
                ],
                &[(&dop_raw, self.op_out_dim), (dmode_logits, self.k_hyp)],
                &mut dh,
                0.0,
                n_rows,
                self.d3,
            );
            dh
        } else {
            let dh_op = backend::linear_backward(
                &dop_raw,
                &tp.h_trk,
                &self.w_op.w,
                &mut self.w_op.g,
                n_rows,
                self.d3,
                self.op_out_dim,
            );
            let dh_pi = backend::linear_backward(
                dmode_logits,
                &tp.h_trk,
                &self.w_pi.w,
                &mut self.w_pi.g,
                n_rows,
                self.d3,
                self.k_hyp,
            );
            backend::axpy(&dh_op, &dh_pi, 1.0)
        };
        (dz_prev, dh_trk)
    }

    /// Differentiably combines `\hat{e}_M^{(k)}` using either smooth mode-mixing (`use_st_1hot=false`)
    /// or GOPA v0.2 Discrete Straight-Through 1-Hot Mode Commitment (`use_st_1hot=true`).
    pub fn select_fiber_fwd(
        &self,
        e_hat: &Buf,
        weights: &Buf,
        n_rows: usize,
        is_posterior: bool,
        tau_op: f32,
        keep_tape: bool,
    ) -> (Buf, Option<ModeSelectTape>) {
        self.select_fiber_fwd_ex(
            e_hat,
            weights,
            n_rows,
            is_posterior,
            tau_op,
            false,
            keep_tape,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn select_fiber_fwd_ex(
        &self,
        e_hat: &Buf,
        weights: &Buf,
        n_rows: usize,
        is_posterior: bool,
        tau_op: f32,
        use_st_1hot: bool,
        keep_tape: bool,
    ) -> (Buf, Option<ModeSelectTape>) {
        if self.k_hyp == 1 {
            let z = clone_buf(e_hat);
            let tp = if keep_tape {
                Some(ModeSelectTape {
                    u_mix: clone_buf(e_hat),
                    weights: clone_buf(weights),
                    is_posterior,
                    tau_op,
                })
            } else {
                None
            };
            return (z, tp);
        }
        if use_st_1hot {
            // Discrete 1-Hot forward (`z_hard = e_hat[argmax_k w_k]` strictly on `(S^3_2)^B`, 0 centroid blur!)
            // with smooth Straight-Through `u_mix` surrogate tape on backward!
            let z_hard = ffi::mode_st1hot_fwd(e_hat, weights, n_rows, self.k_hyp, self.d3);
            let tp = if keep_tape {
                let u_mix = ffi::mode_mix_fwd(e_hat, weights, n_rows, self.k_hyp, self.d3);
                Some(ModeSelectTape {
                    u_mix,
                    weights: clone_buf(weights),
                    is_posterior,
                    tau_op,
                })
            } else {
                None
            };
            return (z_hard, tp);
        }
        let u_mix = ffi::mode_mix_fwd(e_hat, weights, n_rows, self.k_hyp, self.d3);
        let z_sel = ffi::sphere2_norm_fwd(&u_mix, n_rows * self.n_blocks);
        let tp = if keep_tape {
            Some(ModeSelectTape {
                u_mix,
                weights: clone_buf(weights),
                is_posterior,
                tau_op,
            })
        } else {
            None
        };
        (z_sel, tp)
    }

    /// Contrastive InfoNCE Transition-Consistency Verifier forward + analytical backward (`GOPA v0.2`).
    /// Trains `q_M = Sphere_2(W_ver h_trk_M)` to discriminate true next-clause fiber `sg(e_M)` against
    /// in-batch negatives, providing a grounded consistency energy `E_cons` for `(C3)` Undo Rewind!
    #[allow(clippy::too_many_arguments)]
    pub fn verifier_loss_fwd_bwd(
        &mut self,
        h_trk: &Buf,
        e_target_sg: &Buf,
        valid_mask: Option<&Buf>,
        tau_ver: f32,
        loss_scale: f32,
        compute_grad: bool,
        read_loss: bool,
        n_rows: usize,
    ) -> (f64, Option<Buf>) {
        if n_rows == 0 || (loss_scale <= 0.0 && !read_loss) {
            return (0.0, None);
        }
        let d3 = self.d3;
        let q_raw = backend::linear(h_trk, &self.w_ver.w, n_rows, d3, d3);
        let q_ver = ffi::sphere2_norm_fwd(&q_raw, n_rows * self.n_blocks);
        let gram = backend::linear(&q_ver, e_target_sg, n_rows, d3, n_rows);
        let do_bwd = compute_grad && loss_scale > 0.0;
        let (l_ver, dgram_opt) = ffi::verifier_infonce_fwd_bwd(
            &gram, valid_mask, tau_ver, loss_scale, do_bwd, read_loss, n_rows, d3,
        );
        let dh_trk_opt = if let Some(dgram) = dgram_opt {
            let mut dummy_de = Buf::zeros(n_rows * d3);
            let dq_ver = backend::linear_backward(
                &dgram,
                &q_ver,
                e_target_sg,
                &mut dummy_de,
                n_rows,
                d3,
                n_rows,
            );
            let dq_raw = ffi::sphere2_norm_bwd(&q_raw, &dq_ver, n_rows * self.n_blocks);
            let dh = backend::linear_backward(
                &dq_raw,
                h_trk,
                &self.w_ver.w,
                &mut self.w_ver.g,
                n_rows,
                d3,
                d3,
            );
            Some(dh)
        } else {
            None
        };
        (l_ver, dh_trk_opt)
    }

    /// Evaluates per-hypothesis Transition-Consistency Energy `E_cons(h_trk, \hat{e}^{(k)}) = 1 - <q_ver, \hat{e}^{(k)}>/d3`
    /// in `[0, 2]` for a single planning step (`[1, d3]` context against `[K_hyp, d3]` candidate fibers).
    pub fn verifier_branch_energies(&self, h_trk_single: &Buf, e_hat_single: &[f32]) -> Vec<f32> {
        let d3 = self.d3;
        let q_raw = backend::linear(h_trk_single, &self.w_ver.w, 1, d3, d3);
        let q_ver = ffi::sphere2_norm_fwd(&q_raw, self.n_blocks).to_vec();
        let inv_d3 = 1.0f32 / (d3.max(1) as f32);
        let mut out = vec![0.0f32; self.k_hyp];
        for k in 0..self.k_hyp {
            let cand = &e_hat_single[k * d3..(k + 1) * d3];
            let mut dot = 0.0f32;
            for d in 0..d3 {
                dot += q_ver[d] * cand[d];
            }
            out[k] = (1.0 - dot * inv_d3).clamp(0.0, 2.0);
        }
        out
    }

    /// Zero-sync GPU backward of `select_fiber_fwd`, accumulating directly into device buffers.
    pub fn select_fiber_bwd_gpu(
        &self,
        dz_sel: &Buf,
        e_hat: &Buf,
        e_target_sg: Option<&Buf>,
        tp: &ModeSelectTape,
        de_hat_inout: &mut Buf,
        dlogits_inout: &mut Buf,
        n_rows: usize,
    ) {
        if self.k_hyp == 1 {
            *de_hat_inout = backend::axpy(de_hat_inout, dz_sel, 1.0);
            return;
        }
        let du_mix = ffi::sphere2_norm_bwd(&tp.u_mix, dz_sel, n_rows * self.n_blocks);
        ffi::mode_mix_bwd(
            &du_mix,
            e_hat,
            &tp.weights,
            e_target_sg,
            tp.is_posterior,
            tp.tau_op,
            de_hat_inout,
            dlogits_inout,
            n_rows,
            self.k_hyp,
            self.d3,
        );
    }

    /// Host-slice wrapper around `select_fiber_bwd_gpu` (used by standalone kernel gradcheck).
    pub fn select_fiber_bwd(
        &self,
        dz_sel: &Buf,
        e_hat: &Buf,
        e_target_sg: Option<&Buf>,
        tp: &ModeSelectTape,
        de_hat_acc: &mut [f32],
        dlogits_acc: &mut [f32],
        n_rows: usize,
    ) {
        let mut de_buf = Buf::from_slice(de_hat_acc);
        let mut dl_buf = Buf::from_slice(dlogits_acc);
        self.select_fiber_bwd_gpu(
            dz_sel,
            e_hat,
            e_target_sg,
            tp,
            &mut de_buf,
            &mut dl_buf,
            n_rows,
        );
        de_hat_acc.copy_from_slice(&de_buf.to_vec());
        dlogits_acc.copy_from_slice(&dl_buf.to_vec());
    }
}

/// Computes `softmax` probabilities `[n_rows, k_hyp]` from `mode_logits` on CPU/host for inference.
pub fn host_mode_probs(mode_logits: &[f32], k_hyp: usize) -> Vec<f32> {
    if k_hyp == 1 {
        return vec![1.0f32; mode_logits.len()];
    }
    let n_rows = mode_logits.len() / k_hyp;
    let mut out = vec![0.0f32; n_rows * k_hyp];
    for n in 0..n_rows {
        let row = &mode_logits[n * k_hyp..(n + 1) * k_hyp];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for k in 0..k_hyp {
            let e = (row[k] - mx).exp();
            out[n * k_hyp + k] = e;
            s += e;
        }
        let inv = 1.0 / s.max(1e-20);
        for k in 0..k_hyp {
            out[n * k_hyp + k] *= inv;
        }
    }
    out
}
