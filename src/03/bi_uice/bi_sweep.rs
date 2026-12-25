//! `Bi-UICE` Dual Forward-Backward Warp-Shuffle Gated Scan Module (`Section 3.2`, Eq. 2–3):
//!   - Projects active block latent canvas `h_in [n_blks, w_blk, d3]` into forward & backward
//!     injections `(u_F, u_B)` and per-channel gates `(alpha_F, alpha_B)` (`4 * d3^2` unique params / Core layer,
//!     matching Table 2 of the Bi-UICE specification).
//!   - Runs 5-step `sm_120` logarithmic warp-shuffle prefix/suffix scans (`warp_biscan.cuh`)
//!     with zero shared memory access for `W_blk <= 32` (`<= 64` supported via fallback).
//!   - `b_alpha_b` defaults to `+2.20` (`sigmoid(+2.20) = 0.900`) so trailing-anchor backward
//!     signals propagate across all 32 clauses without exponential vanishing (`Section 6`, Criterion 3).

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::super::galois_02::blocks::clone_buf;
use super::super::galois_02::ffi::G02RawDev;
use super::super::galois_02::spec::G02Param;
use super::ffi;

pub struct BiWarpSweepLayer {
    pub dim: usize,
    pub w_f: G02Param,       // [dim, dim] forward injection W_F
    pub w_b: G02Param,       // [dim, dim] backward injection W_B
    pub w_gate_f: G02Param,  // [dim, dim] forward gate W_{alpha,F}
    pub w_gate_b: G02Param,  // [dim, dim] backward gate W_{alpha,B}
    pub b_alpha_f: G02Param, // [1, dim] forward gate bias (default +1.5 => ~0.82)
    pub b_alpha_b: G02Param, // [1, dim] backward gate bias (default +2.2 => ~0.90 long-horizon transmission!)
}

pub struct BiWarpSweepTape {
    pub n_blks: usize,
    pub w_blk: usize,
    pub x_in: Buf,
    pub uf: Buf,
    pub ub: Buf,
    pub af_raw: Buf,
    pub ab_raw: Buf,
    pub f_out: Buf,
    pub b_out: Buf,
    pub fast_bf16: bool,
}

impl BiWarpSweepLayer {
    pub fn new(dim: usize, depth_scale: f32, rng: &mut Rng) -> Self {
        let std_d = (1.0 / (dim as f32).sqrt()) * depth_scale;
        let std_g = 0.25 / (dim as f32).sqrt();
        Self {
            dim,
            w_f: G02Param::matrix(dim, dim, std_d, rng),
            w_b: G02Param::matrix(dim, dim, std_d, rng),
            w_gate_f: G02Param::matrix(dim, dim, std_g, rng),
            w_gate_b: G02Param::matrix(dim, dim, std_g, rng),
            b_alpha_f: G02Param::vector_fill(dim, 1.50),
            b_alpha_b: G02Param::vector_fill(dim, 2.20),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([
            &self.w_f,
            &self.w_b,
            &self.w_gate_f,
            &self.w_gate_b,
            &self.b_alpha_f,
            &self.b_alpha_b,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.w_f,
            &mut self.w_b,
            &mut self.w_gate_f,
            &mut self.w_gate_b,
            &mut self.b_alpha_f,
            &mut self.b_alpha_b,
        ]);
    }

    /// Runs dual forward (`j = 0 -> W_blk - 1`) and backward (`j = W_blk - 1 -> 0`) gated scans,
    /// returning `(f_out + b_out [n_blks * w_blk, dim], Option<BiWarpSweepTape>)`.
    pub fn forward(
        &self,
        x_in: &Buf,
        f_init: Option<&Buf>,
        b_init: Option<&Buf>,
        blk_valid_len: Option<&G02RawDev>,
        n_blks: usize,
        w_blk: usize,
        keep_tape: bool,
    ) -> (Buf, Option<BiWarpSweepTape>) {
        let rows = n_blks * w_blk;
        let dim = self.dim;
        let fast = backend::is_fast_gemm() && rows > 0 && (dim % 8 == 0);
        let (uf, ub, af_lin, ab_lin) = if fast {
            let mut u0 = Buf::uninit(rows * dim);
            let mut u1 = Buf::uninit(rows * dim);
            let mut a0 = Buf::uninit(rows * dim);
            let mut a1 = Buf::uninit(rows * dim);
            backend::multi_linear_fwd_bf16(
                x_in,
                &[
                    (&self.w_f.w, dim),
                    (&self.w_b.w, dim),
                    (&self.w_gate_f.w, dim),
                    (&self.w_gate_b.w, dim),
                ],
                &mut [
                    (&mut u0, dim),
                    (&mut u1, dim),
                    (&mut a0, dim),
                    (&mut a1, dim),
                ],
                rows,
                dim,
            );
            (u0, u1, a0, a1)
        } else {
            let u0 = backend::linear(x_in, &self.w_f.w, rows, dim, dim);
            let u1 = backend::linear(x_in, &self.w_b.w, rows, dim, dim);
            let a0 = backend::linear(x_in, &self.w_gate_f.w, rows, dim, dim);
            let a1 = backend::linear(x_in, &self.w_gate_b.w, rows, dim, dim);
            (u0, u1, a0, a1)
        };
        let af_raw =
            super::super::galois_02::ffi::add_row_slice(&af_lin, &self.b_alpha_f.w, 0, rows, dim);
        let ab_raw =
            super::super::galois_02::ffi::add_row_slice(&ab_lin, &self.b_alpha_b.w, 0, rows, dim);

        let (f_out, b_out) = ffi::warp_biscan_fwd(
            &uf,
            &ub,
            &af_raw,
            &ab_raw,
            f_init,
            b_init,
            blk_valid_len,
            n_blks,
            w_blk,
            dim,
        );
        let fb_sum = backend::axpy(&f_out, &b_out, 1.0);

        let tape = if keep_tape {
            Some(BiWarpSweepTape {
                n_blks,
                w_blk,
                x_in: clone_buf(x_in),
                uf,
                ub,
                af_raw,
                ab_raw,
                f_out,
                b_out,
                fast_bf16: fast,
            })
        } else {
            None
        };
        (fb_sum, tape)
    }

    pub fn backward(
        &mut self,
        dfb_sum: &Buf,
        f_init: Option<&Buf>,
        b_init: Option<&Buf>,
        blk_valid_len: Option<&G02RawDev>,
        tp: &BiWarpSweepTape,
    ) -> (Buf, Option<Buf>, Option<Buf>) {
        let rows = tp.n_blks * tp.w_blk;
        let dim = self.dim;
        let want_init = f_init.is_some() || b_init.is_some();

        let (duf, dub, daf_raw, dab_raw, df_init, db_init) = ffi::warp_biscan_bwd(
            &tp.uf,
            &tp.ub,
            &tp.af_raw,
            &tp.ab_raw,
            f_init,
            b_init,
            &tp.f_out,
            &tp.b_out,
            dfb_sum,
            dfb_sum,
            blk_valid_len,
            want_init,
            tp.n_blks,
            tp.w_blk,
            dim,
        );

        super::super::galois_02::ffi::reduce_rows_to_slice(
            &daf_raw,
            &mut self.b_alpha_f.g,
            0,
            rows,
            dim,
        );
        super::super::galois_02::ffi::reduce_rows_to_slice(
            &dab_raw,
            &mut self.b_alpha_b.g,
            0,
            rows,
            dim,
        );

        let dx = if tp.fast_bf16 {
            let mut dx_out = Buf::uninit(rows * dim);
            backend::multi_linear_bwd_bf16(
                &tp.x_in,
                &mut [
                    (&self.w_f.w, &mut self.w_f.g, dim),
                    (&self.w_b.w, &mut self.w_b.g, dim),
                    (&self.w_gate_f.w, &mut self.w_gate_f.g, dim),
                    (&self.w_gate_b.w, &mut self.w_gate_b.g, dim),
                ],
                &[(&duf, dim), (&dub, dim), (&daf_raw, dim), (&dab_raw, dim)],
                &mut dx_out,
                0.0,
                rows,
                dim,
            );
            dx_out
        } else {
            let dx_uf = backend::linear_backward(
                &duf,
                &tp.x_in,
                &self.w_f.w,
                &mut self.w_f.g,
                rows,
                dim,
                dim,
            );
            let dx_ub = backend::linear_backward(
                &dub,
                &tp.x_in,
                &self.w_b.w,
                &mut self.w_b.g,
                rows,
                dim,
                dim,
            );
            let dx_af = backend::linear_backward(
                &daf_raw,
                &tp.x_in,
                &self.w_gate_f.w,
                &mut self.w_gate_f.g,
                rows,
                dim,
                dim,
            );
            let dx_ab = backend::linear_backward(
                &dab_raw,
                &tp.x_in,
                &self.w_gate_b.w,
                &mut self.w_gate_b.g,
                rows,
                dim,
                dim,
            );

            let mut dxs = backend::axpy(&dx_uf, &dx_ub, 1.0);
            dxs = backend::axpy(&dxs, &dx_af, 1.0);
            backend::axpy(&dxs, &dx_ab, 1.0)
        };
        (dx, df_init, db_init)
    }
}
