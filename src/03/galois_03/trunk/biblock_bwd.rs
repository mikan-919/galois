//! Mode B (`Bi-UICE Turbo v0.4`): Bidirectional outer block and full revision sweep backward passes.

use super::*;

impl Galois03WordTrunk {
    pub(super) fn backward_bi_outer_block(
        blk: &mut SpinSwaBlock,
        dx_out: &Buf,
        blk_valid_len: Option<&G02RawDev>,
        tp: &BiOuterLayerTape,
    ) -> Buf {
        let rows = tp.sdpa_tape.n_blks * tp.sdpa_tape.w_blk;
        let dh2 = if tp.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(
                dx_out,
                &tp.h2,
                &tp.u_pre,
                &blk.w_up.w,
                &blk.w_down.w,
                &mut blk.w_up.g,
                &mut blk.w_down.g,
                rows,
                blk.dim,
                blk.ffn_dim,
            )
        } else {
            let du_act = backend::linear_backward(
                dx_out,
                &tp.u_act,
                &blk.w_down.w,
                &mut blk.w_down.g,
                rows,
                blk.ffn_dim,
                blk.dim,
            );
            let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
            backend::linear_backward(
                &du_pre,
                &tp.h2,
                &blk.w_up.w,
                &mut blk.w_up.g,
                rows,
                blk.dim,
                blk.ffn_dim,
            )
        };
        let dx_ffn = backend::rmsnorm_backward(
            &tp.x_mid,
            &blk.norm2.w,
            &dh2,
            &mut blk.norm2.g,
            rows,
            blk.dim,
            1e-6,
        );
        let dx_mid = backend::axpy(dx_out, &dx_ffn, 1.0);
        let dh1 = backward_block_bi_spin_sdpa(
            &dx_mid,
            &mut blk.w_qkv,
            &mut blk.w_omega,
            &mut blk.w_o,
            blk_valid_len,
            &tp.sdpa_tape,
            blk.dim,
            blk.n_heads,
            blk.head_dim,
            blk.omega_dim,
            blk.rope_base,
        );
        let dx_attn = backend::rmsnorm_backward(
            &tp.x_in,
            &blk.norm1.w,
            &dh1,
            &mut blk.norm1.g,
            rows,
            blk.dim,
            1e-6,
        );
        backend::axpy(&dx_mid, &dx_attn, 1.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_biblock_sweep(
        &mut self,
        dz_damped_ext: Option<&Buf>,
        de_hat_khyp: &Buf,
        dmode_logits: &Buf,
        dconf_logits: &Buf,
        past_bank_snaps: &[Buf],
        f_init_opt: Option<&Buf>,
        b_init_opt: Option<&Buf>,
        blk_valid_len: Option<&G02RawDev>,
        sweep_idx: usize,
        tp: &Galois03BiSweepTape,
    ) -> Buf {
        let rows = tp.n_blks * tp.w_blk;
        let d3 = self.d3;
        let s_idx = sweep_idx.min(MAX_LOOPS - 1);

        g02_ffi::reduce_rows_to_slice(dconf_logits, &mut self.b_conf_head.g, 0, rows, 1);
        let dh_conf = backend::linear_backward(
            dconf_logits,
            &tp.h_ref,
            &self.w_conf_head.w,
            &mut self.w_conf_head.g,
            rows,
            d3,
            1,
        );

        let (mut dz_damped, dh_op) =
            self.op_head
                .backward_operators(de_hat_khyp, dmode_logits, &tp.op_tape);
        if let Some(dz_ext) = dz_damped_ext {
            dz_damped = backend::axpy(&dz_damped, dz_ext, 1.0);
        }

        let (dz_from_spin, dstep_op_raw, _dc_in) = bi_ffi::damped_spin4_bwd(
            &tp.z_in,
            &tp.c_in,
            &tp.step_op_raw,
            &self.eta_step.w,
            &dz_damped,
            &mut self.eta_step.g,
            false,
            rows,
            self.n_blocks_q,
        );
        let dh_step = backend::linear_backward(
            &dstep_op_raw,
            &tp.h_ref,
            &self.w_step_op.w,
            &mut self.w_step_op.g,
            rows,
            d3,
            10 * self.n_blocks_q,
        );

        let mut dh_ref = backend::axpy(&dh_conf, &dh_op, 1.0);
        dh_ref = backend::axpy(&dh_ref, &dh_step, 1.0);

        let mut dx_cur = backend::rmsnorm_backward(
            &tp.h_coda_out,
            &self.norm_out.w,
            &dh_ref,
            &mut self.norm_out.g,
            rows,
            d3,
            1e-6,
        );
        for (blk, c_tp) in self.coda.iter_mut().rev().zip(tp.coda_tapes.iter().rev()) {
            dx_cur = Self::backward_bi_outer_block(blk, &dx_cur, blk_valid_len, c_tp);
        }

        for ell in (0..self.core_blocks.len()).rev() {
            let ctp = &tp.core_tapes[ell];
            let blk = &mut self.core_blocks[ell];
            let bisw = &mut self.bi_sweeps[ell];

            let dh2 = if ctp.fast_core_bf16 {
                backend::ffn_relu2_bwd_bf16(
                    &dx_cur,
                    &ctp.h2,
                    &ctp.u_pre,
                    &blk.w_up.w,
                    &blk.w_down.w,
                    &mut blk.w_up.g,
                    &mut blk.w_down.g,
                    rows,
                    d3,
                    blk.ffn_dim,
                )
            } else {
                let du_act = backend::linear_backward(
                    &dx_cur,
                    &ctp.u_act,
                    &blk.w_down.w,
                    &mut blk.w_down.g,
                    rows,
                    blk.ffn_dim,
                    d3,
                );
                let du_pre = backend::relu2_backward(&ctp.u_pre, &du_act);
                backend::linear_backward(
                    &du_pre,
                    &ctp.h2,
                    &blk.w_up.w,
                    &mut blk.w_up.g,
                    rows,
                    d3,
                    blk.ffn_dim,
                )
            };
            let dx_ffn = backend::rmsnorm_backward(
                &ctp.x_mid,
                &blk.norm2.w,
                &dh2,
                &mut blk.norm2.g,
                rows,
                d3,
                1e-6,
            );
            let dx_mid = backend::axpy(&dx_cur, &dx_ffn, 1.0);

            let dy_mem = backend::linear_backward(
                &dx_mid,
                &ctp.y_mem,
                &blk.w_o_mem.w,
                &mut blk.w_o_mem.g,
                rows,
                blk.d_mem,
                d3,
            );
            let (dq_mem, drouter_cap) = bi_ffi::past_bank_ro_query_bwd(
                &ctp.q_mem,
                &ctp.probs4,
                &past_bank_snaps[ell],
                &dy_mem,
                blk_valid_len,
                tp.n_blks,
                tp.w_blk,
                blk.h_mem,
            );
            let drouter_raw = g02_ffi::tanh_cap_bwd(&ctp.router_raw, &drouter_cap, 2.5);
            let dh_routed = if ctp.fast_core_bf16 {
                let mut dhr = Buf::uninit(rows * d3);
                backend::multi_linear_bwd_bf16(
                    &ctp.h_routed,
                    &mut [
                        (&blk.w_q_mem.w, &mut blk.w_q_mem.g, blk.d_mem),
                        (&blk.w_router.w, &mut blk.w_router.g, 4),
                    ],
                    &[(&dq_mem, blk.d_mem), (&drouter_raw, 4)],
                    &mut dhr,
                    0.0,
                    rows,
                    d3,
                );
                dhr
            } else {
                let dhr_q = backend::linear_backward(
                    &dq_mem,
                    &ctp.h_routed,
                    &blk.w_q_mem.w,
                    &mut blk.w_q_mem.g,
                    rows,
                    d3,
                    blk.d_mem,
                );
                let dhr_r = backend::linear_backward(
                    &drouter_raw,
                    &ctp.h_routed,
                    &blk.w_router.w,
                    &mut blk.w_router.g,
                    rows,
                    d3,
                    4,
                );
                backend::axpy(&dhr_q, &dhr_r, 1.0)
            };
            g02_ffi::reduce_rows_to_slice(&dh_routed, &mut self.loop_emb.g, s_idx, rows, d3);

            let (dh1_scan, _dfi, _dbi) = bisw.backward(
                &dx_mid,
                f_init_opt,
                b_init_opt,
                blk_valid_len,
                &ctp.bisweep_tape,
            );
            let dh1_sdpa = backward_block_bi_spin_sdpa(
                &dx_mid,
                &mut blk.w_qkv,
                &mut blk.w_omega,
                &mut blk.w_o_swa,
                blk_valid_len,
                &ctp.sdpa_tape,
                d3,
                blk.n_heads,
                blk.head_dim,
                blk.omega_dim,
                blk.rope_base,
            );

            let mut dh1_tot = backend::axpy(&dh_routed, &dh1_scan, 1.0);
            dh1_tot = backend::axpy(&dh1_tot, &dh1_sdpa, 1.0);
            let dx_in_h1 = backend::rmsnorm_backward(
                &ctp.x_in,
                &blk.norm1.w,
                &dh1_tot,
                &mut blk.norm1.g,
                rows,
                d3,
                1e-6,
            );
            dx_cur = backend::axpy(&dx_mid, &dx_in_h1, 1.0);
        }

        for (blk, p_tp) in self
            .prelude
            .iter_mut()
            .rev()
            .zip(tp.prelude_tapes.iter().rev())
        {
            dx_cur = Self::backward_bi_outer_block(blk, &dx_cur, blk_valid_len, p_tp);
        }

        self.td_cond.backward(&dx_cur, &tp.td_tape, rows);
        let _dc_in = backend::linear_backward(
            &dx_cur,
            &tp.c_in,
            &self.w_conf_emb.w,
            &mut self.w_conf_emb.g,
            rows,
            1,
            d3,
        );
        if let Some(ref z_sc) = tp.z_sc_opt {
            let _dz_sc = backend::linear_backward(
                &dx_cur,
                z_sc,
                &self.w_self_cond.w,
                &mut self.w_self_cond.g,
                rows,
                d3,
                d3,
            );
        }

        backend::axpy(&dz_from_spin, &dx_cur, 1.0)
    }
}
