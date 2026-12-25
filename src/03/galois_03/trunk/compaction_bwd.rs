//! Axis 4 (`ARL`) physical active-row compacted and ragged `LoopedCoreBlock` backward.

use super::*;

impl Galois03WordTrunk {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn core_block_bwd_compacted(
        blk: &mut LoopedCoreBlock,
        dx_out: &Buf,
        dbank_ext: Option<&Buf>,
        prev_step_bank: Option<&Buf>,
        act_idx_dev: Option<&G02RawDev>,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        dbeta_write_all: &mut Buf,
        dloop_emb_all: &mut Buf,
        dlambda_loop_all: &mut Buf,
        tp: &CompactCoreStepTape,
        slice_loop_idx: usize,
        batch: usize,
        seq_len: usize,
        force_fp32: bool,
    ) -> (Buf, Option<Buf>) {
        Self::core_block_bwd_compacted_ragged(
            blk,
            dx_out,
            dbank_ext,
            prev_step_bank,
            act_idx_dev,
            None,
            beta_write_all,
            lambda_loop_all,
            dbeta_write_all,
            dloop_emb_all,
            dlambda_loop_all,
            tp,
            slice_loop_idx,
            batch,
            seq_len,
            force_fp32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn core_block_bwd_compacted_ragged(
        blk: &mut LoopedCoreBlock,
        dx_out: &Buf,
        dbank_ext: Option<&Buf>,
        prev_step_bank: Option<&Buf>,
        act_idx_dev: Option<&G02RawDev>,
        ragged_offs: Option<(&G02RawDev, usize)>,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        dbeta_write_all: &mut Buf,
        dloop_emb_all: &mut Buf,
        dlambda_loop_all: &mut Buf,
        tp: &CompactCoreStepTape,
        slice_loop_idx: usize,
        batch: usize,
        seq_len: usize,
        force_fp32: bool,
    ) -> (Buf, Option<Buf>) {
        let rows = batch * seq_len;

        let dx_mid = if tp.compacted {
            let mut dxm = clone_buf(dx_out);
            if tp.n_ffn_rows > 0 {
                let d_idx = act_idx_dev.expect("act_idx_dev for compacted FFN bwd");
                let dx_act = arl_ffi::gather_rows(dx_out, d_idx, tp.n_ffn_rows, blk.dim);
                let dh2_act = if tp.ffn_bf16 {
                    backend::ffn_relu2_bwd_bf16(
                        &dx_act,
                        &tp.h2_ffn_in,
                        &tp.u_pre,
                        &blk.w_up.w,
                        &blk.w_down.w,
                        &mut blk.w_up.g,
                        &mut blk.w_down.g,
                        tp.n_ffn_rows,
                        blk.dim,
                        blk.ffn_dim,
                    )
                } else {
                    let du_act = backend::linear_backward(
                        &dx_act,
                        &tp.u_act,
                        &blk.w_down.w,
                        &mut blk.w_down.g,
                        tp.n_ffn_rows,
                        blk.ffn_dim,
                        blk.dim,
                    );
                    let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
                    backend::linear_backward(
                        &du_pre,
                        &tp.h2_ffn_in,
                        &blk.w_up.w,
                        &mut blk.w_up.g,
                        tp.n_ffn_rows,
                        blk.dim,
                        blk.ffn_dim,
                    )
                };
                let dx_ffn_act = backend::rmsnorm_backward(
                    &tp.x_mid_ffn_in,
                    &blk.norm2.w,
                    &dh2_act,
                    &mut blk.norm2.g,
                    tp.n_ffn_rows,
                    blk.dim,
                    1e-6,
                );
                arl_ffi::scatter_add_rows(&dx_ffn_act, d_idx, &mut dxm, tp.n_ffn_rows, blk.dim);
            }
            dxm
        } else {
            let dh2 = if tp.ffn_bf16 {
                backend::ffn_relu2_bwd_bf16(
                    dx_out,
                    &tp.h2_ffn_in,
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
                    &tp.h2_ffn_in,
                    &blk.w_up.w,
                    &mut blk.w_up.g,
                    rows,
                    blk.dim,
                    blk.ffn_dim,
                )
            };
            let dx_ffn = backend::rmsnorm_backward(
                &tp.x_mid_ffn_in,
                &blk.norm2.w,
                &dh2,
                &mut blk.norm2.g,
                rows,
                blk.dim,
                1e-6,
            );
            backend::axpy(dx_out, &dx_ffn, 1.0)
        };

        let fast_bwd = !force_fp32 && backend::is_fast_gemm() && rows > 0 && (blk.dim % 8 == 0);
        let dy_mem = backend::linear_backward(
            &dx_mid,
            &tp.y_mem,
            &blk.w_o_mem.w,
            &mut blk.w_o_mem.g,
            rows,
            blk.d_mem,
            blk.dim,
        );
        let (dq_mem, dk_mem, dv_mem, drouter_logits, dwrite_raw, dprev_step_bank) =
            g02_ffi::looped_moe4_rw_bwd_ragged(
                &tp.q_mem,
                &tp.k_mem,
                &tp.v_mem,
                &blk.theta_qaks.w,
                &tp.probs4,
                &tp.write_raw,
                beta_write_all,
                prev_step_bank,
                None,
                &tp.bank_out,
                &dy_mem,
                dbank_ext,
                lambda_loop_all,
                slice_loop_idx,
                ragged_offs,
                &mut blk.theta_qaks.g,
                dbeta_write_all,
                dlambda_loop_all,
                batch,
                seq_len,
                blk.h_mem,
            );
        let drouter_raw = g02_ffi::tanh_cap_bwd(&tp.router_raw, &drouter_logits, 2.5);

        let do_pull = backend::linear_backward(
            &dx_mid,
            &tp.o_pull,
            &blk.w_o_swa.w,
            &mut blk.w_o_swa.g,
            rows,
            blk.dim,
            blk.dim,
        );
        let do_sdpa = backend::spin_o_pullback_bwd_pre(
            &do_pull,
            &tp.spin_tape,
            batch,
            seq_len,
            blk.n_heads,
            blk.head_dim,
        );
        let (dq_spin, dk_spin, dv_spin) = backend::online_sdpa_backward_batched(
            &tp.q_spin,
            &tp.k_spin,
            &tp.v_spin,
            &tp.o_sdpa,
            &do_sdpa,
            &tp.lse,
            batch,
            seq_len,
            blk.n_heads,
            blk.head_dim,
            Some(blk.window),
        );
        let (dq_raw, dk_raw, dv_raw, domega) = backend::spin_qkv_bwd_mode(
            &tp.q_raw,
            &tp.k_raw,
            &tp.v_raw,
            Some(&tp.o_sdpa),
            Some(&do_pull),
            &tp.omega_raw,
            None,
            &tp.spin_tape,
            &dq_spin,
            &dk_spin,
            &dv_spin,
            batch,
            seq_len,
            blk.n_heads,
            blk.n_heads,
            blk.head_dim,
            blk.rope_base,
            1,
            0.25,
            3,
        );

        let dh1 = if fast_bwd {
            let mut dh_routed = Buf::uninit(rows * blk.dim);
            backend::multi_linear_bwd_bf16(
                &tp.h_routed_in,
                &mut [
                    (&blk.w_q_mem.w, &mut blk.w_q_mem.g, blk.d_mem),
                    (&blk.w_router.w, &mut blk.w_router.g, 4),
                    (&blk.w_write_gate.w, &mut blk.w_write_gate.g, blk.h_mem),
                ],
                &[
                    (&dq_mem, blk.d_mem),
                    (&drouter_raw, 4),
                    (&dwrite_raw, blk.h_mem),
                ],
                &mut dh_routed,
                0.0,
                rows,
                blk.dim,
            );
            g02_ffi::reduce_rows_to_slice(&dh_routed, dloop_emb_all, slice_loop_idx, rows, blk.dim);
            backend::multi_linear_bwd_bf16(
                &tp.h1,
                &mut [
                    (&blk.w_qkv.w, &mut blk.w_qkv.g, 3 * blk.dim),
                    (&blk.w_omega.w, &mut blk.w_omega.g, blk.omega_dim),
                    (&blk.w_k_mem.w, &mut blk.w_k_mem.g, blk.d_mem),
                    (&blk.w_v_mem.w, &mut blk.w_v_mem.g, blk.d_mem),
                ],
                &[
                    (&dq_raw, blk.dim),
                    (&dk_raw, blk.dim),
                    (&dv_raw, blk.dim),
                    (&domega, blk.omega_dim),
                    (&dk_mem, blk.d_mem),
                    (&dv_mem, blk.d_mem),
                ],
                &mut dh_routed,
                1.0,
                rows,
                blk.dim,
            );
            dh_routed
        } else {
            let dhr_q = backend::linear_backward(
                &dq_mem,
                &tp.h_routed_in,
                &blk.w_q_mem.w,
                &mut blk.w_q_mem.g,
                rows,
                blk.dim,
                blk.d_mem,
            );
            let dhr_r = backend::linear_backward(
                &drouter_raw,
                &tp.h_routed_in,
                &blk.w_router.w,
                &mut blk.w_router.g,
                rows,
                blk.dim,
                4,
            );
            let dhr_w = backend::linear_backward(
                &dwrite_raw,
                &tp.h_routed_in,
                &blk.w_write_gate.w,
                &mut blk.w_write_gate.g,
                rows,
                blk.dim,
                blk.h_mem,
            );
            let mut dh_routed = backend::axpy(&dhr_q, &dhr_r, 1.0);
            dh_routed = backend::axpy(&dh_routed, &dhr_w, 1.0);
            g02_ffi::reduce_rows_to_slice(&dh_routed, dloop_emb_all, slice_loop_idx, rows, blk.dim);

            let dh1_k = backend::linear_backward(
                &dk_mem,
                &tp.h1,
                &blk.w_k_mem.w,
                &mut blk.w_k_mem.g,
                rows,
                blk.dim,
                blk.d_mem,
            );
            let dh1_v = backend::linear_backward(
                &dv_mem,
                &tp.h1,
                &blk.w_v_mem.w,
                &mut blk.w_v_mem.g,
                rows,
                blk.dim,
                blk.d_mem,
            );
            let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, blk.dim);
            let dh1_qkv = backend::linear_backward(
                &dqkv,
                &tp.h1,
                &blk.w_qkv.w,
                &mut blk.w_qkv.g,
                rows,
                blk.dim,
                3 * blk.dim,
            );
            let dh1_om = backend::linear_backward(
                &domega,
                &tp.h1,
                &blk.w_omega.w,
                &mut blk.w_omega.g,
                rows,
                blk.dim,
                blk.omega_dim,
            );
            let mut dh1_acc = backend::axpy(&dh_routed, &dh1_k, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_v, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_qkv, 1.0);
            backend::axpy(&dh1_acc, &dh1_om, 1.0)
        };

        let dx_attn = backend::rmsnorm_backward(
            &tp.x_in,
            &blk.norm1.w,
            &dh1,
            &mut blk.norm1.g,
            rows,
            blk.dim,
            1e-6,
        );
        (backend::axpy(&dx_mid, &dx_attn, 1.0), dprev_step_bank)
    }
}
