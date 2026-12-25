//! Axis 4 (`ARL`) physical active-row compacted `LoopedCoreBlock` forward and Write-on-Ready bridge forward/backward.

use super::*;

impl Galois03WordTrunk {
    pub(super) fn bridge_fwd(
        &self,
        dz_step: &Buf,
        z_new: &Buf,
        act_opt: Option<(&G02RawDev, usize)>,
        n_pad: usize,
        keep_tape: bool,
    ) -> (Buf, Option<BridgeStepTape>) {
        let d3 = self.d3;
        let rb = self.r_bridge;
        match act_opt {
            Some((d_idx, n_act)) => {
                let mut p_out = clone_buf(dz_step);
                if n_act == 0 {
                    let tp = if keep_tape {
                        Some(BridgeStepTape {
                            z_in_act: Buf::uninit(1),
                            h_pre: Buf::uninit(1),
                            h_act: Buf::uninit(1),
                            n_rows: 0,
                            compacted: true,
                        })
                    } else {
                        None
                    };
                    return (p_out, tp);
                }
                let z_act = arl_ffi::gather_rows(z_new, d_idx, n_act, d3);
                let h_pre = backend::linear(&z_act, &self.w_bridge_down.w, n_act, d3, rb);
                let h_act = arl_ffi::silu_fwd(&h_pre);
                let delta_act = backend::linear(&h_act, &self.w_bridge_up.w, n_act, rb, d3);
                arl_ffi::scatter_add_rows(&delta_act, d_idx, &mut p_out, n_act, d3);
                let tp = if keep_tape {
                    Some(BridgeStepTape {
                        z_in_act: z_act,
                        h_pre,
                        h_act,
                        n_rows: n_act,
                        compacted: true,
                    })
                } else {
                    None
                };
                (p_out, tp)
            }
            None => {
                let h_pre = backend::linear(z_new, &self.w_bridge_down.w, n_pad, d3, rb);
                let h_act = arl_ffi::silu_fwd(&h_pre);
                let delta = backend::linear(&h_act, &self.w_bridge_up.w, n_pad, rb, d3);
                let p_out = backend::axpy(dz_step, &delta, 1.0);
                let tp = if keep_tape {
                    Some(BridgeStepTape {
                        z_in_act: clone_buf(z_new),
                        h_pre,
                        h_act,
                        n_rows: n_pad,
                        compacted: false,
                    })
                } else {
                    None
                };
                (p_out, tp)
            }
        }
    }

    pub(super) fn bridge_bwd(
        &mut self,
        dp: &Buf,
        act_idx_dev: Option<&G02RawDev>,
        tp: &BridgeStepTape,
        n_pad: usize,
    ) -> Buf {
        let d3 = self.d3;
        let rb = self.r_bridge;
        if tp.compacted {
            let mut dz_adapter = Buf::zeros((n_pad * d3).max(1));
            if tp.n_rows == 0 {
                return dz_adapter;
            }
            let d_idx = act_idx_dev.expect("act_idx_dev present for compacted bridge");
            let dp_act = arl_ffi::gather_rows(dp, d_idx, tp.n_rows, d3);
            let dh_act = backend::linear_backward(
                &dp_act,
                &tp.h_act,
                &self.w_bridge_up.w,
                &mut self.w_bridge_up.g,
                tp.n_rows,
                rb,
                d3,
            );
            let dh_pre = arl_ffi::silu_bwd(&tp.h_pre, &dh_act);
            let dz_act = backend::linear_backward(
                &dh_pre,
                &tp.z_in_act,
                &self.w_bridge_down.w,
                &mut self.w_bridge_down.g,
                tp.n_rows,
                d3,
                rb,
            );
            arl_ffi::scatter_add_rows(&dz_act, d_idx, &mut dz_adapter, tp.n_rows, d3);
            dz_adapter
        } else {
            let dh_act = backend::linear_backward(
                dp,
                &tp.h_act,
                &self.w_bridge_up.w,
                &mut self.w_bridge_up.g,
                tp.n_rows,
                rb,
                d3,
            );
            let dh_pre = arl_ffi::silu_bwd(&tp.h_pre, &dh_act);
            backend::linear_backward(
                &dh_pre,
                &tp.z_in_act,
                &self.w_bridge_down.w,
                &mut self.w_bridge_down.g,
                tp.n_rows,
                d3,
                rb,
            )
        }
    }

    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn core_block_fwd_compacted(
        blk: &LoopedCoreBlock,
        x_in: &Buf,
        loop_emb_all: &Buf,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        router_bal_bias: &Buf,
        prev_step_bank: Option<&Buf>,
        act_opt: Option<(&G02RawDev, usize)>,
        batch: usize,
        seq_len: usize,
        loop_idx: usize,
        block_idx: usize,
        keep_tape: bool,
        need_eval_bank: bool,
        force_fp32: bool,
    ) -> (Buf, Option<Buf>, Buf, Option<CompactCoreStepTape>) {
        Self::core_block_fwd_compacted_ex(
            blk,
            x_in,
            loop_emb_all,
            beta_write_all,
            lambda_loop_all,
            router_bal_bias,
            prev_step_bank,
            act_opt,
            None,
            None,
            batch,
            seq_len,
            loop_idx,
            block_idx,
            keep_tape,
            need_eval_bank,
            force_fp32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn core_block_fwd_compacted_ex(
        blk: &LoopedCoreBlock,
        x_in: &Buf,
        loop_emb_all: &Buf,
        beta_write_all: &Buf,
        lambda_loop_all: &Buf,
        router_bal_bias: &Buf,
        prev_step_bank: Option<&Buf>,
        act_opt: Option<(&G02RawDev, usize)>,
        ragged_offs: Option<(&G02RawDev, usize)>,
        precomputed_bank: Option<Buf>,
        batch: usize,
        seq_len: usize,
        loop_idx: usize,
        block_idx: usize,
        keep_tape: bool,
        need_eval_bank: bool,
        force_fp32: bool,
    ) -> (Buf, Option<Buf>, Buf, Option<CompactCoreStepTape>) {
        let rows = batch * seq_len;
        let fast_proj = !force_fp32 && backend::is_fast_gemm() && rows > 0 && (blk.dim % 8 == 0);
        let bal_slice_idx = if router_bal_bias.len() >= (block_idx + 1) * 4 {
            block_idx
        } else {
            0
        };
        let h1 = backend::rmsnorm(x_in, &blk.norm1.w, rows, blk.dim, 1e-6);
        let h_routed_in = g02_ffi::add_row_slice(&h1, loop_emb_all, loop_idx, rows, blk.dim);

        let (q_raw, k_raw, v_raw, omega_raw, k_mem, v_mem, q_mem, router_raw, write_raw) =
            if fast_proj {
                let mut qr = Buf::uninit(rows * blk.dim);
                let mut kr = Buf::uninit(rows * blk.dim);
                let mut vr = Buf::uninit(rows * blk.dim);
                let mut om = Buf::uninit(rows * blk.omega_dim);
                let mut km = Buf::uninit(rows * blk.d_mem);
                let mut vm = Buf::uninit(rows * blk.d_mem);
                backend::multi_linear_fwd_bf16(
                    &h1,
                    &[
                        (&blk.w_qkv.w, 3 * blk.dim),
                        (&blk.w_omega.w, blk.omega_dim),
                        (&blk.w_k_mem.w, blk.d_mem),
                        (&blk.w_v_mem.w, blk.d_mem),
                    ],
                    &mut [
                        (&mut qr, blk.dim),
                        (&mut kr, blk.dim),
                        (&mut vr, blk.dim),
                        (&mut om, blk.omega_dim),
                        (&mut km, blk.d_mem),
                        (&mut vm, blk.d_mem),
                    ],
                    rows,
                    blk.dim,
                );
                let mut qm = Buf::uninit(rows * blk.d_mem);
                let mut rr = Buf::uninit(rows * 4);
                let mut wr = Buf::uninit(rows * blk.h_mem);
                backend::multi_linear_fwd_bf16(
                    &h_routed_in,
                    &[
                        (&blk.w_q_mem.w, blk.d_mem),
                        (&blk.w_router.w, 4),
                        (&blk.w_write_gate.w, blk.h_mem),
                    ],
                    &mut [(&mut qm, blk.d_mem), (&mut rr, 4), (&mut wr, blk.h_mem)],
                    rows,
                    blk.dim,
                );
                (qr, kr, vr, om, km, vm, qm, rr, wr)
            } else {
                let qkv = backend::linear(&h1, &blk.w_qkv.w, rows, blk.dim, 3 * blk.dim);
                let (qr, kr, vr) = backend::qkv_split(&qkv, rows, blk.dim);
                let om = backend::linear(&h1, &blk.w_omega.w, rows, blk.dim, blk.omega_dim);
                let km = backend::linear(&h1, &blk.w_k_mem.w, rows, blk.dim, blk.d_mem);
                let vm = backend::linear(&h1, &blk.w_v_mem.w, rows, blk.dim, blk.d_mem);
                let qm = backend::linear(&h_routed_in, &blk.w_q_mem.w, rows, blk.dim, blk.d_mem);
                let rr = backend::linear(&h_routed_in, &blk.w_router.w, rows, blk.dim, 4);
                let wr =
                    backend::linear(&h_routed_in, &blk.w_write_gate.w, rows, blk.dim, blk.h_mem);
                (qr, kr, vr, om, km, vm, qm, rr, wr)
            };

        let (q_spin, k_spin, v_spin, spin_tape) = backend::spin_qkv_fwd_mode(
            &q_raw,
            &k_raw,
            &v_raw,
            &omega_raw,
            None,
            None,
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
        let (o_sdpa, lse) = backend::online_sdpa_fwd_lse_batched(
            &q_spin,
            &k_spin,
            &v_spin,
            batch,
            seq_len,
            blk.n_heads,
            blk.head_dim,
            Some(blk.window),
        );
        let o_pull = backend::spin_o_pullback_fwd(
            &o_sdpa,
            &spin_tape,
            batch,
            seq_len,
            blk.n_heads,
            blk.head_dim,
        );
        let swa_proj = backend::linear(&o_pull, &blk.w_o_swa.w, rows, blk.dim, blk.dim);

        let router_cap = g02_ffi::tanh_cap_fwd(&router_raw, 2.5);
        let router_logits =
            g02_ffi::add_row_slice(&router_cap, router_bal_bias, bal_slice_idx, rows, 4);

        let want_bank = precomputed_bank.is_none() && (keep_tape || need_eval_bank);
        let (y_mem, probs4, bank_opt) = g02_ffi::looped_moe4_rw_fwd_ragged(
            &q_mem,
            &k_mem,
            &v_mem,
            &blk.theta_qaks.w,
            &router_logits,
            &write_raw,
            beta_write_all,
            prev_step_bank,
            None,
            lambda_loop_all,
            loop_idx,
            ragged_offs,
            None,
            batch,
            seq_len,
            blk.h_mem,
            want_bank,
        );
        let mem_proj = backend::linear(&y_mem, &blk.w_o_mem.w, rows, blk.d_mem, blk.dim);
        let x_after_swa = backend::axpy(x_in, &swa_proj, 1.0);
        let x_mid = backend::axpy(&x_after_swa, &mem_proj, 1.0);

        let (x_out, x_mid_ffn_in, h2_ffn_in, u_pre, u_act, ffn_bf16, n_ffn_rows, compacted) =
            match act_opt {
                Some((d_idx, n_act)) => {
                    let mut xo = clone_buf(&x_mid);
                    if n_act == 0 {
                        (
                            xo,
                            Buf::uninit(1),
                            Buf::uninit(1),
                            Buf::uninit(1),
                            Buf::uninit(1),
                            false,
                            0,
                            true,
                        )
                    } else {
                        let xm_act = arl_ffi::gather_rows(&x_mid, d_idx, n_act, blk.dim);
                        let h2_act = backend::rmsnorm(&xm_act, &blk.norm2.w, n_act, blk.dim, 1e-6);
                        let use_bf16 =
                            fast_proj && (blk.ffn_dim % 8 == 0) && ((n_act * blk.ffn_dim) % 2 == 0);
                        if use_bf16 {
                            let mut ffn_delta = Buf::zeros(n_act * blk.dim);
                            let u_bf = backend::ffn_relu2_fwd_bf16(
                                &h2_act,
                                &blk.w_up.w,
                                &blk.w_down.w,
                                &mut ffn_delta,
                                n_act,
                                blk.dim,
                                blk.ffn_dim,
                            );
                            arl_ffi::scatter_add_rows(&ffn_delta, d_idx, &mut xo, n_act, blk.dim);
                            (xo, xm_act, h2_act, u_bf, Buf::uninit(1), true, n_act, true)
                        } else {
                            let up =
                                backend::linear(&h2_act, &blk.w_up.w, n_act, blk.dim, blk.ffn_dim);
                            let ua = backend::relu2(&up);
                            let ffn_delta =
                                backend::linear(&ua, &blk.w_down.w, n_act, blk.ffn_dim, blk.dim);
                            arl_ffi::scatter_add_rows(&ffn_delta, d_idx, &mut xo, n_act, blk.dim);
                            (xo, xm_act, h2_act, up, ua, false, n_act, true)
                        }
                    }
                }
                None => {
                    let h2 = backend::rmsnorm(&x_mid, &blk.norm2.w, rows, blk.dim, 1e-6);
                    let use_bf16 =
                        fast_proj && (blk.ffn_dim % 8 == 0) && ((rows * blk.ffn_dim) % 2 == 0);
                    if use_bf16 {
                        let mut xo = clone_buf(&x_mid);
                        let u_bf = backend::ffn_relu2_fwd_bf16(
                            &h2,
                            &blk.w_up.w,
                            &blk.w_down.w,
                            &mut xo,
                            rows,
                            blk.dim,
                            blk.ffn_dim,
                        );
                        (xo, x_mid, h2, u_bf, Buf::uninit(1), true, rows, false)
                    } else {
                        let up = backend::linear(&h2, &blk.w_up.w, rows, blk.dim, blk.ffn_dim);
                        let ua = backend::relu2(&up);
                        let ffn_out =
                            backend::linear(&ua, &blk.w_down.w, rows, blk.ffn_dim, blk.dim);
                        let xo = backend::axpy(&x_mid, &ffn_out, 1.0);
                        (xo, x_mid, h2, up, ua, false, rows, false)
                    }
                }
            };

        if keep_tape {
            let b_owned = match precomputed_bank {
                Some(pb) => pb,
                None => bank_opt.expect("bank_out returned"),
            };
            let tp = CompactCoreStepTape {
                loop_idx,
                block_idx,
                x_in: clone_buf(x_in),
                h1,
                h_routed_in,
                q_raw,
                k_raw,
                v_raw,
                omega_raw,
                spin_tape,
                q_spin,
                k_spin,
                v_spin,
                o_sdpa,
                lse,
                o_pull,
                q_mem,
                k_mem,
                v_mem,
                router_raw,
                write_raw,
                y_mem,
                probs4: clone_buf(&probs4),
                bank_out: b_owned,
                x_mid_ffn_in,
                h2_ffn_in,
                u_pre,
                u_act,
                ffn_bf16,
                n_ffn_rows,
                compacted,
            };
            (x_out, None, probs4, Some(tp))
        } else {
            (x_out, bank_opt, probs4, None)
        }
    }
}
