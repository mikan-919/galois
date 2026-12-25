//! Mode A (`GOPA + ZBT`): Multi-mode `Spin(4)` GaugeOperatorHead readout forward and backward.

use super::*;

impl Galois03WordTrunk {
    /// Projects any committed padded bus state `y_pad` through `Coda -> GOPA Spin(4) OperatorHead -> ZBT -> ByteWing slots`.
    #[allow(clippy::too_many_arguments)]
    pub fn project_gopa_readout(
        &self,
        y_pad: &Buf,
        e_true: &Buf,
        z_prev: &Buf,
        w_max: usize,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        tau_op: f32,
        hard_1hot_mode: bool,
        lambda_op: f32,
        lambda_bal: f32,
        lambda_sig: f32,
        sigreg_dirs: &Buf,
        sigreg_du: usize,
        zbt_opt: Option<&Galois03ZbtContinuum>,
        need_surprise: bool,
        keep_tape: bool,
        collect_telemetry: bool,
        arl_telem: &ArlTelemetry,
    ) -> (CausalGopaForwardOut, Option<Galois03GopaReadoutTape>) {
        self.project_gopa_readout_scaled(
            y_pad,
            e_true,
            z_prev,
            w_max,
            tb,
            tdev,
            tau_op,
            hard_1hot_mode,
            lambda_op,
            lambda_bal,
            lambda_sig,
            1.0,
            sigreg_dirs,
            sigreg_du,
            zbt_opt,
            need_surprise,
            keep_tape,
            collect_telemetry || !keep_tape,
            collect_telemetry,
            arl_telem,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn project_gopa_readout_scaled(
        &self,
        y_pad: &Buf,
        e_true: &Buf,
        z_prev: &Buf,
        w_max: usize,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        tau_op: f32,
        hard_1hot_mode: bool,
        lambda_op: f32,
        lambda_bal: f32,
        lambda_sig: f32,
        grad_scale: f32,
        sigreg_dirs: &Buf,
        sigreg_du: usize,
        zbt_opt: Option<&Galois03ZbtContinuum>,
        need_surprise: bool,
        keep_tape: bool,
        read_loss_stats: bool,
        collect_telemetry: bool,
        arl_telem: &ArlTelemetry,
    ) -> (CausalGopaForwardOut, Option<Galois03GopaReadoutTape>) {
        let db = self.d_byte;
        let d3 = self.d3;
        let nw = tb.total_words;
        let nb = tb.total_bytes;

        let mut c_pad = clone_buf(y_pad);
        let mut coda_tapes = if keep_tape {
            Vec::with_capacity(self.coda.len())
        } else {
            Vec::new()
        };
        for blk in &self.coda {
            let (nh, tp) = blk.forward(&c_pad, tb.batch_size, w_max, keep_tape);
            c_pad = nh;
            if let Some(t) = tp {
                coda_tapes.push(t);
            }
        }

        let h_unpad = unpad_ragged_sequences(&c_pad, &tb.seq_word_offs, w_max, d3);
        let h_norm = backend::rmsnorm(&h_unpad, &self.norm_out.w, nw, d3, 1e-6);

        let (e_hat, mode_logits, op_tp_opt) = self
            .op_head
            .forward_operators(z_prev, &h_norm, nw, keep_tape);
        let pi_prior = bi_ffi::turbo_mode_softmax_gpu(&mode_logits, nw, self.op_head.k_hyp);

        let (z_pred_raw, st_tp_opt) = select_mode_st1hot_gpu_fwd(
            &self.op_head,
            &e_hat,
            &mode_logits,
            &pi_prior,
            nw,
            tau_op,
            hard_1hot_mode,
            keep_tape,
        );
        let z_pred = if let Some(zbt) = zbt_opt {
            zbt.apply_latent_delta_to_zpred(&z_pred_raw, &h_norm, nw)
        } else {
            z_pred_raw
        };

        let want_op_loss = keep_tape || (read_loss_stats && (lambda_op > 0.0 || lambda_bal > 0.0));
        let (l_op, l_bal, op_grads_opt) = if want_op_loss {
            let (lo, lb, _pi, _resp, grads) = gopa_ffi::mixture_loss_fwd_bwd_ex(
                &e_hat,
                e_true,
                &mode_logits,
                None,
                tau_op,
                lambda_bal,
                lambda_op * grad_scale,
                keep_tape,
                read_loss_stats,
                nw,
                self.op_head.k_hyp,
                d3,
            );
            (lo, lb, grads)
        } else {
            (0.0, 0.0, None)
        };

        let mut de_true_sig = if keep_tape {
            Some(Buf::zeros(nw * d3))
        } else {
            None
        };
        let mut dz_pred_sig = if keep_tape {
            Some(Buf::zeros(nw * d3))
        } else {
            None
        };
        let l_sigreg = if keep_tape || (read_loss_stats && lambda_sig > 0.0) {
            crate::v03::gopa::sigreg::compute_dual_sigreg_loss_ex(
                e_true,
                &z_pred,
                sigreg_dirs,
                None,
                lambda_sig * grad_scale,
                de_true_sig.as_mut(),
                dz_pred_sig.as_mut(),
                read_loss_stats,
                nw,
                d3,
                sigreg_du,
            )
        } else {
            0.0
        };

        let s_word_surprise = if need_surprise {
            let zp_v = z_pred.to_vec();
            let et_v = e_true.to_vec();
            let inv_b = 1.0f32 / (self.n_blocks_q.max(1) as f32);
            let mut sv = vec![0.0f32; nw];
            for w in 0..nw {
                let mut sq = 0.0f32;
                let base = w * d3;
                for d in 0..d3 {
                    let df = zp_v[base + d] - et_v[base + d];
                    sq += df * df;
                }
                sv[w] = sq * inv_b;
            }
            Buf::from_slice(&sv)
        } else {
            Buf::uninit(0)
        };

        let h_plan = g02_ffi::gated_lerp_fwd(&h_norm, &z_pred, &self.g_op_mix.w, 0);

        let (z_word_d2, z_byte_slots_packed) = if let Some(zbt) = zbt_opt {
            let zw = zbt.forward_effective_word_ctx(&h_plan, &self.w_to_byte_ctx.w, nw);
            let zs = backend::linear(
                &h_plan,
                &self.w_word_to_byte_slots.w,
                nw,
                d3,
                MAX_B_PER_WORD * db,
            );
            (zw, zs)
        } else if !self.force_fp32 && backend::is_fast_gemm() && nw > 0 && (d3 % 8 == 0) {
            let nw_cap = if nw >= 256 { (nw + 4095) & !4095 } else { nw };
            let mut zw = Buf::uninit(nw * db);
            let mut zs = Buf::uninit(nw_cap * MAX_B_PER_WORD * db);
            backend::multi_linear_fwd_bf16(
                &h_plan,
                &[
                    (&self.w_to_byte_ctx.w, db),
                    (&self.w_word_to_byte_slots.w, MAX_B_PER_WORD * db),
                ],
                &mut [(&mut zw, db), (&mut zs, MAX_B_PER_WORD * db)],
                nw,
                d3,
            );
            (zw, zs)
        } else {
            let zw = backend::linear(&h_plan, &self.w_to_byte_ctx.w, nw, d3, db);
            let zs = backend::linear(
                &h_plan,
                &self.w_word_to_byte_slots.w,
                nw,
                d3,
                MAX_B_PER_WORD * db,
            );
            (zw, zs)
        };
        let z_byte_slot_d2 = g02_ffi::slot_pack_bwd(
            &z_byte_slots_packed,
            &tdev.byte_to_word,
            &tdev.byte_word_slot,
            nb,
            MAX_B_PER_WORD,
            db,
        );

        let mut mode_usage = vec![0.0f32; self.op_head.k_hyp];
        if collect_telemetry {
            let pv = pi_prior.to_vec();
            let kh = self.op_head.k_hyp;
            for w in 0..nw {
                for k in 0..kh {
                    mode_usage[k] += pv[w * kh + k] / (nw.max(1) as f32);
                }
            }
        } else {
            mode_usage.fill(1.0 / (self.op_head.k_hyp.max(1) as f32));
        }

        let trunk_telem = TrunkTelemetry {
            active_loops: arl_telem.r_executed,
            expert_util: arl_telem.expert_util,
            per_blk_expert_util: if arl_telem.per_blk_expert_util.is_empty() {
                vec![[0.25; 4]; self.core_blocks.len()]
            } else {
                arl_telem.per_blk_expert_util.clone()
            },
            loop_rel_residuals: arl_telem.y_rel_residuals.clone(),
        };

        let tape = if keep_tape {
            let (de_hat_op_loss, dlogits_op_loss) = op_grads_opt.unwrap();
            Some(Galois03GopaReadoutTape {
                w_max,
                coda_tapes,
                h_unpad,
                h_norm: clone_buf(&h_norm),
                op_tape: op_tp_opt.unwrap(),
                pi_prior,
                st_sel_tape: st_tp_opt.unwrap(),
                z_pred: clone_buf(&z_pred),
                h_plan: clone_buf(&h_plan),
                de_hat_op_loss,
                dlogits_op_loss,
                de_true_sig_loss: de_true_sig.unwrap(),
                dz_pred_sig_loss: dz_pred_sig.unwrap(),
            })
        } else {
            None
        };

        (
            CausalGopaForwardOut {
                e_true: clone_buf(e_true),
                z_pred,
                h_norm,
                h_plan,
                z_word_d2,
                z_byte_slot_d2,
                s_word_surprise,
                l_op,
                l_bal,
                l_sigreg,
                mode_usage,
                trunk_telem,
                arl_telem: arl_telem.clone(),
            },
            tape,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_causal_gopa(
        &self,
        w_left: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        r_loops: usize,
        tau_op: f32,
        hard_1hot_mode: bool,
        lambda_op: f32,
        lambda_bal: f32,
        lambda_sig: f32,
        sigreg_dirs: &Buf,
        sigreg_du: usize,
        zbt_opt: Option<&Galois03ZbtContinuum>,
        need_surprise: bool,
        keep_tape: bool,
        collect_telemetry: bool,
    ) -> (CausalGopaForwardOut, Option<Galois03CausalTape>) {
        let policy = ArlExecPolicy::DualUnthrottled {
            r_loops: r_loops.clamp(1, MAX_LOOPS),
            use_compaction: false,
        };
        let (e_true, z_prev, y_hist, w_max, arl_tp_opt, arl_telem) = self.forward_arl_trajectory(
            w_left,
            tb,
            tdev,
            &policy,
            keep_tape,
            false,
            collect_telemetry,
        );
        let y_final = y_hist.last().expect("at least 1 ARL loop");
        let (out, ro_tp_opt) = self.project_gopa_readout(
            y_final,
            &e_true,
            &z_prev,
            w_max,
            tb,
            tdev,
            tau_op,
            hard_1hot_mode,
            lambda_op,
            lambda_bal,
            lambda_sig,
            sigreg_dirs,
            sigreg_du,
            zbt_opt,
            need_surprise,
            keep_tape,
            collect_telemetry,
            &arl_telem,
        );
        let tape = if keep_tape {
            Some(Galois03CausalTape {
                arl_tape: arl_tp_opt.unwrap(),
                readout_tape: ro_tp_opt.unwrap(),
            })
        } else {
            None
        };
        (out, tape)
    }

    pub fn backward_gopa_readout(
        &mut self,
        dz_word_d2: &Buf,
        dz_byte_slot_d2: &Buf,
        tp: &Galois03GopaReadoutTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> (Buf, Buf, Buf) {
        let db = self.d_byte;
        let d3 = self.d3;
        let nw = tb.total_words;
        let nb = tb.total_bytes;

        let dz_slots_packed = g02_ffi::slot_pack_fwd(
            dz_byte_slot_d2,
            &tdev.byte_to_word,
            &tdev.byte_word_slot,
            nb,
            nw,
            MAX_B_PER_WORD,
            db,
        );
        let dh_plan = if !self.force_fp32 && backend::is_fast_gemm() && nw > 0 && (d3 % 8 == 0) {
            let mut dhp = Buf::uninit(nw * d3);
            backend::multi_linear_bwd_bf16(
                &tp.h_plan,
                &mut [
                    (&self.w_to_byte_ctx.w, &mut self.w_to_byte_ctx.g, db),
                    (
                        &self.w_word_to_byte_slots.w,
                        &mut self.w_word_to_byte_slots.g,
                        MAX_B_PER_WORD * db,
                    ),
                ],
                &[(dz_word_d2, db), (&dz_slots_packed, MAX_B_PER_WORD * db)],
                &mut dhp,
                0.0,
                nw,
                d3,
            );
            dhp
        } else {
            let dh_ctx = backend::linear_backward(
                dz_word_d2,
                &tp.h_plan,
                &self.w_to_byte_ctx.w,
                &mut self.w_to_byte_ctx.g,
                nw,
                d3,
                db,
            );
            let dh_slots = backend::linear_backward(
                &dz_slots_packed,
                &tp.h_plan,
                &self.w_word_to_byte_slots.w,
                &mut self.w_word_to_byte_slots.g,
                nw,
                d3,
                MAX_B_PER_WORD * db,
            );
            backend::axpy(&dh_ctx, &dh_slots, 1.0)
        };

        let (dh_norm_from_plan, dz_pred_from_plan) = g02_ffi::gated_lerp_bwd(
            &dh_plan,
            &tp.h_norm,
            &tp.z_pred,
            &self.g_op_mix.w,
            &mut self.g_op_mix.g,
            0,
        );
        let dz_pred_tot = backend::axpy(&dz_pred_from_plan, &tp.dz_pred_sig_loss, 1.0);

        let mut de_hat_tot = clone_buf(&tp.de_hat_op_loss);
        let mut dlogits_tot = clone_buf(&tp.dlogits_op_loss);
        self.op_head.select_fiber_bwd_gpu(
            &dz_pred_tot,
            &tp.op_tape.e_hat,
            None,
            &tp.st_sel_tape.soft_tape,
            &mut de_hat_tot,
            &mut dlogits_tot,
            nw,
        );
        let (dz_prev_from_op, dh_norm_from_op) =
            self.op_head
                .backward_operators(&de_hat_tot, &dlogits_tot, &tp.op_tape);

        let dh_norm = backend::axpy(&dh_norm_from_plan, &dh_norm_from_op, 1.0);
        let dh_unpad = backend::rmsnorm_backward(
            &tp.h_unpad,
            &self.norm_out.w,
            &dh_norm,
            &mut self.norm_out.g,
            nw,
            d3,
            1e-6,
        );
        let (mut dy_pad, w_max) = pad_ragged_words_g03(&dh_unpad, &tb.seq_word_offs, d3);
        debug_assert_eq!(w_max, tp.w_max);

        for (blk, blk_tp) in self.coda.iter_mut().rev().zip(tp.coda_tapes.iter().rev()) {
            dy_pad = blk.backward(&dy_pad, blk_tp);
        }
        (dy_pad, dz_prev_from_op, clone_buf(&tp.de_true_sig_loss))
    }

    pub fn backward_causal_gopa(
        &mut self,
        dz_word_d2: &Buf,
        dz_byte_slot_d2: &Buf,
        w_left: &Buf,
        tp: &Galois03CausalTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        let (dy_pad, dz_prev_from_op, de_true_from_sig) =
            self.backward_gopa_readout(dz_word_d2, dz_byte_slot_d2, &tp.readout_tape, tb, tdev);
        let r_active = match &tp.arl_tape.loop_tapes {
            ArlLoopTapes::Single(v) => v.len(),
            ArlLoopTapes::Dual(v) => v.len(),
        };
        let mut dy_at_loops: Vec<Option<Buf>> = (0..r_active).map(|_| None).collect();
        if r_active > 0 {
            dy_at_loops[r_active - 1] = Some(dy_pad);
        }
        self.backward_arl_loops(
            &dy_at_loops,
            &dz_prev_from_op,
            &de_true_from_sig,
            w_left,
            &tp.arl_tape,
            tb,
        )
    }
}
