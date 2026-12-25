#[allow(unused_imports)]
use super::*;

impl WaterfallCouncilV3Rgb {
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_step(
        &mut self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        b: usize,
        k: usize,
        l_sh_bytes: usize,
        l_tgt_bytes: usize,
        mid_stage_j: usize,
        enable_coop_hinge: bool,
    ) -> (f64, f64, f32) {
        self.zero_grad();
        let n_prem = b * k;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);
        let use_orth = self.use_orth;

        let (prem_rgb_v, s_sh) = pack_premise_rgb_f32(prem_bk, n_prem, l_sh_bytes);
        let (rgb_in_v, rgb_tgt_v, rgb_w_v, s_tgt, active_bytes) =
            pack_target_rgb_f32(tgt_x, tgt_y, None, b, l_tgt_bytes);
        let rows_pix = b * s_tgt;
        let inv_denom = 1.0f32 / active_bytes;
        let fee = self.speak_fee_per_bt(b, k, s_tgt);

        let d_prem_rgb = Buf::from_slice(&prem_rgb_v);
        let d_rgb_in = Buf::from_slice(&rgb_in_v);
        let d_rgb_tgt = Buf::from_slice(&rgb_tgt_v);
        let d_rgb_w = Buf::from_slice(&rgb_w_v);
        let rec_feats = build_recency_feats_dev(k);

        // 1. Premise Readers (`22` RGB steps instead of `64` raw byte steps -> 2.9x faster!)
        let xp0 = backend::wf3_rgb_embed_conv4_fwd(
            &d_prem_rgb,
            &self.e_rgb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_zero,
            n_prem,
            s_sh,
            D_MODEL,
        );
        let (xp1, p_tp0) = self.layers[0].forward_seq(xp0, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let (xp2, p_tp1) = self.layers[1].forward_seq(xp1, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let cb_mid = self
            .mid_chamber
            .emit_cards(&xp2, &p_tp1.x_in, &rec_feats, b, k, s_sh);
        let (xp3, p_tp2) = self.layers[2].forward_seq(xp2, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let (xp4, p_tp3) = self.layers[3].forward_seq(xp3, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let cb_top = self
            .top_chamber
            .emit_cards(&xp4, &p_tp1.x_mid, &rec_feats, b, k, s_sh);

        // 2. Chair Layers 0..1 (`86` RGB steps instead of `256` raw byte steps -> 3.0x faster!)
        let xc0 = backend::wf3_rgb_embed_conv4_fwd(
            &d_rgb_in,
            &self.e_rgb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_chair.w,
            b,
            s_tgt,
            D_MODEL,
        );
        let (xc1, c_tp0) = self.layers[0].forward_seq(xc0, b, s_tgt, &dbgru_zero, self.d_ffn);
        let (xc2_base, c_tp1) = self.layers[1].forward_seq(xc1, b, s_tgt, &dbgru_zero, self.d_ffn);

        // 3. Real 2-Level Orthogonal Waterfall Council
        let ct_mid = self.mid_chamber.convene_council(
            &xc2_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b,
            k,
            s_tgt,
            false,
            use_orth,
        );
        let (xc2, st_mid_final, _) =
            self.mid_chamber
                .spell_stage_fwd(&xc2_base, &ct_mid, b, k, s_tgt, k - 1, 0.0);

        let (xc3, c_tp2) = self.layers[2].forward_seq(xc2, b, s_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, c_tp3) = self.layers[3].forward_seq(xc3, b, s_tgt, &dbgru_zero, self.d_ffn);

        let ct_top = self.top_chamber.convene_council(
            &xc4,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b,
            k,
            s_tgt,
            false,
            use_orth,
        );
        let (x_norm_f, rstd_f) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_pix, D_MODEL, 1e-5);

        let (y_final, st_top_final, _) =
            self.top_chamber
                .spell_stage_fwd(&x_norm_f, &ct_top, b, k, s_tgt, k - 1, 0.0);
        let j_sub = mid_stage_j.min(k - 1);
        let (y_sub, st_top_sub, _) = self
            .top_chamber
            .spell_stage_fwd(&x_norm_f, &ct_top, b, k, s_tgt, j_sub, 0.0);

        let mut loss_acc = Buf::zeros(8);
        let _ = self.rgb_subhead_loss_and_bwd(
            &y_final,
            &d_rgb_tgt,
            &d_rgb_w,
            Some((&mut loss_acc, 0)),
            rows_pix,
            256,
            inv_denom,
            0.0,
            false,
            false,
        );
        let _ = self.rgb_subhead_loss_and_bwd(
            &y_sub,
            &d_rgb_tgt,
            &d_rgb_w,
            Some((&mut loss_acc, 1)),
            rows_pix,
            256,
            inv_denom,
            0.0,
            false,
            false,
        );

        let mut dcards_mid_vkq = Buf::zeros(cb_mid.cards_vkq.len());
        let mut dcards_mid_gate = Buf::zeros(cb_mid.cards_gate.len());
        let mut dcards_top_vkq = Buf::zeros(cb_top.cards_vkq.len());
        let mut dcards_top_gate = Buf::zeros(cb_top.cards_gate.len());

        let (ce_real, ce_shuf, real_final_weight) = if enable_coop_hinge && b >= 2 {
            let doc_shift = 1 + (self.step % (b - 1));
            let shuf_mid_vkq =
                backend::wf2_permute_cards_doc(&cb_mid.cards_vkq, b, doc_shift, false);
            let shuf_mid_gate =
                backend::wf2_permute_cards_doc(&cb_mid.cards_gate, b, doc_shift, false);
            let shuf_top_vkq =
                backend::wf2_permute_cards_doc(&cb_top.cards_vkq, b, doc_shift, false);
            let shuf_top_gate =
                backend::wf2_permute_cards_doc(&cb_top.cards_gate, b, doc_shift, false);

            let ct_mid_s = self.mid_chamber.convene_council(
                &xc2_base,
                &shuf_mid_vkq,
                &shuf_mid_gate,
                b,
                k,
                s_tgt,
                false,
                use_orth,
            );
            let (xc2_s, st_mid_s, _) =
                self.mid_chamber
                    .spell_stage_fwd(&xc2_base, &ct_mid_s, b, k, s_tgt, k - 1, 0.0);
            let (xc3_s, s_tp2) =
                self.layers[2].forward_seq(xc2_s, b, s_tgt, &dbgru_zero, self.d_ffn);
            let (xc4_s, s_tp3) =
                self.layers[3].forward_seq(xc3_s, b, s_tgt, &dbgru_zero, self.d_ffn);
            let ct_top_s = self.top_chamber.convene_council(
                &xc4_s,
                &shuf_top_vkq,
                &shuf_top_gate,
                b,
                k,
                s_tgt,
                false,
                use_orth,
            );
            let (x_norm_fs, rstd_fs) =
                backend::rnn_batched_rmsnorm_fwd(&xc4_s, &self.ln_f.w, 1, rows_pix, D_MODEL, 1e-5);
            let (y_shuf, st_top_s, _) =
                self.top_chamber
                    .spell_stage_fwd(&x_norm_fs, &ct_top_s, b, k, s_tgt, k - 1, 0.0);

            let _ = self.rgb_subhead_loss_and_bwd(
                &y_shuf,
                &d_rgb_tgt,
                &d_rgb_w,
                Some((&mut loss_acc, 2)),
                rows_pix,
                256,
                inv_denom,
                0.0,
                false,
                false,
            );
            let ls = backend::swarm_unpack_losses_f64(&loss_acc, 3);
            let c_real = ls[0];
            let c_shuf = ls[2];

            let tau_mi_nats = 0.085f64;
            let lambda_mi = 0.38f32;
            if (c_shuf - c_real) < tau_mi_nats {
                let dy_shuf = self
                    .rgb_subhead_loss_and_bwd(
                        &y_shuf, &d_rgb_tgt, &d_rgb_w, None, rows_pix, 256, inv_denom, -lambda_mi,
                        true, false,
                    )
                    .unwrap();

                let mut dctx_top_s = Buf::zeros(rows_pix * D_SPELL_TOP);
                let mut dmu_top_s = Buf::zeros(b * k * s_tgt * D_BOARD);
                self.top_chamber.spell_stage_bwd(
                    &dy_shuf,
                    &ct_top_s,
                    &st_top_s,
                    &mut dctx_top_s,
                    &mut dmu_top_s,
                    b,
                    k,
                    s_tgt,
                    false,
                );

                let mut dc_top_vkq_s = Buf::zeros(shuf_top_vkq.len());
                let mut dc_top_gate_s = Buf::zeros(shuf_top_gate.len());
                let mut dx_c4_s = Buf::zeros(rows_pix * D_MODEL);
                self.top_chamber.backward_council(
                    &ct_top_s,
                    &shuf_top_vkq,
                    &shuf_top_gate,
                    &dctx_top_s,
                    &dmu_top_s,
                    &mut dx_c4_s,
                    &mut dc_top_vkq_s,
                    &mut dc_top_gate_s,
                    b,
                    k,
                    s_tgt,
                    false,
                    use_orth,
                    0.0,
                    false,
                );

                let mut dm_lnf = Buf::zeros(D_MODEL);
                backend::rnn_batched_rmsnorm_bwd(
                    &dy_shuf,
                    &xc4_s,
                    &self.ln_f.w,
                    &rstd_fs,
                    &mut dx_c4_s,
                    &mut dm_lnf,
                    1,
                    rows_pix,
                    D_MODEL,
                    1.0,
                );
                let dx_c3_s =
                    self.layers[3].backward_seq(dx_c4_s, &s_tp3, b, s_tgt, self.d_ffn, false);
                let dx_c2_s =
                    self.layers[2].backward_seq(dx_c3_s, &s_tp2, b, s_tgt, self.d_ffn, false);

                let mut dctx_mid_s = Buf::zeros(rows_pix * D_SPELL_MID);
                let mut dmu_mid_s = Buf::zeros(b * k * s_tgt * D_BOARD);
                self.mid_chamber.spell_stage_bwd(
                    &dx_c2_s,
                    &ct_mid_s,
                    &st_mid_s,
                    &mut dctx_mid_s,
                    &mut dmu_mid_s,
                    b,
                    k,
                    s_tgt,
                    false,
                );

                let mut dc_mid_vkq_s = Buf::zeros(shuf_mid_vkq.len());
                let mut dc_mid_gate_s = Buf::zeros(shuf_mid_gate.len());
                let mut dx_c2b_dummy = Buf::zeros(rows_pix * D_MODEL);
                self.mid_chamber.backward_council(
                    &ct_mid_s,
                    &shuf_mid_vkq,
                    &shuf_mid_gate,
                    &dctx_mid_s,
                    &dmu_mid_s,
                    &mut dx_c2b_dummy,
                    &mut dc_mid_vkq_s,
                    &mut dc_mid_gate_s,
                    b,
                    k,
                    s_tgt,
                    false,
                    use_orth,
                    0.0,
                    false,
                );

                dcards_mid_vkq = backend::wf2_permute_cards_doc(&dc_mid_vkq_s, b, doc_shift, true);
                dcards_mid_gate =
                    backend::wf2_permute_cards_doc(&dc_mid_gate_s, b, doc_shift, true);
                dcards_top_vkq = backend::wf2_permute_cards_doc(&dc_top_vkq_s, b, doc_shift, true);
                dcards_top_gate =
                    backend::wf2_permute_cards_doc(&dc_top_gate_s, b, doc_shift, true);

                (c_real, c_shuf, 0.75 + lambda_mi)
            } else {
                (c_real, c_shuf, 0.75)
            }
        } else {
            let ls = backend::swarm_unpack_losses_f64(&loss_acc, 2);
            (ls[0], ls[0], 0.75)
        };

        // 5. Backprop Real Progressive Objective (`w_final * CE_final + 0.25 * CE_sub`)
        let dy_final = self
            .rgb_subhead_loss_and_bwd(
                &y_final,
                &d_rgb_tgt,
                &d_rgb_w,
                None,
                rows_pix,
                256,
                inv_denom,
                real_final_weight,
                true,
                true,
            )
            .unwrap();
        let dy_sub = self
            .rgb_subhead_loss_and_bwd(
                &y_sub, &d_rgb_tgt, &d_rgb_w, None, rows_pix, 256, inv_denom, 0.25, true, true,
            )
            .unwrap();

        let mut dctx_top = Buf::zeros(rows_pix * D_SPELL_TOP);
        let mut dmu_top = Buf::zeros(b * k * s_tgt * D_BOARD);
        self.top_chamber.spell_stage_bwd(
            &dy_final,
            &ct_top,
            &st_top_final,
            &mut dctx_top,
            &mut dmu_top,
            b,
            k,
            s_tgt,
            true,
        );
        self.top_chamber.spell_stage_bwd(
            &dy_sub,
            &ct_top,
            &st_top_sub,
            &mut dctx_top,
            &mut dmu_top,
            b,
            k,
            s_tgt,
            true,
        );

        let dy_norm_f = backend::rnn_vec_add(&dy_final, &dy_sub);
        let mut dx_c4 = Buf::uninit(rows_pix * D_MODEL);
        backend::rnn_batched_rmsnorm_bwd(
            &dy_norm_f,
            &xc4,
            &self.ln_f.w,
            &rstd_f,
            &mut dx_c4,
            &mut self.ln_f.g,
            1,
            rows_pix,
            D_MODEL,
            0.0,
        );

        self.top_chamber.backward_council(
            &ct_top,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            &dctx_top,
            &dmu_top,
            &mut dx_c4,
            &mut dcards_top_vkq,
            &mut dcards_top_gate,
            b,
            k,
            s_tgt,
            false,
            use_orth,
            fee,
            true,
        );

        let dx_c3 = self.layers[3].backward_seq(dx_c4, &c_tp3, b, s_tgt, self.d_ffn, true);
        let dx_c2 = self.layers[2].backward_seq(dx_c3, &c_tp2, b, s_tgt, self.d_ffn, true);

        let mut dctx_mid = Buf::zeros(rows_pix * D_SPELL_MID);
        let mut dmu_mid = Buf::zeros(b * k * s_tgt * D_BOARD);
        self.mid_chamber.spell_stage_bwd(
            &dx_c2,
            &ct_mid,
            &st_mid_final,
            &mut dctx_mid,
            &mut dmu_mid,
            b,
            k,
            s_tgt,
            true,
        );

        let mut dx_c2_base = dx_c2;
        self.mid_chamber.backward_council(
            &ct_mid,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            &dctx_mid,
            &dmu_mid,
            &mut dx_c2_base,
            &mut dcards_mid_vkq,
            &mut dcards_mid_gate,
            b,
            k,
            s_tgt,
            false,
            use_orth,
            fee,
            true,
        );

        let dx_c1 = self.layers[1].backward_seq(dx_c2_base, &c_tp1, b, s_tgt, self.d_ffn, true);
        let dx_c0 = self.layers[0].backward_seq(dx_c1, &c_tp0, b, s_tgt, self.d_ffn, true);
        backend::wf3_rgb_embed_conv4_bwd(
            &d_rgb_in,
            &self.e_rgb.w,
            &self.conv_w.w,
            &dx_c0,
            &mut self.e_rgb.g,
            &mut self.conv_w.g,
            &mut self.conv_b.g,
            &mut self.role_chair.g,
            b,
            s_tgt,
            D_MODEL,
        );

        // 6. Backprop Card Gradients through Premise Readers
        let (dx_p4, dx_p1_mid_from_top) = self.top_chamber.backward_cards(
            &cb_top,
            &rec_feats,
            &dcards_top_vkq,
            &dcards_top_gate,
            b,
            k,
            s_sh,
        );
        let dx_p3 = self.layers[3].backward_seq(dx_p4, &p_tp3, n_prem, s_sh, self.d_ffn, true);
        let dx_p2_from_3 =
            self.layers[2].backward_seq(dx_p3, &p_tp2, n_prem, s_sh, self.d_ffn, true);

        let (dx_p2_from_mid, dx_p1_in_from_mid) = self.mid_chamber.backward_cards(
            &cb_mid,
            &rec_feats,
            &dcards_mid_vkq,
            &dcards_mid_gate,
            b,
            k,
            s_sh,
        );
        let dx_p2 = backend::rnn_vec_add(&dx_p2_from_3, &dx_p2_from_mid);

        let rows_prem = n_prem * s_sh;
        let mut dx_p1_cur = dx_p2;
        {
            let l1 = &mut self.layers[1];
            let mut dffn_act = Buf::uninit(rows_prem * self.d_ffn);
            backend::rnn_batched_linear_bwd(
                &dx_p1_cur,
                &p_tp1.ffn_act,
                &l1.w_down.w,
                Some(&mut dffn_act),
                &mut l1.w_down.g,
                1,
                rows_prem,
                self.d_ffn,
                D_MODEL,
                0.0,
            );
            let dffn_gu = backend::rnn_swiglu_bwd(&p_tp1.ffn_gu, &dffn_act, rows_prem, self.d_ffn);
            let mut dx_norm2 = Buf::uninit(rows_prem * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dffn_gu,
                &p_tp1.x_norm2,
                &l1.w_up.w,
                Some(&mut dx_norm2),
                &mut l1.w_up.g,
                1,
                rows_prem,
                D_MODEL,
                2 * self.d_ffn,
                0.0,
            );
            backend::rnn_batched_rmsnorm_bwd(
                &dx_norm2,
                &p_tp1.x_mid,
                &l1.ln2.w,
                &p_tp1.rstd2,
                &mut dx_p1_cur,
                &mut l1.ln2.g,
                1,
                rows_prem,
                D_MODEL,
                1.0,
            );

            dx_p1_cur = backend::rnn_vec_add(&dx_p1_cur, &dx_p1_mid_from_top);

            let mut dh_out = Buf::uninit(rows_prem * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dx_p1_cur,
                &p_tp1.gru_tape.h_out,
                &l1.w_o.w,
                Some(&mut dh_out),
                &mut l1.w_o.g,
                1,
                rows_prem,
                D_MODEL,
                D_MODEL,
                0.0,
            );
            let dwx = backend::extrap_gru_scan_bwd_fast(
                &l1.r_gru.w,
                &p_tp1.gru_tape,
                &dh_out,
                Some((&mut l1.r_gru.g, &mut l1.b_gru.g)),
                n_prem,
                s_sh,
            );
            let mut dx_norm1 = Buf::uninit(rows_prem * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dwx,
                &p_tp1.x_norm1,
                &l1.w_x.w,
                Some(&mut dx_norm1),
                &mut l1.w_x.g,
                1,
                rows_prem,
                D_MODEL,
                3 * D_MODEL,
                0.0,
            );
            backend::rnn_batched_rmsnorm_bwd(
                &dx_norm1,
                &p_tp1.x_in,
                &l1.ln1.w,
                &p_tp1.rstd1,
                &mut dx_p1_cur,
                &mut l1.ln1.g,
                1,
                rows_prem,
                D_MODEL,
                1.0,
            );
        }

        let dx_p1 = backend::rnn_vec_add(&dx_p1_cur, &dx_p1_in_from_mid);
        let dx_p0 = self.layers[0].backward_seq(dx_p1, &p_tp0, n_prem, s_sh, self.d_ffn, true);
        let mut dummy_role_g = Buf::zeros(D_MODEL);
        backend::wf3_rgb_embed_conv4_bwd(
            &d_prem_rgb,
            &self.e_rgb.w,
            &self.conv_w.w,
            &dx_p0,
            &mut self.e_rgb.g,
            &mut self.conv_w.g,
            &mut self.conv_b.g,
            &mut dummy_role_g,
            n_prem,
            s_sh,
            D_MODEL,
        );

        let mut st_act = Buf::zeros(6);
        backend::wf_speak_fee_loss_accum(&ct_top.act_stages, &mut st_act, b, k, s_tgt, 0, 1.0);
        let act_sum_ge1 = backend::swarm_unpack_losses_f64(&st_act, 3)[0];
        let g_mean = if k > 1 {
            (act_sum_ge1 / ((b * (k - 1) * s_tgt) as f64)) as f32
        } else {
            0.0
        };

        (
            ce_real / std::f64::consts::LN_2,
            (ce_shuf - ce_real) / std::f64::consts::LN_2,
            g_mean,
        )
    }

    pub fn step_opt(&mut self, lr: f32, step_bytes: usize) {
        self.step += 1;
        let wd = 0.02f32;
        let dtau = ((step_bytes as f32) / (self.ref_step_bytes as f32)).clamp(0.125, 32.0);
        self.tau_data_cum += dtau as f64;

        #[cfg(feature = "cuda")]
        {
            let (g_ptrs, g_lens) = self.collect_grad_ptrs();
            let g_cptrs: Vec<*const f32> = g_ptrs.iter().map(|&p| p as *const f32).collect();
            let norm_sq_dev = backend::multi_grad_norm2_ptrs(&g_cptrs, &g_lens, &[], &[]);

            let lr_dt = dtau.sqrt();
            let scale_wd = |w: f32| if w > 0.0 { w * (dtau / lr_dt) } else { 0.0 };
            let b1_a = 0.90f32.powf(dtau);
            let b2_a = 0.95f32.powf(dtau);
            let bc1 = (1.0 - 0.90f64.powf(self.tau_data_cum)).max(1e-6) as f32;
            let bc2 = (1.0 - 0.95f64.powf(self.tau_data_cum)).max(1e-6) as f32;

            let mut adam_descs = Vec::with_capacity(72);
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.e_rgb.w,
                &self.e_rgb.g,
                &mut self.e_rgb.m,
                &mut self.e_rgb.v,
                lr * 2.0 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.conv_w.w,
                &self.conv_w.g,
                &mut self.conv_w.m,
                &mut self.conv_w.v,
                lr * 1.5 * lr_dt,
                scale_wd(0.01),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.conv_b.w,
                &self.conv_b.g,
                &mut self.conv_b.m,
                &mut self.conv_b.v,
                lr * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.role_chair.w,
                &self.role_chair.g,
                &mut self.role_chair.m,
                &mut self.role_chair.v,
                lr * 1.5 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.ln_f.w,
                &self.ln_f.g,
                &mut self.ln_f.m,
                &mut self.ln_f.v,
                lr * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.c_r.w,
                &self.c_r.g,
                &mut self.c_r.m,
                &mut self.c_r.v,
                lr * 2.0 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.c_g.w,
                &self.c_g.g,
                &mut self.c_g.m,
                &mut self.c_g.v,
                lr * 2.0 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.gamma_gb.w,
                &self.gamma_gb.g,
                &mut self.gamma_gb.m,
                &mut self.gamma_gb.v,
                lr * 1.5 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.w_r.w,
                &self.w_r.g,
                &mut self.w_r.m,
                &mut self.w_r.v,
                lr * 1.8 * lr_dt,
                scale_wd(wd),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.w_g.w,
                &self.w_g.g,
                &mut self.w_g.m,
                &mut self.w_g.v,
                lr * 1.8 * lr_dt,
                scale_wd(wd),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.w_b.w,
                &self.w_b.g,
                &mut self.w_b.m,
                &mut self.w_b.v,
                lr * 1.8 * lr_dt,
                scale_wd(wd),
                0,
            ));

            for ch in [&mut self.mid_chamber, &mut self.top_chamber] {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.slot_emb.w,
                    &ch.slot_emb.g,
                    &mut ch.slot_emb.m,
                    &mut ch.slot_emb.v,
                    lr * 1.6 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_rec.w,
                    &ch.w_rec.g,
                    &mut ch.w_rec.m,
                    &mut ch.w_rec.v,
                    lr * 1.6 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.ln_card.w,
                    &ch.ln_card.g,
                    &mut ch.ln_card.m,
                    &mut ch.ln_card.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_vkq.w,
                    &ch.w_vkq.g,
                    &mut ch.w_vkq.m,
                    &mut ch.w_vkq.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(0.005),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_gate.w,
                    &ch.w_gate.g,
                    &mut ch.w_gate.m,
                    &mut ch.w_gate.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(0.005),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.pos_emb16.w,
                    &ch.pos_emb16.g,
                    &mut ch.pos_emb16.m,
                    &mut ch.pos_emb16.v,
                    lr * 1.6 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.ln_chair.w,
                    &ch.ln_chair.g,
                    &mut ch.ln_chair.m,
                    &mut ch.ln_chair.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_qu.w,
                    &ch.w_qu.g,
                    &mut ch.w_qu.m,
                    &mut ch.w_qu.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(0.005),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.bias5.w,
                    &ch.bias5.g,
                    &mut ch.bias5.m,
                    &mut ch.bias5.v,
                    lr * 2.0 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.b_ctx.w,
                    &ch.b_ctx.g,
                    &mut ch.b_ctx.m,
                    &mut ch.b_ctx.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_ev.w,
                    &ch.w_ev.g,
                    &mut ch.w_ev.m,
                    &mut ch.w_ev.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(0.005),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.gamma.w,
                    &ch.gamma.g,
                    &mut ch.gamma.m,
                    &mut ch.gamma.v,
                    lr * 1.8 * lr_dt,
                    0.0,
                    0,
                ));
            }

            let nl = self.n_layers;
            let (mut wx_p, mut wx_g, mut wx_m, mut wx_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wo_p, mut wo_g, mut wo_m, mut wo_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wu_p, mut wu_g, mut wu_m, mut wu_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wd_p, mut wd_g, mut wd_m, mut wd_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );

            for l in &mut self.layers {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.ln1.w,
                    &l.ln1.g,
                    &mut l.ln1.m,
                    &mut l.ln1.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.r_gru.w,
                    &l.r_gru.g,
                    &mut l.r_gru.m,
                    &mut l.r_gru.v,
                    lr * 1.5 * lr_dt,
                    scale_wd(0.005),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.b_gru.w,
                    &l.b_gru.g,
                    &mut l.b_gru.m,
                    &mut l.b_gru.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.ln2.w,
                    &l.ln2.g,
                    &mut l.ln2.m,
                    &mut l.ln2.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));

                wx_p.push(l.w_x.w.as_mut_ptr());
                wx_g.push(l.w_x.g.as_ptr());
                wx_m.push(l.w_x.m.as_mut_ptr());
                wx_v.push(l.w_x.v.as_mut_ptr());
                wo_p.push(l.w_o.w.as_mut_ptr());
                wo_g.push(l.w_o.g.as_ptr());
                wo_m.push(l.w_o.m.as_mut_ptr());
                wo_v.push(l.w_o.v.as_mut_ptr());
                wu_p.push(l.w_up.w.as_mut_ptr());
                wu_g.push(l.w_up.g.as_ptr());
                wu_m.push(l.w_up.m.as_mut_ptr());
                wu_v.push(l.w_up.v.as_mut_ptr());
                wd_p.push(l.w_down.w.as_mut_ptr());
                wd_g.push(l.w_down.g.as_ptr());
                wd_m.push(l.w_down.m.as_mut_ptr());
                wd_v.push(l.w_down.v.as_mut_ptr());
            }

            backend::multi_adamw_clipped_bc(
                &adam_descs,
                norm_sq_dev,
                b1_a,
                b2_a,
                1e-8,
                bc1,
                bc2,
                1.0,
                1.0,
                0.0,
                1.0,
            );

            let nm_lr = lr * 6.0;
            let dtau_vec = vec![dtau; nl];
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &wx_p,
                &wx_g,
                &wx_m,
                &wx_v,
                &dtau_vec,
                3 * D_MODEL,
                D_MODEL,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &wo_p,
                &wo_g,
                &wo_m,
                &wo_v,
                &dtau_vec,
                D_MODEL,
                D_MODEL,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &wu_p,
                &wu_g,
                &wu_m,
                &wu_v,
                &dtau_vec,
                2 * self.d_ffn,
                D_MODEL,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &wd_p,
                &wd_g,
                &wd_m,
                &wd_v,
                &dtau_vec,
                D_MODEL,
                self.d_ffn,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );

            let dtau_1 = [dtau];
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.mid_chamber.w_ctx.w.as_mut_ptr()],
                &[self.mid_chamber.w_ctx.g.as_ptr()],
                &[self.mid_chamber.w_ctx.m.as_mut_ptr()],
                &[self.mid_chamber.w_ctx.v.as_mut_ptr()],
                &dtau_1,
                D_SPELL_MID,
                D_MODEL,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.mid_chamber.w_out.w.as_mut_ptr()],
                &[self.mid_chamber.w_out.g.as_ptr()],
                &[self.mid_chamber.w_out.m.as_mut_ptr()],
                &[self.mid_chamber.w_out.v.as_mut_ptr()],
                &dtau_1,
                D_MODEL,
                D_SPELL_MID,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.top_chamber.w_ctx.w.as_mut_ptr()],
                &[self.top_chamber.w_ctx.g.as_ptr()],
                &[self.top_chamber.w_ctx.m.as_mut_ptr()],
                &[self.top_chamber.w_ctx.v.as_mut_ptr()],
                &dtau_1,
                D_SPELL_TOP,
                D_MODEL,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.top_chamber.w_out.w.as_mut_ptr()],
                &[self.top_chamber.w_out.g.as_ptr()],
                &[self.top_chamber.w_out.m.as_mut_ptr()],
                &[self.top_chamber.w_out.v.as_mut_ptr()],
                &dtau_1,
                D_MODEL,
                D_SPELL_TOP,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::invalidate_multi_w_cache();
        }
    }

    pub fn save_checkpoint(&self, dir: &str, tag: &str, val_bpb: f64) -> io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let path = format!("{}/{}_waterfall_swarm_v3.bin", dir, tag);
        let tmp_path = format!("{}.tmp", path);
        let mut f = File::create(&tmp_path)?;
        f.write_all(b"GALWFSW3")?;
        f.write_all(&((self.n_layers as u32).to_le_bytes()))?;
        f.write_all(&((self.d_ffn as u32).to_le_bytes()))?;
        f.write_all(&((self.step as u64).to_le_bytes()))?;
        f.write_all(&(val_bpb.to_le_bytes()))?;
        f.write_all(&(self.tau_data_cum.to_le_bytes()))?;

        let write_buf = |file: &mut File, buf: &Buf| -> io::Result<()> {
            let v = buf.to_vec();
            file.write_all(&((v.len() as u64).to_le_bytes()))?;
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            file.write_all(bytes)
        };

        write_buf(&mut f, &self.e_rgb.w)?;
        write_buf(&mut f, &self.conv_w.w)?;
        write_buf(&mut f, &self.conv_b.w)?;
        write_buf(&mut f, &self.role_chair.w)?;
        write_buf(&mut f, &self.ln_f.w)?;
        write_buf(&mut f, &self.c_r.w)?;
        write_buf(&mut f, &self.c_g.w)?;
        write_buf(&mut f, &self.gamma_gb.w)?;
        write_buf(&mut f, &self.w_r.w)?;
        write_buf(&mut f, &self.w_g.w)?;
        write_buf(&mut f, &self.w_b.w)?;
        for ch in [&self.mid_chamber, &self.top_chamber] {
            write_buf(&mut f, &ch.slot_emb.w)?;
            write_buf(&mut f, &ch.w_rec.w)?;
            write_buf(&mut f, &ch.ln_card.w)?;
            write_buf(&mut f, &ch.w_vkq.w)?;
            write_buf(&mut f, &ch.w_gate.w)?;
            write_buf(&mut f, &ch.pos_emb16.w)?;
            write_buf(&mut f, &ch.ln_chair.w)?;
            write_buf(&mut f, &ch.w_qu.w)?;
            write_buf(&mut f, &ch.bias5.w)?;
            write_buf(&mut f, &ch.w_ctx.w)?;
            write_buf(&mut f, &ch.b_ctx.w)?;
            write_buf(&mut f, &ch.w_ev.w)?;
            write_buf(&mut f, &ch.w_out.w)?;
            write_buf(&mut f, &ch.gamma.w)?;
        }
        for l in &self.layers {
            write_buf(&mut f, &l.ln1.w)?;
            write_buf(&mut f, &l.w_x.w)?;
            write_buf(&mut f, &l.r_gru.w)?;
            write_buf(&mut f, &l.b_gru.w)?;
            write_buf(&mut f, &l.w_o.w)?;
            write_buf(&mut f, &l.ln2.w)?;
            write_buf(&mut f, &l.w_up.w)?;
            write_buf(&mut f, &l.w_down.w)?;
        }
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp_path, &path)?;
        Ok(())
    }

    pub fn load_checkpoint(
        dir: &str,
        tag: &str,
        ref_step_bytes: usize,
    ) -> io::Result<(Self, usize, f64)> {
        let path = format!("{}/{}_waterfall_swarm_v3.bin", dir, tag);
        let mut f = File::open(&path)?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != b"GALWFSW3" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid GALWFSW3 checkpoint magic",
            ));
        }
        let read_u32 = |file: &mut File| -> io::Result<u32> {
            let mut b = [0u8; 4];
            file.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let read_u64 = |file: &mut File| -> io::Result<u64> {
            let mut b = [0u8; 8];
            file.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let read_f64 = |file: &mut File| -> io::Result<f64> {
            let mut b = [0u8; 8];
            file.read_exact(&mut b)?;
            Ok(f64::from_le_bytes(b))
        };
        let n_layers = read_u32(&mut f)? as usize;
        let d_ffn = read_u32(&mut f)? as usize;
        let step = read_u64(&mut f)? as usize;
        let val_bpb = read_f64(&mut f)?;
        let tau_data_cum = read_f64(&mut f)?;

        let mut model = Self::new(ref_step_bytes, 42);
        assert_eq!(model.n_layers, n_layers);
        assert_eq!(model.d_ffn, d_ffn);
        model.step = step;
        model.tau_data_cum = tau_data_cum;

        let read_into_buf = |file: &mut File, buf: &mut Buf| -> io::Result<()> {
            let len = read_u64(file)? as usize;
            if len != buf.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Buffer length mismatch in GALWFSW3",
                ));
            }
            let mut v = vec![0.0f32; len];
            let bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 4) };
            file.read_exact(bytes)?;
            *buf = Buf::from_slice(&v);
            Ok(())
        };

        read_into_buf(&mut f, &mut model.e_rgb.w)?;
        read_into_buf(&mut f, &mut model.conv_w.w)?;
        read_into_buf(&mut f, &mut model.conv_b.w)?;
        read_into_buf(&mut f, &mut model.role_chair.w)?;
        read_into_buf(&mut f, &mut model.ln_f.w)?;
        read_into_buf(&mut f, &mut model.c_r.w)?;
        read_into_buf(&mut f, &mut model.c_g.w)?;
        read_into_buf(&mut f, &mut model.gamma_gb.w)?;
        read_into_buf(&mut f, &mut model.w_r.w)?;
        read_into_buf(&mut f, &mut model.w_g.w)?;
        read_into_buf(&mut f, &mut model.w_b.w)?;
        for ch in [&mut model.mid_chamber, &mut model.top_chamber] {
            read_into_buf(&mut f, &mut ch.slot_emb.w)?;
            read_into_buf(&mut f, &mut ch.w_rec.w)?;
            read_into_buf(&mut f, &mut ch.ln_card.w)?;
            read_into_buf(&mut f, &mut ch.w_vkq.w)?;
            read_into_buf(&mut f, &mut ch.w_gate.w)?;
            read_into_buf(&mut f, &mut ch.pos_emb16.w)?;
            read_into_buf(&mut f, &mut ch.ln_chair.w)?;
            read_into_buf(&mut f, &mut ch.w_qu.w)?;
            read_into_buf(&mut f, &mut ch.bias5.w)?;
            read_into_buf(&mut f, &mut ch.w_ctx.w)?;
            read_into_buf(&mut f, &mut ch.b_ctx.w)?;
            read_into_buf(&mut f, &mut ch.w_ev.w)?;
            read_into_buf(&mut f, &mut ch.w_out.w)?;
            read_into_buf(&mut f, &mut ch.gamma.w)?;
        }
        for l in &mut model.layers {
            read_into_buf(&mut f, &mut l.ln1.w)?;
            read_into_buf(&mut f, &mut l.w_x.w)?;
            read_into_buf(&mut f, &mut l.r_gru.w)?;
            read_into_buf(&mut f, &mut l.b_gru.w)?;
            read_into_buf(&mut f, &mut l.w_o.w)?;
            read_into_buf(&mut f, &mut l.ln2.w)?;
            read_into_buf(&mut f, &mut l.w_up.w)?;
            read_into_buf(&mut f, &mut l.w_down.w)?;
        }
        Ok((model, step, val_bpb))
    }
}

pub(crate) fn mutate_buf_elem(buf: &mut Buf, idx: usize, delta: f32) {
    let mut v = buf.to_vec();
    v[idx] += delta;
    *buf = Buf::from_slice(&v);
}
