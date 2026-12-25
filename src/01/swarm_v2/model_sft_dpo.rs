#[allow(unused_imports)]
use super::*;

impl WaterfallCouncilV2 {
    /// Masked 257-class (`UTF-8 + EOS=256`) Stage-2 SFT Forward + Exact Analytical Backward Step
    /// with Response-Masked Co-op Detached-Chair `PragMI` Hinge and optional Submodular Orthogonal Whiteboard.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_sft_step(
        &mut self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        row_mask: &[f32],
        b: usize,
        k: usize,
        l_sh: usize,
        l_tgt: usize,
        mid_stage_j: usize,
        enable_coop_hinge: bool,
        mut orth_opt: Option<((f32, &mut f32), (f32, &mut f32))>,
    ) -> (f64, f64, f32) {
        self.zero_grad();
        let n_prem = b * k;
        let rows_tgt = b * l_tgt;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);
        let fee = self.speak_fee_per_bt(b, k, l_tgt);

        let d_prem = backend::swarm_stage_targets_i32(prem_bk);
        let d_tgt_x = backend::swarm_stage_targets_i32(tgt_x);
        let d_tgt_y = backend::swarm_stage_targets_i32(tgt_y);
        let d_mask = Buf::from_slice(row_mask);
        let active_sum: f32 = row_mask.iter().copied().sum::<f32>().max(1.0);
        let inv_denom = 1.0f32 / active_sum;
        let rec_feats = build_recency_feats_dev(k);

        let ol_mid = orth_opt.as_ref().map(|o| (o.0).0);
        let ol_top = orth_opt.as_ref().map(|o| (o.1).0);

        let xp0 = backend::delta_embed_conv4_fwd(
            &d_prem,
            &self.tok_emb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_zero,
            n_prem,
            l_sh,
            D_MODEL,
        );
        let (xp1, p_tp0) = self.layers[0].forward_seq(xp0, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let (xp2, p_tp1) = self.layers[1].forward_seq(xp1, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let cb_mid = self
            .mid_chamber
            .emit_cards(&xp2, &p_tp1.x_in, &rec_feats, b, k, l_sh);
        let (xp3, p_tp2) = self.layers[2].forward_seq(xp2, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let (xp4, p_tp3) = self.layers[3].forward_seq(xp3, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let cb_top = self
            .top_chamber
            .emit_cards(&xp4, &p_tp1.x_mid, &rec_feats, b, k, l_sh);

        let xc0 = backend::delta_embed_conv4_fwd(
            &d_tgt_x,
            &self.tok_emb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_chair.w,
            b,
            l_tgt,
            D_MODEL,
        );
        let (xc1, c_tp0) = self.layers[0].forward_seq(xc0, b, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc2_base, c_tp1) = self.layers[1].forward_seq(xc1, b, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_mid = self.mid_chamber.convene_council_ex(
            &xc2_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b,
            k,
            l_tgt,
            false,
            ol_mid,
        );
        let (xc2, st_mid_final, _) =
            self.mid_chamber
                .spell_stage_fwd(&xc2_base, &ct_mid, b, k, l_tgt, k - 1, 0.0);

        let (xc3, c_tp2) = self.layers[2].forward_seq(xc2, b, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, c_tp3) = self.layers[3].forward_seq(xc3, b, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_top = self.top_chamber.convene_council_ex(
            &xc4,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b,
            k,
            l_tgt,
            false,
            ol_top,
        );
        let (x_norm_f, rstd_f) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_tgt, D_MODEL, 1e-5);

        let (y_final, st_top_final, _) =
            self.top_chamber
                .spell_stage_fwd(&x_norm_f, &ct_top, b, k, l_tgt, k - 1, 0.0);
        let logits_final = backend::rnn_batched_linear_fwd(
            &y_final,
            &self.lm_head.w,
            1,
            rows_tgt,
            D_MODEL,
            VOCAB_PAD,
        );

        let j_sub = mid_stage_j.min(k - 1);
        let (y_sub, st_top_sub, _) = self
            .top_chamber
            .spell_stage_fwd(&x_norm_f, &ct_top, b, k, l_tgt, j_sub, 0.0);
        let logits_sub = backend::rnn_batched_linear_fwd(
            &y_sub,
            &self.lm_head.w,
            1,
            rows_tgt,
            D_MODEL,
            VOCAB_PAD,
        );

        let mut loss_acc = Buf::zeros(8);
        let _ = backend::wf_weighted_ce_vocab_dev(
            &logits_final,
            &d_tgt_y,
            Some(&d_mask),
            Some((&mut loss_acc, 0)),
            rows_tgt,
            VOCAB_PAD,
            257,
            1,
            0,
            inv_denom,
            0.0,
            false,
        );
        let _ = backend::wf_weighted_ce_vocab_dev(
            &logits_sub,
            &d_tgt_y,
            Some(&d_mask),
            Some((&mut loss_acc, 1)),
            rows_tgt,
            VOCAB_PAD,
            257,
            1,
            0,
            inv_denom,
            0.0,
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

            let ct_mid_s = self.mid_chamber.convene_council_ex(
                &xc2_base,
                &shuf_mid_vkq,
                &shuf_mid_gate,
                b,
                k,
                l_tgt,
                false,
                ol_mid,
            );
            let (xc2_s, st_mid_s, _) =
                self.mid_chamber
                    .spell_stage_fwd(&xc2_base, &ct_mid_s, b, k, l_tgt, k - 1, 0.0);
            let (xc3_s, s_tp2) =
                self.layers[2].forward_seq(xc2_s, b, l_tgt, &dbgru_zero, self.d_ffn);
            let (xc4_s, s_tp3) =
                self.layers[3].forward_seq(xc3_s, b, l_tgt, &dbgru_zero, self.d_ffn);
            let ct_top_s = self.top_chamber.convene_council_ex(
                &xc4_s,
                &shuf_top_vkq,
                &shuf_top_gate,
                b,
                k,
                l_tgt,
                false,
                ol_top,
            );
            let (x_norm_fs, rstd_fs) =
                backend::rnn_batched_rmsnorm_fwd(&xc4_s, &self.ln_f.w, 1, rows_tgt, D_MODEL, 1e-5);
            let (y_shuf, st_top_s, _) =
                self.top_chamber
                    .spell_stage_fwd(&x_norm_fs, &ct_top_s, b, k, l_tgt, k - 1, 0.0);
            let logits_shuf = backend::rnn_batched_linear_fwd(
                &y_shuf,
                &self.lm_head.w,
                1,
                rows_tgt,
                D_MODEL,
                VOCAB_PAD,
            );

            let _ = backend::wf_weighted_ce_vocab_dev(
                &logits_shuf,
                &d_tgt_y,
                Some(&d_mask),
                Some((&mut loss_acc, 2)),
                rows_tgt,
                VOCAB_PAD,
                257,
                1,
                0,
                inv_denom,
                0.0,
                false,
            );
            let ls = backend::swarm_unpack_losses_f64(&loss_acc, 3);
            let c_real = ls[0];
            let c_shuf = ls[2];

            let tau_mi_nats = 0.085f64;
            let lambda_mi = 0.30f32;
            if (c_shuf - c_real) < tau_mi_nats {
                let dlog_shuf = backend::wf_weighted_ce_vocab_dev(
                    &logits_shuf,
                    &d_tgt_y,
                    Some(&d_mask),
                    None,
                    rows_tgt,
                    VOCAB_PAD,
                    257,
                    1,
                    0,
                    inv_denom,
                    -lambda_mi,
                    true,
                )
                .unwrap();
                let mut dm_lm = Buf::zeros(self.lm_head.len());
                let mut dy_shuf = Buf::uninit(rows_tgt * D_MODEL);
                backend::rnn_batched_linear_bwd(
                    &dlog_shuf,
                    &y_shuf,
                    &self.lm_head.w,
                    Some(&mut dy_shuf),
                    &mut dm_lm,
                    1,
                    rows_tgt,
                    D_MODEL,
                    VOCAB_PAD,
                    0.0,
                );

                let mut dctx_top_s = Buf::zeros(rows_tgt * D_SPELL_TOP);
                let mut dmu_top_s = Buf::zeros(b * k * l_tgt * D_BOARD);
                self.top_chamber.spell_stage_bwd(
                    &dy_shuf,
                    &ct_top_s,
                    &st_top_s,
                    &mut dctx_top_s,
                    &mut dmu_top_s,
                    b,
                    k,
                    l_tgt,
                    false,
                );

                let mut dc_top_vkq_s = Buf::zeros(shuf_top_vkq.len());
                let mut dc_top_gate_s = Buf::zeros(shuf_top_gate.len());
                let mut dx_c4_s = Buf::zeros(rows_tgt * D_MODEL);
                let mut dummy_ol_top = 0.0f32;
                self.top_chamber.backward_council_ex(
                    &xc4_s,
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
                    l_tgt,
                    false,
                    0.0,
                    false,
                    ol_top.map(|v| (v, &mut dummy_ol_top)),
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
                    rows_tgt,
                    D_MODEL,
                    1.0,
                );
                let dx_c3_s =
                    self.layers[3].backward_seq(dx_c4_s, &s_tp3, b, l_tgt, self.d_ffn, false);
                let dx_c2_s =
                    self.layers[2].backward_seq(dx_c3_s, &s_tp2, b, l_tgt, self.d_ffn, false);

                let mut dctx_mid_s = Buf::zeros(rows_tgt * D_SPELL_MID);
                let mut dmu_mid_s = Buf::zeros(b * k * l_tgt * D_BOARD);
                self.mid_chamber.spell_stage_bwd(
                    &dx_c2_s,
                    &ct_mid_s,
                    &st_mid_s,
                    &mut dctx_mid_s,
                    &mut dmu_mid_s,
                    b,
                    k,
                    l_tgt,
                    false,
                );

                let mut dc_mid_vkq_s = Buf::zeros(shuf_mid_vkq.len());
                let mut dc_mid_gate_s = Buf::zeros(shuf_mid_gate.len());
                let mut dx_c2b_dummy = Buf::zeros(rows_tgt * D_MODEL);
                let mut dummy_ol_mid = 0.0f32;
                self.mid_chamber.backward_council_ex(
                    &xc2_base,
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
                    l_tgt,
                    false,
                    0.0,
                    false,
                    ol_mid.map(|v| (v, &mut dummy_ol_mid)),
                );

                dcards_mid_vkq = backend::wf2_permute_cards_doc(&dc_mid_vkq_s, b, doc_shift, true);
                dcards_mid_gate =
                    backend::wf2_permute_cards_doc(&dc_mid_gate_s, b, doc_shift, true);
                dcards_top_vkq = backend::wf2_permute_cards_doc(&dc_top_vkq_s, b, doc_shift, true);
                dcards_top_gate =
                    backend::wf2_permute_cards_doc(&dc_top_gate_s, b, doc_shift, true);

                (c_real, c_shuf, 0.80 + lambda_mi)
            } else {
                (c_real, c_shuf, 0.80)
            }
        } else {
            let ls = backend::swarm_unpack_losses_f64(&loss_acc, 2);
            (ls[0], ls[0], 0.80)
        };

        let mute_sft_w = if enable_coop_hinge && (self.step & 1) == 1 {
            0.20f32
        } else {
            0.0f32
        };
        let eff_sft_real_w = (real_final_weight - mute_sft_w).max(0.30);

        let dlog_final = backend::wf_weighted_ce_vocab_dev(
            &logits_final,
            &d_tgt_y,
            Some(&d_mask),
            None,
            rows_tgt,
            VOCAB_PAD,
            257,
            1,
            0,
            inv_denom,
            eff_sft_real_w,
            true,
        )
        .unwrap();
        let dlog_sub = backend::wf_weighted_ce_vocab_dev(
            &logits_sub,
            &d_tgt_y,
            Some(&d_mask),
            None,
            rows_tgt,
            VOCAB_PAD,
            257,
            1,
            0,
            inv_denom,
            0.20,
            true,
        )
        .unwrap();

        let mut dy_final = Buf::uninit(rows_tgt * D_MODEL);
        backend::rnn_batched_linear_bwd(
            &dlog_final,
            &y_final,
            &self.lm_head.w,
            Some(&mut dy_final),
            &mut self.lm_head.g,
            1,
            rows_tgt,
            D_MODEL,
            VOCAB_PAD,
            0.0,
        );
        let mut dy_sub = Buf::uninit(rows_tgt * D_MODEL);
        backend::rnn_batched_linear_bwd(
            &dlog_sub,
            &y_sub,
            &self.lm_head.w,
            Some(&mut dy_sub),
            &mut self.lm_head.g,
            1,
            rows_tgt,
            D_MODEL,
            VOCAB_PAD,
            0.0,
        );

        let mut dctx_top = Buf::zeros(rows_tgt * D_SPELL_TOP);
        let mut dmu_top = Buf::zeros(b * k * l_tgt * D_BOARD);
        self.top_chamber.spell_stage_bwd(
            &dy_final,
            &ct_top,
            &st_top_final,
            &mut dctx_top,
            &mut dmu_top,
            b,
            k,
            l_tgt,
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
            l_tgt,
            true,
        );

        let dy_norm_f = backend::rnn_vec_add(&dy_final, &dy_sub);
        let mut dx_c4 = Buf::uninit(rows_tgt * D_MODEL);
        backend::rnn_batched_rmsnorm_bwd(
            &dy_norm_f,
            &xc4,
            &self.ln_f.w,
            &rstd_f,
            &mut dx_c4,
            &mut self.ln_f.g,
            1,
            rows_tgt,
            D_MODEL,
            0.0,
        );

        self.top_chamber.backward_council_ex(
            &xc4,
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
            l_tgt,
            false,
            fee,
            true,
            orth_opt.as_mut().map(|o| ((o.1).0, &mut *(o.1).1)),
        );

        let dx_c3 = self.layers[3].backward_seq(dx_c4, &c_tp3, b, l_tgt, self.d_ffn, true);
        let dx_c2 = self.layers[2].backward_seq(dx_c3, &c_tp2, b, l_tgt, self.d_ffn, true);

        let mut dctx_mid = Buf::zeros(rows_tgt * D_SPELL_MID);
        let mut dmu_mid = Buf::zeros(b * k * l_tgt * D_BOARD);
        self.mid_chamber.spell_stage_bwd(
            &dx_c2,
            &ct_mid,
            &st_mid_final,
            &mut dctx_mid,
            &mut dmu_mid,
            b,
            k,
            l_tgt,
            true,
        );

        let mut dx_c2_base = dx_c2;
        self.mid_chamber.backward_council_ex(
            &xc2_base,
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
            l_tgt,
            false,
            fee,
            true,
            orth_opt.as_mut().map(|o| ((o.0).0, &mut *(o.0).1)),
        );

        if mute_sft_w > 0.0 {
            let mut xc2_m = Buf::uninit(xc2_base.len());
            xc2_m.copy_range_from(0, &xc2_base, 0, xc2_base.len());
            let (xc3_m, m_tp2) =
                self.layers[2].forward_seq(xc2_m, b, l_tgt, &dbgru_zero, self.d_ffn);
            let (xc4_m, m_tp3) =
                self.layers[3].forward_seq(xc3_m, b, l_tgt, &dbgru_zero, self.d_ffn);
            let (x_norm_fm, rstd_fm) =
                backend::rnn_batched_rmsnorm_fwd(&xc4_m, &self.ln_f.w, 1, rows_tgt, D_MODEL, 1e-5);
            let logits_mute = backend::rnn_batched_linear_fwd(
                &x_norm_fm,
                &self.lm_head.w,
                1,
                rows_tgt,
                D_MODEL,
                VOCAB_PAD,
            );
            let dlog_m = backend::wf_weighted_ce_vocab_dev(
                &logits_mute,
                &d_tgt_y,
                Some(&d_mask),
                None,
                rows_tgt,
                VOCAB_PAD,
                257,
                1,
                0,
                inv_denom,
                mute_sft_w,
                true,
            )
            .unwrap();
            let mut dy_m = Buf::uninit(rows_tgt * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dlog_m,
                &x_norm_fm,
                &self.lm_head.w,
                Some(&mut dy_m),
                &mut self.lm_head.g,
                1,
                rows_tgt,
                D_MODEL,
                VOCAB_PAD,
                0.0,
            );
            let mut dx_c4_m = Buf::uninit(rows_tgt * D_MODEL);
            backend::rnn_batched_rmsnorm_bwd(
                &dy_m,
                &xc4_m,
                &self.ln_f.w,
                &rstd_fm,
                &mut dx_c4_m,
                &mut self.ln_f.g,
                1,
                rows_tgt,
                D_MODEL,
                0.0,
            );
            let dx_c3_m = self.layers[3].backward_seq(dx_c4_m, &m_tp3, b, l_tgt, self.d_ffn, true);
            let dx_c2_m = self.layers[2].backward_seq(dx_c3_m, &m_tp2, b, l_tgt, self.d_ffn, true);
            dx_c2_base = backend::rnn_vec_add(&dx_c2_base, &dx_c2_m);
        }

        let dx_c1 = self.layers[1].backward_seq(dx_c2_base, &c_tp1, b, l_tgt, self.d_ffn, true);
        let dx_c0 = self.layers[0].backward_seq(dx_c1, &c_tp0, b, l_tgt, self.d_ffn, true);
        backend::delta_embed_conv4_bwd(
            &d_tgt_x,
            &self.tok_emb.w,
            &self.conv_w.w,
            &dx_c0,
            &mut self.tok_emb.g,
            &mut self.conv_w.g,
            &mut self.conv_b.g,
            &mut self.role_chair.g,
            b,
            l_tgt,
            D_MODEL,
        );

        let (dx_p4, dx_p1_mid_from_top) = self.top_chamber.backward_cards(
            &cb_top,
            &rec_feats,
            &dcards_top_vkq,
            &dcards_top_gate,
            b,
            k,
            l_sh,
        );
        let dx_p3 = self.layers[3].backward_seq(dx_p4, &p_tp3, n_prem, l_sh, self.d_ffn, true);
        let dx_p2_from_3 =
            self.layers[2].backward_seq(dx_p3, &p_tp2, n_prem, l_sh, self.d_ffn, true);

        let (dx_p2_from_mid, dx_p1_in_from_mid) = self.mid_chamber.backward_cards(
            &cb_mid,
            &rec_feats,
            &dcards_mid_vkq,
            &dcards_mid_gate,
            b,
            k,
            l_sh,
        );
        let dx_p2 = backend::rnn_vec_add(&dx_p2_from_3, &dx_p2_from_mid);

        let rows_prem = n_prem * l_sh;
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
                l_sh,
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
        let dx_p0 = self.layers[0].backward_seq(dx_p1, &p_tp0, n_prem, l_sh, self.d_ffn, true);
        let mut dummy_role_g = Buf::zeros(D_MODEL);
        backend::delta_embed_conv4_bwd(
            &d_prem,
            &self.tok_emb.w,
            &self.conv_w.w,
            &dx_p0,
            &mut self.tok_emb.g,
            &mut self.conv_w.g,
            &mut self.conv_b.g,
            &mut dummy_role_g,
            n_prem,
            l_sh,
            D_MODEL,
        );

        let mut st_act = Buf::zeros(6);
        backend::wf_speak_fee_loss_accum(&ct_top.act_stages, &mut st_act, b, k, l_tgt, 0, 1.0);
        let act_sum_ge1 = backend::swarm_unpack_losses_f64(&st_act, 3)[0];
        let g_mean = if k > 1 {
            (act_sum_ge1 / ((b * (k - 1) * l_tgt) as f64)) as f32
        } else {
            0.0
        };

        (
            ce_real / std::f64::consts::LN_2,
            (ce_shuf - ce_real) / std::f64::consts::LN_2,
            g_mean,
        )
    }

    /// Forward logits `[B * L_tgt, VOCAB_PAD]` + initial Chair uncertainty `U_0 [B * L_tgt]`
    /// (used for live chat generation and Uncertainty-Gated Null-Agent Contrastive PMI decoding!).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_logits_with_u0(
        &self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        b: usize,
        k: usize,
        l_sh: usize,
        l_tgt: usize,
        mute: bool,
        orth_logits: Option<(f32, f32)>,
    ) -> (Vec<f32>, Vec<f32>) {
        let k_use = k.max(1);
        let n_prem = b * k_use;
        let rows_tgt = b * l_tgt;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);
        let d_tgt_x = backend::swarm_stage_targets_i32(tgt_x);

        let (cards_mid_vkq, cards_mid_gate, cards_top_vkq, cards_top_gate) = if mute {
            (
                Buf::zeros(n_prem * N_CARDS * 192),
                Buf::zeros(n_prem * N_CARDS * 3),
                Buf::zeros(n_prem * N_CARDS * 192),
                Buf::zeros(n_prem * N_CARDS * 3),
            )
        } else {
            let d_prem = backend::swarm_stage_targets_i32(prem_bk);
            let rec_feats = build_recency_feats_dev(k_use);
            let xp0 = backend::delta_embed_conv4_fwd(
                &d_prem,
                &self.tok_emb.w,
                &self.conv_w.w,
                &self.conv_b.w,
                &self.role_zero,
                n_prem,
                l_sh,
                D_MODEL,
            );
            let (xp1, _) = self.layers[0].forward_seq(xp0, n_prem, l_sh, &dbgru_zero, self.d_ffn);
            let (xp2, tp1) = self.layers[1].forward_seq(xp1, n_prem, l_sh, &dbgru_zero, self.d_ffn);
            let cb_mid = self
                .mid_chamber
                .emit_cards(&xp2, &tp1.x_in, &rec_feats, b, k_use, l_sh);
            let (xp3, _) = self.layers[2].forward_seq(xp2, n_prem, l_sh, &dbgru_zero, self.d_ffn);
            let (xp4, _) = self.layers[3].forward_seq(xp3, n_prem, l_sh, &dbgru_zero, self.d_ffn);
            let cb_top = self
                .top_chamber
                .emit_cards(&xp4, &tp1.x_mid, &rec_feats, b, k_use, l_sh);
            (
                cb_mid.cards_vkq,
                cb_mid.cards_gate,
                cb_top.cards_vkq,
                cb_top.cards_gate,
            )
        };

        let xc0 = backend::delta_embed_conv4_fwd(
            &d_tgt_x,
            &self.tok_emb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_chair.w,
            b,
            l_tgt,
            D_MODEL,
        );
        let (xc1, _) = self.layers[0].forward_seq(xc0, b, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc2_base, _) = self.layers[1].forward_seq(xc1, b, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_mid = self.mid_chamber.convene_council_ex(
            &xc2_base,
            &cards_mid_vkq,
            &cards_mid_gate,
            b,
            k_use,
            l_tgt,
            mute,
            orth_logits.map(|o| o.0),
        );
        let (xc2, _, _) =
            self.mid_chamber
                .spell_stage_fwd(&xc2_base, &ct_mid, b, k_use, l_tgt, k_use - 1, 0.0);

        let (xc3, _) = self.layers[2].forward_seq(xc2, b, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, _) = self.layers[3].forward_seq(xc3, b, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_top = self.top_chamber.convene_council_ex(
            &xc4,
            &cards_top_vkq,
            &cards_top_gate,
            b,
            k_use,
            l_tgt,
            mute,
            orth_logits.map(|o| o.1),
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_tgt, D_MODEL, 1e-5);
        let (y_res, _, _) =
            self.top_chamber
                .spell_stage_fwd(&x_norm_f, &ct_top, b, k_use, l_tgt, k_use - 1, 0.0);
        let logits = backend::rnn_batched_linear_fwd(
            &y_res,
            &self.lm_head.w,
            1,
            rows_tgt,
            D_MODEL,
            VOCAB_PAD,
        )
        .to_vec();

        let b_u0 = self.top_chamber.bias4.w.to_vec()[0];
        let cqu = ct_top.chair_qu.to_vec();
        let mut u0_vec = Vec::with_capacity(rows_tgt);
        for r in 0..rows_tgt {
            let l = cqu[r * 65 + 64] + b_u0;
            u0_vec.push(1.0 / (1.0 + (-l).exp()));
        }
        (logits, u0_vec)
    }

    /// Computes exact per-sequence normalized 257-class NLL `bar_ell(y^(r))` (in nats/byte) for `r = 0..b_tot`.
    /// Requires `norm_mask_2b` normalized per sequence `r` so `sum_t norm_mask_2b[r * l_tgt + t] == 1.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dpo_seq_nlls(
        &self,
        prem_2b: &[usize],
        tgt_x_2b: &[usize],
        tgt_y_2b: &[usize],
        norm_mask_2b: &[f32],
        b_tot: usize,
        k: usize,
        l_sh: usize,
        l_tgt: usize,
        orth_logits: Option<(f32, f32)>,
    ) -> Vec<f64> {
        let k_use = k.max(1);
        let n_prem = b_tot * k_use;
        let rows_tgt = b_tot * l_tgt;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);

        let d_prem = backend::swarm_stage_targets_i32(prem_2b);
        let d_tgt_x = backend::swarm_stage_targets_i32(tgt_x_2b);
        let d_tgt_y = backend::swarm_stage_targets_i32(tgt_y_2b);
        let d_norm_mask = Buf::from_slice(norm_mask_2b);
        let rec_feats = build_recency_feats_dev(k_use);

        let xp0 = backend::delta_embed_conv4_fwd(
            &d_prem,
            &self.tok_emb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_zero,
            n_prem,
            l_sh,
            D_MODEL,
        );
        let (xp1, _) = self.layers[0].forward_seq(xp0, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let (xp2, tp1) = self.layers[1].forward_seq(xp1, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let cb_mid = self
            .mid_chamber
            .emit_cards(&xp2, &tp1.x_in, &rec_feats, b_tot, k_use, l_sh);
        let (xp3, _) = self.layers[2].forward_seq(xp2, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let (xp4, _) = self.layers[3].forward_seq(xp3, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let cb_top = self
            .top_chamber
            .emit_cards(&xp4, &tp1.x_mid, &rec_feats, b_tot, k_use, l_sh);

        let xc0 = backend::delta_embed_conv4_fwd(
            &d_tgt_x,
            &self.tok_emb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_chair.w,
            b_tot,
            l_tgt,
            D_MODEL,
        );
        let (xc1, _) = self.layers[0].forward_seq(xc0, b_tot, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc2_base, _) = self.layers[1].forward_seq(xc1, b_tot, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_mid = self.mid_chamber.convene_council_ex(
            &xc2_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b_tot,
            k_use,
            l_tgt,
            false,
            orth_logits.map(|o| o.0),
        );
        let (xc2, _, _) = self.mid_chamber.spell_stage_fwd(
            &xc2_base,
            &ct_mid,
            b_tot,
            k_use,
            l_tgt,
            k_use - 1,
            0.0,
        );

        let (xc3, _) = self.layers[2].forward_seq(xc2, b_tot, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, _) = self.layers[3].forward_seq(xc3, b_tot, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_top = self.top_chamber.convene_council_ex(
            &xc4,
            &cards_top_vkq_ref(&cb_top),
            &cb_top.cards_gate,
            b_tot,
            k_use,
            l_tgt,
            false,
            orth_logits.map(|o| o.1),
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_tgt, D_MODEL, 1e-5);
        let (y_res, _, _) = self.top_chamber.spell_stage_fwd(
            &x_norm_f,
            &ct_top,
            b_tot,
            k_use,
            l_tgt,
            k_use - 1,
            0.0,
        );
        let logits = backend::rnn_batched_linear_fwd(
            &y_res,
            &self.lm_head.w,
            1,
            rows_tgt,
            D_MODEL,
            VOCAB_PAD,
        );

        backend::wf_per_seq_nll_vocab(
            &logits,
            &d_tgt_y,
            &d_norm_mask,
            b_tot,
            l_tgt,
            VOCAB_PAD,
            257,
        )
    }

    /// Computes both LCP-divergent suffix NLLs (`suf_mask_2b`) and full-sequence NLLs (`full_mask_2b`) in a single GPU forward pass.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dpo_dual_nlls(
        &self,
        prem_2b: &[usize],
        tgt_x_2b: &[usize],
        tgt_y_2b: &[usize],
        suf_mask_2b: &[f32],
        full_mask_2b: &[f32],
        b_tot: usize,
        k: usize,
        l_sh: usize,
        l_tgt: usize,
        orth_logits: Option<(f32, f32)>,
    ) -> (Vec<f64>, Vec<f64>) {
        let k_use = k.max(1);
        let n_prem = b_tot * k_use;
        let rows_tgt = b_tot * l_tgt;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);

        let d_prem = backend::swarm_stage_targets_i32(prem_2b);
        let d_tgt_x = backend::swarm_stage_targets_i32(tgt_x_2b);
        let d_tgt_y = backend::swarm_stage_targets_i32(tgt_y_2b);
        let d_suf_mask = Buf::from_slice(suf_mask_2b);
        let d_full_mask = Buf::from_slice(full_mask_2b);
        let rec_feats = build_recency_feats_dev(k_use);

        let xp0 = backend::delta_embed_conv4_fwd(
            &d_prem,
            &self.tok_emb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_zero,
            n_prem,
            l_sh,
            D_MODEL,
        );
        let (xp1, _) = self.layers[0].forward_seq(xp0, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let (xp2, tp1) = self.layers[1].forward_seq(xp1, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let cb_mid = self
            .mid_chamber
            .emit_cards(&xp2, &tp1.x_in, &rec_feats, b_tot, k_use, l_sh);
        let (xp3, _) = self.layers[2].forward_seq(xp2, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let (xp4, _) = self.layers[3].forward_seq(xp3, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let cb_top = self
            .top_chamber
            .emit_cards(&xp4, &tp1.x_mid, &rec_feats, b_tot, k_use, l_sh);

        let xc0 = backend::delta_embed_conv4_fwd(
            &d_tgt_x,
            &self.tok_emb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_chair.w,
            b_tot,
            l_tgt,
            D_MODEL,
        );
        let (xc1, _) = self.layers[0].forward_seq(xc0, b_tot, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc2_base, _) = self.layers[1].forward_seq(xc1, b_tot, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_mid = self.mid_chamber.convene_council_ex(
            &xc2_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b_tot,
            k_use,
            l_tgt,
            false,
            orth_logits.map(|o| o.0),
        );
        let (xc2, _, _) = self.mid_chamber.spell_stage_fwd(
            &xc2_base,
            &ct_mid,
            b_tot,
            k_use,
            l_tgt,
            k_use - 1,
            0.0,
        );

        let (xc3, _) = self.layers[2].forward_seq(xc2, b_tot, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, _) = self.layers[3].forward_seq(xc3, b_tot, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_top = self.top_chamber.convene_council_ex(
            &xc4,
            &cards_top_vkq_ref(&cb_top),
            &cb_top.cards_gate,
            b_tot,
            k_use,
            l_tgt,
            false,
            orth_logits.map(|o| o.1),
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_tgt, D_MODEL, 1e-5);
        let (y_res, _, _) = self.top_chamber.spell_stage_fwd(
            &x_norm_f,
            &ct_top,
            b_tot,
            k_use,
            l_tgt,
            k_use - 1,
            0.0,
        );
        let logits = backend::rnn_batched_linear_fwd(
            &y_res,
            &self.lm_head.w,
            1,
            rows_tgt,
            D_MODEL,
            VOCAB_PAD,
        );

        let suf_nlls = backend::wf_per_seq_nll_vocab(
            &logits,
            &d_tgt_y,
            &d_suf_mask,
            b_tot,
            l_tgt,
            VOCAB_PAD,
            257,
        );
        let full_nlls = backend::wf_per_seq_nll_vocab(
            &logits,
            &d_tgt_y,
            &d_full_mask,
            b_tot,
            l_tgt,
            VOCAB_PAD,
            257,
        );
        (suf_nlls, full_nlls)
    }
}

impl WaterfallCouncilV2 {
    /// Full GPU Forward + Exact Analytical Backward Step for LCP-Suffix-Masked One-Sided $C^1$ cDPO + Full-Sequence RPO Fluency Anchor:
    ///   - Scores DPO preference contrast `Delta_i` strictly on post-LCP divergent suffix bytes (`suf_mask_2b`),
    ///     so shared ground-truth prefix tokens NEVER receive negative gradient `-w_l`!
    ///   - One-sided $C^1$ margin saturation (`Delta_cap = ln((1-eps)/eps)`): once a pair reaches `Delta_i >= Delta_cap`,
    ///     DPO loss & gradient smoothly hit `0.0` (never reversing against Chosen `y_w` and preventing runaway Likelihood Displacement).
    ///   - Applies full-sequence generative RPO fluency anchor `alpha_nll * ell_pol_full(y_w)` across all Chosen bytes (`full_mask_2b`).
    /// Returns `(mean_loss, pref_acc, mean_margin_nats, chosen_full_bpb, rejected_full_bpb)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_dpo_step(
        &mut self,
        prem_2b: &[usize],
        tgt_x_2b: &[usize],
        tgt_y_2b: &[usize],
        suf_mask_2b: &[f32],
        full_mask_2b: &[f32],
        ref_suf_nlls_2b: &[f64],
        b_pair: usize,
        k: usize,
        l_sh: usize,
        l_tgt: usize,
        beta_dpo: f64,
        label_eps: f64,
        alpha_nll: f64,
        mut orth_opt: Option<((f32, &mut f32), (f32, &mut f32))>,
    ) -> (f64, f64, f64, f64, f64) {
        self.zero_grad();
        let b_tot = 2 * b_pair;
        let k_use = k.max(1);
        let n_prem = b_tot * k_use;
        let rows_tgt = b_tot * l_tgt;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);

        let d_prem = backend::swarm_stage_targets_i32(prem_2b);
        let d_tgt_x = backend::swarm_stage_targets_i32(tgt_x_2b);
        let d_tgt_y = backend::swarm_stage_targets_i32(tgt_y_2b);
        let d_suf_mask = Buf::from_slice(suf_mask_2b);
        let d_full_mask = Buf::from_slice(full_mask_2b);
        let rec_feats = build_recency_feats_dev(k_use);

        let ol_mid = orth_opt.as_ref().map(|o| (o.0).0);
        let ol_top = orth_opt.as_ref().map(|o| (o.1).0);

        let xp0 = backend::delta_embed_conv4_fwd(
            &d_prem,
            &self.tok_emb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_zero,
            n_prem,
            l_sh,
            D_MODEL,
        );
        let (xp1, p_tp0) = self.layers[0].forward_seq(xp0, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let (xp2, p_tp1) = self.layers[1].forward_seq(xp1, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let cb_mid = self
            .mid_chamber
            .emit_cards(&xp2, &p_tp1.x_in, &rec_feats, b_tot, k_use, l_sh);
        let (xp3, p_tp2) = self.layers[2].forward_seq(xp2, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let (xp4, p_tp3) = self.layers[3].forward_seq(xp3, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let cb_top =
            self.top_chamber
                .emit_cards(&xp4, &p_tp1.x_mid, &rec_feats, b_tot, k_use, l_sh);

        let xc0 = backend::delta_embed_conv4_fwd(
            &d_tgt_x,
            &self.tok_emb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_chair.w,
            b_tot,
            l_tgt,
            D_MODEL,
        );
        let (xc1, c_tp0) = self.layers[0].forward_seq(xc0, b_tot, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc2_base, c_tp1) =
            self.layers[1].forward_seq(xc1, b_tot, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_mid = self.mid_chamber.convene_council_ex(
            &xc2_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b_tot,
            k_use,
            l_tgt,
            false,
            ol_mid,
        );
        let (xc2, st_mid_final, _) = self.mid_chamber.spell_stage_fwd(
            &xc2_base,
            &ct_mid,
            b_tot,
            k_use,
            l_tgt,
            k_use - 1,
            0.0,
        );

        let (xc3, c_tp2) = self.layers[2].forward_seq(xc2, b_tot, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, c_tp3) = self.layers[3].forward_seq(xc3, b_tot, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_top = self.top_chamber.convene_council_ex(
            &xc4,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b_tot,
            k_use,
            l_tgt,
            false,
            ol_top,
        );
        let (x_norm_f, rstd_f) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_tgt, D_MODEL, 1e-5);
        let (y_final, st_top_final, _) = self.top_chamber.spell_stage_fwd(
            &x_norm_f,
            &ct_top,
            b_tot,
            k_use,
            l_tgt,
            k_use - 1,
            0.0,
        );
        let logits_final = backend::rnn_batched_linear_fwd(
            &y_final,
            &self.lm_head.w,
            1,
            rows_tgt,
            D_MODEL,
            VOCAB_PAD,
        );

        let pol_suf_nlls = backend::wf_per_seq_nll_vocab(
            &logits_final,
            &d_tgt_y,
            &d_suf_mask,
            b_tot,
            l_tgt,
            VOCAB_PAD,
            257,
        );
        let pol_full_nlls = backend::wf_per_seq_nll_vocab(
            &logits_final,
            &d_tgt_y,
            &d_full_mask,
            b_tot,
            l_tgt,
            VOCAB_PAD,
            257,
        );

        let mut grad_w = vec![0.0f32; rows_tgt];
        let mut loss_sum = 0.0f64;
        let mut acc_sum = 0.0f64;
        let mut margin_sum = 0.0f64;
        let mut chosen_nll_sum = 0.0f64;
        let mut rej_nll_sum = 0.0f64;

        let eps = label_eps.clamp(1e-4, 0.25);
        let delta_cap = ((1.0 - eps) / eps).ln();
        let h_floor = -(1.0 - eps) * (1.0 - eps).ln() - eps * eps.ln();
        let inv_bp = 1.0 / (b_pair.max(1) as f64);

        for i in 0..b_pair {
            let nw_suf = pol_suf_nlls[i];
            let nl_suf = pol_suf_nlls[b_pair + i];
            let rw_suf = ref_suf_nlls_2b[i];
            let rl_suf = ref_suf_nlls_2b[b_pair + i];

            let nw_full = pol_full_nlls[i];
            let nl_full = pol_full_nlls[b_pair + i];

            let rew_w = beta_dpo * (rw_suf - nw_suf);
            let rew_l = beta_dpo * (rl_suf - nl_suf);
            let delta = rew_w - rew_l;

            let (dpo_loss, g_dpo) = if delta < delta_cap {
                let sig_pos = 1.0 / (1.0 + (-delta).exp());
                let sig_neg = 1.0 / (1.0 + delta.exp());
                let l = (-(1.0 - eps) * sig_pos.max(1e-30).ln()
                    - eps * sig_neg.max(1e-30).ln()
                    - h_floor)
                    .max(0.0);
                let g = beta_dpo * (sig_neg - eps).max(0.0);
                (l, g)
            } else {
                (0.0, 0.0)
            };

            let loss_i = dpo_loss + alpha_nll * nw_full;
            loss_sum += loss_i;
            if delta > 0.0 {
                acc_sum += 1.0;
            } else if delta.abs() < 1e-12 {
                acc_sum += 0.5;
            }
            margin_sum += delta;
            chosen_nll_sum += nw_full;
            rej_nll_sum += nl_full;

            let off_w = i * l_tgt;
            let off_l = (b_pair + i) * l_tgt;
            for t in 0..l_tgt {
                let gw = (g_dpo * (suf_mask_2b[off_w + t] as f64)
                    + alpha_nll * (full_mask_2b[off_w + t] as f64))
                    * inv_bp;
                let gl = (-g_dpo * (suf_mask_2b[off_l + t] as f64)) * inv_bp;
                grad_w[off_w + t] = gw as f32;
                grad_w[off_l + t] = gl as f32;
            }
        }

        let d_grad_w = Buf::from_slice(&grad_w);
        let dlog_final = backend::wf_weighted_ce_vocab_dev(
            &logits_final,
            &d_tgt_y,
            Some(&d_grad_w),
            None,
            rows_tgt,
            VOCAB_PAD,
            257,
            1,
            0,
            1.0,
            1.0,
            true,
        )
        .unwrap();

        let mut dy_final = Buf::uninit(rows_tgt * D_MODEL);
        backend::rnn_batched_linear_bwd(
            &dlog_final,
            &y_final,
            &self.lm_head.w,
            Some(&mut dy_final),
            &mut self.lm_head.g,
            1,
            rows_tgt,
            D_MODEL,
            VOCAB_PAD,
            0.0,
        );

        let mut dctx_top = Buf::zeros(rows_tgt * D_SPELL_TOP);
        let mut dmu_top = Buf::zeros(b_tot * k_use * l_tgt * D_BOARD);
        self.top_chamber.spell_stage_bwd(
            &dy_final,
            &ct_top,
            &st_top_final,
            &mut dctx_top,
            &mut dmu_top,
            b_tot,
            k_use,
            l_tgt,
            true,
        );

        let mut dx_c4 = Buf::uninit(rows_tgt * D_MODEL);
        backend::rnn_batched_rmsnorm_bwd(
            &dy_final,
            &xc4,
            &self.ln_f.w,
            &rstd_f,
            &mut dx_c4,
            &mut self.ln_f.g,
            1,
            rows_tgt,
            D_MODEL,
            0.0,
        );

        let mut dcards_mid_vkq = Buf::zeros(cb_mid.cards_vkq.len());
        let mut dcards_mid_gate = Buf::zeros(cb_mid.cards_gate.len());
        let mut dcards_top_vkq = Buf::zeros(cb_top.cards_vkq.len());
        let mut dcards_top_gate = Buf::zeros(cb_top.cards_gate.len());

        self.top_chamber.backward_council_ex(
            &xc4,
            &ct_top,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            &dctx_top,
            &dmu_top,
            &mut dx_c4,
            &mut dcards_top_vkq,
            &mut dcards_top_gate,
            b_tot,
            k_use,
            l_tgt,
            false,
            0.0,
            true,
            orth_opt.as_mut().map(|o| ((o.1).0, &mut *(o.1).1)),
        );

        let dx_c3 = self.layers[3].backward_seq(dx_c4, &c_tp3, b_tot, l_tgt, self.d_ffn, true);
        let dx_c2 = self.layers[2].backward_seq(dx_c3, &c_tp2, b_tot, l_tgt, self.d_ffn, true);

        let mut dctx_mid = Buf::zeros(rows_tgt * D_SPELL_MID);
        let mut dmu_mid = Buf::zeros(b_tot * k_use * l_tgt * D_BOARD);
        self.mid_chamber.spell_stage_bwd(
            &dx_c2,
            &ct_mid,
            &st_mid_final,
            &mut dctx_mid,
            &mut dmu_mid,
            b_tot,
            k_use,
            l_tgt,
            true,
        );

        let mut dx_c2_base = dx_c2;
        self.mid_chamber.backward_council_ex(
            &xc2_base,
            &ct_mid,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            &dctx_mid,
            &dmu_mid,
            &mut dx_c2_base,
            &mut dcards_mid_vkq,
            &mut dcards_mid_gate,
            b_tot,
            k_use,
            l_tgt,
            false,
            0.0,
            true,
            orth_opt.as_mut().map(|o| ((o.0).0, &mut *(o.0).1)),
        );

        let dx_c1 = self.layers[1].backward_seq(dx_c2_base, &c_tp1, b_tot, l_tgt, self.d_ffn, true);
        let dx_c0 = self.layers[0].backward_seq(dx_c1, &c_tp0, b_tot, l_tgt, self.d_ffn, true);
        backend::delta_embed_conv4_bwd(
            &d_tgt_x,
            &self.tok_emb.w,
            &self.conv_w.w,
            &dx_c0,
            &mut self.tok_emb.g,
            &mut self.conv_w.g,
            &mut self.conv_b.g,
            &mut self.role_chair.g,
            b_tot,
            l_tgt,
            D_MODEL,
        );

        let (dx_p4, dx_p1_mid_from_top) = self.top_chamber.backward_cards(
            &cb_top,
            &rec_feats,
            &dcards_top_vkq,
            &dcards_top_gate,
            b_tot,
            k_use,
            l_sh,
        );
        let dx_p3 = self.layers[3].backward_seq(dx_p4, &p_tp3, n_prem, l_sh, self.d_ffn, true);
        let dx_p2_from_3 =
            self.layers[2].backward_seq(dx_p3, &p_tp2, n_prem, l_sh, self.d_ffn, true);

        let (dx_p2_from_mid, dx_p1_in_from_mid) = self.mid_chamber.backward_cards(
            &cb_mid,
            &rec_feats,
            &dcards_mid_vkq,
            &dcards_mid_gate,
            b_tot,
            k_use,
            l_sh,
        );
        let dx_p2 = backend::rnn_vec_add(&dx_p2_from_3, &dx_p2_from_mid);

        let rows_prem = n_prem * l_sh;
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
                l_sh,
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
        let dx_p0 = self.layers[0].backward_seq(dx_p1, &p_tp0, n_prem, l_sh, self.d_ffn, true);
        let mut dummy_role_g = Buf::zeros(D_MODEL);
        backend::delta_embed_conv4_bwd(
            &d_prem,
            &self.tok_emb.w,
            &self.conv_w.w,
            &dx_p0,
            &mut self.tok_emb.g,
            &mut self.conv_w.g,
            &mut self.conv_b.g,
            &mut dummy_role_g,
            n_prem,
            l_sh,
            D_MODEL,
        );

        let inv_bp = 1.0 / (b_pair.max(1) as f64);
        (
            loss_sum * inv_bp,
            acc_sum * inv_bp,
            margin_sum * inv_bp,
            (chosen_nll_sum * inv_bp) / std::f64::consts::LN_2,
            (rej_nll_sum * inv_bp) / std::f64::consts::LN_2,
        )
    }
}

#[inline]
pub(crate) fn cards_top_vkq_ref(cb: &CardBankTape) -> &Buf {
    &cb.cards_vkq
}
