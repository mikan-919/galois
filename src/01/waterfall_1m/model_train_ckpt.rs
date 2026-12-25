#[allow(unused_imports)]
use super::*;

impl WaterfallCouncil1M {
    /// Full 3-Site Persistent Council Forward + Analytical Backward Step
    /// with Uncorked Co-op Detached-Chair `PragMI` Hinge (`tau_mi_nats = 0.55` nats = `0.79 BPB`)
    /// and 10% CFG Unconditional `Mute (wb = 0)` Calibration!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_step(
        &mut self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        row_mask_opt: Option<&[f32]>,
        b: usize,
        k: usize,
        l_sh_bytes: usize,
        l_tgt_bytes: usize,
        mid_stage_j: usize,
        enable_coop_hinge: bool,
        tau_mi_nats: f64,
    ) -> (f64, f64, f32) {
        self.zero_grad();
        let d = self.d_model;
        let n_prem = b * k;
        let dbgru_zero = Buf::zeros(3 * d);
        let use_orth = self.use_orth;

        let (prem_rgb_v, s_sh) = pack_premise_rgb_f32(prem_bk, n_prem, l_sh_bytes);
        let l_sh_eff = s_sh * 3;
        let (rgb_in_v, rgb_tgt_v, rgb_w_v, s_tgt, active_bytes) =
            pack_target_rgb_f32(tgt_x, tgt_y, row_mask_opt, b, l_tgt_bytes);
        let rows_pix = b * s_tgt;
        let inv_denom = 1.0f32 / active_bytes;

        let d_prem_rgb = Buf::from_slice(&prem_rgb_v);
        let d_rgb_in = Buf::from_slice(&rgb_in_v);
        let d_rgb_tgt = Buf::from_slice(&rgb_tgt_v);
        let d_rgb_w = Buf::from_slice(&rgb_w_v);
        let pos_dev = build_sinusoidal_pixel_pos_dev(b, s_tgt, d);
        let rec_feats = build_recency_feats_dev(k);

        // 1. Premise Byte-RGB Readers (`B * K` seats of `S_sh` pixels)
        let xp0 = backend::wf3_rgb_embed_conv4_fwd(
            &d_prem_rgb,
            &self.e_rgb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_zero,
            n_prem,
            s_sh,
            d,
        );
        let (xp1, p_tp0) = self.layers[0].forward_seq(xp0, n_prem, s_sh, &dbgru_zero);
        let (xp2, p_tp1) = self.layers[1].forward_seq(xp1, n_prem, s_sh, &dbgru_zero);
        let cb_mid = self
            .mid_emitter
            .emit_cards(&xp2, &p_tp1.x_in, &rec_feats, b, k, s_sh);
        let (xp3, p_tp2) = self.layers[2].forward_seq(xp2, n_prem, s_sh, &dbgru_zero);
        let (xp4, p_tp3) = self.layers[3].forward_seq(xp3, n_prem, s_sh, &dbgru_zero);
        let cb_top = self
            .top_emitter
            .emit_cards(&xp4, &p_tp1.x_mid, &rec_feats, b, k, s_sh);
        let ct_copy = self
            .copy_speller
            .emit_byte_keys(&xp4, &d_prem_rgb, n_prem, s_sh);

        // 2. Chair Stem + Sinusoidal Pixel Clock (`0` extra params) -> Site 1 (`stem_speller`) -> Layers 0..1 -> Site 2 (`mid_speller`) -> Layers 2..3 -> Site 3 (`top_speller`)
        let xc0_raw = backend::wf3_rgb_embed_conv4_fwd(
            &d_rgb_in,
            &self.e_rgb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_chair.w,
            b,
            s_tgt,
            d,
        );
        let xc0_pos = backend::rnn_vec_add(&xc0_raw, &pos_dev);

        let ct_stem = self.stem_speller.convene(
            &xc0_pos,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b,
            k,
            s_tgt,
            false,
            use_orth,
        );
        let (xc0, st_stem_final, _) =
            self.stem_speller
                .spell_fwd(&xc0_pos, &ct_stem, b, k, s_tgt, k - 1, 0.0);

        let (xc1, c_tp0) = self.layers[0].forward_seq(xc0, b, s_tgt, &dbgru_zero);
        let (xc2_base, c_tp1) = self.layers[1].forward_seq(xc1, b, s_tgt, &dbgru_zero);

        let ct_mid = self.mid_speller.convene(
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
            self.mid_speller
                .spell_fwd(&xc2_base, &ct_mid, b, k, s_tgt, k - 1, 0.0);

        let (xc3, c_tp2) = self.layers[2].forward_seq(xc2, b, s_tgt, &dbgru_zero);
        let (xc4, c_tp3) = self.layers[3].forward_seq(xc3, b, s_tgt, &dbgru_zero);

        let ct_top = self.top_speller.convene(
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
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_pix, d, 1e-5);

        let (y_final, st_top_final, _) =
            self.top_speller
                .spell_fwd(&x_norm_f, &ct_top, b, k, s_tgt, k - 1, 0.0);
        let j_sub = mid_stage_j.min(k - 1);
        let (y_sub, st_top_sub, _) = self
            .top_speller
            .spell_fwd(&x_norm_f, &ct_top, b, k, s_tgt, j_sub, 0.0);

        let mut loss_acc = Buf::zeros(8);
        let _ = self.rgb_subhead_loss_and_bwd(
            &y_final,
            &d_rgb_tgt,
            &d_rgb_w,
            &ct_copy.byte_keys,
            &ct_copy.valid_bytes,
            None,
            Some((&mut loss_acc, 0)),
            b,
            k,
            s_tgt,
            l_sh_eff,
            k,
            inv_denom,
            0.0,
            COPY_AUX_LAMBDA,
            false,
            false,
            false,
        );
        let _ = self.rgb_subhead_loss_and_bwd(
            &y_sub,
            &d_rgb_tgt,
            &d_rgb_w,
            &ct_copy.byte_keys,
            &ct_copy.valid_bytes,
            None,
            Some((&mut loss_acc, 1)),
            b,
            k,
            s_tgt,
            l_sh_eff,
            j_sub + 1,
            inv_denom,
            0.0,
            COPY_AUX_LAMBDA,
            false,
            false,
            false,
        );

        let mut dcards_mid_vkq = Buf::zeros(cb_mid.cards_vkq.len());
        let mut dcards_mid_gate = Buf::zeros(cb_mid.cards_gate.len());
        let mut dcards_top_vkq = Buf::zeros(cb_top.cards_vkq.len());
        let mut dcards_top_gate = Buf::zeros(cb_top.cards_gate.len());
        let mut dbyte_keys_real = Buf::zeros(ct_copy.byte_keys.len());

        // 3. Shuffled Counterfactual Council (`PragMI` Hinge)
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
            let shuf_byte_keys =
                backend::wf2_permute_cards_doc(&ct_copy.byte_keys, b, doc_shift, false);
            let shuf_valid_bytes =
                backend::wf2_permute_cards_doc(&ct_copy.valid_bytes, b, doc_shift, false);

            let ct_stem_s = self.stem_speller.convene(
                &xc0_pos,
                &shuf_top_vkq,
                &shuf_top_gate,
                b,
                k,
                s_tgt,
                false,
                use_orth,
            );
            let (xc0_s, st_stem_s, _) =
                self.stem_speller
                    .spell_fwd(&xc0_pos, &ct_stem_s, b, k, s_tgt, k - 1, 0.0);
            let (xc1_s, s_tp0) = self.layers[0].forward_seq(xc0_s, b, s_tgt, &dbgru_zero);
            let (xc2b_s, s_tp1) = self.layers[1].forward_seq(xc1_s, b, s_tgt, &dbgru_zero);

            let ct_mid_s = self.mid_speller.convene(
                &xc2b_s,
                &shuf_mid_vkq,
                &shuf_mid_gate,
                b,
                k,
                s_tgt,
                false,
                use_orth,
            );
            let (xc2_s, st_mid_s, _) =
                self.mid_speller
                    .spell_fwd(&xc2b_s, &ct_mid_s, b, k, s_tgt, k - 1, 0.0);
            let (xc3_s, s_tp2) = self.layers[2].forward_seq(xc2_s, b, s_tgt, &dbgru_zero);
            let (xc4_s, s_tp3) = self.layers[3].forward_seq(xc3_s, b, s_tgt, &dbgru_zero);

            let ct_top_s = self.top_speller.convene(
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
                backend::rnn_batched_rmsnorm_fwd(&xc4_s, &self.ln_f.w, 1, rows_pix, d, 1e-5);
            let (y_shuf, st_top_s, _) =
                self.top_speller
                    .spell_fwd(&x_norm_fs, &ct_top_s, b, k, s_tgt, k - 1, 0.0);

            let _ = self.rgb_subhead_loss_and_bwd(
                &y_shuf,
                &d_rgb_tgt,
                &d_rgb_w,
                &shuf_byte_keys,
                &shuf_valid_bytes,
                None,
                Some((&mut loss_acc, 2)),
                b,
                k,
                s_tgt,
                l_sh_eff,
                k,
                inv_denom,
                0.0,
                0.0,
                false,
                false,
                false,
            );
            let ls = backend::swarm_unpack_losses_f64(&loss_acc, 3);
            let c_real = ls[0];
            let c_shuf = ls[2];

            let lambda_mi = 0.42f32;
            if (c_shuf - c_real) < tau_mi_nats {
                let dy_shuf = self
                    .rgb_subhead_loss_and_bwd(
                        &y_shuf,
                        &d_rgb_tgt,
                        &d_rgb_w,
                        &shuf_byte_keys,
                        &shuf_valid_bytes,
                        None,
                        None,
                        b,
                        k,
                        s_tgt,
                        l_sh_eff,
                        k,
                        inv_denom,
                        -lambda_mi,
                        0.0,
                        false,
                        true,
                        false,
                    )
                    .unwrap();

                let mut dctx_top_s = Buf::zeros(rows_pix * self.d_spell_top);
                let mut dmu_top_s = Buf::zeros(b * k * s_tgt * D_BOARD);
                self.top_speller.spell_bwd(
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
                let mut dx_c4_s = Buf::zeros(rows_pix * d);
                self.top_speller.backward_council(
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

                let mut dm_lnf = Buf::zeros(d);
                backend::rnn_batched_rmsnorm_bwd(
                    &dy_shuf,
                    &xc4_s,
                    &self.ln_f.w,
                    &rstd_fs,
                    &mut dx_c4_s,
                    &mut dm_lnf,
                    1,
                    rows_pix,
                    d,
                    1.0,
                );
                let dx_c3_s = self.layers[3].backward_seq(dx_c4_s, &s_tp3, b, s_tgt, false);
                let dx_c2_s = self.layers[2].backward_seq(dx_c3_s, &s_tp2, b, s_tgt, false);

                let mut dctx_mid_s = Buf::zeros(rows_pix * self.d_spell_mid);
                let mut dmu_mid_s = Buf::zeros(b * k * s_tgt * D_BOARD);
                self.mid_speller.spell_bwd(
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
                let mut dx_c2b_s = dx_c2_s;
                self.mid_speller.backward_council(
                    &ct_mid_s,
                    &shuf_mid_vkq,
                    &shuf_mid_gate,
                    &dctx_mid_s,
                    &dmu_mid_s,
                    &mut dx_c2b_s,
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

                let dx_c1_s = self.layers[1].backward_seq(dx_c2b_s, &s_tp1, b, s_tgt, false);
                let dx_c0_s = self.layers[0].backward_seq(dx_c1_s, &s_tp0, b, s_tgt, false);

                let mut dctx_stem_s = Buf::zeros(rows_pix * self.d_spell_stem);
                let mut dmu_stem_s = Buf::zeros(b * k * s_tgt * D_BOARD);
                self.stem_speller.spell_bwd(
                    &dx_c0_s,
                    &ct_stem_s,
                    &st_stem_s,
                    &mut dctx_stem_s,
                    &mut dmu_stem_s,
                    b,
                    k,
                    s_tgt,
                    false,
                );
                let mut dx_c0p_dummy = Buf::zeros(rows_pix * d);
                self.stem_speller.backward_council(
                    &ct_stem_s,
                    &shuf_top_vkq,
                    &shuf_top_gate,
                    &dctx_stem_s,
                    &dmu_stem_s,
                    &mut dx_c0p_dummy,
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

        // 4. Real Progressive Backward + Light 2% CFG Unconditional `Mute (wb = 0)` Calibration
        let mute_w = if enable_coop_hinge && (self.step & 3) == 3 {
            0.08f32
        } else {
            0.0f32
        };
        let eff_real_w = (real_final_weight - mute_w).max(0.30);

        let byte_keys_ref = ct_copy.byte_keys.to_vec();
        let valid_bytes_ref = ct_copy.valid_bytes.to_vec();
        let bk_buf = Buf::from_slice(&byte_keys_ref);
        let vb_buf = Buf::from_slice(&valid_bytes_ref);

        let dy_final = self
            .rgb_subhead_loss_and_bwd(
                &y_final,
                &d_rgb_tgt,
                &d_rgb_w,
                &bk_buf,
                &vb_buf,
                Some(&mut dbyte_keys_real),
                None,
                b,
                k,
                s_tgt,
                l_sh_eff,
                k,
                inv_denom,
                eff_real_w,
                COPY_AUX_LAMBDA,
                false,
                true,
                true,
            )
            .unwrap();
        let dy_sub = self
            .rgb_subhead_loss_and_bwd(
                &y_sub,
                &d_rgb_tgt,
                &d_rgb_w,
                &bk_buf,
                &vb_buf,
                Some(&mut dbyte_keys_real),
                None,
                b,
                k,
                s_tgt,
                l_sh_eff,
                j_sub + 1,
                inv_denom,
                0.20,
                COPY_AUX_LAMBDA,
                false,
                true,
                true,
            )
            .unwrap();

        let mut dctx_top = Buf::zeros(rows_pix * self.d_spell_top);
        let mut dmu_top = Buf::zeros(b * k * s_tgt * D_BOARD);
        self.top_speller.spell_bwd(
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
        self.top_speller.spell_bwd(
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
        let mut dx_c4 = Buf::uninit(rows_pix * d);
        backend::rnn_batched_rmsnorm_bwd(
            &dy_norm_f,
            &xc4,
            &self.ln_f.w,
            &rstd_f,
            &mut dx_c4,
            &mut self.ln_f.g,
            1,
            rows_pix,
            d,
            0.0,
        );

        self.top_speller.backward_council(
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
            0.0,
            true,
        );

        let dx_c3 = self.layers[3].backward_seq(dx_c4, &c_tp3, b, s_tgt, true);
        let dx_c2 = self.layers[2].backward_seq(dx_c3, &c_tp2, b, s_tgt, true);

        let mut dctx_mid = Buf::zeros(rows_pix * self.d_spell_mid);
        let mut dmu_mid = Buf::zeros(b * k * s_tgt * D_BOARD);
        self.mid_speller.spell_bwd(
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
        self.mid_speller.backward_council(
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
            0.0,
            true,
        );

        let dx_c1 = self.layers[1].backward_seq(dx_c2_base, &c_tp1, b, s_tgt, true);
        let dx_c0 = self.layers[0].backward_seq(dx_c1, &c_tp0, b, s_tgt, true);

        let mut dctx_stem = Buf::zeros(rows_pix * self.d_spell_stem);
        let mut dmu_stem = Buf::zeros(b * k * s_tgt * D_BOARD);
        self.stem_speller.spell_bwd(
            &dx_c0,
            &ct_stem,
            &st_stem_final,
            &mut dctx_stem,
            &mut dmu_stem,
            b,
            k,
            s_tgt,
            true,
        );

        let mut dx_c0_pos = dx_c0;
        self.stem_speller.backward_council(
            &ct_stem,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            &dctx_stem,
            &dmu_stem,
            &mut dx_c0_pos,
            &mut dcards_top_vkq,
            &mut dcards_top_gate,
            b,
            k,
            s_tgt,
            false,
            use_orth,
            0.0,
            true,
        );

        // Optional Light CFG Unconditional `Mute (wb = 0, g_copy = 0)` pass through all 4 Chair layers!
        if mute_w > 0.0 {
            let mut xc0_m = Buf::uninit(xc0_pos.len());
            xc0_m.copy_range_from(0, &xc0_pos, 0, xc0_pos.len());
            let (xc1_m, m_tp0) = self.layers[0].forward_seq(xc0_m, b, s_tgt, &dbgru_zero);
            let (xc2_m, m_tp1) = self.layers[1].forward_seq(xc1_m, b, s_tgt, &dbgru_zero);
            let (xc3_m, m_tp2) = self.layers[2].forward_seq(xc2_m, b, s_tgt, &dbgru_zero);
            let (xc4_m, m_tp3) = self.layers[3].forward_seq(xc3_m, b, s_tgt, &dbgru_zero);
            let (x_norm_fm, rstd_fm) =
                backend::rnn_batched_rmsnorm_fwd(&xc4_m, &self.ln_f.w, 1, rows_pix, d, 1e-5);
            let dummy_bk = Buf::zeros(1);
            let dy_m = self
                .rgb_subhead_loss_and_bwd(
                    &x_norm_fm, &d_rgb_tgt, &d_rgb_w, &dummy_bk, &dummy_bk, None, None, b, k,
                    s_tgt, l_sh_eff, k, inv_denom, mute_w, 0.0, true, true, true,
                )
                .unwrap();
            let mut dx_c4_m = Buf::uninit(rows_pix * d);
            backend::rnn_batched_rmsnorm_bwd(
                &dy_m,
                &xc4_m,
                &self.ln_f.w,
                &rstd_fm,
                &mut dx_c4_m,
                &mut self.ln_f.g,
                1,
                rows_pix,
                d,
                0.0,
            );
            let dx_c3_m = self.layers[3].backward_seq(dx_c4_m, &m_tp3, b, s_tgt, true);
            let dx_c2_m = self.layers[2].backward_seq(dx_c3_m, &m_tp2, b, s_tgt, true);
            let dx_c1_m = self.layers[1].backward_seq(dx_c2_m, &m_tp1, b, s_tgt, true);
            let dx_c0_m = self.layers[0].backward_seq(dx_c1_m, &m_tp0, b, s_tgt, true);
            dx_c0_pos = backend::rnn_vec_add(&dx_c0_pos, &dx_c0_m);
        }

        // `pos_dev` is constant -> dx_c0_raw == dx_c0_pos!
        backend::wf3_rgb_embed_conv4_bwd(
            &d_rgb_in,
            &self.e_rgb.w,
            &self.conv_w.w,
            &dx_c0_pos,
            &mut self.e_rgb.g,
            &mut self.conv_w.g,
            &mut self.conv_b.g,
            &mut self.role_chair.g,
            b,
            s_tgt,
            d,
        );

        // 5. Backprop Card + Copy-Key Gradients through Premise Byte-RGB Readers!
        let (dx_p4_cards, dx_p1_mid_from_top) = self.top_emitter.backward_cards(
            &cb_top,
            &rec_feats,
            &dcards_top_vkq,
            &dcards_top_gate,
            b,
            k,
            s_sh,
        );
        let dx_p4_copy =
            self.copy_speller
                .backward_byte_keys(&xp4, &ct_copy, &dbyte_keys_real, n_prem, s_sh);
        let dx_p4 = backend::rnn_vec_add(&dx_p4_cards, &dx_p4_copy);
        let dx_p3 = self.layers[3].backward_seq(dx_p4, &p_tp3, n_prem, s_sh, true);
        let dx_p2_from_3 = self.layers[2].backward_seq(dx_p3, &p_tp2, n_prem, s_sh, true);

        let (dx_p2_from_mid, dx_p1_in_from_mid) = self.mid_emitter.backward_cards(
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
            let d_ffn = l1.d_ffn;
            let mut dffn_act = Buf::uninit(rows_prem * d_ffn);
            backend::rnn_batched_linear_bwd(
                &dx_p1_cur,
                &p_tp1.ffn_act,
                &l1.w_down.w,
                Some(&mut dffn_act),
                &mut l1.w_down.g,
                1,
                rows_prem,
                d_ffn,
                d,
                0.0,
            );
            let dffn_gu = backend::rnn_swiglu_bwd(&p_tp1.ffn_gu, &dffn_act, rows_prem, d_ffn);
            let mut dx_norm2 = Buf::uninit(rows_prem * d);
            backend::rnn_batched_linear_bwd(
                &dffn_gu,
                &p_tp1.x_norm2,
                &l1.w_up.w,
                Some(&mut dx_norm2),
                &mut l1.w_up.g,
                1,
                rows_prem,
                d,
                2 * d_ffn,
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
                d,
                1.0,
            );

            dx_p1_cur = backend::rnn_vec_add(&dx_p1_cur, &dx_p1_mid_from_top);

            let mut dh_out = Buf::uninit(rows_prem * d);
            backend::rnn_batched_linear_bwd(
                &dx_p1_cur,
                &p_tp1.gru_tape.h_out,
                &l1.w_o.w,
                Some(&mut dh_out),
                &mut l1.w_o.g,
                1,
                rows_prem,
                d,
                d,
                0.0,
            );
            let dwx = backend::extrap_gru_scan_d_bwd_fast(
                &l1.r_gru.w,
                &p_tp1.gru_tape,
                &dh_out,
                Some((&mut l1.r_gru.g, &mut l1.b_gru.g)),
                n_prem,
                s_sh,
                d,
            );
            let mut dx_norm1 = Buf::uninit(rows_prem * d);
            backend::rnn_batched_linear_bwd(
                &dwx,
                &p_tp1.x_norm1,
                &l1.w_x.w,
                Some(&mut dx_norm1),
                &mut l1.w_x.g,
                1,
                rows_prem,
                d,
                3 * d,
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
                d,
                1.0,
            );
        }

        let dx_p1 = backend::rnn_vec_add(&dx_p1_cur, &dx_p1_in_from_mid);
        let dx_p0 = self.layers[0].backward_seq(dx_p1, &p_tp0, n_prem, s_sh, true);
        let mut dummy_role_g = Buf::zeros(d);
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
            d,
        );

        let act_vec = ct_top.act_stages.to_vec();
        let act_sum: f64 = act_vec.iter().map(|&v| v as f64).sum();
        let g_mean = (act_sum / ((b * k.max(1) * s_tgt).max(1) as f64)) as f32;

        (
            ce_real / std::f64::consts::LN_2,
            (ce_shuf - ce_real) / std::f64::consts::LN_2,
            g_mean,
        )
    }

    pub fn step_opt(&mut self, lr: f32, step_bytes: usize, muon_mult: f32, wd: f32) {
        self.step += 1;
        let d = self.d_model;
        let dtau = ((step_bytes as f32) / (self.ref_step_bytes as f32)).clamp(0.125, 16.0);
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

            let mut adam_descs = Vec::with_capacity(80);
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.e_rgb.w,
                &self.e_rgb.g,
                &mut self.e_rgb.m,
                &mut self.e_rgb.v,
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.conv_w.w,
                &self.conv_w.g,
                &mut self.conv_w.m,
                &mut self.conv_w.v,
                lr * 1.4 * lr_dt,
                scale_wd(wd * 0.5),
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
                lr * 1.4 * lr_dt,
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
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.c_g.w,
                &self.c_g.g,
                &mut self.c_g.m,
                &mut self.c_g.v,
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.gamma_gb.w,
                &self.gamma_gb.g,
                &mut self.gamma_gb.m,
                &mut self.gamma_gb.v,
                lr * 1.4 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.w_r.w,
                &self.w_r.g,
                &mut self.w_r.m,
                &mut self.w_r.v,
                lr * 1.6 * lr_dt,
                scale_wd(wd),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.w_g.w,
                &self.w_g.g,
                &mut self.w_g.m,
                &mut self.w_g.v,
                lr * 1.6 * lr_dt,
                scale_wd(wd),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.w_b.w,
                &self.w_b.g,
                &mut self.w_b.m,
                &mut self.w_b.v,
                lr * 1.6 * lr_dt,
                scale_wd(wd),
                0,
            ));

            for em in [&mut self.mid_emitter, &mut self.top_emitter] {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut em.slot_emb.w,
                    &em.slot_emb.g,
                    &mut em.slot_emb.m,
                    &mut em.slot_emb.v,
                    lr * 1.6 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut em.w_rec.w,
                    &em.w_rec.g,
                    &mut em.w_rec.m,
                    &mut em.w_rec.v,
                    lr * 1.6 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut em.ln_card.w,
                    &em.ln_card.g,
                    &mut em.ln_card.m,
                    &mut em.ln_card.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut em.w_vkq.w,
                    &em.w_vkq.g,
                    &mut em.w_vkq.m,
                    &mut em.w_vkq.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut em.w_gate.w,
                    &em.w_gate.g,
                    &mut em.w_gate.m,
                    &mut em.w_gate.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
            }
            for sp in [
                &mut self.stem_speller,
                &mut self.mid_speller,
                &mut self.top_speller,
            ] {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.pos_emb16.w,
                    &sp.pos_emb16.g,
                    &mut sp.pos_emb16.m,
                    &mut sp.pos_emb16.v,
                    lr * 1.5 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.ln_chair.w,
                    &sp.ln_chair.g,
                    &mut sp.ln_chair.m,
                    &mut sp.ln_chair.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.w_qu.w,
                    &sp.w_qu.g,
                    &mut sp.w_qu.m,
                    &mut sp.w_qu.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.bias5.w,
                    &sp.bias5.g,
                    &mut sp.bias5.m,
                    &mut sp.bias5.v,
                    lr * 2.0 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.b_ctx.w,
                    &sp.b_ctx.g,
                    &mut sp.b_ctx.m,
                    &mut sp.b_ctx.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.w_ev.w,
                    &sp.w_ev.g,
                    &mut sp.w_ev.m,
                    &mut sp.w_ev.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.gamma.w,
                    &sp.gamma.g,
                    &mut sp.gamma.m,
                    &mut sp.gamma.v,
                    lr * 1.8 * lr_dt,
                    0.0,
                    0,
                ));
            }
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.scale_q_rgb.w,
                &self.copy_speller.scale_q_rgb.g,
                &mut self.copy_speller.scale_q_rgb.m,
                &mut self.copy_speller.scale_q_rgb.v,
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.bias_q_rgb.w,
                &self.copy_speller.bias_q_rgb.g,
                &mut self.copy_speller.bias_q_rgb.m,
                &mut self.copy_speller.bias_q_rgb.v,
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.w_gate_r.w,
                &self.copy_speller.w_gate_r.g,
                &mut self.copy_speller.w_gate_r.m,
                &mut self.copy_speller.w_gate_r.v,
                lr * 2.0 * lr_dt,
                scale_wd(wd * 0.25),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.w_gate_g.w,
                &self.copy_speller.w_gate_g.g,
                &mut self.copy_speller.w_gate_g.m,
                &mut self.copy_speller.w_gate_g.v,
                lr * 2.0 * lr_dt,
                scale_wd(wd * 0.25),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.w_gate_b.w,
                &self.copy_speller.w_gate_b.g,
                &mut self.copy_speller.w_gate_b.m,
                &mut self.copy_speller.w_gate_b.v,
                lr * 2.0 * lr_dt,
                scale_wd(wd * 0.25),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.b_gate_rgb.w,
                &self.copy_speller.b_gate_rgb.g,
                &mut self.copy_speller.b_gate_rgb.m,
                &mut self.copy_speller.b_gate_rgb.v,
                lr * 2.0 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.seat_bias.w,
                &self.copy_speller.seat_bias.g,
                &mut self.copy_speller.seat_bias.m,
                &mut self.copy_speller.seat_bias.v,
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));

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
                    scale_wd(wd * 0.25),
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

            let nm_lr = lr * muon_mult.max(0.5);
            let ffn_down_scale = ((d as f32) / (self.d_ffn as f32)).sqrt().min(1.0);
            let nm_lr_down = nm_lr * ffn_down_scale;
            let dtau_vec = vec![dtau; nl];
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &wx_p,
                &wx_g,
                &wx_m,
                &wx_v,
                &dtau_vec,
                3 * d,
                d,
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
                d,
                d,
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
                d,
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
                d,
                self.d_ffn,
                nm_lr_down,
                nm_lr_down,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );

            let dtau_1 = [dtau];
            for sp in [
                &mut self.stem_speller,
                &mut self.mid_speller,
                &mut self.top_speller,
            ] {
                let dsp = sp.d_spell;
                let sp_out_scale = ((d as f32) / (dsp as f32)).sqrt().min(1.0);
                backend::rc_muon_step_multi_dtau_clipped_ex(
                    &[sp.w_ctx.w.as_mut_ptr()],
                    &[sp.w_ctx.g.as_ptr()],
                    &[sp.w_ctx.m.as_mut_ptr()],
                    &[sp.w_ctx.v.as_mut_ptr()],
                    &dtau_1,
                    dsp,
                    d,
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
                    &[sp.w_out.w.as_mut_ptr()],
                    &[sp.w_out.g.as_ptr()],
                    &[sp.w_out.m.as_mut_ptr()],
                    &[sp.w_out.v.as_mut_ptr()],
                    &dtau_1,
                    d,
                    dsp,
                    nm_lr * sp_out_scale,
                    nm_lr * sp_out_scale,
                    wd,
                    self.rc_mode,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
            }
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.copy_speller.w_k_cur.w.as_mut_ptr()],
                &[self.copy_speller.w_k_cur.g.as_ptr()],
                &[self.copy_speller.w_k_cur.m.as_mut_ptr()],
                &[self.copy_speller.w_k_cur.v.as_mut_ptr()],
                &dtau_1,
                3 * D_COPY,
                d,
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
                &[self.copy_speller.w_k_prev.w.as_mut_ptr()],
                &[self.copy_speller.w_k_prev.g.as_ptr()],
                &[self.copy_speller.w_k_prev.m.as_mut_ptr()],
                &[self.copy_speller.w_k_prev.v.as_mut_ptr()],
                &dtau_1,
                D_COPY,
                d,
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
                &[self.copy_speller.w_q.w.as_mut_ptr()],
                &[self.copy_speller.w_q.g.as_ptr()],
                &[self.copy_speller.w_q.m.as_mut_ptr()],
                &[self.copy_speller.w_q.v.as_mut_ptr()],
                &dtau_1,
                D_COPY,
                d,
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
        fs::create_dir_all(dir)?;
        let path = format!("{}/{}_waterfall_1m.bin", dir, tag);
        let tmp_path = format!("{}.tmp", path);
        let mut f = File::create(&tmp_path)?;
        f.write_all(b"GALWF1M4")?;
        f.write_all(&((if self.d_model == 256 { 1u32 } else { 0u32 }).to_le_bytes()))?;
        f.write_all(&((self.step as u64).to_le_bytes()))?;
        f.write_all(&(val_bpb.to_le_bytes()))?;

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
        for em in [&self.mid_emitter, &self.top_emitter] {
            write_buf(&mut f, &em.slot_emb.w)?;
            write_buf(&mut f, &em.w_rec.w)?;
            write_buf(&mut f, &em.ln_card.w)?;
            write_buf(&mut f, &em.w_vkq.w)?;
            write_buf(&mut f, &em.w_gate.w)?;
        }
        for sp in [&self.stem_speller, &self.mid_speller, &self.top_speller] {
            write_buf(&mut f, &sp.pos_emb16.w)?;
            write_buf(&mut f, &sp.ln_chair.w)?;
            write_buf(&mut f, &sp.w_qu.w)?;
            write_buf(&mut f, &sp.bias5.w)?;
            write_buf(&mut f, &sp.w_ctx.w)?;
            write_buf(&mut f, &sp.b_ctx.w)?;
            write_buf(&mut f, &sp.w_ev.w)?;
            write_buf(&mut f, &sp.w_out.w)?;
            write_buf(&mut f, &sp.gamma.w)?;
        }
        write_buf(&mut f, &self.copy_speller.w_k_cur.w)?;
        write_buf(&mut f, &self.copy_speller.w_k_prev.w)?;
        write_buf(&mut f, &self.copy_speller.w_q.w)?;
        write_buf(&mut f, &self.copy_speller.scale_q_rgb.w)?;
        write_buf(&mut f, &self.copy_speller.bias_q_rgb.w)?;
        write_buf(&mut f, &self.copy_speller.w_gate_r.w)?;
        write_buf(&mut f, &self.copy_speller.w_gate_g.w)?;
        write_buf(&mut f, &self.copy_speller.w_gate_b.w)?;
        write_buf(&mut f, &self.copy_speller.b_gate_rgb.w)?;
        write_buf(&mut f, &self.copy_speller.seat_bias.w)?;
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
        fs::rename(&tmp_path, &path)?;
        Ok(())
    }

    pub fn load_checkpoint(
        dir: &str,
        tag: &str,
        ref_step_bytes: usize,
    ) -> io::Result<(Self, usize, f64)> {
        let path = format!("{}/{}_waterfall_1m.bin", dir, tag);
        let mut f = File::open(&path)?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != b"GALWF1M4" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid GALWF1M4 magic",
            ));
        }
        let mut b4 = [0u8; 4];
        f.read_exact(&mut b4)?;
        let scale_3m = u32::from_le_bytes(b4) != 0;
        let mut b8 = [0u8; 8];
        f.read_exact(&mut b8)?;
        let step = u64::from_le_bytes(b8) as usize;
        f.read_exact(&mut b8)?;
        let val_bpb = f64::from_le_bytes(b8);

        let mut model = Self::new_scaled(scale_3m, ref_step_bytes, 42);
        model.step = step;
        model.tau_data_cum = 0.0;

        let read_into = |file: &mut File, buf: &mut Buf| -> io::Result<()> {
            let mut lb = [0u8; 8];
            file.read_exact(&mut lb)?;
            let len = u64::from_le_bytes(lb) as usize;
            if len != buf.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "GALWF1M4 tensor len mismatch",
                ));
            }
            let mut v = vec![0.0f32; len];
            let bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 4) };
            file.read_exact(bytes)?;
            *buf = Buf::from_slice(&v);
            Ok(())
        };

        read_into(&mut f, &mut model.e_rgb.w)?;
        read_into(&mut f, &mut model.conv_w.w)?;
        read_into(&mut f, &mut model.conv_b.w)?;
        read_into(&mut f, &mut model.role_chair.w)?;
        read_into(&mut f, &mut model.ln_f.w)?;
        read_into(&mut f, &mut model.c_r.w)?;
        read_into(&mut f, &mut model.c_g.w)?;
        read_into(&mut f, &mut model.gamma_gb.w)?;
        read_into(&mut f, &mut model.w_r.w)?;
        read_into(&mut f, &mut model.w_g.w)?;
        read_into(&mut f, &mut model.w_b.w)?;
        for em in [&mut model.mid_emitter, &mut model.top_emitter] {
            read_into(&mut f, &mut em.slot_emb.w)?;
            read_into(&mut f, &mut em.w_rec.w)?;
            read_into(&mut f, &mut em.ln_card.w)?;
            read_into(&mut f, &mut em.w_vkq.w)?;
            read_into(&mut f, &mut em.w_gate.w)?;
        }
        for sp in [
            &mut model.stem_speller,
            &mut model.mid_speller,
            &mut model.top_speller,
        ] {
            read_into(&mut f, &mut sp.pos_emb16.w)?;
            read_into(&mut f, &mut sp.ln_chair.w)?;
            read_into(&mut f, &mut sp.w_qu.w)?;
            read_into(&mut f, &mut sp.bias5.w)?;
            read_into(&mut f, &mut sp.w_ctx.w)?;
            read_into(&mut f, &mut sp.b_ctx.w)?;
            read_into(&mut f, &mut sp.w_ev.w)?;
            read_into(&mut f, &mut sp.w_out.w)?;
            read_into(&mut f, &mut sp.gamma.w)?;
        }
        read_into(&mut f, &mut model.copy_speller.w_k_cur.w)?;
        read_into(&mut f, &mut model.copy_speller.w_k_prev.w)?;
        read_into(&mut f, &mut model.copy_speller.w_q.w)?;
        read_into(&mut f, &mut model.copy_speller.scale_q_rgb.w)?;
        read_into(&mut f, &mut model.copy_speller.bias_q_rgb.w)?;
        read_into(&mut f, &mut model.copy_speller.w_gate_r.w)?;
        read_into(&mut f, &mut model.copy_speller.w_gate_g.w)?;
        read_into(&mut f, &mut model.copy_speller.w_gate_b.w)?;
        read_into(&mut f, &mut model.copy_speller.b_gate_rgb.w)?;
        read_into(&mut f, &mut model.copy_speller.seat_bias.w)?;
        for l in &mut model.layers {
            read_into(&mut f, &mut l.ln1.w)?;
            read_into(&mut f, &mut l.w_x.w)?;
            read_into(&mut f, &mut l.r_gru.w)?;
            read_into(&mut f, &mut l.b_gru.w)?;
            read_into(&mut f, &mut l.w_o.w)?;
            read_into(&mut f, &mut l.ln2.w)?;
            read_into(&mut f, &mut l.w_up.w)?;
            read_into(&mut f, &mut l.w_down.w)?;
        }
        Ok((model, step, val_bpb))
    }

    /// Batched Exact Joint-Pixel Byte-RGB Multi-Turn / Multi-Seat Council Generation (`3` UTF-8 bytes per step, ZERO tokenizer!).
    /// Evaluates exact joint intra-pixel log-likelihood `log P(r) + log P(g|r) + log P(b|r,g)` over Top-6 R x Top-3 G
    /// under strict RFC-3629 incremental UTF-8 state legality + optional Council PMI (`Real - Mute`) + 6-byte anti-repeat.
    pub fn generate_batch_raw_seats(
        &self,
        seat_batches: &[Vec<Vec<u8>>],
        l_sh_bytes: usize,
        max_pixels: usize,
        pmi_lambda: f32,
        early_exit_tau: f32,
    ) -> Vec<(String, bool, bool, f64)> {
        self.generate_batch_raw_seats_scored(
            seat_batches,
            l_sh_bytes,
            max_pixels,
            pmi_lambda,
            early_exit_tau,
            0.0,
        )
        .into_iter()
        .map(|(txt, eos, utf8, spk, _lp)| (txt, eos, utf8, spk))
        .collect()
    }
}
