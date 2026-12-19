#[allow(unused_imports)]
use super::*;

impl WaterfallMesMoe {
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
        update_router_balance: bool,
    ) -> (f64, f64, f32) {
        self.zero_grad();
        let d = self.spec.d_model;
        let nl = self.spec.n_layers;
        let split_l = self.split_layer_idx();
        let n_prem = b * k;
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

        // 1. Premise Readers (`B * K` seats)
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
        let mut p_tapes: Vec<WfMesLayerTape> = Vec::with_capacity(nl);
        let mut xp = clone_buf(&xp0);
        for li in 0..split_l {
            let (xn, tp) =
                self.layers[li].forward_seq(&xp, n_prem, s_sh, true, update_router_balance);
            p_tapes.push(tp.unwrap());
            xp = xn;
        }
        let xp_mid = xp;
        let cb_mid = self
            .mid_emitter
            .emit_cards(&xp_mid, &xp0, &rec_feats, b, k, s_sh);

        let mut xp_hi = clone_buf(&xp_mid);
        for li in split_l..nl {
            let (xn, tp) =
                self.layers[li].forward_seq(&xp_hi, n_prem, s_sh, true, update_router_balance);
            p_tapes.push(tp.unwrap());
            xp_hi = xn;
        }
        let xp_top = xp_hi;
        let cb_top = self
            .top_emitter
            .emit_cards(&xp_top, &xp_mid, &rec_feats, b, k, s_sh);
        let ct_copy = self
            .copy_speller
            .emit_byte_keys(&xp_top, &d_prem_rgb, n_prem, s_sh);

        // 2. Chair Forward (`Stem -> Layers 0..split_l -> Mid -> Layers split_l..nl -> Top`)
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
        let (mut xc, st_stem_final, _) =
            self.stem_speller
                .spell_fwd(&xc0_pos, &ct_stem, b, k, s_tgt, k - 1, 0.0);

        let mut c_tapes: Vec<WfMesLayerTape> = Vec::with_capacity(nl);
        for li in 0..split_l {
            let (xn, tp) = self.layers[li].forward_seq(&xc, b, s_tgt, true, update_router_balance);
            c_tapes.push(tp.unwrap());
            xc = xn;
        }
        let xc_mid_base = xc;

        let ct_mid = self.mid_speller.convene(
            &xc_mid_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b,
            k,
            s_tgt,
            false,
            use_orth,
        );
        let (mut xc_hi, st_mid_final, _) =
            self.mid_speller
                .spell_fwd(&xc_mid_base, &ct_mid, b, k, s_tgt, k - 1, 0.0);

        for li in split_l..nl {
            let (xn, tp) =
                self.layers[li].forward_seq(&xc_hi, b, s_tgt, true, update_router_balance);
            c_tapes.push(tp.unwrap());
            xc_hi = xn;
        }
        let xc_top = xc_hi;

        let ct_top = self.top_speller.convene(
            &xc_top,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b,
            k,
            s_tgt,
            false,
            use_orth,
        );
        let (x_norm_f, rstd_f) =
            backend::rnn_batched_rmsnorm_fwd(&xc_top, &self.ln_f.w, 1, rows_pix, d, 1e-5);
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
            let (mut xcs, st_stem_s, _) =
                self.stem_speller
                    .spell_fwd(&xc0_pos, &ct_stem_s, b, k, s_tgt, k - 1, 0.0);
            let mut s_tapes: Vec<WfMesLayerTape> = Vec::with_capacity(nl);
            for li in 0..split_l {
                let (xn, tp) = self.layers[li].forward_seq(&xcs, b, s_tgt, true, false);
                s_tapes.push(tp.unwrap());
                xcs = xn;
            }
            let xcs_mid_base = xcs;
            let ct_mid_s = self.mid_speller.convene(
                &xcs_mid_base,
                &shuf_mid_vkq,
                &shuf_mid_gate,
                b,
                k,
                s_tgt,
                false,
                use_orth,
            );
            let (mut xcs_hi, st_mid_s, _) =
                self.mid_speller
                    .spell_fwd(&xcs_mid_base, &ct_mid_s, b, k, s_tgt, k - 1, 0.0);
            for li in split_l..nl {
                let (xn, tp) = self.layers[li].forward_seq(&xcs_hi, b, s_tgt, true, false);
                s_tapes.push(tp.unwrap());
                xcs_hi = xn;
            }
            let xcs_top = xcs_hi;
            let ct_top_s = self.top_speller.convene(
                &xcs_top,
                &shuf_top_vkq,
                &shuf_top_gate,
                b,
                k,
                s_tgt,
                false,
                use_orth,
            );
            let (x_norm_fs, rstd_fs) =
                backend::rnn_batched_rmsnorm_fwd(&xcs_top, &self.ln_f.w, 1, rows_pix, d, 1e-5);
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

                let mut dctx_top_s = Buf::zeros(rows_pix * self.spec.d_spell_top);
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
                let mut dx_cs = Buf::zeros(rows_pix * d);
                self.top_speller.backward_council(
                    &ct_top_s,
                    &shuf_top_vkq,
                    &shuf_top_gate,
                    &dctx_top_s,
                    &dmu_top_s,
                    &mut dx_cs,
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
                    &xcs_top,
                    &self.ln_f.w,
                    &rstd_fs,
                    &mut dx_cs,
                    &mut dm_lnf,
                    1,
                    rows_pix,
                    d,
                    1.0,
                );

                for li in (split_l..nl).rev() {
                    dx_cs = self.layers[li].backward_seq(&dx_cs, &s_tapes[li], false);
                }

                let mut dctx_mid_s = Buf::zeros(rows_pix * self.spec.d_spell_mid);
                let mut dmu_mid_s = Buf::zeros(b * k * s_tgt * D_BOARD);
                self.mid_speller.spell_bwd(
                    &dx_cs,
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
                self.mid_speller.backward_council(
                    &ct_mid_s,
                    &shuf_mid_vkq,
                    &shuf_mid_gate,
                    &dctx_mid_s,
                    &dmu_mid_s,
                    &mut dx_cs,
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

                for li in (0..split_l).rev() {
                    dx_cs = self.layers[li].backward_seq(&dx_cs, &s_tapes[li], false);
                }

                let mut dctx_stem_s = Buf::zeros(rows_pix * self.spec.d_spell_stem);
                let mut dmu_stem_s = Buf::zeros(b * k * s_tgt * D_BOARD);
                self.stem_speller.spell_bwd(
                    &dx_cs,
                    &ct_stem_s,
                    &st_stem_s,
                    &mut dctx_stem_s,
                    &mut dmu_stem_s,
                    b,
                    k,
                    s_tgt,
                    false,
                );
                let mut dx_dummy = Buf::zeros(rows_pix * d);
                self.stem_speller.backward_council(
                    &ct_stem_s,
                    &shuf_top_vkq,
                    &shuf_top_gate,
                    &dctx_stem_s,
                    &dmu_stem_s,
                    &mut dx_dummy,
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

        // 4. Real Progressive Backward + Light CFG `Mute` Calibration
        let mute_w = if enable_coop_hinge && (self.step & 3) == 3 {
            0.08f32
        } else {
            0.0f32
        };
        let eff_real_w = (real_final_weight - mute_w).max(0.30);

        let bk_buf = clone_buf(&ct_copy.byte_keys);
        let vb_buf = clone_buf(&ct_copy.valid_bytes);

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

        let mut dctx_top = Buf::zeros(rows_pix * self.spec.d_spell_top);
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
        let mut dx_c = Buf::uninit(rows_pix * d);
        backend::rnn_batched_rmsnorm_bwd(
            &dy_norm_f,
            &xc_top,
            &self.ln_f.w,
            &rstd_f,
            &mut dx_c,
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
            &mut dx_c,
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

        for li in (split_l..nl).rev() {
            dx_c = self.layers[li].backward_seq(&dx_c, &c_tapes[li], true);
        }

        let mut dctx_mid = Buf::zeros(rows_pix * self.spec.d_spell_mid);
        let mut dmu_mid = Buf::zeros(b * k * s_tgt * D_BOARD);
        self.mid_speller.spell_bwd(
            &dx_c,
            &ct_mid,
            &st_mid_final,
            &mut dctx_mid,
            &mut dmu_mid,
            b,
            k,
            s_tgt,
            true,
        );
        self.mid_speller.backward_council(
            &ct_mid,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            &dctx_mid,
            &dmu_mid,
            &mut dx_c,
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

        for li in (0..split_l).rev() {
            dx_c = self.layers[li].backward_seq(&dx_c, &c_tapes[li], true);
        }

        let mut dctx_stem = Buf::zeros(rows_pix * self.spec.d_spell_stem);
        let mut dmu_stem = Buf::zeros(b * k * s_tgt * D_BOARD);
        self.stem_speller.spell_bwd(
            &dx_c,
            &ct_stem,
            &st_stem_final,
            &mut dctx_stem,
            &mut dmu_stem,
            b,
            k,
            s_tgt,
            true,
        );
        let mut dx_c0_pos = dx_c;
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

        if mute_w > 0.0 {
            let mut xcm = clone_buf(&xc0_pos);
            let mut m_tapes: Vec<WfMesLayerTape> = Vec::with_capacity(nl);
            for li in 0..nl {
                let (xn, tp) = self.layers[li].forward_seq(&xcm, b, s_tgt, true, false);
                m_tapes.push(tp.unwrap());
                xcm = xn;
            }
            let (x_norm_fm, rstd_fm) =
                backend::rnn_batched_rmsnorm_fwd(&xcm, &self.ln_f.w, 1, rows_pix, d, 1e-5);
            let dummy_bk = Buf::zeros(1);
            let dy_m = self
                .rgb_subhead_loss_and_bwd(
                    &x_norm_fm, &d_rgb_tgt, &d_rgb_w, &dummy_bk, &dummy_bk, None, None, b, k,
                    s_tgt, l_sh_eff, k, inv_denom, mute_w, 0.0, true, true, true,
                )
                .unwrap();
            let mut dx_cm = Buf::uninit(rows_pix * d);
            backend::rnn_batched_rmsnorm_bwd(
                &dy_m,
                &xcm,
                &self.ln_f.w,
                &rstd_fm,
                &mut dx_cm,
                &mut self.ln_f.g,
                1,
                rows_pix,
                d,
                0.0,
            );
            for li in (0..nl).rev() {
                dx_cm = self.layers[li].backward_seq(&dx_cm, &m_tapes[li], true);
            }
            dx_c0_pos = backend::rnn_vec_add(&dx_c0_pos, &dx_cm);
        }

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

        // 5. Backprop Card + Copy-Key Gradients through Premise MES-MoE Readers
        let (dx_ptop_cards, dx_pmid_from_top) = self.top_emitter.backward_cards(
            &cb_top,
            &rec_feats,
            &dcards_top_vkq,
            &dcards_top_gate,
            b,
            k,
            s_sh,
        );
        let dx_ptop_copy =
            self.copy_speller
                .backward_byte_keys(&xp_top, &ct_copy, &dbyte_keys_real, n_prem, s_sh);
        let mut dx_p = backend::rnn_vec_add(&dx_ptop_cards, &dx_ptop_copy);

        for li in (split_l..nl).rev() {
            dx_p = self.layers[li].backward_seq(&dx_p, &p_tapes[li], true);
        }
        let (dx_pmid_from_mid, dx_p0_from_mid) = self.mid_emitter.backward_cards(
            &cb_mid,
            &rec_feats,
            &dcards_mid_vkq,
            &dcards_mid_gate,
            b,
            k,
            s_sh,
        );
        dx_p = backend::rnn_vec_add(&dx_p, &dx_pmid_from_top);
        dx_p = backend::rnn_vec_add(&dx_p, &dx_pmid_from_mid);

        for li in (0..split_l).rev() {
            dx_p = self.layers[li].backward_seq(&dx_p, &p_tapes[li], true);
        }
        dx_p = backend::rnn_vec_add(&dx_p, &dx_p0_from_mid);

        let mut dummy_role_g = Buf::zeros(d);
        backend::wf3_rgb_embed_conv4_bwd(
            &d_prem_rgb,
            &self.e_rgb.w,
            &self.conv_w.w,
            &dx_p,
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
}
