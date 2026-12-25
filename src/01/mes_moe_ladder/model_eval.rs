#[allow(unused_imports)]
use super::*;

impl WaterfallMesMoe {
    #[allow(clippy::too_many_arguments)]
    pub fn eval_masked_bpb(
        &self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        row_mask_opt: Option<&[f32]>,
        b: usize,
        k: usize,
        l_sh_bytes: usize,
        l_tgt_bytes: usize,
        fixed_stage_j: Option<usize>,
        early_exit_tau: f32,
        mute: bool,
    ) -> (f64, f32, f64) {
        let d = self.spec.d_model;
        let k_use = k.max(1);
        let n_prem = b * k_use;
        let split_l = self.split_layer_idx();
        let (rgb_in_v, rgb_tgt_v, rgb_w_v, s_tgt, active_bytes) =
            pack_target_rgb_f32(tgt_x, tgt_y, row_mask_opt, b, l_tgt_bytes);
        let rows_pix = b * s_tgt;
        let d_rgb_in = Buf::from_slice(&rgb_in_v);
        let d_rgb_tgt = Buf::from_slice(&rgb_tgt_v);
        let d_rgb_w = Buf::from_slice(&rgb_w_v);
        let pos_dev = build_sinusoidal_pixel_pos_dev(b, s_tgt, d);
        let inv_denom = 1.0f32 / active_bytes;
        let st_j = fixed_stage_j.unwrap_or(k_use - 1).min(k_use - 1);

        let (
            cards_mid_vkq,
            cards_mid_gate,
            cards_top_vkq,
            cards_top_gate,
            byte_keys,
            valid_bytes,
            l_sh_eff,
        ) = if mute {
            (
                Buf::zeros(n_prem * N_CARDS * 192),
                Buf::zeros(n_prem * N_CARDS * 3),
                Buf::zeros(n_prem * N_CARDS * 192),
                Buf::zeros(n_prem * N_CARDS * 3),
                Buf::zeros(1),
                Buf::zeros(1),
                l_sh_bytes.max(3),
            )
        } else {
            let (prem_rgb_v, s_sh) = pack_premise_rgb_f32(prem_bk, n_prem, l_sh_bytes);
            let d_prem_rgb = Buf::from_slice(&prem_rgb_v);
            let rec_feats = build_recency_feats_dev(k_use);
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
            let mut xp = clone_buf(&xp0);
            for li in 0..split_l {
                let (xn, _) = self.layers[li].forward_seq(&xp, n_prem, s_sh, false, false);
                xp = xn;
            }
            let xp_mid = xp;
            let cb_mid = self
                .mid_emitter
                .emit_cards(&xp_mid, &xp0, &rec_feats, b, k_use, s_sh);
            let mut xp_hi = clone_buf(&xp_mid);
            for li in split_l..self.spec.n_layers {
                let (xn, _) = self.layers[li].forward_seq(&xp_hi, n_prem, s_sh, false, false);
                xp_hi = xn;
            }
            let cb_top = self
                .top_emitter
                .emit_cards(&xp_hi, &xp_mid, &rec_feats, b, k_use, s_sh);
            let ct_copy = self
                .copy_speller
                .emit_byte_keys(&xp_hi, &d_prem_rgb, n_prem, s_sh);
            (
                cb_mid.cards_vkq,
                cb_mid.cards_gate,
                cb_top.cards_vkq,
                cb_top.cards_gate,
                ct_copy.byte_keys,
                ct_copy.valid_bytes,
                s_sh * 3,
            )
        };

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
            &cards_top_vkq,
            &cards_top_gate,
            b,
            k_use,
            s_tgt,
            mute,
            self.use_orth,
        );
        let (mut xc, _, _) =
            self.stem_speller
                .spell_fwd(&xc0_pos, &ct_stem, b, k_use, s_tgt, st_j, early_exit_tau);

        for li in 0..split_l {
            let (xn, _) = self.layers[li].forward_seq(&xc, b, s_tgt, false, false);
            xc = xn;
        }
        let ct_mid = self.mid_speller.convene(
            &xc,
            &cards_mid_vkq,
            &cards_mid_gate,
            b,
            k_use,
            s_tgt,
            mute,
            self.use_orth,
        );
        let (mut xc_hi, _, _) =
            self.mid_speller
                .spell_fwd(&xc, &ct_mid, b, k_use, s_tgt, st_j, early_exit_tau);

        for li in split_l..self.spec.n_layers {
            let (xn, _) = self.layers[li].forward_seq(&xc_hi, b, s_tgt, false, false);
            xc_hi = xn;
        }
        let ct_top = self.top_speller.convene(
            &xc_hi,
            &cards_top_vkq,
            &cards_top_gate,
            b,
            k_use,
            s_tgt,
            mute,
            self.use_orth,
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc_hi, &self.ln_f.w, 1, rows_pix, d, 1e-5);
        let (y_res, _, avg_spk) =
            self.top_speller
                .spell_fwd(&x_norm_f, &ct_top, b, k_use, s_tgt, st_j, early_exit_tau);

        let (h_g, h_b) = backend::wf3_rgb_autoreg_cond_fwd(
            &y_res,
            &d_rgb_tgt,
            &self.c_r.w,
            &self.c_g.w,
            &self.gamma_gb.w,
            rows_pix,
            d,
        );
        let logits_r =
            backend::rnn_batched_linear_fwd(&y_res, &self.w_r.w, 1, rows_pix, d, VOCAB_PAD);
        let logits_g =
            backend::rnn_batched_linear_fwd(&h_g, &self.w_g.w, 1, rows_pix, d, VOCAB_PAD);
        let logits_b =
            backend::rnn_batched_linear_fwd(&h_b, &self.w_b.w, 1, rows_pix, d, VOCAB_PAD);
        let q_r = backend::rnn_batched_linear_fwd(
            &y_res,
            &self.copy_speller.w_q.w,
            1,
            rows_pix,
            d,
            D_COPY,
        );
        let q_g =
            backend::rnn_batched_linear_fwd(&h_g, &self.copy_speller.w_q.w, 1, rows_pix, d, D_COPY);
        let q_b =
            backend::rnn_batched_linear_fwd(&h_b, &self.copy_speller.w_q.w, 1, rows_pix, d, D_COPY);
        let gl_r = backend::rnn_batched_linear_fwd(
            &y_res,
            &self.copy_speller.w_gate_r.w,
            1,
            rows_pix,
            d,
            1,
        );
        let gl_g =
            backend::rnn_batched_linear_fwd(&h_g, &self.copy_speller.w_gate_g.w, 1, rows_pix, d, 1);
        let gl_b =
            backend::rnn_batched_linear_fwd(&h_b, &self.copy_speller.w_gate_b.w, 1, rows_pix, d, 1);

        let mut loss_acc = Buf::zeros(4);
        for (c_ch, lg, qr, gl) in [
            (0usize, &logits_r, &q_r, &gl_r),
            (1usize, &logits_g, &q_g, &gl_g),
            (2usize, &logits_b, &q_b, &gl_b),
        ] {
            let _ = backend::wf3_ptr_gen_ce_bwd(
                lg,
                &d_rgb_tgt,
                Some(&d_rgb_w),
                qr,
                gl,
                &self.copy_speller.scale_q_rgb.w,
                &self.copy_speller.bias_q_rgb.w,
                &self.copy_speller.b_gate_rgb.w,
                &self.copy_speller.seat_bias.w,
                &byte_keys,
                &valid_bytes,
                Some((&mut loss_acc, 0)),
                None,
                None,
                None,
                None,
                None,
                b,
                k_use,
                s_tgt,
                l_sh_eff,
                st_j + 1,
                VOCAB_PAD,
                c_ch,
                inv_denom,
                0.0,
                0.0,
                mute,
                false,
            );
        }

        let ce_nats = backend::swarm_unpack_losses_f64(&loss_acc, 1)[0];
        let bpb = ce_nats / std::f64::consts::LN_2;
        let gate_mean = if mute {
            0.0
        } else {
            let act_vec = ct_top.act_stages.to_vec();
            let sum: f64 = act_vec.iter().map(|&v| v as f64).sum();
            (sum / ((b * k_use * s_tgt).max(1) as f64)) as f32
        };
        (bpb, gate_mean, if mute { 0.0 } else { avg_spk })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_pure_objective_nats(
        &self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        b: usize,
        k: usize,
        l_sh_bytes: usize,
        l_tgt_bytes: usize,
        mid_stage_j: usize,
    ) -> f64 {
        let d = self.spec.d_model;
        let n_prem = b * k;
        let split_l = self.split_layer_idx();
        let (prem_rgb_v, s_sh) = pack_premise_rgb_f32(prem_bk, n_prem, l_sh_bytes);
        let l_sh_eff = s_sh * 3;
        let (rgb_in_v, rgb_tgt_v, rgb_w_v, s_tgt, active_bytes) =
            pack_target_rgb_f32(tgt_x, tgt_y, None, b, l_tgt_bytes);
        let rows_pix = b * s_tgt;
        let inv_denom = 1.0f32 / active_bytes;

        let d_prem_rgb = Buf::from_slice(&prem_rgb_v);
        let d_rgb_in = Buf::from_slice(&rgb_in_v);
        let d_rgb_tgt = Buf::from_slice(&rgb_tgt_v);
        let d_rgb_w = Buf::from_slice(&rgb_w_v);
        let pos_dev = build_sinusoidal_pixel_pos_dev(b, s_tgt, d);
        let rec_feats = build_recency_feats_dev(k);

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
        let mut xp = clone_buf(&xp0);
        for li in 0..split_l {
            let (xn, _) = self.layers[li].forward_seq(&xp, n_prem, s_sh, false, false);
            xp = xn;
        }
        let xp_mid = xp;
        let cb_mid = self
            .mid_emitter
            .emit_cards(&xp_mid, &xp0, &rec_feats, b, k, s_sh);
        let mut xp_hi = clone_buf(&xp_mid);
        for li in split_l..self.spec.n_layers {
            let (xn, _) = self.layers[li].forward_seq(&xp_hi, n_prem, s_sh, false, false);
            xp_hi = xn;
        }
        let cb_top = self
            .top_emitter
            .emit_cards(&xp_hi, &xp_mid, &rec_feats, b, k, s_sh);
        let ct_copy = self
            .copy_speller
            .emit_byte_keys(&xp_hi, &d_prem_rgb, n_prem, s_sh);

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
            self.use_orth,
        );
        let (mut xc, _, _) =
            self.stem_speller
                .spell_fwd(&xc0_pos, &ct_stem, b, k, s_tgt, k - 1, 0.0);
        for li in 0..split_l {
            let (xn, _) = self.layers[li].forward_seq(&xc, b, s_tgt, false, false);
            xc = xn;
        }
        let ct_mid = self.mid_speller.convene(
            &xc,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b,
            k,
            s_tgt,
            false,
            self.use_orth,
        );
        let (mut xc_hi, _, _) = self
            .mid_speller
            .spell_fwd(&xc, &ct_mid, b, k, s_tgt, k - 1, 0.0);
        for li in split_l..self.spec.n_layers {
            let (xn, _) = self.layers[li].forward_seq(&xc_hi, b, s_tgt, false, false);
            xc_hi = xn;
        }
        let ct_top = self.top_speller.convene(
            &xc_hi,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b,
            k,
            s_tgt,
            false,
            self.use_orth,
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc_hi, &self.ln_f.w, 1, rows_pix, d, 1e-5);
        let (y_final, _, _) =
            self.top_speller
                .spell_fwd(&x_norm_f, &ct_top, b, k, s_tgt, k - 1, 0.0);
        let j_sub = mid_stage_j.min(k - 1);
        let (y_sub, _, _) = self
            .top_speller
            .spell_fwd(&x_norm_f, &ct_top, b, k, s_tgt, j_sub, 0.0);

        let mut loss_acc = Buf::zeros(4);
        for (slot, y_cur, act_k) in [(0usize, &y_final, k), (1usize, &y_sub, j_sub + 1)] {
            let (h_g, h_b) = backend::wf3_rgb_autoreg_cond_fwd(
                y_cur,
                &d_rgb_tgt,
                &self.c_r.w,
                &self.c_g.w,
                &self.gamma_gb.w,
                rows_pix,
                d,
            );
            let lr = backend::rnn_batched_linear_fwd(y_cur, &self.w_r.w, 1, rows_pix, d, VOCAB_PAD);
            let lg = backend::rnn_batched_linear_fwd(&h_g, &self.w_g.w, 1, rows_pix, d, VOCAB_PAD);
            let lb = backend::rnn_batched_linear_fwd(&h_b, &self.w_b.w, 1, rows_pix, d, VOCAB_PAD);
            let qr = backend::rnn_batched_linear_fwd(
                y_cur,
                &self.copy_speller.w_q.w,
                1,
                rows_pix,
                d,
                D_COPY,
            );
            let qg = backend::rnn_batched_linear_fwd(
                &h_g,
                &self.copy_speller.w_q.w,
                1,
                rows_pix,
                d,
                D_COPY,
            );
            let qb = backend::rnn_batched_linear_fwd(
                &h_b,
                &self.copy_speller.w_q.w,
                1,
                rows_pix,
                d,
                D_COPY,
            );
            let glr = backend::rnn_batched_linear_fwd(
                y_cur,
                &self.copy_speller.w_gate_r.w,
                1,
                rows_pix,
                d,
                1,
            );
            let glg = backend::rnn_batched_linear_fwd(
                &h_g,
                &self.copy_speller.w_gate_g.w,
                1,
                rows_pix,
                d,
                1,
            );
            let glb = backend::rnn_batched_linear_fwd(
                &h_b,
                &self.copy_speller.w_gate_b.w,
                1,
                rows_pix,
                d,
                1,
            );
            for (c_ch, lg_c, qr_c, gl_c) in [
                (0, &lr, &qr, &glr),
                (1, &lg, &qg, &glg),
                (2, &lb, &qb, &glb),
            ] {
                let _ = backend::wf3_ptr_gen_ce_bwd(
                    lg_c,
                    &d_rgb_tgt,
                    Some(&d_rgb_w),
                    qr_c,
                    gl_c,
                    &self.copy_speller.scale_q_rgb.w,
                    &self.copy_speller.bias_q_rgb.w,
                    &self.copy_speller.b_gate_rgb.w,
                    &self.copy_speller.seat_bias.w,
                    &ct_copy.byte_keys,
                    &ct_copy.valid_bytes,
                    Some((&mut loss_acc, slot)),
                    None,
                    None,
                    None,
                    None,
                    None,
                    b,
                    k,
                    s_tgt,
                    l_sh_eff,
                    act_k,
                    VOCAB_PAD,
                    c_ch,
                    inv_denom,
                    0.0,
                    COPY_AUX_LAMBDA,
                    false,
                    false,
                );
            }
        }
        let ls = backend::swarm_unpack_losses_f64(&loss_acc, 2);
        0.80 * ls[0] + 0.20 * ls[1]
    }
}
