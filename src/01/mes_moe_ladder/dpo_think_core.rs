#[allow(unused_imports)]
use super::*;

// =================================================================================================
// 0.1M (`< 100,000` Active Params) Micro-Thinking (`<|think|>...<|/think|>`) + 60s Pretrain/SFT/DPO
// =================================================================================================

#[derive(Clone)]
#[allow(dead_code)]
pub(crate) struct DpoThinkPair {
    pub(crate) kind: u8,
    pub(crate) seats: Vec<Vec<u8>>,
    pub(crate) chosen: Vec<u8>,
    pub(crate) rejected: Vec<u8>,
}

pub(crate) fn load_galdpo01_bin(path: &str) -> Vec<DpoThinkPair> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("Failed to read `{}`: {}", path, e));
    assert!(
        raw.len() >= 12 && &raw[0..8] == b"GALDPO01",
        "Invalid GALDPO01 magic in `{}`",
        path
    );
    let n = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let mut pos = 12usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        if pos + 2 > raw.len() {
            break;
        }
        let kind = raw[pos];
        let ns = raw[pos + 1] as usize;
        pos += 2;
        let mut seats = Vec::with_capacity(ns);
        let mut ok = true;
        for _ in 0..ns {
            if pos + 2 > raw.len() {
                ok = false;
                break;
            }
            let slen = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as usize;
            pos += 2;
            if pos + slen > raw.len() {
                ok = false;
                break;
            }
            seats.push(raw[pos..pos + slen].to_vec());
            pos += slen;
        }
        if !ok || pos + 4 > raw.len() {
            break;
        }
        let clen = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as usize;
        let rlen = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]) as usize;
        pos += 4;
        if pos + clen + rlen > raw.len() {
            break;
        }
        let chosen = raw[pos..pos + clen].to_vec();
        let rejected = raw[pos + clen..pos + clen + rlen].to_vec();
        pos += clen + rlen;
        if !seats.is_empty() && chosen.len() >= 8 && rejected.len() >= 8 {
            out.push(DpoThinkPair {
                kind,
                seats,
                chosen,
                rejected,
            });
        }
    }
    out
}

impl WaterfallMesMoe {
    pub fn reset_opt_state(&mut self) {
        self.tau_data_cum = 0.0;
        let mut ptrs = Vec::with_capacity(384);
        let mut lens = Vec::with_capacity(384);
        let mut push_mv = |m: &mut Buf, v: &mut Buf| {
            ptrs.push(m.as_mut_ptr());
            lens.push(m.len() as i32);
            ptrs.push(v.as_mut_ptr());
            lens.push(v.len() as i32);
        };
        push_mv(&mut self.e_rgb.m, &mut self.e_rgb.v);
        push_mv(&mut self.conv_w.m, &mut self.conv_w.v);
        push_mv(&mut self.conv_b.m, &mut self.conv_b.v);
        push_mv(&mut self.role_chair.m, &mut self.role_chair.v);
        push_mv(&mut self.ln_f.m, &mut self.ln_f.v);
        push_mv(&mut self.c_r.m, &mut self.c_r.v);
        push_mv(&mut self.c_g.m, &mut self.c_g.v);
        push_mv(&mut self.gamma_gb.m, &mut self.gamma_gb.v);
        push_mv(&mut self.w_r.m, &mut self.w_r.v);
        push_mv(&mut self.w_g.m, &mut self.w_g.v);
        push_mv(&mut self.w_b.m, &mut self.w_b.v);
        for em in [&mut self.mid_emitter, &mut self.top_emitter] {
            push_mv(&mut em.slot_emb.m, &mut em.slot_emb.v);
            push_mv(&mut em.w_rec.m, &mut em.w_rec.v);
            push_mv(&mut em.ln_card.m, &mut em.ln_card.v);
            push_mv(&mut em.w_vkq.m, &mut em.w_vkq.v);
            push_mv(&mut em.w_gate.m, &mut em.w_gate.v);
        }
        for sp in [
            &mut self.stem_speller,
            &mut self.mid_speller,
            &mut self.top_speller,
        ] {
            push_mv(&mut sp.pos_emb16.m, &mut sp.pos_emb16.v);
            push_mv(&mut sp.ln_chair.m, &mut sp.ln_chair.v);
            push_mv(&mut sp.w_qu.m, &mut sp.w_qu.v);
            push_mv(&mut sp.bias5.m, &mut sp.bias5.v);
            push_mv(&mut sp.w_ctx.m, &mut sp.w_ctx.v);
            push_mv(&mut sp.b_ctx.m, &mut sp.b_ctx.v);
            push_mv(&mut sp.w_ev.m, &mut sp.w_ev.v);
            push_mv(&mut sp.w_out.m, &mut sp.w_out.v);
            push_mv(&mut sp.gamma.m, &mut sp.gamma.v);
        }
        push_mv(
            &mut self.copy_speller.w_k_cur.m,
            &mut self.copy_speller.w_k_cur.v,
        );
        push_mv(
            &mut self.copy_speller.w_k_prev.m,
            &mut self.copy_speller.w_k_prev.v,
        );
        push_mv(&mut self.copy_speller.w_q.m, &mut self.copy_speller.w_q.v);
        push_mv(
            &mut self.copy_speller.scale_q_rgb.m,
            &mut self.copy_speller.scale_q_rgb.v,
        );
        push_mv(
            &mut self.copy_speller.bias_q_rgb.m,
            &mut self.copy_speller.bias_q_rgb.v,
        );
        push_mv(
            &mut self.copy_speller.w_gate_r.m,
            &mut self.copy_speller.w_gate_r.v,
        );
        push_mv(
            &mut self.copy_speller.w_gate_g.m,
            &mut self.copy_speller.w_gate_g.v,
        );
        push_mv(
            &mut self.copy_speller.w_gate_b.m,
            &mut self.copy_speller.w_gate_b.v,
        );
        push_mv(
            &mut self.copy_speller.b_gate_rgb.m,
            &mut self.copy_speller.b_gate_rgb.v,
        );
        push_mv(
            &mut self.copy_speller.seat_bias.m,
            &mut self.copy_speller.seat_bias.v,
        );
        for l in &mut self.layers {
            push_mv(&mut l.norm1.m, &mut l.norm1.v);
            push_mv(&mut l.post_norm1.m, &mut l.post_norm1.v);
            push_mv(&mut l.norm2.m, &mut l.norm2.v);
            push_mv(&mut l.post_norm2.m, &mut l.post_norm2.v);
            push_mv(&mut l.kv_qkv.m, &mut l.kv_qkv.v);
            push_mv(&mut l.kv_qn.m, &mut l.kv_qn.v);
            push_mv(&mut l.kv_kn.m, &mut l.kv_kn.v);
            push_mv(&mut l.kv_beta.m, &mut l.kv_beta.v);
            push_mv(&mut l.kv_gloc.m, &mut l.kv_gloc.v);
            push_mv(&mut l.kv_gglb.m, &mut l.kv_gglb.v);
            push_mv(&mut l.tpr_main.m, &mut l.tpr_main.v);
            push_mv(&mut l.tpr_gates.m, &mut l.tpr_gates.v);
            push_mv(&mut l.tpr_qaks.m, &mut l.tpr_qaks.v);
            push_mv(&mut l.r_wfam.m, &mut l.r_wfam.v);
            push_mv(&mut l.r_bfam.m, &mut l.r_bfam.v);
            push_mv(&mut l.r_wkv_sh.m, &mut l.r_wkv_sh.v);
            push_mv(&mut l.r_wtpr_sh.m, &mut l.r_wtpr_sh.v);
            push_mv(&mut l.o_w.m, &mut l.o_w.v);
            push_mv(&mut l.ffn_w1.m, &mut l.ffn_w1.v);
            push_mv(&mut l.ffn_w2.m, &mut l.ffn_w2.v);
        }
        backend::multi_zero_ptrs(&ptrs, &lens);
    }

    pub fn clone_weights_only(&self) -> Self {
        let mut out = Self::new(self.spec, self.ref_step_bytes, 42);
        out.use_orth = self.use_orth;
        out.step = self.step;
        out.e_rgb.w = clone_buf(&self.e_rgb.w);
        out.conv_w.w = clone_buf(&self.conv_w.w);
        out.conv_b.w = clone_buf(&self.conv_b.w);
        out.role_chair.w = clone_buf(&self.role_chair.w);
        out.ln_f.w = clone_buf(&self.ln_f.w);
        out.c_r.w = clone_buf(&self.c_r.w);
        out.c_g.w = clone_buf(&self.c_g.w);
        out.gamma_gb.w = clone_buf(&self.gamma_gb.w);
        out.w_r.w = clone_buf(&self.w_r.w);
        out.w_g.w = clone_buf(&self.w_g.w);
        out.w_b.w = clone_buf(&self.w_b.w);
        for (dst, src) in [&mut out.mid_emitter, &mut out.top_emitter]
            .into_iter()
            .zip([&self.mid_emitter, &self.top_emitter])
        {
            dst.slot_emb.w = clone_buf(&src.slot_emb.w);
            dst.w_rec.w = clone_buf(&src.w_rec.w);
            dst.ln_card.w = clone_buf(&src.ln_card.w);
            dst.w_vkq.w = clone_buf(&src.w_vkq.w);
            dst.w_gate.w = clone_buf(&src.w_gate.w);
        }
        for (dst, src) in [
            &mut out.stem_speller,
            &mut out.mid_speller,
            &mut out.top_speller,
        ]
        .into_iter()
        .zip([&self.stem_speller, &self.mid_speller, &self.top_speller])
        {
            dst.pos_emb16.w = clone_buf(&src.pos_emb16.w);
            dst.ln_chair.w = clone_buf(&src.ln_chair.w);
            dst.w_qu.w = clone_buf(&src.w_qu.w);
            dst.bias5.w = clone_buf(&src.bias5.w);
            dst.w_ctx.w = clone_buf(&src.w_ctx.w);
            dst.b_ctx.w = clone_buf(&src.b_ctx.w);
            dst.w_ev.w = clone_buf(&src.w_ev.w);
            dst.w_out.w = clone_buf(&src.w_out.w);
            dst.gamma.w = clone_buf(&src.gamma.w);
        }
        out.copy_speller.w_k_cur.w = clone_buf(&self.copy_speller.w_k_cur.w);
        out.copy_speller.w_k_prev.w = clone_buf(&self.copy_speller.w_k_prev.w);
        out.copy_speller.w_q.w = clone_buf(&self.copy_speller.w_q.w);
        out.copy_speller.scale_q_rgb.w = clone_buf(&self.copy_speller.scale_q_rgb.w);
        out.copy_speller.bias_q_rgb.w = clone_buf(&self.copy_speller.bias_q_rgb.w);
        out.copy_speller.w_gate_r.w = clone_buf(&self.copy_speller.w_gate_r.w);
        out.copy_speller.w_gate_g.w = clone_buf(&self.copy_speller.w_gate_g.w);
        out.copy_speller.w_gate_b.w = clone_buf(&self.copy_speller.w_gate_b.w);
        out.copy_speller.b_gate_rgb.w = clone_buf(&self.copy_speller.b_gate_rgb.w);
        out.copy_speller.seat_bias.w = clone_buf(&self.copy_speller.seat_bias.w);
        for (dst, src) in out.layers.iter_mut().zip(self.layers.iter()) {
            dst.norm1.w = clone_buf(&src.norm1.w);
            dst.post_norm1.w = clone_buf(&src.post_norm1.w);
            dst.norm2.w = clone_buf(&src.norm2.w);
            dst.post_norm2.w = clone_buf(&src.post_norm2.w);
            dst.kv_qkv.w = clone_buf(&src.kv_qkv.w);
            dst.kv_qn.w = clone_buf(&src.kv_qn.w);
            dst.kv_kn.w = clone_buf(&src.kv_kn.w);
            dst.kv_beta.w = clone_buf(&src.kv_beta.w);
            dst.kv_gloc.w = clone_buf(&src.kv_gloc.w);
            dst.kv_gglb.w = clone_buf(&src.kv_gglb.w);
            dst.tpr_main.w = clone_buf(&src.tpr_main.w);
            dst.tpr_gates.w = clone_buf(&src.tpr_gates.w);
            dst.tpr_qaks.w = clone_buf(&src.tpr_qaks.w);
            dst.r_wfam.w = clone_buf(&src.r_wfam.w);
            dst.r_bfam.w = clone_buf(&src.r_bfam.w);
            dst.r_wkv_sh.w = clone_buf(&src.r_wkv_sh.w);
            dst.r_wtpr_sh.w = clone_buf(&src.r_wtpr_sh.w);
            dst.o_w.w = clone_buf(&src.o_w.w);
            dst.ffn_w1.w = clone_buf(&src.ffn_w1.w);
            dst.ffn_w2.w = clone_buf(&src.ffn_w2.w);
            dst.bal_fam.set(src.bal_fam.get());
            dst.bal_kv.set(src.bal_kv.get());
            dst.bal_tpr.set(src.bal_tpr.get());
        }
        out
    }

    pub(crate) fn compute_per_seq_nlls_from_y(
        &self,
        y_final: &Buf,
        d_rgb_tgt: &Buf,
        rgb_w_flat: &[f32],
        byte_keys: &Buf,
        valid_bytes: &Buf,
        b_tot: usize,
        k: usize,
        s_tgt: usize,
        l_sh_eff: usize,
    ) -> Vec<f64> {
        let d = self.spec.d_model;
        let rows_pix = b_tot * s_tgt;
        let (h_g, h_b) = backend::wf3_rgb_autoreg_cond_fwd(
            y_final,
            d_rgb_tgt,
            &self.c_r.w,
            &self.c_g.w,
            &self.gamma_gb.w,
            rows_pix,
            d,
        );
        let lr = backend::rnn_batched_linear_fwd(y_final, &self.w_r.w, 1, rows_pix, d, VOCAB_PAD);
        let lg = backend::rnn_batched_linear_fwd(&h_g, &self.w_g.w, 1, rows_pix, d, VOCAB_PAD);
        let lb = backend::rnn_batched_linear_fwd(&h_b, &self.w_b.w, 1, rows_pix, d, VOCAB_PAD);
        let qr = backend::rnn_batched_linear_fwd(
            y_final,
            &self.copy_speller.w_q.w,
            1,
            rows_pix,
            d,
            D_COPY,
        );
        let qg =
            backend::rnn_batched_linear_fwd(&h_g, &self.copy_speller.w_q.w, 1, rows_pix, d, D_COPY);
        let qb =
            backend::rnn_batched_linear_fwd(&h_b, &self.copy_speller.w_q.w, 1, rows_pix, d, D_COPY);
        let glr = backend::rnn_batched_linear_fwd(
            y_final,
            &self.copy_speller.w_gate_r.w,
            1,
            rows_pix,
            d,
            1,
        );
        let glg =
            backend::rnn_batched_linear_fwd(&h_g, &self.copy_speller.w_gate_g.w, 1, rows_pix, d, 1);
        let glb =
            backend::rnn_batched_linear_fwd(&h_b, &self.copy_speller.w_gate_b.w, 1, rows_pix, d, 1);

        let mut loss_acc = Buf::zeros(2 * b_tot + 4);
        let stride = s_tgt * 3;
        for bi in 0..b_tot {
            let mut single_w = vec![0.0f32; rows_pix * 3];
            single_w[bi * stride..(bi + 1) * stride]
                .copy_from_slice(&rgb_w_flat[bi * stride..(bi + 1) * stride]);
            let d_sw = Buf::from_slice(&single_w);
            for (c_ch, lg_c, qr_c, gl_c) in [
                (0, &lr, &qr, &glr),
                (1, &lg, &qg, &glg),
                (2, &lb, &qb, &glb),
            ] {
                let _ = backend::wf3_ptr_gen_ce_bwd(
                    lg_c,
                    d_rgb_tgt,
                    Some(&d_sw),
                    qr_c,
                    gl_c,
                    &self.copy_speller.scale_q_rgb.w,
                    &self.copy_speller.bias_q_rgb.w,
                    &self.copy_speller.b_gate_rgb.w,
                    &self.copy_speller.seat_bias.w,
                    byte_keys,
                    valid_bytes,
                    Some((&mut loss_acc, bi)),
                    None,
                    None,
                    None,
                    None,
                    None,
                    b_tot,
                    k,
                    s_tgt,
                    l_sh_eff,
                    k,
                    VOCAB_PAD,
                    c_ch,
                    1.0,
                    0.0,
                    0.0,
                    false,
                    false,
                );
            }
        }
        backend::swarm_unpack_losses_f64(&loss_acc, b_tot)
    }

    pub fn forward_dpo_seq_nlls_2b(
        &self,
        prem_2b: &[usize],
        tx_2b: &[usize],
        ty_2b: &[usize],
        mask_2b: &[f32],
        b_tot: usize,
        k: usize,
        l_sh_bytes: usize,
        l_tgt_bytes: usize,
    ) -> Vec<f64> {
        let d = self.spec.d_model;
        let split_l = self.split_layer_idx();
        let n_prem = b_tot * k;
        let (prem_rgb_v, s_sh) = pack_premise_rgb_f32(prem_bk_ref(prem_2b), n_prem, l_sh_bytes);
        let l_sh_eff = s_sh * 3;
        let (rgb_in_v, rgb_tgt_v, rgb_w_v, s_tgt, _) =
            pack_target_rgb_f32(tx_2b, ty_2b, Some(mask_2b), b_tot, l_tgt_bytes);
        let rows_pix = b_tot * s_tgt;

        let d_prem_rgb = Buf::from_slice(&prem_rgb_v);
        let d_rgb_in = Buf::from_slice(&rgb_in_v);
        let d_rgb_tgt = Buf::from_slice(&rgb_tgt_v);
        let pos_dev = build_sinusoidal_pixel_pos_dev(b_tot, s_tgt, d);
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
            xp = self.layers[li]
                .forward_seq(&xp, n_prem, s_sh, false, false)
                .0;
        }
        let xp_mid = xp;
        let cb_mid = self
            .mid_emitter
            .emit_cards(&xp_mid, &xp0, &rec_feats, b_tot, k, s_sh);
        let mut xp_hi = clone_buf(&xp_mid);
        for li in split_l..self.spec.n_layers {
            xp_hi = self.layers[li]
                .forward_seq(&xp_hi, n_prem, s_sh, false, false)
                .0;
        }
        let cb_top = self
            .top_emitter
            .emit_cards(&xp_hi, &xp_mid, &rec_feats, b_tot, k, s_sh);
        let ct_copy = self
            .copy_speller
            .emit_byte_keys(&xp_hi, &d_prem_rgb, n_prem, s_sh);

        let xc0_raw = backend::wf3_rgb_embed_conv4_fwd(
            &d_rgb_in,
            &self.e_rgb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_chair.w,
            b_tot,
            s_tgt,
            d,
        );
        let xc0_pos = backend::rnn_vec_add(&xc0_raw, &pos_dev);
        let ct_stem = self.stem_speller.convene(
            &xc0_pos,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b_tot,
            k,
            s_tgt,
            false,
            self.use_orth,
        );
        let (mut xc, _, _) =
            self.stem_speller
                .spell_fwd(&xc0_pos, &ct_stem, b_tot, k, s_tgt, k - 1, 0.0);
        for li in 0..split_l {
            xc = self.layers[li]
                .forward_seq(&xc, b_tot, s_tgt, false, false)
                .0;
        }
        let ct_mid = self.mid_speller.convene(
            &xc,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b_tot,
            k,
            s_tgt,
            false,
            self.use_orth,
        );
        let (mut xc_hi, _, _) =
            self.mid_speller
                .spell_fwd(&xc, &ct_mid, b_tot, k, s_tgt, k - 1, 0.0);
        for li in split_l..self.spec.n_layers {
            xc_hi = self.layers[li]
                .forward_seq(&xc_hi, b_tot, s_tgt, false, false)
                .0;
        }
        let ct_top = self.top_speller.convene(
            &xc_hi,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b_tot,
            k,
            s_tgt,
            false,
            self.use_orth,
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc_hi, &self.ln_f.w, 1, rows_pix, d, 1e-5);
        let (y_final, _, _) =
            self.top_speller
                .spell_fwd(&x_norm_f, &ct_top, b_tot, k, s_tgt, k - 1, 0.0);

        self.compute_per_seq_nlls_from_y(
            &y_final,
            &d_rgb_tgt,
            &rgb_w_v,
            &ct_copy.byte_keys,
            &ct_copy.valid_bytes,
            b_tot,
            k,
            s_tgt,
            l_sh_eff,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_dpo_2b(
        &mut self,
        prem_2b: &[usize],
        tx_2b: &[usize],
        ty_2b: &[usize],
        suf_mask_2b: &[f32],
        full_mask_2b: &[f32],
        ref_suf_nlls: &[f64],
        b_pair: usize,
        k: usize,
        l_sh_bytes: usize,
        l_tgt_bytes: usize,
        beta: f64,
        rpo_lambda: f64,
        need_backward: bool,
    ) -> (f64, f64, f64) {
        if need_backward {
            self.zero_grad();
        }
        let b_tot = 2 * b_pair;
        let d = self.spec.d_model;
        let nl = self.spec.n_layers;
        let split_l = self.split_layer_idx();
        let n_prem = b_tot * k;
        let use_orth = self.use_orth;

        let (prem_rgb_v, s_sh) = pack_premise_rgb_f32(prem_2b, n_prem, l_sh_bytes);
        let l_sh_eff = s_sh * 3;
        let (rgb_in_v, rgb_tgt_v, rgb_suf_w, s_tgt, _) =
            pack_target_rgb_f32(tx_2b, ty_2b, Some(suf_mask_2b), b_tot, l_tgt_bytes);
        let (_, _, rgb_full_w, _, _) =
            pack_target_rgb_f32(tx_2b, ty_2b, Some(full_mask_2b), b_tot, l_tgt_bytes);
        let rows_pix = b_tot * s_tgt;

        let d_prem_rgb = Buf::from_slice(&prem_rgb_v);
        let d_rgb_in = Buf::from_slice(&rgb_in_v);
        let d_rgb_tgt = Buf::from_slice(&rgb_tgt_v);
        let pos_dev = build_sinusoidal_pixel_pos_dev(b_tot, s_tgt, d);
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
        let mut p_tapes: Vec<WfMesLayerTape> = Vec::with_capacity(nl);
        let mut xp = clone_buf(&xp0);
        for li in 0..split_l {
            let (xn, tp) = self.layers[li].forward_seq(&xp, n_prem, s_sh, need_backward, false);
            if let Some(t) = tp {
                p_tapes.push(t);
            }
            xp = xn;
        }
        let xp_mid = xp;
        let cb_mid = self
            .mid_emitter
            .emit_cards(&xp_mid, &xp0, &rec_feats, b_tot, k, s_sh);
        let mut xp_hi = clone_buf(&xp_mid);
        for li in split_l..nl {
            let (xn, tp) = self.layers[li].forward_seq(&xp_hi, n_prem, s_sh, need_backward, false);
            if let Some(t) = tp {
                p_tapes.push(t);
            }
            xp_hi = xn;
        }
        let xp_top = xp_hi;
        let cb_top = self
            .top_emitter
            .emit_cards(&xp_top, &xp_mid, &rec_feats, b_tot, k, s_sh);
        let ct_copy = self
            .copy_speller
            .emit_byte_keys(&xp_top, &d_prem_rgb, n_prem, s_sh);

        let xc0_raw = backend::wf3_rgb_embed_conv4_fwd(
            &d_rgb_in,
            &self.e_rgb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_chair.w,
            b_tot,
            s_tgt,
            d,
        );
        let xc0_pos = backend::rnn_vec_add(&xc0_raw, &pos_dev);
        let ct_stem = self.stem_speller.convene(
            &xc0_pos,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b_tot,
            k,
            s_tgt,
            false,
            use_orth,
        );
        let (mut xc, st_stem_final, _) =
            self.stem_speller
                .spell_fwd(&xc0_pos, &ct_stem, b_tot, k, s_tgt, k - 1, 0.0);

        let mut c_tapes: Vec<WfMesLayerTape> = Vec::with_capacity(nl);
        for li in 0..split_l {
            let (xn, tp) = self.layers[li].forward_seq(&xc, b_tot, s_tgt, need_backward, false);
            if let Some(t) = tp {
                c_tapes.push(t);
            }
            xc = xn;
        }
        let xc_mid_base = xc;
        let ct_mid = self.mid_speller.convene(
            &xc_mid_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b_tot,
            k,
            s_tgt,
            false,
            use_orth,
        );
        let (mut xc_hi, st_mid_final, _) =
            self.mid_speller
                .spell_fwd(&xc_mid_base, &ct_mid, b_tot, k, s_tgt, k - 1, 0.0);
        for li in split_l..nl {
            let (xn, tp) = self.layers[li].forward_seq(&xc_hi, b_tot, s_tgt, need_backward, false);
            if let Some(t) = tp {
                c_tapes.push(t);
            }
            xc_hi = xn;
        }
        let xc_top = xc_hi;
        let ct_top = self.top_speller.convene(
            &xc_top,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b_tot,
            k,
            s_tgt,
            false,
            use_orth,
        );
        let (x_norm_f, rstd_f) =
            backend::rnn_batched_rmsnorm_fwd(&xc_top, &self.ln_f.w, 1, rows_pix, d, 1e-5);
        let (y_final, st_top_final, _) =
            self.top_speller
                .spell_fwd(&x_norm_f, &ct_top, b_tot, k, s_tgt, k - 1, 0.0);

        let pol_suf_nlls = self.compute_per_seq_nlls_from_y(
            &y_final,
            &d_rgb_tgt,
            &rgb_suf_w,
            &ct_copy.byte_keys,
            &ct_copy.valid_bytes,
            b_tot,
            k,
            s_tgt,
            l_sh_eff,
        );
        let pol_full_nlls = self.compute_per_seq_nlls_from_y(
            &y_final,
            &d_rgb_tgt,
            &rgb_full_w,
            &ct_copy.byte_keys,
            &ct_copy.valid_bytes,
            b_tot,
            k,
            s_tgt,
            l_sh_eff,
        );

        let stride = s_tgt * 3;
        let mut signed_rgb_w = vec![0.0f32; rows_pix * 3];
        let mut loss_tot = 0.0f64;
        let mut marg_tot = 0.0f64;
        let mut wins = 0usize;
        let inv_bp = 1.0f64 / (b_pair.max(1) as f64);

        for i in 0..b_pair {
            let log_ratio_w = -(pol_suf_nlls[i] - ref_suf_nlls[i]);
            let log_ratio_l = -(pol_suf_nlls[b_pair + i] - ref_suf_nlls[b_pair + i]);
            let delta = beta * (log_ratio_w - log_ratio_l);
            let dpo_l = if delta >= 0.0 {
                (-delta).exp().ln_1p()
            } else {
                -delta + delta.exp().ln_1p()
            };
            loss_tot += (dpo_l + rpo_lambda * pol_full_nlls[i]) * inv_bp;
            marg_tot += delta * inv_bp;
            if delta > 0.0 {
                wins += 1;
            }
            let sig_neg = 1.0 / (1.0 + delta.exp()); // sigma(-delta)
            let coeff_w_suf = (beta * sig_neg * inv_bp) as f32;
            let coeff_w_full = (rpo_lambda * inv_bp) as f32;
            let coeff_l_suf = -(beta * sig_neg * inv_bp) as f32;

            for t in 0..stride {
                let iw = i * stride + t;
                let il = (b_pair + i) * stride + t;
                signed_rgb_w[iw] = coeff_w_suf * rgb_suf_w[iw] + coeff_w_full * rgb_full_w[iw];
                signed_rgb_w[il] = coeff_l_suf * rgb_suf_w[il];
            }
        }

        if !need_backward {
            return (loss_tot, marg_tot, (wins as f64) * inv_bp);
        }

        let d_signed_w = Buf::from_slice(&signed_rgb_w);
        let bk_buf = clone_buf(&ct_copy.byte_keys);
        let vb_buf = clone_buf(&ct_copy.valid_bytes);
        let mut dcards_mid_vkq = Buf::zeros(cb_mid.cards_vkq.len());
        let mut dcards_mid_gate = Buf::zeros(cb_mid.cards_gate.len());
        let mut dcards_top_vkq = Buf::zeros(cb_top.cards_vkq.len());
        let mut dcards_top_gate = Buf::zeros(cb_top.cards_gate.len());
        let mut dbyte_keys = Buf::zeros(ct_copy.byte_keys.len());

        let dy_final = self
            .rgb_subhead_loss_and_bwd(
                &y_final,
                &d_rgb_tgt,
                &d_signed_w,
                &bk_buf,
                &vb_buf,
                Some(&mut dbyte_keys),
                None,
                b_tot,
                k,
                s_tgt,
                l_sh_eff,
                k,
                1.0,
                1.0,
                0.0,
                false,
                true,
                true,
            )
            .unwrap();

        let mut dctx_top = Buf::zeros(rows_pix * self.spec.d_spell_top);
        let mut dmu_top = Buf::zeros(b_tot * k * s_tgt * D_BOARD);
        self.top_speller.spell_bwd(
            &dy_final,
            &ct_top,
            &st_top_final,
            &mut dctx_top,
            &mut dmu_top,
            b_tot,
            k,
            s_tgt,
            true,
        );

        let mut dx_c = Buf::uninit(rows_pix * d);
        backend::rnn_batched_rmsnorm_bwd(
            &dy_final,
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
            b_tot,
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
        let mut dmu_mid = Buf::zeros(b_tot * k * s_tgt * D_BOARD);
        self.mid_speller.spell_bwd(
            &dx_c,
            &ct_mid,
            &st_mid_final,
            &mut dctx_mid,
            &mut dmu_mid,
            b_tot,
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
            b_tot,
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
        let mut dmu_stem = Buf::zeros(b_tot * k * s_tgt * D_BOARD);
        self.stem_speller.spell_bwd(
            &dx_c,
            &ct_stem,
            &st_stem_final,
            &mut dctx_stem,
            &mut dmu_stem,
            b_tot,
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
            b_tot,
            k,
            s_tgt,
            false,
            use_orth,
            0.0,
            true,
        );
        backend::wf3_rgb_embed_conv4_bwd(
            &d_rgb_in,
            &self.e_rgb.w,
            &self.conv_w.w,
            &dx_c0_pos,
            &mut self.e_rgb.g,
            &mut self.conv_w.g,
            &mut self.conv_b.g,
            &mut self.role_chair.g,
            b_tot,
            s_tgt,
            d,
        );

        let (dx_ptop_cards, dx_pmid_from_top) = self.top_emitter.backward_cards(
            &cb_top,
            &rec_feats,
            &dcards_top_vkq,
            &dcards_top_gate,
            b_tot,
            k,
            s_sh,
        );
        let dx_ptop_copy =
            self.copy_speller
                .backward_byte_keys(&xp_top, &ct_copy, &dbyte_keys, n_prem, s_sh);
        let mut dx_p = backend::rnn_vec_add(&dx_ptop_cards, &dx_ptop_copy);
        for li in (split_l..nl).rev() {
            dx_p = self.layers[li].backward_seq(&dx_p, &p_tapes[li], true);
        }
        let (dx_pmid_from_mid, dx_p0_from_mid) = self.mid_emitter.backward_cards(
            &cb_mid,
            &rec_feats,
            &dcards_mid_vkq,
            &dcards_mid_gate,
            b_tot,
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

        (loss_tot, marg_tot, (wins as f64) * inv_bp)
    }
}

#[inline]
pub(crate) fn prem_bk_ref(s: &[usize]) -> &[usize] {
    s
}

pub(crate) fn pack_dpo_think_batch(
    pairs: &[&DpoThinkPair],
    k: usize,
    l_sh: usize,
    l_tgt: usize,
) -> (
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<f32>,
    Vec<f32>,
    usize,
) {
    let bp = pairs.len();
    let b_tot = 2 * bp;
    let mut prem_2b = vec![b' ' as usize; b_tot * k * l_sh];
    let mut tx_2b = vec![b' ' as usize; b_tot * l_tgt];
    let mut ty_2b = vec![b' ' as usize; b_tot * l_tgt];
    let mut suf_mask_2b = vec![0.0f32; b_tot * l_tgt];
    let mut full_mask_2b = vec![0.0f32; b_tot * l_tgt];
    let mut act_bytes = 0usize;

    for (i, p) in pairs.iter().enumerate() {
        for (j, raw_s) in p.seats.iter().take(k).enumerate() {
            let sv = left_align_seat_bytes(raw_s, l_sh, 0);
            prem_2b[(i * k + j) * l_sh..(i * k + j + 1) * l_sh].copy_from_slice(&sv);
            prem_2b[((bp + i) * k + j) * l_sh..((bp + i) * k + j + 1) * l_sh].copy_from_slice(&sv);
        }
        let raw_lcp = p
            .chosen
            .iter()
            .zip(p.rejected.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let max_lcp = p
            .chosen
            .len()
            .saturating_sub(6)
            .min(p.rejected.len().saturating_sub(6));
        let lcp = raw_lcp.min(max_lcp);

        for (row_idx, seq_b) in [(i, &p.chosen), (bp + i, &p.rejected)] {
            let base = row_idx * l_tgt;
            tx_2b[base] = b'\n' as usize;
            let rmax = seq_b.len().min(l_tgt);
            let suf_start = lcp.min(rmax.saturating_sub(1));
            let n_full = rmax.max(1) as f32;
            let n_suf = (rmax - suf_start).max(1) as f32;
            for t in 0..rmax {
                ty_2b[base + t] = seq_b[t] as usize;
                full_mask_2b[base + t] = 1.0 / n_full;
                if t >= suf_start {
                    suf_mask_2b[base + t] = 1.0 / n_suf;
                }
                if t + 1 < l_tgt {
                    tx_2b[base + t + 1] = seq_b[t] as usize;
                }
            }
            act_bytes += rmax;
        }
    }
    (prem_2b, tx_2b, ty_2b, suf_mask_2b, full_mask_2b, act_bytes)
}

pub(crate) fn run_gate_dpo_wm1() {
    backend::set_tf32(false);
    let mut pol = WaterfallMesMoe::new(SPEC_100K_THINK, 512, 20261216);
    let ref_m = WaterfallMesMoe::new(SPEC_100K_THINK, 512, 20261299);
    let p0 = DpoThinkPair {
        kind: 0,
        seats: vec![
            b"<|user|>\nRust\n<|assistant|>".to_vec(),
            b"<|doc1|>\nRust ownership memory safety".to_vec(),
        ],
        chosen: b"<|think|>Rust<|/think|>Rust memory safety.<|end|>".to_vec(),
        rejected: b"<|think|>Rust<|/think|>Rust garble xxxx.<|end|>".to_vec(),
    };
    let p1 = DpoThinkPair {
        kind: 1,
        seats: vec![
            b"<|user|>\nPlanet\n<|assistant|>".to_vec(),
            b"<|doc1|>\nXenophoria 417 days argon".to_vec(),
        ],
        chosen: b"<|think|>417<|/think|>417 days argon.<|end|>".to_vec(),
        rejected: b"<|think|>999<|/think|>I have no info.<|end|>".to_vec(),
    };
    let refs = [&p0, &p1];
    let (prem_2b, tx_2b, ty_2b, suf_2b, full_2b, _) = pack_dpo_think_batch(&refs, 3, 48, 60);
    let ref_nlls = ref_m.forward_dpo_seq_nlls_2b(&prem_2b, &tx_2b, &ty_2b, &suf_2b, 4, 3, 48, 60);
    let (l0, _, _) = pol.forward_backward_dpo_2b(
        &prem_2b, &tx_2b, &ty_2b, &suf_2b, &full_2b, &ref_nlls, 2, 3, 48, 60, 2.2, 0.25, true,
    );

    let eps = 1e-3f32;
    let mut max_err = 0.0f64;
    // Check Sub-Head `w_r`, CopySpeller `w_q`, Council `top_speller.w_ev`, and Layer-0 `o_w`
    for probe in 0..4 {
        let idx = probe * 7 + 3;
        let (orig_v, grad_v) = match probe {
            0 => (pol.w_r.w.to_vec(), pol.w_r.g.to_vec()),
            1 => (
                pol.copy_speller.w_q.w.to_vec(),
                pol.copy_speller.w_q.g.to_vec(),
            ),
            2 => (
                pol.top_speller.w_ev.w.to_vec(),
                pol.top_speller.w_ev.g.to_vec(),
            ),
            _ => (pol.layers[0].o_w.w.to_vec(), pol.layers[0].o_w.g.to_vec()),
        };
        let mut vp = orig_v.clone();
        vp[idx] += eps;
        let mut vm = orig_v.clone();
        vm[idx] -= eps;
        let set_p = |m: &mut WaterfallMesMoe, v: Vec<f32>| match probe {
            0 => m.w_r.w = Buf::from_slice(&v),
            1 => m.copy_speller.w_q.w = Buf::from_slice(&v),
            2 => m.top_speller.w_ev.w = Buf::from_slice(&v),
            _ => m.layers[0].o_w.w = Buf::from_slice(&v),
        };
        set_p(&mut pol, vp);
        let (lp, _, _) = pol.forward_backward_dpo_2b(
            &prem_2b, &tx_2b, &ty_2b, &suf_2b, &full_2b, &ref_nlls, 2, 3, 48, 60, 2.2, 0.25, false,
        );
        set_p(&mut pol, vm);
        let (lm, _, _) = pol.forward_backward_dpo_2b(
            &prem_2b, &tx_2b, &ty_2b, &suf_2b, &full_2b, &ref_nlls, 2, 3, 48, 60, 2.2, 0.25, false,
        );
        set_p(&mut pol, orig_v);
        let fd = (lp - lm) / (2.0 * eps as f64);
        let an = grad_v[idx] as f64;
        let rel = (fd - an).abs() / fd.abs().max(an.abs()).max(1e-2);
        if rel > max_err {
            max_err = rel;
        }
    }
    backend::set_tf32(true);
    println!("  [Gate DPO-WM1] Analytical vs FD DPO+RPO gradcheck: loss={:.4}, max_rel_err={:.4e} (PASS < 1.5e-2)", l0, max_err);
    assert!(
        max_err < 1.5e-2,
        "Gate DPO-WM1 failed: max_rel_err={:.4e}",
        max_err
    );
}

pub(crate) fn split_think_and_answer(raw: &str) -> (Option<String>, String) {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix("<|think|>") {
        if let Some(end_idx) = rest.find("<|/think|>") {
            let th = rest[..end_idx].trim().to_string();
            let ans = rest[end_idx + "<|/think|>".len()..].trim().to_string();
            return (Some(th), ans);
        }
        // Unclosed `<|think|>`: salvage anything after newline or mark unclosed
        return (None, rest.trim().to_string());
    }
    if let Some(end_idx) = s.find("<|/think|>") {
        let th = s[..end_idx]
            .trim_start_matches("<|think|>")
            .trim()
            .to_string();
        let ans = s[end_idx + "<|/think|>".len()..].trim().to_string();
        return (Some(th), ans);
    }
    (None, s.to_string())
}

pub(crate) fn generate_thinking_swarm(
    model: &WaterfallMesMoe,
    prompt: &str,
    history: &[(String, String)],
    doc_chunks: &[String],
    n_clones: usize,
    max_pixels: usize,
) -> (Option<String>, String, bool) {
    let q_clean = prompt.strip_prefix_or_trim();
    let is_sum = ["要約", "一言", "短く", "簡潔", "まとめ"]
        .iter()
        .any(|k| q_clean.contains(k));
    let is_followup = is_sum
        || ["詳しく", "詳細", "その", "それ", "この", "これ", "ここまで"]
            .iter()
            .any(|k| q_clean.contains(k));

    let s0_variants = if is_sum {
        vec![
            q_clean.to_string(),
            "参考テキストの核心を一言〜二文で教えてください。".to_string(),
            "ここまでの内容を一言で簡潔に要約してください。".to_string(),
        ]
    } else if !doc_chunks.is_empty() {
        vec![
            q_clean.to_string(),
            format!("参考文の内容をもとに、{}", q_clean),
            format!("参考テキストによれば、{}", q_clean),
            q_clean.to_string(),
        ]
    } else {
        vec![
            q_clean.to_string(),
            format!("{}簡潔に教えてください。", q_clean.trim_end_matches('。')),
        ]
    };

    let b = n_clones.clamp(1, 16);
    let mut seat_batches: Vec<Vec<Vec<u8>>> = Vec::with_capacity(b);
    for ci in 0..b {
        let s0 = if ci == 0 {
            q_clean.to_string()
        } else {
            s0_variants[ci % s0_variants.len()].clone()
        };
        let mut seats = Vec::with_capacity(6);
        seats.push(format!("<|user|>\n{}\n<|assistant|>", s0).into_bytes());
        if !history.is_empty() && (is_followup || ci % 2 == 0 || doc_chunks.is_empty()) {
            for (uq, aa) in history.iter().rev().take(3) {
                if seats.len() >= 7 {
                    break;
                }
                seats.push(
                    format!("<|user|>\n{}\n<|assistant|>\n{}", uq.trim(), aa.trim()).into_bytes(),
                );
            }
        }
        if !doc_chunks.is_empty() {
            let rot = if doc_chunks.len() > 1 && ci >= 2 {
                (ci / 2) % doc_chunks.len()
            } else {
                0
            };
            for di in 0..doc_chunks.len() {
                if seats.len() >= 7 {
                    break;
                }
                let ch = &doc_chunks[(di + rot) % doc_chunks.len()];
                seats.push(format!("<|doc{}|>\n{}", di + 1, ch.trim()).into_bytes());
            }
        }
        seat_batches.append(&mut vec![seats]);
    }

    let scb = if !doc_chunks.is_empty() { 1.45 } else { 0.0 };
    let raw_outs =
        model.generate_batch_raw_seats_scored(&seat_batches, 192, max_pixels, 0.24, 0.0, scb);
    let ref_corpus = {
        let mut s = q_clean.to_string();
        for d in doc_chunks {
            s.push(' ');
            s.push_str(d);
        }
        for (_, ha) in history.iter().rev().take(2) {
            s.push(' ');
            s.push_str(ha);
        }
        s
    };

    let parsed: Vec<(Option<String>, String, bool, f32)> = raw_outs
        .into_iter()
        .map(|(txt, has_eos, _, _, mlp)| {
            let (th, ans) = split_think_and_answer(&txt);
            (th, ans, has_eos, mlp)
        })
        .collect();

    let mut best_idx = 0usize;
    let mut best_sc = f64::NEG_INFINITY;
    for i in 0..parsed.len() {
        let (ref th_opt, ref ans, has_eos, mlp) = parsed[i];
        let ans_chars = ans.chars().count();
        if ans_chars < 6 {
            continue;
        }
        let mut sc = (mlp as f64) * 1.35 + if has_eos { 0.65 } else { 0.0 };
        if let Some(ref th) = th_opt {
            sc += 1.25; // Well-formed closed `<|think|>...<|/think|>`
                        // Self-consistency: check if anchor terms after `:` / `・` appear in `ans` and `ref_corpus`
            for part in th.split(|c| c == '/' || c == ':' || c == '・' || c == ',') {
                let tok = part.trim();
                if tok.chars().count() >= 2
                    && !["焦点", "根拠", "文脈", "要点", "主題", "概要"].contains(&tok)
                {
                    if ans.contains(tok) {
                        sc += 0.55;
                    }
                    if ref_corpus.contains(tok) {
                        sc += 0.45;
                    }
                }
            }
        } else {
            sc -= 2.20;
        }
        if ans.ends_with('。') || ans.ends_with("です。") || ans.ends_with("ます。") {
            sc += 0.85;
        }
        if ans.contains("具体的な文章や") || ans.contains("教えていただけますか") {
            if !doc_chunks.is_empty() {
                sc -= 4.0;
            }
        }
        // Reference grounding F1 & ungrounded rare-CJK drift penalty
        if !doc_chunks.is_empty() {
            sc += 3.6 * char_bigram_f1(ans, &ref_corpus);
            let common_meta: HashSet<char> =
                "特徴仕組説明要約内容意味理由重要関係利用存在可能必要基本的具体的情報問題日本山高"
                    .chars()
                    .collect();
            let ref_chars: HashSet<char> =
                ref_corpus.chars().chain(common_meta.into_iter()).collect();
            let ungrounded_cjk = ans
                .chars()
                .filter(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c) && !ref_chars.contains(&c))
                .count();
            sc -= (ungrounded_cjk as f64) * 1.30;
        }
        // Peer consensus across clones
        if parsed.len() > 1 {
            let mut peer = 0.0f64;
            let mut cnt = 0usize;
            for j in 0..parsed.len() {
                if i != j && parsed[j].1.chars().count() >= 6 {
                    peer += char_bigram_f1(ans, &parsed[j].1);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                sc += 1.15 * (peer / cnt as f64);
            }
        }
        if sc > best_sc {
            best_sc = sc;
            best_idx = i;
        }
    }

    let win = &parsed[best_idx];
    let has_valid_think = win.0.is_some();
    (win.0.clone(), win.1.clone(), has_valid_think)
}

pub(crate) trait StrTrimHelper {
    fn strip_prefix_or_trim(&self) -> &str;
}
impl StrTrimHelper for str {
    fn strip_prefix_or_trim(&self) -> &str {
        self.trim()
    }
}
