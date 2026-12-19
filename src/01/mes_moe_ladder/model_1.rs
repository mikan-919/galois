#[allow(unused_imports)]
use super::*;

pub struct WaterfallMesMoe {
    pub spec: WfMesScaleSpec,
    pub use_orth: bool,

    pub(crate) e_rgb: Param1D,
    pub(crate) conv_w: Param1D,
    pub(crate) conv_b: Param1D,
    pub(crate) role_zero: Buf,
    pub(crate) role_chair: Param1D,

    pub(crate) layers: Vec<WfMesMoeLayer>,
    pub(crate) mid_emitter: CardEmitterD,
    pub(crate) top_emitter: CardEmitterD,
    pub(crate) stem_speller: CouncilSpellerD,
    pub(crate) mid_speller: CouncilSpellerD,
    pub(crate) top_speller: CouncilSpellerD,
    pub(crate) copy_speller: ByteCopySpellerD,

    pub(crate) ln_f: Param1D,
    pub(crate) c_r: Param1D,
    pub(crate) c_g: Param1D,
    pub(crate) gamma_gb: Param1D,
    pub(crate) w_r: Param1D,
    pub(crate) w_g: Param1D,
    pub(crate) w_b: Param1D,

    pub step: usize,
    pub ref_step_bytes: usize,
    pub tau_data_cum: f64,
    pub rc_mode: i32,
}

impl WaterfallMesMoe {
    pub fn new(spec: WfMesScaleSpec, ref_step_bytes: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d = spec.d_model;
        let s_d = 1.0 / (d as f32).sqrt();

        let e_rgb = Param1D::from_vec(normal_vec(&mut rng, 3 * 256 * d, 0.03));
        let conv_w = Param1D::from_vec(normal_vec(&mut rng, 4 * d, 0.08));
        let conv_b = Param1D::from_vec(vec![0.0; d]);
        let role_chair = Param1D::from_vec(normal_vec(&mut rng, d, 0.02));

        let layers = (0..spec.n_layers)
            .map(|_| WfMesMoeLayer::new(spec, &mut rng))
            .collect();
        let mid_emitter = CardEmitterD::new(d, &mut rng);
        let top_emitter = CardEmitterD::new(d, &mut rng);
        let stem_speller = CouncilSpellerD::new(d, spec.d_spell_stem, 0.65, &mut rng);
        let mid_speller = CouncilSpellerD::new(d, spec.d_spell_mid, 0.65, &mut rng);
        let top_speller = CouncilSpellerD::new(d, spec.d_spell_top, 0.80, &mut rng);
        let copy_speller = ByteCopySpellerD::new(d, &mut rng);

        let ln_f = Param1D::from_vec(vec![1.0; d]);
        let c_r = Param1D::from_vec(normal_vec(&mut rng, 256 * d, 0.04));
        let c_g = Param1D::from_vec(normal_vec(&mut rng, 256 * d, 0.04));
        let gamma_gb = Param1D::from_vec(vec![0.50; 2 * d]);
        let w_r = Param1D::from_vec(normal_vec(&mut rng, VOCAB_PAD * d, s_d * 0.5));
        let w_g = Param1D::from_vec(normal_vec(&mut rng, VOCAB_PAD * d, s_d * 0.5));
        let w_b = Param1D::from_vec(normal_vec(&mut rng, VOCAB_PAD * d, s_d * 0.5));

        Self {
            spec,
            use_orth: true,
            e_rgb,
            conv_w,
            conv_b,
            role_zero: Buf::zeros(d),
            role_chair,
            layers,
            mid_emitter,
            top_emitter,
            stem_speller,
            mid_speller,
            top_speller,
            copy_speller,
            ln_f,
            c_r,
            c_g,
            gamma_gb,
            w_r,
            w_g,
            w_b,
            step: 0,
            ref_step_bytes: ref_step_bytes.max(64),
            tau_data_cum: 0.0,
            rc_mode: 5,
        }
    }

    pub fn total_params_allocated(&self) -> usize {
        self.e_rgb.len()
            + self.conv_w.len()
            + self.conv_b.len()
            + self.role_chair.len()
            + self.layers.iter().map(|l| l.num_params()).sum::<usize>()
            + self.mid_emitter.num_params()
            + self.top_emitter.num_params()
            + self.stem_speller.num_params()
            + self.mid_speller.num_params()
            + self.top_speller.num_params()
            + self.copy_speller.num_params()
            + self.ln_f.len()
            + self.c_r.len()
            + self.c_g.len()
            + self.gamma_gb.len()
            + self.w_r.len()
            + self.w_g.len()
            + self.w_b.len()
    }

    pub fn total_params_active(&self) -> usize {
        self.total_params_allocated() - 3 * (VOCAB_PAD - 256) * self.spec.d_model
    }

    pub fn mean_expert_gates(&self) -> [f32; 4] {
        let mut acc = [0.0f32; 4];
        let nl = self.layers.len().max(1) as f32;
        for l in &self.layers {
            let g = l.last_gates.get();
            for i in 0..4 {
                acc[i] += g[i] / nl;
            }
        }
        acc
    }

    pub(crate) fn collect_grad_ptrs(&mut self) -> (Vec<*mut f32>, Vec<i32>) {
        let mut ptrs = Vec::with_capacity(192);
        let mut lens = Vec::with_capacity(192);
        let mut push = |b: &mut Buf| {
            ptrs.push(b.as_mut_ptr());
            lens.push(b.len() as i32);
        };
        push(&mut self.e_rgb.g);
        push(&mut self.conv_w.g);
        push(&mut self.conv_b.g);
        push(&mut self.role_chair.g);
        push(&mut self.ln_f.g);
        push(&mut self.c_r.g);
        push(&mut self.c_g.g);
        push(&mut self.gamma_gb.g);
        push(&mut self.w_r.g);
        push(&mut self.w_g.g);
        push(&mut self.w_b.g);
        for em in [&mut self.mid_emitter, &mut self.top_emitter] {
            push(&mut em.slot_emb.g);
            push(&mut em.w_rec.g);
            push(&mut em.ln_card.g);
            push(&mut em.w_vkq.g);
            push(&mut em.w_gate.g);
        }
        for sp in [
            &mut self.stem_speller,
            &mut self.mid_speller,
            &mut self.top_speller,
        ] {
            push(&mut sp.pos_emb16.g);
            push(&mut sp.ln_chair.g);
            push(&mut sp.w_qu.g);
            push(&mut sp.bias5.g);
            push(&mut sp.w_ctx.g);
            push(&mut sp.b_ctx.g);
            push(&mut sp.w_ev.g);
            push(&mut sp.w_out.g);
            push(&mut sp.gamma.g);
        }
        push(&mut self.copy_speller.w_k_cur.g);
        push(&mut self.copy_speller.w_k_prev.g);
        push(&mut self.copy_speller.w_q.g);
        push(&mut self.copy_speller.scale_q_rgb.g);
        push(&mut self.copy_speller.bias_q_rgb.g);
        push(&mut self.copy_speller.w_gate_r.g);
        push(&mut self.copy_speller.w_gate_g.g);
        push(&mut self.copy_speller.w_gate_b.g);
        push(&mut self.copy_speller.b_gate_rgb.g);
        push(&mut self.copy_speller.seat_bias.g);
        for l in &mut self.layers {
            push(&mut l.norm1.g);
            push(&mut l.post_norm1.g);
            push(&mut l.norm2.g);
            push(&mut l.post_norm2.g);
            push(&mut l.kv_qkv.g);
            push(&mut l.kv_qn.g);
            push(&mut l.kv_kn.g);
            push(&mut l.kv_beta.g);
            push(&mut l.kv_gloc.g);
            push(&mut l.kv_gglb.g);
            push(&mut l.tpr_main.g);
            push(&mut l.tpr_gates.g);
            push(&mut l.tpr_qaks.g);
            push(&mut l.r_wfam.g);
            push(&mut l.r_bfam.g);
            push(&mut l.r_wkv_sh.g);
            push(&mut l.r_wtpr_sh.g);
            push(&mut l.o_w.g);
            push(&mut l.ffn_w1.g);
            push(&mut l.ffn_w2.g);
        }
        (ptrs, lens)
    }

    pub fn zero_grad(&mut self) {
        let (ptrs, lens) = self.collect_grad_ptrs();
        backend::multi_zero_ptrs(&ptrs, &lens);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rgb_subhead_loss_and_bwd(
        &mut self,
        h_r: &Buf,
        d_rgb_tgt: &Buf,
        d_rgb_w: &Buf,
        byte_keys: &Buf,
        valid_bytes: &Buf,
        mut dbyte_keys_accum: Option<&mut Buf>,
        loss_acc_opt: Option<(&mut Buf, usize)>,
        b: usize,
        k: usize,
        s_tgt: usize,
        l_sh_bytes: usize,
        active_k: usize,
        inv_denom: f32,
        grad_scale: f32,
        aux_lambda: f32,
        mute_copy: bool,
        need_grad: bool,
        accum_weights: bool,
    ) -> Option<Buf> {
        let d = self.spec.d_model;
        let rows_pix = b * s_tgt;
        let (h_g, h_b) = backend::wf3_rgb_autoreg_cond_fwd(
            h_r,
            d_rgb_tgt,
            &self.c_r.w,
            &self.c_g.w,
            &self.gamma_gb.w,
            rows_pix,
            d,
        );
        let logits_r = backend::rnn_batched_linear_fwd(h_r, &self.w_r.w, 1, rows_pix, d, VOCAB_PAD);
        let logits_g =
            backend::rnn_batched_linear_fwd(&h_g, &self.w_g.w, 1, rows_pix, d, VOCAB_PAD);
        let logits_b =
            backend::rnn_batched_linear_fwd(&h_b, &self.w_b.w, 1, rows_pix, d, VOCAB_PAD);

        let q_r =
            backend::rnn_batched_linear_fwd(h_r, &self.copy_speller.w_q.w, 1, rows_pix, d, D_COPY);
        let q_g =
            backend::rnn_batched_linear_fwd(&h_g, &self.copy_speller.w_q.w, 1, rows_pix, d, D_COPY);
        let q_b =
            backend::rnn_batched_linear_fwd(&h_b, &self.copy_speller.w_q.w, 1, rows_pix, d, D_COPY);
        let gl_r =
            backend::rnn_batched_linear_fwd(h_r, &self.copy_speller.w_gate_r.w, 1, rows_pix, d, 1);
        let gl_g =
            backend::rnn_batched_linear_fwd(&h_g, &self.copy_speller.w_gate_g.w, 1, rows_pix, d, 1);
        let gl_b =
            backend::rnn_batched_linear_fwd(&h_b, &self.copy_speller.w_gate_b.w, 1, rows_pix, d, 1);

        let slot_idx = loss_acc_opt.as_ref().map(|&(_, s)| s).unwrap_or(0);
        let mut lbuf_opt = loss_acc_opt.map(|(lb, _)| lb);

        let (g_r, g_g, g_b) = if accum_weights && need_grad {
            let gr = backend::wf3_ptr_gen_ce_bwd(
                &logits_r,
                d_rgb_tgt,
                Some(d_rgb_w),
                &q_r,
                &gl_r,
                &self.copy_speller.scale_q_rgb.w,
                &self.copy_speller.bias_q_rgb.w,
                &self.copy_speller.b_gate_rgb.w,
                &self.copy_speller.seat_bias.w,
                byte_keys,
                valid_bytes,
                lbuf_opt.as_deref_mut().map(|lb| (lb, slot_idx)),
                Some(&mut self.copy_speller.scale_q_rgb.g),
                Some(&mut self.copy_speller.bias_q_rgb.g),
                Some(&mut self.copy_speller.b_gate_rgb.g),
                Some(&mut self.copy_speller.seat_bias.g),
                dbyte_keys_accum.as_deref_mut(),
                b,
                k,
                s_tgt,
                l_sh_bytes,
                active_k,
                VOCAB_PAD,
                0,
                inv_denom,
                grad_scale,
                aux_lambda,
                mute_copy,
                true,
            );
            let gg = backend::wf3_ptr_gen_ce_bwd(
                &logits_g,
                d_rgb_tgt,
                Some(d_rgb_w),
                &q_g,
                &gl_g,
                &self.copy_speller.scale_q_rgb.w,
                &self.copy_speller.bias_q_rgb.w,
                &self.copy_speller.b_gate_rgb.w,
                &self.copy_speller.seat_bias.w,
                byte_keys,
                valid_bytes,
                lbuf_opt.as_deref_mut().map(|lb| (lb, slot_idx)),
                Some(&mut self.copy_speller.scale_q_rgb.g),
                Some(&mut self.copy_speller.bias_q_rgb.g),
                Some(&mut self.copy_speller.b_gate_rgb.g),
                Some(&mut self.copy_speller.seat_bias.g),
                dbyte_keys_accum.as_deref_mut(),
                b,
                k,
                s_tgt,
                l_sh_bytes,
                active_k,
                VOCAB_PAD,
                1,
                inv_denom,
                grad_scale,
                aux_lambda,
                mute_copy,
                true,
            );
            let gb = backend::wf3_ptr_gen_ce_bwd(
                &logits_b,
                d_rgb_tgt,
                Some(d_rgb_w),
                &q_b,
                &gl_b,
                &self.copy_speller.scale_q_rgb.w,
                &self.copy_speller.bias_q_rgb.w,
                &self.copy_speller.b_gate_rgb.w,
                &self.copy_speller.seat_bias.w,
                byte_keys,
                valid_bytes,
                lbuf_opt.as_deref_mut().map(|lb| (lb, slot_idx)),
                Some(&mut self.copy_speller.scale_q_rgb.g),
                Some(&mut self.copy_speller.bias_q_rgb.g),
                Some(&mut self.copy_speller.b_gate_rgb.g),
                Some(&mut self.copy_speller.seat_bias.g),
                dbyte_keys_accum,
                b,
                k,
                s_tgt,
                l_sh_bytes,
                active_k,
                VOCAB_PAD,
                2,
                inv_denom,
                grad_scale,
                aux_lambda,
                mute_copy,
                true,
            );
            (gr, gg, gb)
        } else {
            let gr = backend::wf3_ptr_gen_ce_bwd(
                &logits_r,
                d_rgb_tgt,
                Some(d_rgb_w),
                &q_r,
                &gl_r,
                &self.copy_speller.scale_q_rgb.w,
                &self.copy_speller.bias_q_rgb.w,
                &self.copy_speller.b_gate_rgb.w,
                &self.copy_speller.seat_bias.w,
                byte_keys,
                valid_bytes,
                lbuf_opt.as_deref_mut().map(|lb| (lb, slot_idx)),
                None,
                None,
                None,
                None,
                dbyte_keys_accum.as_deref_mut(),
                b,
                k,
                s_tgt,
                l_sh_bytes,
                active_k,
                VOCAB_PAD,
                0,
                inv_denom,
                grad_scale,
                aux_lambda,
                mute_copy,
                need_grad,
            );
            let gg = backend::wf3_ptr_gen_ce_bwd(
                &logits_g,
                d_rgb_tgt,
                Some(d_rgb_w),
                &q_g,
                &gl_g,
                &self.copy_speller.scale_q_rgb.w,
                &self.copy_speller.bias_q_rgb.w,
                &self.copy_speller.b_gate_rgb.w,
                &self.copy_speller.seat_bias.w,
                byte_keys,
                valid_bytes,
                lbuf_opt.as_deref_mut().map(|lb| (lb, slot_idx)),
                None,
                None,
                None,
                None,
                dbyte_keys_accum.as_deref_mut(),
                b,
                k,
                s_tgt,
                l_sh_bytes,
                active_k,
                VOCAB_PAD,
                1,
                inv_denom,
                grad_scale,
                aux_lambda,
                mute_copy,
                need_grad,
            );
            let gb = backend::wf3_ptr_gen_ce_bwd(
                &logits_b,
                d_rgb_tgt,
                Some(d_rgb_w),
                &q_b,
                &gl_b,
                &self.copy_speller.scale_q_rgb.w,
                &self.copy_speller.bias_q_rgb.w,
                &self.copy_speller.b_gate_rgb.w,
                &self.copy_speller.seat_bias.w,
                byte_keys,
                valid_bytes,
                lbuf_opt.as_deref_mut().map(|lb| (lb, slot_idx)),
                None,
                None,
                None,
                None,
                dbyte_keys_accum,
                b,
                k,
                s_tgt,
                l_sh_bytes,
                active_k,
                VOCAB_PAD,
                2,
                inv_denom,
                grad_scale,
                aux_lambda,
                mute_copy,
                need_grad,
            );
            (gr, gg, gb)
        };

        if !need_grad {
            return None;
        }

        let (dlog_r, dq_r, dgl_r) = g_r.unwrap();
        let (dlog_g, dq_g, dgl_g) = g_g.unwrap();
        let (dlog_b, dq_b, dgl_b) = g_b.unwrap();

        let mut dhr_in = Buf::uninit(rows_pix * d);
        let mut dhg_in = Buf::uninit(rows_pix * d);
        let mut dhb_in = Buf::uninit(rows_pix * d);
        if accum_weights {
            backend::rnn_batched_linear_bwd(
                &dlog_r,
                h_r,
                &self.w_r.w,
                Some(&mut dhr_in),
                &mut self.w_r.g,
                1,
                rows_pix,
                d,
                VOCAB_PAD,
                0.0,
            );
            backend::rnn_batched_linear_bwd(
                &dq_r,
                h_r,
                &self.copy_speller.w_q.w,
                Some(&mut dhr_in),
                &mut self.copy_speller.w_q.g,
                1,
                rows_pix,
                d,
                D_COPY,
                1.0,
            );
            backend::rnn_batched_linear_bwd(
                &dgl_r,
                h_r,
                &self.copy_speller.w_gate_r.w,
                Some(&mut dhr_in),
                &mut self.copy_speller.w_gate_r.g,
                1,
                rows_pix,
                d,
                1,
                1.0,
            );

            backend::rnn_batched_linear_bwd(
                &dlog_g,
                &h_g,
                &self.w_g.w,
                Some(&mut dhg_in),
                &mut self.w_g.g,
                1,
                rows_pix,
                d,
                VOCAB_PAD,
                0.0,
            );
            backend::rnn_batched_linear_bwd(
                &dq_g,
                &h_g,
                &self.copy_speller.w_q.w,
                Some(&mut dhg_in),
                &mut self.copy_speller.w_q.g,
                1,
                rows_pix,
                d,
                D_COPY,
                1.0,
            );
            backend::rnn_batched_linear_bwd(
                &dgl_g,
                &h_g,
                &self.copy_speller.w_gate_g.w,
                Some(&mut dhg_in),
                &mut self.copy_speller.w_gate_g.g,
                1,
                rows_pix,
                d,
                1,
                1.0,
            );

            backend::rnn_batched_linear_bwd(
                &dlog_b,
                &h_b,
                &self.w_b.w,
                Some(&mut dhb_in),
                &mut self.w_b.g,
                1,
                rows_pix,
                d,
                VOCAB_PAD,
                0.0,
            );
            backend::rnn_batched_linear_bwd(
                &dq_b,
                &h_b,
                &self.copy_speller.w_q.w,
                Some(&mut dhb_in),
                &mut self.copy_speller.w_q.g,
                1,
                rows_pix,
                d,
                D_COPY,
                1.0,
            );
            backend::rnn_batched_linear_bwd(
                &dgl_b,
                &h_b,
                &self.copy_speller.w_gate_b.w,
                Some(&mut dhb_in),
                &mut self.copy_speller.w_gate_b.g,
                1,
                rows_pix,
                d,
                1,
                1.0,
            );

            Some(backend::wf3_rgb_autoreg_cond_bwd(
                h_r,
                d_rgb_tgt,
                &self.c_r.w,
                &self.c_g.w,
                &self.gamma_gb.w,
                &dhr_in,
                &dhg_in,
                &dhb_in,
                &mut self.c_r.g,
                &mut self.c_g.g,
                &mut self.gamma_gb.g,
                rows_pix,
                d,
                true,
            ))
        } else {
            let mut dm_wr = Buf::zeros(self.w_r.len());
            let mut dm_wg = Buf::zeros(self.w_g.len());
            let mut dm_wb = Buf::zeros(self.w_b.len());
            let mut dm_wq = Buf::zeros(self.copy_speller.w_q.len());
            let mut dm_wgr = Buf::zeros(d);
            let mut dm_wgg = Buf::zeros(d);
            let mut dm_wgb = Buf::zeros(d);
            let mut dm_cr = Buf::zeros(self.c_r.len());
            let mut dm_cg = Buf::zeros(self.c_g.len());
            let mut dm_ggb = Buf::zeros(self.gamma_gb.len());

            backend::rnn_batched_linear_bwd(
                &dlog_r,
                h_r,
                &self.w_r.w,
                Some(&mut dhr_in),
                &mut dm_wr,
                1,
                rows_pix,
                d,
                VOCAB_PAD,
                0.0,
            );
            backend::rnn_batched_linear_bwd(
                &dq_r,
                h_r,
                &self.copy_speller.w_q.w,
                Some(&mut dhr_in),
                &mut dm_wq,
                1,
                rows_pix,
                d,
                D_COPY,
                1.0,
            );
            backend::rnn_batched_linear_bwd(
                &dgl_r,
                h_r,
                &self.copy_speller.w_gate_r.w,
                Some(&mut dhr_in),
                &mut dm_wgr,
                1,
                rows_pix,
                d,
                1,
                1.0,
            );

            backend::rnn_batched_linear_bwd(
                &dlog_g,
                &h_g,
                &self.w_g.w,
                Some(&mut dhg_in),
                &mut dm_wg,
                1,
                rows_pix,
                d,
                VOCAB_PAD,
                0.0,
            );
            backend::rnn_batched_linear_bwd(
                &dq_g,
                &h_g,
                &self.copy_speller.w_q.w,
                Some(&mut dhg_in),
                &mut dm_wq,
                1,
                rows_pix,
                d,
                D_COPY,
                1.0,
            );
            backend::rnn_batched_linear_bwd(
                &dgl_g,
                &h_g,
                &self.copy_speller.w_gate_g.w,
                Some(&mut dhg_in),
                &mut dm_wgg,
                1,
                rows_pix,
                d,
                1,
                1.0,
            );

            backend::rnn_batched_linear_bwd(
                &dlog_b,
                &h_b,
                &self.w_b.w,
                Some(&mut dhb_in),
                &mut dm_wb,
                1,
                rows_pix,
                d,
                VOCAB_PAD,
                0.0,
            );
            backend::rnn_batched_linear_bwd(
                &dq_b,
                &h_b,
                &self.copy_speller.w_q.w,
                Some(&mut dhb_in),
                &mut dm_wq,
                1,
                rows_pix,
                d,
                D_COPY,
                1.0,
            );
            backend::rnn_batched_linear_bwd(
                &dgl_b,
                &h_b,
                &self.copy_speller.w_gate_b.w,
                Some(&mut dhb_in),
                &mut dm_wgb,
                1,
                rows_pix,
                d,
                1,
                1.0,
            );

            Some(backend::wf3_rgb_autoreg_cond_bwd(
                h_r,
                d_rgb_tgt,
                &self.c_r.w,
                &self.c_g.w,
                &self.gamma_gb.w,
                &dhr_in,
                &dhg_in,
                &dhb_in,
                &mut dm_cr,
                &mut dm_cg,
                &mut dm_ggb,
                rows_pix,
                d,
                false,
            ))
        }
    }

    pub(crate) fn split_layer_idx(&self) -> usize {
        (self.spec.n_layers / 2).max(1)
    }
}
