#[allow(unused_imports)]
use super::*;

pub struct WaterfallCouncil1M {
    pub n_layers: usize,
    pub d_model: usize,
    pub d_ffn: usize,
    pub d_spell_stem: usize,
    pub d_spell_mid: usize,
    pub d_spell_top: usize,
    pub use_orth: bool,

    pub(crate) e_rgb: Param1D,
    pub(crate) conv_w: Param1D,
    pub(crate) conv_b: Param1D,
    pub(crate) role_zero: Buf,
    pub(crate) role_chair: Param1D,

    pub(crate) layers: Vec<GruSwigluLayerD>,
    pub(crate) mid_emitter: CardEmitterD,
    pub(crate) top_emitter: CardEmitterD,

    pub(crate) stem_speller: CouncilSpellerD, // Site 1: Before Layer 0 (reads `cb_top` deep semantic cards!)
    pub(crate) mid_speller: CouncilSpellerD, // Site 2: After Layer 1  (reads `cb_mid` lexical/phrase cards!)
    pub(crate) top_speller: CouncilSpellerD, // Site 3: After Layer 3  (reads `cb_top` deep semantic cards!)
    pub(crate) copy_speller: ByteCopySpellerD, // Site 4: Phase-Invariant Byte-RGB Pointer-Generator Head!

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

impl WaterfallCouncil1M {
    /// `--scale 1m`: `d_model = 128, d_ffn = 160, d_spell = (96, 96, 128)` + `ByteCopySpeller(D_copy=24)`
    ///   -> exact **`989,802` allocated / `983,658` active params (< `993,905` `minidora-1M`!)**
    /// `--scale 3m`: `d_model = 256, d_ffn = 320, d_spell = (160, 160, 224)` -> `3,135,130` params
    pub fn new_scaled(scale_3m: bool, ref_step_bytes: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let n_layers = 4usize;
        let (d_model, d_ffn, d_spell_stem, d_spell_mid, d_spell_top) = if scale_3m {
            (256, 320, 160, 160, 224)
        } else {
            (128, 160, 96, 96, 128)
        };
        let s_d = 1.0 / (d_model as f32).sqrt();

        let e_rgb = Param1D::from_vec(normal_vec(&mut rng, 3 * 256 * d_model, 0.03));
        let conv_w = Param1D::from_vec(normal_vec(&mut rng, 4 * d_model, 0.08));
        let conv_b = Param1D::from_vec(vec![0.0; d_model]);
        let role_chair = Param1D::from_vec(normal_vec(&mut rng, d_model, 0.02));

        let layers = (0..n_layers)
            .map(|_| GruSwigluLayerD::new(n_layers, d_model, d_ffn, &mut rng))
            .collect();
        let mid_emitter = CardEmitterD::new(d_model, &mut rng);
        let top_emitter = CardEmitterD::new(d_model, &mut rng);

        let stem_speller = CouncilSpellerD::new(d_model, d_spell_stem, 0.65, &mut rng);
        let mid_speller = CouncilSpellerD::new(d_model, d_spell_mid, 0.65, &mut rng);
        let top_speller = CouncilSpellerD::new(d_model, d_spell_top, 0.80, &mut rng);
        let copy_speller = ByteCopySpellerD::new(d_model, &mut rng);

        let ln_f = Param1D::from_vec(vec![1.0; d_model]);
        let c_r = Param1D::from_vec(normal_vec(&mut rng, 256 * d_model, 0.04));
        let c_g = Param1D::from_vec(normal_vec(&mut rng, 256 * d_model, 0.04));
        let gamma_gb = Param1D::from_vec(vec![0.50; 2 * d_model]);
        let w_r = Param1D::from_vec(normal_vec(&mut rng, VOCAB_PAD * d_model, s_d * 0.5));
        let w_g = Param1D::from_vec(normal_vec(&mut rng, VOCAB_PAD * d_model, s_d * 0.5));
        let w_b = Param1D::from_vec(normal_vec(&mut rng, VOCAB_PAD * d_model, s_d * 0.5));

        Self {
            n_layers,
            d_model,
            d_ffn,
            d_spell_stem,
            d_spell_mid,
            d_spell_top,
            use_orth: true,
            e_rgb,
            conv_w,
            conv_b,
            role_zero: Buf::zeros(d_model),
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

    /// True mathematical active parameter count (counting `256` active byte rows on `w_r/w_g/w_b`, excluding 16-row Tensor-Core zero padding)
    /// AND physical allocated buffer count — BOTH strictly `< 993,905` (`minidora-1M`) on `1M`!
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
        self.total_params_allocated() - 3 * (VOCAB_PAD - 256) * self.d_model
    }

    pub(crate) fn collect_grad_ptrs(&mut self) -> (Vec<*mut f32>, Vec<i32>) {
        let mut ptrs = Vec::with_capacity(128);
        let mut lens = Vec::with_capacity(128);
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
            push(&mut l.ln1.g);
            push(&mut l.w_x.g);
            push(&mut l.r_gru.g);
            push(&mut l.b_gru.g);
            push(&mut l.w_o.g);
            push(&mut l.ln2.g);
            push(&mut l.w_up.g);
            push(&mut l.w_down.g);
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
        let d = self.d_model;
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
        let d = self.d_model;
        let k_use = k.max(1);
        let n_prem = b * k_use;
        let dbgru_zero = Buf::zeros(3 * d);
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
            let (xp1, _) = self.layers[0].forward_seq(xp0, n_prem, s_sh, &dbgru_zero);
            let (xp2, tp1) = self.layers[1].forward_seq(xp1, n_prem, s_sh, &dbgru_zero);
            let cb_mid = self
                .mid_emitter
                .emit_cards(&xp2, &tp1.x_in, &rec_feats, b, k_use, s_sh);
            let (xp3, _) = self.layers[2].forward_seq(xp2, n_prem, s_sh, &dbgru_zero);
            let (xp4, _) = self.layers[3].forward_seq(xp3, n_prem, s_sh, &dbgru_zero);
            let cb_top = self
                .top_emitter
                .emit_cards(&xp4, &tp1.x_mid, &rec_feats, b, k_use, s_sh);
            let ct_copy = self
                .copy_speller
                .emit_byte_keys(&xp4, &d_prem_rgb, n_prem, s_sh);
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
        let (xc0, _, _) =
            self.stem_speller
                .spell_fwd(&xc0_pos, &ct_stem, b, k_use, s_tgt, st_j, early_exit_tau);

        let (xc1, _) = self.layers[0].forward_seq(xc0, b, s_tgt, &dbgru_zero);
        let (xc2_base, _) = self.layers[1].forward_seq(xc1, b, s_tgt, &dbgru_zero);
        let ct_mid = self.mid_speller.convene(
            &xc2_base,
            &cards_mid_vkq,
            &cards_mid_gate,
            b,
            k_use,
            s_tgt,
            mute,
            self.use_orth,
        );
        let (xc2, _, _) =
            self.mid_speller
                .spell_fwd(&xc2_base, &ct_mid, b, k_use, s_tgt, st_j, early_exit_tau);

        let (xc3, _) = self.layers[2].forward_seq(xc2, b, s_tgt, &dbgru_zero);
        let (xc4, _) = self.layers[3].forward_seq(xc3, b, s_tgt, &dbgru_zero);
        let ct_top = self.top_speller.convene(
            &xc4,
            &cards_top_vkq,
            &cards_top_gate,
            b,
            k_use,
            s_tgt,
            mute,
            self.use_orth,
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_pix, d, 1e-5);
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

        // Pure proper normalized mixture `P_final(v)` (`aux_lambda = 0.0`) for exact Shannon BPB & Gate W2 Prefix Invariance!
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
        let d = self.d_model;
        let n_prem = b * k;
        let dbgru_zero = Buf::zeros(3 * d);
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
        let (xp1, _) = self.layers[0].forward_seq(xp0, n_prem, s_sh, &dbgru_zero);
        let (xp2, tp1) = self.layers[1].forward_seq(xp1, n_prem, s_sh, &dbgru_zero);
        let cb_mid = self
            .mid_emitter
            .emit_cards(&xp2, &tp1.x_in, &rec_feats, b, k, s_sh);
        let (xp3, _) = self.layers[2].forward_seq(xp2, n_prem, s_sh, &dbgru_zero);
        let (xp4, _) = self.layers[3].forward_seq(xp3, n_prem, s_sh, &dbgru_zero);
        let cb_top = self
            .top_emitter
            .emit_cards(&xp4, &tp1.x_mid, &rec_feats, b, k, s_sh);
        let ct_copy = self
            .copy_speller
            .emit_byte_keys(&xp4, &d_prem_rgb, n_prem, s_sh);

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
        let (xc0, _, _) = self
            .stem_speller
            .spell_fwd(&xc0_pos, &ct_stem, b, k, s_tgt, k - 1, 0.0);

        let (xc1, _) = self.layers[0].forward_seq(xc0, b, s_tgt, &dbgru_zero);
        let (xc2_base, _) = self.layers[1].forward_seq(xc1, b, s_tgt, &dbgru_zero);
        let ct_mid = self.mid_speller.convene(
            &xc2_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b,
            k,
            s_tgt,
            false,
            self.use_orth,
        );
        let (xc2, _, _) = self
            .mid_speller
            .spell_fwd(&xc2_base, &ct_mid, b, k, s_tgt, k - 1, 0.0);

        let (xc3, _) = self.layers[2].forward_seq(xc2, b, s_tgt, &dbgru_zero);
        let (xc4, _) = self.layers[3].forward_seq(xc3, b, s_tgt, &dbgru_zero);
        let ct_top = self.top_speller.convene(
            &xc4,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b,
            k,
            s_tgt,
            false,
            self.use_orth,
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_pix, d, 1e-5);

        let (y_final, _, _) =
            self.top_speller
                .spell_fwd(&x_norm_f, &ct_top, b, k, s_tgt, k - 1, 0.0);
        let j_sub = mid_stage_j.min(k - 1);
        let (y_sub, _, _) = self
            .top_speller
            .spell_fwd(&x_norm_f, &ct_top, b, k, s_tgt, j_sub, 0.0);

        let mut loss_acc = Buf::zeros(4);
        for (slot, act_k, y_cur) in [(0usize, k, &y_final), (1usize, j_sub + 1, &y_sub)] {
            let (hg, hb) = backend::wf3_rgb_autoreg_cond_fwd(
                y_cur,
                &d_rgb_tgt,
                &self.c_r.w,
                &self.c_g.w,
                &self.gamma_gb.w,
                rows_pix,
                d,
            );
            let lr = backend::rnn_batched_linear_fwd(y_cur, &self.w_r.w, 1, rows_pix, d, VOCAB_PAD);
            let lg = backend::rnn_batched_linear_fwd(&hg, &self.w_g.w, 1, rows_pix, d, VOCAB_PAD);
            let lb = backend::rnn_batched_linear_fwd(&hb, &self.w_b.w, 1, rows_pix, d, VOCAB_PAD);
            let qr = backend::rnn_batched_linear_fwd(
                y_cur,
                &self.copy_speller.w_q.w,
                1,
                rows_pix,
                d,
                D_COPY,
            );
            let qg = backend::rnn_batched_linear_fwd(
                &hg,
                &self.copy_speller.w_q.w,
                1,
                rows_pix,
                d,
                D_COPY,
            );
            let qb = backend::rnn_batched_linear_fwd(
                &hb,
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
                &hg,
                &self.copy_speller.w_gate_g.w,
                1,
                rows_pix,
                d,
                1,
            );
            let glb = backend::rnn_batched_linear_fwd(
                &hb,
                &self.copy_speller.w_gate_b.w,
                1,
                rows_pix,
                d,
                1,
            );
            for (c_ch, lg_c, qr_c, gl_c) in [
                (0usize, &lr, &qr, &glr),
                (1usize, &lg, &qg, &glg),
                (2usize, &lb, &qb, &glb),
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
        let losses = backend::swarm_unpack_losses_f64(&loss_acc, 2);
        0.80 * losses[0] + 0.20 * losses[1]
    }
}
