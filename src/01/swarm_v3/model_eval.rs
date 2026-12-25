#[allow(unused_imports)]
use super::*;

pub struct WaterfallCouncilV3Rgb {
    pub n_layers: usize,
    pub d_ffn: usize,
    pub use_orth: bool,

    // Byte-RGB 3-Byte Tuple Input Embedding + 12B Causal Pixel Conv
    pub(crate) e_rgb: Param1D,  // [3 * 256, D_MODEL]
    pub(crate) conv_w: Param1D, // [4, D_MODEL]
    pub(crate) conv_b: Param1D, // [D_MODEL]
    pub(crate) role_zero: Buf,
    pub(crate) role_chair: Param1D,

    pub(crate) layers: Vec<GruSwigluLayer>,
    pub(crate) mid_chamber: OrthogonalCouncilChamber,
    pub(crate) top_chamber: OrthogonalCouncilChamber,

    pub(crate) ln_f: Param1D,
    // Multiplicative-Additive Intra-Step Autoregressive Sub-Head (`r -> g(r) -> b(r, g)`)
    pub(crate) c_r: Param1D,      // [256, D_MODEL]
    pub(crate) c_g: Param1D,      // [256, D_MODEL]
    pub(crate) gamma_gb: Param1D, // [2 * D_MODEL]
    pub(crate) w_r: Param1D,      // [VOCAB_PAD, D_MODEL]
    pub(crate) w_g: Param1D,      // [VOCAB_PAD, D_MODEL]
    pub(crate) w_b: Param1D,      // [VOCAB_PAD, D_MODEL]

    pub step: usize,
    pub ref_step_bytes: usize,
    pub tau_data_cum: f64,
    pub rc_mode: i32,
}

impl WaterfallCouncilV3Rgb {
    pub fn new(ref_step_bytes: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let n_layers = 4usize;
        let d_ffn = D_FFN;
        let s_d = 1.0 / (D_MODEL as f32).sqrt();

        let e_rgb = Param1D::from_vec(normal_vec(&mut rng, 3 * 256 * D_MODEL, 0.03));
        let conv_w = Param1D::from_vec(normal_vec(&mut rng, 4 * D_MODEL, 0.08));
        let conv_b = Param1D::from_vec(vec![0.0; D_MODEL]);
        let role_chair = Param1D::from_vec(normal_vec(&mut rng, D_MODEL, 0.02));

        let layers = (0..n_layers)
            .map(|_| GruSwigluLayer::new(n_layers, d_ffn, &mut rng))
            .collect();
        let mid_chamber = OrthogonalCouncilChamber::new(D_SPELL_MID, 0.55, &mut rng);
        let top_chamber = OrthogonalCouncilChamber::new(D_SPELL_TOP, 0.75, &mut rng);

        let ln_f = Param1D::from_vec(vec![1.0; D_MODEL]);
        let c_r = Param1D::from_vec(normal_vec(&mut rng, 256 * D_MODEL, 0.04));
        let c_g = Param1D::from_vec(normal_vec(&mut rng, 256 * D_MODEL, 0.04));
        let gamma_gb = Param1D::from_vec(vec![0.50; 2 * D_MODEL]);
        let w_r = Param1D::from_vec(normal_vec(&mut rng, VOCAB_PAD * D_MODEL, s_d * 0.5));
        let w_g = Param1D::from_vec(normal_vec(&mut rng, VOCAB_PAD * D_MODEL, s_d * 0.5));
        let w_b = Param1D::from_vec(normal_vec(&mut rng, VOCAB_PAD * D_MODEL, s_d * 0.5));

        Self {
            n_layers,
            d_ffn,
            use_orth: true,
            e_rgb,
            conv_w,
            conv_b,
            role_zero: Buf::zeros(D_MODEL),
            role_chair,
            layers,
            mid_chamber,
            top_chamber,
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

    pub fn total_params(&self) -> usize {
        self.e_rgb.len()
            + self.conv_w.len()
            + self.conv_b.len()
            + self.role_chair.len()
            + self.layers.iter().map(|l| l.num_params()).sum::<usize>()
            + self.mid_chamber.num_params()
            + self.top_chamber.num_params()
            + self.ln_f.len()
            + self.c_r.len()
            + self.c_g.len()
            + self.gamma_gb.len()
            + self.w_r.len()
            + self.w_g.len()
            + self.w_b.len()
    }

    pub(crate) fn collect_grad_ptrs(&mut self) -> (Vec<*mut f32>, Vec<i32>) {
        let mut ptrs = Vec::with_capacity(96);
        let mut lens = Vec::with_capacity(96);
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
        for ch in [&mut self.mid_chamber, &mut self.top_chamber] {
            push(&mut ch.slot_emb.g);
            push(&mut ch.w_rec.g);
            push(&mut ch.ln_card.g);
            push(&mut ch.w_vkq.g);
            push(&mut ch.w_gate.g);
            push(&mut ch.pos_emb16.g);
            push(&mut ch.ln_chair.g);
            push(&mut ch.w_qu.g);
            push(&mut ch.bias5.g);
            push(&mut ch.w_ctx.g);
            push(&mut ch.b_ctx.g);
            push(&mut ch.w_ev.g);
            push(&mut ch.w_out.g);
            push(&mut ch.gamma.g);
        }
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

    pub(crate) fn speak_fee_per_bt(&self, b: usize, k: usize, s_tgt: usize) -> f32 {
        let lambda_speak = 0.0008f32;
        lambda_speak / ((b * s_tgt * k.max(1) * 2) as f32)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rgb_subhead_loss_and_bwd(
        &mut self,
        h_r: &Buf,
        d_rgb_tgt: &Buf,
        d_rgb_w: &Buf,
        loss_acc_opt: Option<(&mut Buf, usize)>,
        rows_pix: usize,
        n_classes: usize,
        inv_denom: f32,
        grad_scale: f32,
        need_grad: bool,
        accum_weights: bool,
    ) -> Option<Buf> {
        let (h_g, h_b) = backend::wf3_rgb_autoreg_cond_fwd(
            h_r,
            d_rgb_tgt,
            &self.c_r.w,
            &self.c_g.w,
            &self.gamma_gb.w,
            rows_pix,
            D_MODEL,
        );
        let logits_r =
            backend::rnn_batched_linear_fwd(h_r, &self.w_r.w, 1, rows_pix, D_MODEL, VOCAB_PAD);
        let logits_g =
            backend::rnn_batched_linear_fwd(&h_g, &self.w_g.w, 1, rows_pix, D_MODEL, VOCAB_PAD);
        let logits_b =
            backend::rnn_batched_linear_fwd(&h_b, &self.w_b.w, 1, rows_pix, D_MODEL, VOCAB_PAD);

        let slot_idx = loss_acc_opt.as_ref().map(|&(_, s)| s).unwrap_or(0);
        let mut dlog_r = None;
        let mut dlog_g = None;
        let mut dlog_b = None;

        if let Some((lbuf, _)) = loss_acc_opt {
            dlog_r = backend::wf_weighted_ce_vocab_dev(
                &logits_r,
                d_rgb_tgt,
                Some(d_rgb_w),
                Some((lbuf, slot_idx)),
                rows_pix,
                VOCAB_PAD,
                n_classes,
                3,
                0,
                inv_denom,
                grad_scale,
                need_grad,
            );
            dlog_g = backend::wf_weighted_ce_vocab_dev(
                &logits_g,
                d_rgb_tgt,
                Some(d_rgb_w),
                Some((lbuf, slot_idx)),
                rows_pix,
                VOCAB_PAD,
                n_classes,
                3,
                1,
                inv_denom,
                grad_scale,
                need_grad,
            );
            dlog_b = backend::wf_weighted_ce_vocab_dev(
                &logits_b,
                d_rgb_tgt,
                Some(d_rgb_w),
                Some((lbuf, slot_idx)),
                rows_pix,
                VOCAB_PAD,
                n_classes,
                3,
                2,
                inv_denom,
                grad_scale,
                need_grad,
            );
        } else if need_grad {
            dlog_r = backend::wf_weighted_ce_vocab_dev(
                &logits_r,
                d_rgb_tgt,
                Some(d_rgb_w),
                None,
                rows_pix,
                VOCAB_PAD,
                n_classes,
                3,
                0,
                inv_denom,
                grad_scale,
                true,
            );
            dlog_g = backend::wf_weighted_ce_vocab_dev(
                &logits_g,
                d_rgb_tgt,
                Some(d_rgb_w),
                None,
                rows_pix,
                VOCAB_PAD,
                n_classes,
                3,
                1,
                inv_denom,
                grad_scale,
                true,
            );
            dlog_b = backend::wf_weighted_ce_vocab_dev(
                &logits_b,
                d_rgb_tgt,
                Some(d_rgb_w),
                None,
                rows_pix,
                VOCAB_PAD,
                n_classes,
                3,
                2,
                inv_denom,
                grad_scale,
                true,
            );
        }

        if !need_grad {
            return None;
        }

        let mut dhr_in = Buf::uninit(rows_pix * D_MODEL);
        let mut dhg_in = Buf::uninit(rows_pix * D_MODEL);
        let mut dhb_in = Buf::uninit(rows_pix * D_MODEL);
        if accum_weights {
            backend::rnn_batched_linear_bwd(
                &dlog_r.unwrap(),
                h_r,
                &self.w_r.w,
                Some(&mut dhr_in),
                &mut self.w_r.g,
                1,
                rows_pix,
                D_MODEL,
                VOCAB_PAD,
                0.0,
            );
            backend::rnn_batched_linear_bwd(
                &dlog_g.unwrap(),
                &h_g,
                &self.w_g.w,
                Some(&mut dhg_in),
                &mut self.w_g.g,
                1,
                rows_pix,
                D_MODEL,
                VOCAB_PAD,
                0.0,
            );
            backend::rnn_batched_linear_bwd(
                &dlog_b.unwrap(),
                &h_b,
                &self.w_b.w,
                Some(&mut dhb_in),
                &mut self.w_b.g,
                1,
                rows_pix,
                D_MODEL,
                VOCAB_PAD,
                0.0,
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
                D_MODEL,
                true,
            ))
        } else {
            let mut dm_wr = Buf::zeros(self.w_r.len());
            let mut dm_wg = Buf::zeros(self.w_g.len());
            let mut dm_wb = Buf::zeros(self.w_b.len());
            let mut dm_cr = Buf::zeros(self.c_r.len());
            let mut dm_cg = Buf::zeros(self.c_g.len());
            let mut dm_ggb = Buf::zeros(self.gamma_gb.len());
            backend::rnn_batched_linear_bwd(
                &dlog_r.unwrap(),
                h_r,
                &self.w_r.w,
                Some(&mut dhr_in),
                &mut dm_wr,
                1,
                rows_pix,
                D_MODEL,
                VOCAB_PAD,
                0.0,
            );
            backend::rnn_batched_linear_bwd(
                &dlog_g.unwrap(),
                &h_g,
                &self.w_g.w,
                Some(&mut dhg_in),
                &mut dm_wg,
                1,
                rows_pix,
                D_MODEL,
                VOCAB_PAD,
                0.0,
            );
            backend::rnn_batched_linear_bwd(
                &dlog_b.unwrap(),
                &h_b,
                &self.w_b.w,
                Some(&mut dhb_in),
                &mut dm_wb,
                1,
                rows_pix,
                D_MODEL,
                VOCAB_PAD,
                0.0,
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
                D_MODEL,
                false,
            ))
        }
    }

    /// Exact byte-level BPB evaluation at arbitrary `(K, stage_j, early_exit_tau, mute)`!
    #[allow(clippy::too_many_arguments)]
    pub fn eval_bpb_mode(
        &self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        b: usize,
        k: usize,
        l_sh_bytes: usize,
        l_tgt_bytes: usize,
        eval_stage_j: Option<usize>,
        early_exit_tau: f32,
        mute: bool,
    ) -> (f64, f32, f64) {
        let k_use = k.max(1);
        let n_prem = b * k_use;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);

        let (rgb_in_v, rgb_tgt_v, rgb_w_v, s_tgt, active_bytes) =
            pack_target_rgb_f32(tgt_x, tgt_y, None, b, l_tgt_bytes);
        let rows_pix = b * s_tgt;
        let d_rgb_in = Buf::from_slice(&rgb_in_v);
        let d_rgb_tgt = Buf::from_slice(&rgb_tgt_v);
        let d_rgb_w = Buf::from_slice(&rgb_w_v);

        let (cards_mid_vkq, cards_mid_gate, cards_top_vkq, cards_top_gate) = if mute {
            (
                Buf::zeros(n_prem * N_CARDS * 192),
                Buf::zeros(n_prem * N_CARDS * 3),
                Buf::zeros(n_prem * N_CARDS * 192),
                Buf::zeros(n_prem * N_CARDS * 3),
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
                D_MODEL,
            );
            let (xp1, _) = self.layers[0].forward_seq(xp0, n_prem, s_sh, &dbgru_zero, self.d_ffn);
            let (xp2, tp1) = self.layers[1].forward_seq(xp1, n_prem, s_sh, &dbgru_zero, self.d_ffn);
            let cb_mid = self
                .mid_chamber
                .emit_cards(&xp2, &tp1.x_in, &rec_feats, b, k_use, s_sh);
            let (xp3, _) = self.layers[2].forward_seq(xp2, n_prem, s_sh, &dbgru_zero, self.d_ffn);
            let (xp4, _) = self.layers[3].forward_seq(xp3, n_prem, s_sh, &dbgru_zero, self.d_ffn);
            let cb_top = self
                .top_chamber
                .emit_cards(&xp4, &tp1.x_mid, &rec_feats, b, k_use, s_sh);
            (
                cb_mid.cards_vkq,
                cb_mid.cards_gate,
                cb_top.cards_vkq,
                cb_top.cards_gate,
            )
        };

        let st_j = eval_stage_j.unwrap_or(k_use - 1).min(k_use - 1);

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
        let (xc1, _) = self.layers[0].forward_seq(xc0, b, s_tgt, &dbgru_zero, self.d_ffn);
        let (xc2_base, _) = self.layers[1].forward_seq(xc1, b, s_tgt, &dbgru_zero, self.d_ffn);

        let ct_mid = self.mid_chamber.convene_council(
            &xc2_base,
            &cards_mid_vkq,
            &cards_mid_gate,
            b,
            k_use,
            s_tgt,
            mute,
            self.use_orth,
        );
        let (xc2, _, spk_mid) = self.mid_chamber.spell_stage_fwd(
            &xc2_base,
            &ct_mid,
            b,
            k_use,
            s_tgt,
            st_j,
            early_exit_tau,
        );

        let (xc3, _) = self.layers[2].forward_seq(xc2, b, s_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, _) = self.layers[3].forward_seq(xc3, b, s_tgt, &dbgru_zero, self.d_ffn);

        let ct_top = self.top_chamber.convene_council(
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
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_pix, D_MODEL, 1e-5);
        let (y_res, _, spk_top) = self.top_chamber.spell_stage_fwd(
            &x_norm_f,
            &ct_top,
            b,
            k_use,
            s_tgt,
            st_j,
            early_exit_tau,
        );

        let (h_g, h_b) = backend::wf3_rgb_autoreg_cond_fwd(
            &y_res,
            &d_rgb_tgt,
            &self.c_r.w,
            &self.c_g.w,
            &self.gamma_gb.w,
            rows_pix,
            D_MODEL,
        );
        let logits_r =
            backend::rnn_batched_linear_fwd(&y_res, &self.w_r.w, 1, rows_pix, D_MODEL, VOCAB_PAD);
        let logits_g =
            backend::rnn_batched_linear_fwd(&h_g, &self.w_g.w, 1, rows_pix, D_MODEL, VOCAB_PAD);
        let logits_b =
            backend::rnn_batched_linear_fwd(&h_b, &self.w_b.w, 1, rows_pix, D_MODEL, VOCAB_PAD);

        let inv_denom = 1.0f32 / active_bytes;
        let mut loss_acc = Buf::zeros(4);
        let _ = backend::wf_weighted_ce_vocab_dev(
            &logits_r,
            &d_rgb_tgt,
            Some(&d_rgb_w),
            Some((&mut loss_acc, 0)),
            rows_pix,
            VOCAB_PAD,
            256,
            3,
            0,
            inv_denom,
            0.0,
            false,
        );
        let _ = backend::wf_weighted_ce_vocab_dev(
            &logits_g,
            &d_rgb_tgt,
            Some(&d_rgb_w),
            Some((&mut loss_acc, 0)),
            rows_pix,
            VOCAB_PAD,
            256,
            3,
            1,
            inv_denom,
            0.0,
            false,
        );
        let _ = backend::wf_weighted_ce_vocab_dev(
            &logits_b,
            &d_rgb_tgt,
            Some(&d_rgb_w),
            Some((&mut loss_acc, 0)),
            rows_pix,
            VOCAB_PAD,
            256,
            3,
            2,
            inv_denom,
            0.0,
            false,
        );
        let ce_nats = backend::swarm_unpack_losses_f64(&loss_acc, 1)[0];
        let bpb = ce_nats / std::f64::consts::LN_2;

        let gate_mean = if mute {
            0.0
        } else {
            let act_vec = ct_top.act_stages.to_vec();
            let mut sum = 0.0f64;
            let k_cnt = st_j + 1;
            for bi in 0..b {
                for j in 0..k_cnt {
                    let base = (bi * k_use + j) * s_tgt;
                    for ti in 0..s_tgt {
                        sum += act_vec[base + ti] as f64;
                    }
                }
            }
            (sum / ((b * k_cnt * s_tgt).max(1) as f64)) as f32
        };
        let avg_spk = if mute {
            0.0
        } else if early_exit_tau > 0.0 {
            0.5 * (spk_mid + spk_top)
        } else {
            (st_j + 1) as f64
        };
        (bpb, gate_mean, avg_spk)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_chunked(
        &self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        b: usize,
        k: usize,
        l_sh_bytes: usize,
        l_tgt_bytes: usize,
        early_exit_tau: f32,
        mute: bool,
        chunk_b: usize,
    ) -> (f64, f32, f64) {
        let cb_max = chunk_b.max(1);
        let k_use = k.max(1);
        let mut bpb_acc = 0.0f64;
        let mut g_acc = 0.0f64;
        let mut spk_acc = 0.0f64;
        let mut done = 0usize;
        while done < b {
            let cb = (b - done).min(cb_max);
            let p_slice = if mute {
                &[][..]
            } else {
                &prem_bk[done * k_use * l_sh_bytes..(done + cb) * k_use * l_sh_bytes]
            };
            let tx_slice = &tgt_x[done * l_tgt_bytes..(done + cb) * l_tgt_bytes];
            let ty_slice = &tgt_y[done * l_tgt_bytes..(done + cb) * l_tgt_bytes];
            let (b_c, g_c, s_c) = self.eval_bpb_mode(
                p_slice,
                tx_slice,
                ty_slice,
                cb,
                k_use,
                l_sh_bytes,
                l_tgt_bytes,
                None,
                early_exit_tau,
                mute,
            );
            bpb_acc += b_c * (cb as f64);
            g_acc += (g_c as f64) * (cb as f64);
            spk_acc += s_c * (cb as f64);
            done += cb;
        }
        let inv_b = 1.0 / (b.max(1) as f64);
        (bpb_acc * inv_b, (g_acc * inv_b) as f32, spk_acc * inv_b)
    }

    /// Per-byte `[B * l_tgt_bytes, 256]` logit extractor used by Gate W3-v3 Byte-Level Causality Audit!
    pub fn forward_all_byte_logits(
        &self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        b: usize,
        k: usize,
        l_sh_bytes: usize,
        l_tgt_bytes: usize,
    ) -> Vec<f32> {
        let k_use = k.max(1);
        let n_prem = b * k_use;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);

        let (prem_rgb_v, s_sh) = pack_premise_rgb_f32(prem_bk, n_prem, l_sh_bytes);
        let (rgb_in_v, rgb_tgt_v, _, s_tgt, _) =
            pack_target_rgb_f32(tgt_x, tgt_y, None, b, l_tgt_bytes);
        let rows_pix = b * s_tgt;
        let d_prem_rgb = Buf::from_slice(&prem_rgb_v);
        let d_rgb_in = Buf::from_slice(&rgb_in_v);
        let d_rgb_tgt = Buf::from_slice(&rgb_tgt_v);
        let rec_feats = build_recency_feats_dev(k_use);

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
        let (xp1, _) = self.layers[0].forward_seq(xp0, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let (xp2, tp1) = self.layers[1].forward_seq(xp1, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let cb_mid = self
            .mid_chamber
            .emit_cards(&xp2, &tp1.x_in, &rec_feats, b, k_use, s_sh);
        let (xp3, _) = self.layers[2].forward_seq(xp2, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let (xp4, _) = self.layers[3].forward_seq(xp3, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let cb_top = self
            .top_chamber
            .emit_cards(&xp4, &tp1.x_mid, &rec_feats, b, k_use, s_sh);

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
        let (xc1, _) = self.layers[0].forward_seq(xc0, b, s_tgt, &dbgru_zero, self.d_ffn);
        let (xc2_base, _) = self.layers[1].forward_seq(xc1, b, s_tgt, &dbgru_zero, self.d_ffn);
        let ct_mid = self.mid_chamber.convene_council(
            &xc2_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b,
            k_use,
            s_tgt,
            false,
            self.use_orth,
        );
        let (xc2, _, _) =
            self.mid_chamber
                .spell_stage_fwd(&xc2_base, &ct_mid, b, k_use, s_tgt, k_use - 1, 0.0);
        let (xc3, _) = self.layers[2].forward_seq(xc2, b, s_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, _) = self.layers[3].forward_seq(xc3, b, s_tgt, &dbgru_zero, self.d_ffn);
        let ct_top = self.top_chamber.convene_council(
            &xc4,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b,
            k_use,
            s_tgt,
            false,
            self.use_orth,
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_pix, D_MODEL, 1e-5);
        let (y_res, _, _) =
            self.top_chamber
                .spell_stage_fwd(&x_norm_f, &ct_top, b, k_use, s_tgt, k_use - 1, 0.0);

        let (h_g, h_b) = backend::wf3_rgb_autoreg_cond_fwd(
            &y_res,
            &d_rgb_tgt,
            &self.c_r.w,
            &self.c_g.w,
            &self.gamma_gb.w,
            rows_pix,
            D_MODEL,
        );
        let lr =
            backend::rnn_batched_linear_fwd(&y_res, &self.w_r.w, 1, rows_pix, D_MODEL, VOCAB_PAD)
                .to_vec();
        let lg =
            backend::rnn_batched_linear_fwd(&h_g, &self.w_g.w, 1, rows_pix, D_MODEL, VOCAB_PAD)
                .to_vec();
        let lb =
            backend::rnn_batched_linear_fwd(&h_b, &self.w_b.w, 1, rows_pix, D_MODEL, VOCAB_PAD)
                .to_vec();

        let mut out = vec![0.0f32; b * l_tgt_bytes * 256];
        for bi in 0..b {
            for t in 0..l_tgt_bytes {
                let s = t / 3;
                let c = t % 3;
                let row = bi * s_tgt + s;
                let src_v = match c {
                    0 => &lr[row * VOCAB_PAD..row * VOCAB_PAD + 256],
                    1 => &lg[row * VOCAB_PAD..row * VOCAB_PAD + 256],
                    _ => &lb[row * VOCAB_PAD..row * VOCAB_PAD + 256],
                };
                let dst_off = (bi * l_tgt_bytes + t) * 256;
                out[dst_off..dst_off + 256].copy_from_slice(src_v);
            }
        }
        out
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
        let n_prem = b * k;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);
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
        let (xp1, _) = self.layers[0].forward_seq(xp0, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let (xp2, tp1) = self.layers[1].forward_seq(xp1, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let cb_mid = self
            .mid_chamber
            .emit_cards(&xp2, &tp1.x_in, &rec_feats, b, k, s_sh);
        let (xp3, _) = self.layers[2].forward_seq(xp2, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let (xp4, _) = self.layers[3].forward_seq(xp3, n_prem, s_sh, &dbgru_zero, self.d_ffn);
        let cb_top = self
            .top_chamber
            .emit_cards(&xp4, &tp1.x_mid, &rec_feats, b, k, s_sh);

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
        let (xc1, _) = self.layers[0].forward_seq(xc0, b, s_tgt, &dbgru_zero, self.d_ffn);
        let (xc2_base, _) = self.layers[1].forward_seq(xc1, b, s_tgt, &dbgru_zero, self.d_ffn);

        let ct_mid = self.mid_chamber.convene_council(
            &xc2_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b,
            k,
            s_tgt,
            false,
            self.use_orth,
        );
        let (xc2, _, _) =
            self.mid_chamber
                .spell_stage_fwd(&xc2_base, &ct_mid, b, k, s_tgt, k - 1, 0.0);

        let (xc3, _) = self.layers[2].forward_seq(xc2, b, s_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, _) = self.layers[3].forward_seq(xc3, b, s_tgt, &dbgru_zero, self.d_ffn);

        let ct_top = self.top_chamber.convene_council(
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
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_pix, D_MODEL, 1e-5);

        let (y_final, _, _) =
            self.top_chamber
                .spell_stage_fwd(&x_norm_f, &ct_top, b, k, s_tgt, k - 1, 0.0);
        let j_sub = mid_stage_j.min(k - 1);
        let (y_sub, _, _) = self
            .top_chamber
            .spell_stage_fwd(&x_norm_f, &ct_top, b, k, s_tgt, j_sub, 0.0);

        let mut loss_acc = Buf::zeros(6);
        for (slot, y_cur) in [(0usize, &y_final), (1usize, &y_sub)] {
            let (hg, hb) = backend::wf3_rgb_autoreg_cond_fwd(
                y_cur,
                &d_rgb_tgt,
                &self.c_r.w,
                &self.c_g.w,
                &self.gamma_gb.w,
                rows_pix,
                D_MODEL,
            );
            let lr = backend::rnn_batched_linear_fwd(
                y_cur,
                &self.w_r.w,
                1,
                rows_pix,
                D_MODEL,
                VOCAB_PAD,
            );
            let lg =
                backend::rnn_batched_linear_fwd(&hg, &self.w_g.w, 1, rows_pix, D_MODEL, VOCAB_PAD);
            let lb =
                backend::rnn_batched_linear_fwd(&hb, &self.w_b.w, 1, rows_pix, D_MODEL, VOCAB_PAD);
            let _ = backend::wf_weighted_ce_vocab_dev(
                &lr,
                &d_rgb_tgt,
                Some(&d_rgb_w),
                Some((&mut loss_acc, slot)),
                rows_pix,
                VOCAB_PAD,
                256,
                3,
                0,
                inv_denom,
                0.0,
                false,
            );
            let _ = backend::wf_weighted_ce_vocab_dev(
                &lg,
                &d_rgb_tgt,
                Some(&d_rgb_w),
                Some((&mut loss_acc, slot)),
                rows_pix,
                VOCAB_PAD,
                256,
                3,
                1,
                inv_denom,
                0.0,
                false,
            );
            let _ = backend::wf_weighted_ce_vocab_dev(
                &lb,
                &d_rgb_tgt,
                Some(&d_rgb_w),
                Some((&mut loss_acc, slot)),
                rows_pix,
                VOCAB_PAD,
                256,
                3,
                2,
                inv_denom,
                0.0,
                false,
            );
        }
        let losses = backend::swarm_unpack_losses_f64(&loss_acc, 2);
        let fee_sum: f64 = ct_mid
            .act_stages
            .to_vec()
            .iter()
            .chain(ct_top.act_stages.to_vec().iter())
            .map(|&v| v as f64)
            .sum();
        0.75 * losses[0] + 0.25 * losses[1] + (fee as f64) * fee_sum
    }
}
