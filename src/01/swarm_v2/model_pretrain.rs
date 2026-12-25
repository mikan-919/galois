#[allow(unused_imports)]
use super::*;

pub struct WaterfallCouncilV2 {
    pub n_layers: usize,
    pub d_ffn: usize,

    pub(crate) tok_emb: Param1D,
    pub(crate) conv_w: Param1D,
    pub(crate) conv_b: Param1D,
    pub(crate) role_zero: Buf,
    pub(crate) role_chair: Param1D,

    pub(crate) layers: Vec<GruSwigluLayer>,
    pub(crate) mid_chamber: EpistemicCouncilChamber,
    pub(crate) top_chamber: EpistemicCouncilChamber,

    pub(crate) ln_f: Param1D,
    pub(crate) lm_head: Param1D,

    pub step: usize,
    pub ref_step_bytes: usize,
    pub tau_data_cum: f64,
    pub rc_mode: i32,
}

impl WaterfallCouncilV2 {
    pub fn new(ref_step_bytes: usize, seed: u64) -> Self {
        Self::new_with_ffn(D_FFN, ref_step_bytes, seed)
    }

    pub fn new_with_ffn(d_ffn_req: usize, ref_step_bytes: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let n_layers = 4usize;
        let d_ffn = ((d_ffn_req.max(64) + 31) / 32) * 32;
        let s_d = 1.0 / (D_MODEL as f32).sqrt();

        let tok_emb = Param1D::from_vec(normal_vec(&mut rng, 256 * D_MODEL, 0.04));
        let conv_w = Param1D::from_vec(normal_vec(&mut rng, 4 * D_MODEL, 0.08));
        let conv_b = Param1D::from_vec(vec![0.0; D_MODEL]);
        let role_chair = Param1D::from_vec(normal_vec(&mut rng, D_MODEL, 0.02));

        let layers = (0..n_layers)
            .map(|_| GruSwigluLayer::new(n_layers, d_ffn, &mut rng))
            .collect();
        let mid_chamber = EpistemicCouncilChamber::new(D_SPELL_MID, 0.55, &mut rng);
        let top_chamber = EpistemicCouncilChamber::new(D_SPELL_TOP, 0.75, &mut rng);

        let ln_f = Param1D::from_vec(vec![1.0; D_MODEL]);
        let lm_head = Param1D::from_vec(normal_vec(&mut rng, VOCAB_PAD * D_MODEL, s_d * 0.5));

        Self {
            n_layers,
            d_ffn,
            tok_emb,
            conv_w,
            conv_b,
            role_zero: Buf::zeros(D_MODEL),
            role_chair,
            layers,
            mid_chamber,
            top_chamber,
            ln_f,
            lm_head,
            step: 0,
            ref_step_bytes: ref_step_bytes.max(64),
            tau_data_cum: 0.0,
            rc_mode: 5,
        }
    }

    pub fn total_params(&self) -> usize {
        self.tok_emb.len()
            + self.conv_w.len()
            + self.conv_b.len()
            + self.role_chair.len()
            + self.layers.iter().map(|l| l.num_params()).sum::<usize>()
            + self.mid_chamber.num_params()
            + self.top_chamber.num_params()
            + self.ln_f.len()
            + self.lm_head.len()
    }

    pub(crate) fn collect_grad_ptrs(&mut self) -> (Vec<*mut f32>, Vec<i32>) {
        let mut ptrs = Vec::with_capacity(96);
        let mut lens = Vec::with_capacity(96);
        let mut push = |b: &mut Buf| {
            ptrs.push(b.as_mut_ptr());
            lens.push(b.len() as i32);
        };
        push(&mut self.tok_emb.g);
        push(&mut self.conv_w.g);
        push(&mut self.conv_b.g);
        push(&mut self.role_chair.g);
        push(&mut self.ln_f.g);
        push(&mut self.lm_head.g);
        for ch in [&mut self.mid_chamber, &mut self.top_chamber] {
            push(&mut ch.slot_emb.g);
            push(&mut ch.w_rec.g);
            push(&mut ch.ln_card.g);
            push(&mut ch.w_vkq.g);
            push(&mut ch.w_gate.g);
            push(&mut ch.pos_emb16.g);
            push(&mut ch.ln_chair.g);
            push(&mut ch.w_qu.g);
            push(&mut ch.bias4.g);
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

    pub(crate) fn speak_fee_per_bt(&self, b: usize, k: usize, t_tgt: usize) -> f32 {
        let lambda_speak = 0.0008f32;
        lambda_speak / ((b * t_tgt * k.max(1) * 2) as f32)
    }

    /// Forward evaluation at arbitrary `(K, stage_j, early_exit_tau, mute)` returning `(bpb, mean_gate, avg_active_speakers)`.
    pub fn eval_bpb_mode(
        &self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        b: usize,
        k: usize,
        l_sh: usize,
        l_tgt: usize,
        eval_stage_j: Option<usize>,
        early_exit_tau: f32,
        mute: bool,
    ) -> (f64, f32, f64) {
        let k_use = k.max(1);
        let n_prem = b * k_use;
        let rows_tgt = b * l_tgt;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);

        let d_tgt_x = backend::swarm_stage_targets_i32(tgt_x);
        let d_tgt_y = backend::swarm_stage_targets_i32(tgt_y);

        // If Mute, skip running Premise Readers completely (`O(1)` pure Chair pass!)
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

        let st_j = eval_stage_j.unwrap_or(k_use - 1).min(k_use - 1);

        // Chair Layers 0..1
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

        // Mid-Trunk Council
        let ct_mid = self.mid_chamber.convene_council(
            &xc2_base,
            &cards_mid_vkq,
            &cards_mid_gate,
            b,
            k_use,
            l_tgt,
            mute,
        );
        let (xc2, _, spk_mid) = self.mid_chamber.spell_stage_fwd(
            &xc2_base,
            &ct_mid,
            b,
            k_use,
            l_tgt,
            st_j,
            early_exit_tau,
        );

        // Chair Layers 2..3
        let (xc3, _) = self.layers[2].forward_seq(xc2, b, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, _) = self.layers[3].forward_seq(xc3, b, l_tgt, &dbgru_zero, self.d_ffn);

        // Top-Executive Council + Bilinear Spelling Readout
        let ct_top = self.top_chamber.convene_council(
            &xc4,
            &cards_top_vkq,
            &cards_top_gate,
            b,
            k_use,
            l_tgt,
            mute,
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_tgt, D_MODEL, 1e-5);
        let (y_res, _, spk_top) = self.top_chamber.spell_stage_fwd(
            &x_norm_f,
            &ct_top,
            b,
            k_use,
            l_tgt,
            st_j,
            early_exit_tau,
        );
        let logits = backend::rnn_batched_linear_fwd(
            &y_res,
            &self.lm_head.w,
            1,
            rows_tgt,
            D_MODEL,
            VOCAB_PAD,
        );

        let mut loss_acc = Buf::zeros(4);
        let _ = backend::delta_weighted_ce_256_dev(
            &logits,
            &d_tgt_y,
            None,
            false,
            Some((&mut loss_acc, 0)),
            rows_tgt,
            VOCAB_PAD,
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
                    let base = (bi * k_use + j) * l_tgt;
                    for ti in 0..l_tgt {
                        sum += act_vec[base + ti] as f64;
                    }
                }
            }
            (sum / ((b * k_cnt * l_tgt).max(1) as f64)) as f32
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

    pub fn eval_chunked(
        &self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        b: usize,
        k: usize,
        l_sh: usize,
        l_tgt: usize,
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
                &prem_bk[done * k_use * l_sh..(done + cb) * k_use * l_sh]
            };
            let tx_slice = &tgt_x[done * l_tgt..(done + cb) * l_tgt];
            let ty_slice = &tgt_y[done * l_tgt..(done + cb) * l_tgt];
            let (b_c, g_c, s_c) = self.eval_bpb_mode(
                p_slice,
                tx_slice,
                ty_slice,
                cb,
                k_use,
                l_sh,
                l_tgt,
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

    /// Exact pure differentiable objective in nats (used by Gate W1 FD gradcheck).
    pub fn eval_pure_objective_nats(
        &self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        b: usize,
        k: usize,
        l_sh: usize,
        l_tgt: usize,
        mid_stage_j: usize,
    ) -> f64 {
        let n_prem = b * k;
        let rows_tgt = b * l_tgt;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);
        let fee = self.speak_fee_per_bt(b, k, l_tgt);

        let d_prem = backend::swarm_stage_targets_i32(prem_bk);
        let d_tgt_x = backend::swarm_stage_targets_i32(tgt_x);
        let d_tgt_y = backend::swarm_stage_targets_i32(tgt_y);
        let rec_feats = build_recency_feats_dev(k);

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
            .emit_cards(&xp2, &tp1.x_in, &rec_feats, b, k, l_sh);
        let (xp3, _) = self.layers[2].forward_seq(xp2, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let (xp4, _) = self.layers[3].forward_seq(xp3, n_prem, l_sh, &dbgru_zero, self.d_ffn);
        let cb_top = self
            .top_chamber
            .emit_cards(&xp4, &tp1.x_mid, &rec_feats, b, k, l_sh);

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

        let ct_mid = self.mid_chamber.convene_council(
            &xc2_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b,
            k,
            l_tgt,
            false,
        );
        let (xc2, _, _) =
            self.mid_chamber
                .spell_stage_fwd(&xc2_base, &ct_mid, b, k, l_tgt, k - 1, 0.0);

        let (xc3, _) = self.layers[2].forward_seq(xc2, b, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, _) = self.layers[3].forward_seq(xc3, b, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_top = self.top_chamber.convene_council(
            &xc4,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b,
            k,
            l_tgt,
            false,
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_tgt, D_MODEL, 1e-5);

        let (y_final, _, _) =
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
        let (y_sub, _, _) = self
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

        let mut loss_acc = Buf::zeros(6);
        let _ = backend::delta_weighted_ce_256_dev(
            &logits_final,
            &d_tgt_y,
            None,
            false,
            Some((&mut loss_acc, 0)),
            rows_tgt,
            VOCAB_PAD,
            0.0,
            false,
        );
        let _ = backend::delta_weighted_ce_256_dev(
            &logits_sub,
            &d_tgt_y,
            None,
            false,
            Some((&mut loss_acc, 1)),
            rows_tgt,
            VOCAB_PAD,
            0.0,
            false,
        );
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

    /// Full GPU Forward + Exact Analytical Backward Step with Co-op Detached-Chair `PragMI` Hinge!
    /// Returns `(real_bpb, shuf_minus_real_bpb, mean_gate)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_step(
        &mut self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        b: usize,
        k: usize,
        l_sh: usize,
        l_tgt: usize,
        mid_stage_j: usize,
        enable_coop_hinge: bool,
    ) -> (f64, f64, f32) {
        self.zero_grad();
        let n_prem = b * k;
        let rows_tgt = b * l_tgt;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);
        let fee = self.speak_fee_per_bt(b, k, l_tgt);

        let d_prem = backend::swarm_stage_targets_i32(prem_bk);
        let d_tgt_x = backend::swarm_stage_targets_i32(tgt_x);
        let d_tgt_y = backend::swarm_stage_targets_i32(tgt_y);
        let rec_feats = build_recency_feats_dev(k);

        // 1. Premise Readers (B * K shards of L_sh = 64B, ZERO Target access!)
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

        // 2. Chair Layers 0..1 (O(1) shared by Real & Shuf!)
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

        // 3. Real Mid-Trunk Council -> Chair Layers 2..3 -> Top-Executive Council
        let ct_mid = self.mid_chamber.convene_council(
            &xc2_base,
            &cb_mid.cards_vkq,
            &cb_mid.cards_gate,
            b,
            k,
            l_tgt,
            false,
        );
        let (xc2, st_mid_final, _) =
            self.mid_chamber
                .spell_stage_fwd(&xc2_base, &ct_mid, b, k, l_tgt, k - 1, 0.0);

        let (xc3, c_tp2) = self.layers[2].forward_seq(xc2, b, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, c_tp3) = self.layers[3].forward_seq(xc3, b, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_top = self.top_chamber.convene_council(
            &xc4,
            &cb_top.cards_vkq,
            &cb_top.cards_gate,
            b,
            k,
            l_tgt,
            false,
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
        let _ = backend::delta_weighted_ce_256_dev(
            &logits_final,
            &d_tgt_y,
            None,
            false,
            Some((&mut loss_acc, 0)),
            rows_tgt,
            VOCAB_PAD,
            0.0,
            false,
        );
        let _ = backend::delta_weighted_ce_256_dev(
            &logits_sub,
            &d_tgt_y,
            None,
            false,
            Some((&mut loss_acc, 1)),
            rows_tgt,
            VOCAB_PAD,
            0.0,
            false,
        );

        // 4. Shuffled Counterfactual Council (`b_shuf = (b + doc_shift) % B`, ZERO Premise Reader passes!)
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
                l_tgt,
                false,
            );
            let (xc2_s, st_mid_s, _) =
                self.mid_chamber
                    .spell_stage_fwd(&xc2_base, &ct_mid_s, b, k, l_tgt, k - 1, 0.0);
            let (xc3_s, s_tp2) =
                self.layers[2].forward_seq(xc2_s, b, l_tgt, &dbgru_zero, self.d_ffn);
            let (xc4_s, s_tp3) =
                self.layers[3].forward_seq(xc3_s, b, l_tgt, &dbgru_zero, self.d_ffn);
            let ct_top_s = self.top_chamber.convene_council(
                &xc4_s,
                &shuf_top_vkq,
                &shuf_top_gate,
                b,
                k,
                l_tgt,
                false,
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

            let _ = backend::delta_weighted_ce_256_dev(
                &logits_shuf,
                &d_tgt_y,
                None,
                false,
                Some((&mut loss_acc, 2)),
                rows_tgt,
                VOCAB_PAD,
                0.0,
                false,
            );
            let ls = backend::swarm_unpack_losses_f64(&loss_acc, 3);
            let c_real = ls[0];
            let c_shuf = ls[2];

            // Co-op Decoder-Stop-Grad PragMI Hinge (`HingeTarget = 0.085 nats = 0.1226 BPB`):
            let tau_mi_nats = 0.085f64;
            let lambda_mi = 0.38f32;
            let hinge_active = (c_shuf - c_real) < tau_mi_nats;
            if hinge_active {
                let (_, dlog_shuf_opt) = backend::delta_weighted_ce_256_dev(
                    &logits_shuf,
                    &d_tgt_y,
                    None,
                    false,
                    None,
                    rows_tgt,
                    VOCAB_PAD,
                    -lambda_mi,
                    true,
                );
                let dlog_shuf = dlog_shuf_opt.unwrap();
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
                self.top_chamber.backward_council(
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
                self.mid_chamber.backward_council(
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
                );

                // Reverse-permute shuffled card gradients back onto their originating Premise Shards!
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
        //    + 12% Classifier-Free Guidance Unconditional `Mute (wb = 0)` Calibration (`0.24` on odd steps)
        //      so `Layers 2..3` & `lm_head` stay strictly In-Distribution at `wb = 0` (`Val Real < Val Mute <= Val Shuf`)!
        let mute_w = if enable_coop_hinge && (self.step & 1) == 1 {
            0.24f32
        } else {
            0.0f32
        };
        let eff_real_w = (real_final_weight - mute_w).max(0.25);

        let (_, dlog_final_opt) = backend::delta_weighted_ce_256_dev(
            &logits_final,
            &d_tgt_y,
            None,
            false,
            None,
            rows_tgt,
            VOCAB_PAD,
            eff_real_w,
            true,
        );
        let (_, dlog_sub_opt) = backend::delta_weighted_ce_256_dev(
            &logits_sub,
            &d_tgt_y,
            None,
            false,
            None,
            rows_tgt,
            VOCAB_PAD,
            0.25,
            true,
        );

        let mut dy_final = Buf::uninit(rows_tgt * D_MODEL);
        backend::rnn_batched_linear_bwd(
            &dlog_final_opt.unwrap(),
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
            &dlog_sub_opt.unwrap(),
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

        self.top_chamber.backward_council(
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
        );

        // Backprop Chair Layers 3 -> 2 -> Mid-Trunk Council -> Chair Layers 1 -> 0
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
        self.mid_chamber.backward_council(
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
        );

        if mute_w > 0.0 {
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
            let (_, dlog_m_opt) = backend::delta_weighted_ce_256_dev(
                &logits_mute,
                &d_tgt_y,
                None,
                false,
                None,
                rows_tgt,
                VOCAB_PAD,
                mute_w,
                true,
            );
            let mut dy_m = Buf::uninit(rows_tgt * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dlog_m_opt.unwrap(),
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

        // 6. Backprop Combined (Real + Co-op Shuf Hinge) Card Gradients through Premise Shard Readers!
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

        // Layer 1 backward with extra skip gradient `dx_p1_mid_from_top` entering at `p_tp1.x_mid`!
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
}
