#[allow(unused_imports)]
use super::*;

impl FlagshipTrainer {
    /// Forward + backward accumulation supporting both dense pretraining (`scored_rows = None`)
    /// and response-masked Stage-2 Chat SFT (`scored_rows = Some((&row_ids, &row_targets))`).
    pub fn forward_backward_accum(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        scored_override: Option<(&[i32], &[usize])>,
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
        update_router_sup: bool,
    ) -> f32 {
        self.forward_backward_accum_ex(
            tokens,
            targets,
            scored_override,
            batch,
            seq_len,
            loss_scale,
            update_router_sup,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_accum_ex(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        scored_override: Option<(&[i32], &[usize])>,
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
        update_router_sup: bool,
        defer_loss_read: bool,
    ) -> f32 {
        #[cfg(feature = "cuda")]
        if scored_override.is_none() {
            return self.forward_backward_tiled_core(
                tokens,
                targets,
                1,
                batch,
                seq_len,
                loss_scale,
                update_router_sup,
                defer_loss_read,
            );
        }
        self.forward_backward_accum_cpu_route(
            tokens,
            targets,
            scored_override,
            batch,
            seq_len,
            loss_scale,
            update_router_sup,
            defer_loss_read,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_accum_cpu_route(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        scored_override: Option<(&[i32], &[usize])>,
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
        update_router_sup: bool,
        defer_loss_read: bool,
    ) -> f32 {
        let rows = batch * seq_len;
        let dl = self.model.cfg.d_local;
        self.forward_backward_custom_head(
            tokens,
            targets,
            batch,
            seq_len,
            loss_scale,
            update_router_sup,
            |h_f, model, g_lm_head| {
                if !defer_loss_read {
                    backend::fast_loss_reset();
                    backend::loss_reset();
                }
                if let Some((s_rows, s_tgts)) = scored_override {
                    let n_sc = s_rows.len().max(1);
                    let h_sc = backend::gather_rows(h_f, s_rows, dl);
                    let (l_cpu, dh_sc) = backend::lm_head_cross_entropy_backward_weighted(
                        &h_sc,
                        &model.lm_head,
                        s_tgts,
                        g_lm_head,
                        n_sc,
                        dl,
                        VOCAB_PAD,
                        loss_scale,
                        loss_scale,
                    );
                    let ml = if cfg!(feature = "cuda") {
                        if defer_loss_read {
                            0.0
                        } else {
                            backend::loss_read()
                        }
                    } else {
                        l_cpu
                    };
                    let mut dh_full = Buf::zeros(rows * dl);
                    backend::scatter_add_rows(&dh_sc, s_rows, &mut dh_full, dl);
                    (ml, dh_full)
                } else {
                    let s = if rows > 0 {
                        loss_scale / (rows as f32)
                    } else {
                        0.0
                    };
                    let (l_cpu, dh_full) = backend::lm_ce_bwd_reuse(
                        h_f,
                        &model.lm_head,
                        targets,
                        g_lm_head,
                        rows,
                        dl,
                        VOCAB_PAD,
                        VOCAB_PAD,
                        s,
                        s,
                    );
                    let ml = if cfg!(feature = "cuda") {
                        if defer_loss_read {
                            0.0
                        } else {
                            backend::fast_loss_read()
                        }
                    } else {
                        l_cpu
                    };
                    (ml, dh_full)
                }
            },
        )
    }

    /// Full 2-Stage Multiscale Forward + Analytical Backward with a custom head `(h_f, &model, &mut g_lm_head) -> (loss, dh_f)`.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn forward_backward_custom_head<F>(
        &mut self,
        tokens: &[usize],
        aux_targets: &[usize],
        batch: usize,
        seq_len: usize,
        aux_loss_scale: f32,
        update_router_sup: bool,
        custom_head: F,
    ) -> f32
    where
        F: FnOnce(&Buf, &FlagshipModel, &mut Buf) -> (f32, Buf),
    {
        let tape = self.forward_saved_tape(
            tokens,
            aux_targets,
            batch,
            seq_len,
            aux_loss_scale,
            update_router_sup,
        );
        let (main_loss, dh_f) = custom_head(&tape.h_f, &self.model, &mut self.g_lm_head);
        self.backward_saved_tape(tape, tokens, &dh_f, false);
        main_loss
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_saved_tape(
        &mut self,
        tokens: &[usize],
        aux_targets: &[usize],
        batch: usize,
        seq_len: usize,
        aux_loss_scale: f32,
        update_router_sup: bool,
    ) -> FlagshipSavedTape {
        self.sync_gpu_routers();
        let rows = batch * seq_len;
        self.last_step_bytes = rows;
        let dl = self.model.cfg.d_local;
        let ds1 = self.model.cfg.d_stage1();
        let dt = self.model.cfg.d_trunk;
        let eg_in = 4 * self.model.cfg.engram_hd;
        let ks = self.model.cfg.dechunk_slots;
        let is_ms = self.model.cfg.is_multiscale();

        let _valid_main = backend::stage_tokens_targets_reuse(
            tokens,
            aux_targets,
            VOCAB_PAD,
            &mut self.tok_i32_scratch,
            &mut self.tgt_i32_scratch,
        );
        let x0 = backend::embed_lookup_staged(&self.model.tok_emb, tokens, rows, dl, IN_VOCAB);
        let eraw = backend::engram4_build_and_gather_4tbl_staged(
            &self.model.engram_tables,
            tokens,
            batch,
            seq_len,
            self.model.cfg.engram_hd,
            self.model.cfg.engram_slots,
        );
        let (x_enc, enc_tape_opt) =
            FlagshipModel::fwd_local(&self.model.enc_block, &eraw, &x0, batch, seq_len, true);
        let enc_tape = enc_tape_opt.unwrap();

        let h_aux = backend::rmsnorm(&x_enc, &self.model.aux_norm, rows, dl, 1e-6);
        let use_toll = self.model.cfg.use_toll;
        backend::router1_prep_into(
            &h_aux,
            &self.model.w_aux,
            if use_toll {
                Some(&self.model.w_route1)
            } else {
                None
            },
            tokens,
            batch,
            seq_len,
            dl,
            &mut self.router1_host_scratch,
        );
        let (surp1_cpu, r1_proj4_slice) = self.router1_host_scratch.split_at(rows);

        let route1 = self.model.run_router1(
            tokens,
            surp1_cpu,
            if use_toll { Some(r1_proj4_slice) } else { None },
            batch,
            seq_len,
        );
        let m1_step = route1.m1_step;
        let total_m1 = batch * m1_step;
        self.last_m1_step = m1_step;
        self.last_c1_bytes = 1.0 / route1.uncapped_rate.max(1e-3);

        let c1_bnd = backend::gather_rows(&x_enc, &route1.sel_idx, dl);
        let mut c1_pool_sum = Buf::zeros((total_m1 + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route1.pool_dst, &mut c1_pool_sum, dl);
        let c1_pool_norm =
            backend::rmsnorm(&c1_pool_sum, &self.model.pool_norm, total_m1, dl, 1e-6);
        let c1_byte = backend::vec_scale_add_fwd(
            &c1_bnd,
            &c1_pool_norm,
            &self.model.pool_scale,
            total_m1,
            dl,
        );
        let c1_up = backend::linear(&c1_byte, &self.model.w_up, total_m1, dl, ds1);

        let s0 = backend::gather_rows(
            &self.model.span_tables[0],
            &route1.span_h0,
            self.model.cfg.span_hd,
        );
        let s1 = backend::gather_rows(
            &self.model.span_tables[1],
            &route1.span_h1,
            self.model.cfg.span_hd,
        );
        let s_raw = backend::concat_halves(&s0, &s1, total_m1, self.model.cfg.span_hd);
        let s_proj = backend::linear(
            &s_raw,
            &self.model.w_span_proj,
            total_m1,
            2 * self.model.cfg.span_hd,
            ds1,
        );
        let c1_in = backend::ctx_gate_add_fwd(
            &c1_up,
            &c1_up,
            &s_proj,
            &self.model.span_gate,
            total_m1,
            ds1,
        );

        // Trunk / Multiscale Stage-1 & Stage-2 forward with bit-exact layer-wise activation checkpointing
        let n_trunk = self.model.trunk_blocks.len();
        let mut ckpt_inputs_1s: Vec<(Buf, [f32; 3])> = Vec::new();
        let mut full_tapes_1s: Vec<TrunkBlockTape> = Vec::new();
        let mut ms_ctx_opt: Option<MultiScaleStage2Ctx> = None;

        let c1_out = if !is_ms {
            let mut c_cur = clone_buf(&c1_in);
            if self.grad_ckpt {
                ckpt_inputs_1s.reserve(n_trunk);
                for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                    let bal_snap = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                    ckpt_inputs_1s.push((clone_buf(&c_cur), bal_snap));
                    let (nx, _) = tb.forward(&c_cur, batch, m1_step, false, Some(l_idx));
                    c_cur = nx;
                }
            } else {
                full_tapes_1s.reserve(n_trunk);
                for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                    let (nx, tp) = tb.forward(&c_cur, batch, m1_step, true, Some(l_idx));
                    c_cur = nx;
                    full_tapes_1s.push(tp.unwrap());
                }
            }
            self.last_m2_step = m1_step;
            self.last_c2_bytes = self.last_c1_bytes;
            c_cur
        } else {
            let dm = self.model.cfg.d_mid;
            let ks2 = self.model.cfg.dechunk2_slots.max(1);
            let n_me = self.model.mid_enc_blocks.len();
            let n_md = self.model.mid_dec_blocks.len();

            let mut mid_enc_ckpt = Vec::new();
            let mut mid_enc_tapes = Vec::new();
            let mut c1_enc = clone_buf(&c1_in);
            if self.grad_ckpt {
                mid_enc_ckpt.reserve(n_me);
                for (l_idx, mb) in self.model.mid_enc_blocks.iter().enumerate() {
                    let bal_snap = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                    mid_enc_ckpt.push((clone_buf(&c1_enc), bal_snap));
                    let (nx, _) = mb.forward(&c1_enc, batch, m1_step, false, Some(l_idx));
                    c1_enc = nx;
                }
            } else {
                mid_enc_tapes.reserve(n_me);
                for (l_idx, mb) in self.model.mid_enc_blocks.iter().enumerate() {
                    let (nx, tp) = mb.forward(&c1_enc, batch, m1_step, true, Some(l_idx));
                    c1_enc = nx;
                    mid_enc_tapes.push(tp.unwrap());
                }
            }

            let (h_r2_opt, r2_proj8_opt) = if use_toll {
                let hr2 = backend::rmsnorm(
                    &c1_enc,
                    self.model.route2_norm.as_ref().unwrap(),
                    total_m1,
                    dm,
                    1e-6,
                );
                let p8 =
                    backend::linear(&hr2, self.model.w_route2.as_ref().unwrap(), total_m1, dm, 8)
                        .to_vec();
                (Some(hr2), Some(p8))
            } else {
                (None, None)
            };
            let route2 = self
                .model
                .run_router2(&route1, r2_proj8_opt.as_deref(), batch);
            let m2_step = route2.m2_step;
            let total_m2 = batch * m2_step;
            self.last_m2_step = m2_step;
            self.last_c2_bytes = self.last_c1_bytes / route2.uncapped_rate2.max(1e-3);

            let c2_bnd = backend::gather_rows(&c1_enc, &route2.sel2_idx, dm);
            let mut c2_pool_sum = Buf::zeros((total_m2 + 1) * dm);
            backend::scatter_add_rows(&c1_enc, &route2.pool2_dst, &mut c2_pool_sum, dm);
            let c2_pool_norm = backend::rmsnorm(
                &c2_pool_sum,
                self.model.pool2_norm.as_ref().unwrap(),
                total_m2,
                dm,
                1e-6,
            );
            let c2_mid = backend::vec_scale_add_fwd(
                &c2_bnd,
                &c2_pool_norm,
                self.model.pool2_scale.as_ref().unwrap(),
                total_m2,
                dm,
            );
            let c2_up = backend::linear(
                &c2_mid,
                self.model.w_up2.as_ref().unwrap(),
                total_m2,
                dm,
                dt,
            );

            let sp2_0 = backend::gather_rows(
                &self.model.span2_tables[0],
                &route2.span2_h0,
                self.model.cfg.span_hd,
            );
            let sp2_1 = backend::gather_rows(
                &self.model.span2_tables[1],
                &route2.span2_h1,
                self.model.cfg.span_hd,
            );
            let sp2_raw = backend::concat_halves(&sp2_0, &sp2_1, total_m2, self.model.cfg.span_hd);
            let sp2_proj = backend::linear(
                &sp2_raw,
                self.model.w_span2_proj.as_ref().unwrap(),
                total_m2,
                2 * self.model.cfg.span_hd,
                dt,
            );
            let mut c2_cur = backend::ctx_gate_add_fwd(
                &c2_up,
                &c2_up,
                &sp2_proj,
                self.model.span2_gate.as_ref().unwrap(),
                total_m2,
                dt,
            );

            let mut trunk_ckpt = Vec::new();
            let mut trunk_tapes = Vec::new();
            if self.grad_ckpt {
                trunk_ckpt.reserve(n_trunk);
                for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                    let bal_snap = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                    trunk_ckpt.push((clone_buf(&c2_cur), bal_snap));
                    let (nx, _) = tb.forward(&c2_cur, batch, m2_step, false, Some(n_me + l_idx));
                    c2_cur = nx;
                }
            } else {
                trunk_tapes.reserve(n_trunk);
                for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                    let (nx, tp) = tb.forward(&c2_cur, batch, m2_step, true, Some(n_me + l_idx));
                    c2_cur = nx;
                    trunk_tapes.push(tp.unwrap());
                }
            }
            let c2_out = c2_cur;

            let subslot2_idx = self.model.subslot2_indices(&route2);
            let p2_buf = Buf::from_slice(&route2.p2_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2_out, &p2_buf, &route2.seq2_offs, batch, dt);
            let c2_bar_dm = backend::linear(
                &c2_bar,
                self.model.w_down2.as_ref().unwrap(),
                total_m2,
                dt,
                ks2 * dm,
            );
            let c2_full = backend::gather_rows(&c2_bar_dm, &subslot2_idx, dm);

            let c1_dec0 = backend::vec_scale_add_fwd(
                &c1_enc,
                &c2_full,
                self.model.coarse_scale2.as_ref().unwrap(),
                total_m1,
                dm,
            );
            let pos2_emb = backend::embed_lookup(
                self.model.chunk2_pos_emb.as_ref().unwrap(),
                &route2.chunk2_pos,
                dm,
            );
            let mut c1_dec = backend::axpy(&c1_dec0, &pos2_emb, 1.0);

            let mut mid_dec_ckpt = Vec::new();
            let mut mid_dec_tapes = Vec::new();
            if self.grad_ckpt {
                mid_dec_ckpt.reserve(n_md);
                for (l_idx, mb) in self.model.mid_dec_blocks.iter().enumerate() {
                    let bal_snap = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                    mid_dec_ckpt.push((clone_buf(&c1_dec), bal_snap));
                    let (nx, _) =
                        mb.forward(&c1_dec, batch, m1_step, false, Some(n_me + n_trunk + l_idx));
                    c1_dec = nx;
                }
            } else {
                mid_dec_tapes.reserve(n_md);
                for (l_idx, mb) in self.model.mid_dec_blocks.iter().enumerate() {
                    let (nx, tp) =
                        mb.forward(&c1_dec, batch, m1_step, true, Some(n_me + n_trunk + l_idx));
                    c1_dec = nx;
                    mid_dec_tapes.push(tp.unwrap());
                }
            }

            ms_ctx_opt = Some(MultiScaleStage2Ctx {
                dm,
                ks2,
                m2_step,
                total_m2,
                route2,
                h_r2_opt,
                r2_proj8_opt,
                c1_enc,
                c2_pool_sum,
                c2_pool_norm,
                c2_mid,
                c2_up,
                sp2_raw,
                sp2_proj,
                c2_out,
                p2_buf,
                c2_bar,
                subslot2_idx,
                c2_full,
                mid_enc_ckpt,
                mid_enc_tapes,
                trunk_ckpt,
                trunk_tapes,
                mid_dec_ckpt,
                mid_dec_tapes,
            });
            c1_dec
        };

        let subslot_idx = self.model.subslot_indices(&route1);
        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, batch, ds1);
        let c1_bar_dl = backend::linear(&c1_bar, &self.model.w_down, total_m1, ds1, ks * dl);
        let c1_full = backend::gather_rows(&c1_bar_dl, &subslot_idx, dl);

        let x_dec0 =
            backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.model.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.model.chunk_pos_emb, &route1.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let mut x_dec = x_dec_in;
        let mut dec_tapes = Vec::with_capacity(self.model.dec_blocks.len());
        for db in &self.model.dec_blocks {
            let (nx, tp) = FlagshipModel::fwd_local(db, &eraw, &x_dec, batch, seq_len, true);
            x_dec = nx;
            dec_tapes.push(tp.unwrap());
        }

        let out_e_proj = backend::linear(&eraw, &self.model.out_engram_proj, rows, eg_in, dl);
        let x_final = backend::ctx_gate_add_fwd(
            &x_dec,
            &x_dec,
            &out_e_proj,
            &self.model.out_engram_gate,
            rows,
            dl,
        );
        let h_f = backend::rmsnorm(&x_final, &self.model.norm_f, rows, dl, 1e-6);

        // MDL Uniform-Capped Profit-vs-Toll Router Supervision (Stage-1 + optional Stage-2!)
        self.last_did_route1_sup = false;
        self.last_did_route2_sup = false;
        let do_route_sup = update_router_sup
            && use_toll
            && (seq_len <= 512 || self.step < 240 || (self.step % 4 == 0));

        if do_route_sup {
            backend::lm_logits_surp_into(
                &h_f,
                &self.model.lm_head,
                tokens,
                batch,
                seq_len,
                dl,
                VOCAB_PAD,
                &mut self.surp_final_scratch,
            );
            let surp_final = &self.surp_final_scratch[..rows];

            self.last_did_route1_sup = true;
            let warm = (self.toll_warmup_frac / 0.15).clamp(0.0, 1.0);
            let eff_l1 = 0.05 * (1.0 - warm) + self.model.cfg.toll_bits * warm;
            let mut d_p4 = vec![0.0f32; rows * 4];
            let (mut gw1, mut gb1, mut gw2, mut gb2) =
                ([0.0f32; 16 * 7], [0.0f32; 16], [0.0f32; 16], 0.0f32);
            let mut cnt = 0.0f32;

            for bi in 0..batch {
                let base = bi * seq_len;
                let mut s_ema4 = 3.0f32;
                let mut run_l = 0usize;
                for t in 1..(seq_len - 1) {
                    let row = base + t;
                    if route1.fired_mask[row] {
                        run_l = 1;
                    } else {
                        run_l += 1;
                    }
                    let s_bits = surp1_cpu[row] / LN2_F32;
                    s_ema4 = 0.75 * s_ema4 + 0.25 * s_bits;

                    let s_loc1 = (surp1_cpu[row + 1] / LN2_F32).min(MDL_UNIF_CAP_BITS);
                    let s_fin1 = surp_final[row + 1] / LN2_F32;
                    let gain1 = (s_loc1 - s_fin1).max(-1.0);
                    let gain2 = if t + 2 < seq_len {
                        let s_loc2 = (surp1_cpu[row + 2] / LN2_F32).min(MDL_UNIF_CAP_BITS);
                        let s_fin2 = surp_final[row + 2] / LN2_F32;
                        (s_loc2 - s_fin2).max(0.0)
                    } else {
                        0.0
                    };
                    let g_bits = gain1 + 0.5 * gain2;
                    let target_u =
                        (1.0 / (1.0 + (-(g_bits - eff_l1) / 0.14).exp())).clamp(0.002, 0.99);

                    let p4 = &r1_proj4_slice[row * 4..row * 4 + 4];
                    let (feat, h, u_t) =
                        self.model
                            .mlp1
                            .eval(p4, s_bits, s_ema4, (run_l as f32) * 0.0625);
                    let dlogit = u_t - target_u;
                    gb2 += dlogit;
                    for j in 0..16 {
                        gw2[j] += dlogit * h[j];
                        let dz = dlogit * self.model.mlp1.w2[j] * (1.0 - h[j] * h[j]);
                        gb1[j] += dz;
                        let wbase = j * 7;
                        for k in 0..7 {
                            gw1[wbase + k] += dz * feat[k];
                        }
                        for k in 0..4 {
                            d_p4[row * 4 + k] += dz * self.model.mlp1.w1[wbase + k];
                        }
                    }
                    cnt += 1.0;
                }
            }
            let inv_n = 1.0 / cnt.max(1.0);
            for v in &mut d_p4 {
                *v *= inv_n;
            }
            let d_p4_buf = Buf::from_slice(&d_p4);
            let _ = backend::linear_backward(
                &d_p4_buf,
                &h_aux,
                &self.model.w_route1,
                &mut self.g_w_route1,
                rows,
                dl,
                4,
            );
            self.model
                .mlp1
                .adam_step(&gw1, &gb1, &gw2, gb2, inv_n, self.step);

            if let Some(ref ms) = ms_ctx_opt {
                if let (Some(ref hr2), Some(ref p8_vec)) = (&ms.h_r2_opt, &ms.r2_proj8_opt) {
                    self.last_did_route2_sup = true;
                    let eff_l2 = 0.06 * (1.0 - warm) + self.model.cfg.toll2_bits * warm;
                    let mut d_p8 = vec![0.0f32; total_m1 * 8];
                    let (mut gw2_1, mut gb2_1, mut gw2_2, mut gb2_2) =
                        ([0.0f32; 16 * 7], [0.0f32; 16], [0.0f32; 16], 0.0f32);
                    let mut cnt2 = 0.0f32;
                    let mlp2_ref = self.model.mlp2.as_ref().unwrap();

                    for bi in 0..batch {
                        let m1_base = bi * m1_step;
                        let n_act1 = route1.n_active[bi];
                        let mut s2_ema = 2.0f32;
                        let mut run2 = 0usize;
                        for m in 1..n_act1.saturating_sub(1) {
                            let slot1 = m1_base + m;
                            if ms.route2.fired2_mask[slot1] {
                                run2 = 1;
                            } else {
                                run2 += 1;
                            }
                            let s2_b = ms.route2.s2_bits_trace[slot1];
                            let d_cos = ms.route2.dcos_trace[slot1];
                            s2_ema = 0.75 * s2_ema + 0.25 * s2_b;

                            let nx_row = (route1.sel_idx[slot1 + 1] as usize).min(rows - 1);
                            let s_loc_nx = (surp1_cpu[nx_row] / LN2_F32).min(MDL_UNIF_CAP_BITS);
                            let s_fin_nx = surp_final[nx_row] / LN2_F32;
                            let g2_bits = (s_loc_nx - s_fin_nx).max(-1.0) + 0.35 * d_cos;
                            let target_u2 = (1.0 / (1.0 + (-(g2_bits - eff_l2) / 0.25).exp()))
                                .clamp(0.18, 0.92);

                            let p4_2 = &p8_vec[slot1 * 8..slot1 * 8 + 4];
                            let (feat, h, u2) =
                                mlp2_ref.eval(p4_2, s2_b, s2_ema, (run2 as f32) * 0.125);
                            let dlogit = u2 - target_u2;
                            gb2_2 += dlogit;
                            for j in 0..16 {
                                gw2_2[j] += dlogit * h[j];
                                let dz = dlogit * mlp2_ref.w2[j] * (1.0 - h[j] * h[j]);
                                gb2_1[j] += dz;
                                let wbase = j * 7;
                                for k in 0..7 {
                                    gw2_1[wbase + k] += dz * feat[k];
                                }
                                for k in 0..4 {
                                    d_p8[slot1 * 8 + k] += dz * mlp2_ref.w1[wbase + k];
                                }
                            }
                            cnt2 += 1.0;
                        }
                    }
                    let inv_n2 = 1.0 / cnt2.max(1.0);
                    for v in &mut d_p8 {
                        *v *= inv_n2;
                    }
                    let d_p8_buf = Buf::from_slice(&d_p8);
                    let dhr2 = backend::linear_backward(
                        &d_p8_buf,
                        hr2,
                        self.model.w_route2.as_ref().unwrap(),
                        self.g_w_route2.as_mut().unwrap(),
                        total_m1,
                        ms.dm,
                        8,
                    );
                    let _ = backend::rmsnorm_backward(
                        &ms.c1_enc,
                        self.model.route2_norm.as_ref().unwrap(),
                        &dhr2,
                        self.g_route2_norm.as_mut().unwrap(),
                        total_m1,
                        ms.dm,
                        1e-6,
                    );
                    self.model
                        .mlp2
                        .as_mut()
                        .unwrap()
                        .adam_step(&gw2_1, &gb2_1, &gw2_2, gb2_2, inv_n2, self.step);
                }
            }
            self.push_gpu_routers();
        }

        // Aux Byte-Surprisal Head Loss (computed immediately while cached `aux_logits` & staged targets are live!)
        let dh_aux = if aux_loss_scale > 0.0 {
            Some(backend::aux_ce_bwd_from_cached(
                &h_aux,
                &self.model.w_aux,
                aux_targets,
                &mut self.g_w_aux,
                rows,
                dl,
                aux_loss_scale,
            ))
        } else {
            None
        };

        FlagshipSavedTape {
            h_f,
            batch,
            seq_len,
            rows,
            m1_step,
            total_m1,
            eraw,
            enc_tape,
            x_enc,
            route1,
            c1_pool_sum,
            c1_pool_norm,
            c1_byte,
            c1_up,
            s_raw,
            s_proj,
            ckpt_inputs_1s,
            full_tapes_1s,
            ms_ctx_opt,
            c1_out,
            subslot_idx,
            p1_buf,
            c1_bar,
            c1_full,
            x_dec,
            dec_tapes,
            out_e_proj,
            x_final,
            dh_aux,
        }
    }
}

impl FlagshipTrainer {
    pub fn backward_saved_tape(
        &mut self,
        tape: FlagshipSavedTape,
        tokens: &[usize],
        dh_f: &Buf,
        restage_tokens: bool,
    ) {
        let FlagshipSavedTape {
            h_f: _,
            batch,
            seq_len,
            rows,
            m1_step,
            total_m1,
            eraw,
            enc_tape,
            x_enc,
            route1,
            c1_pool_sum,
            c1_pool_norm,
            c1_byte,
            c1_up,
            s_raw,
            s_proj,
            ckpt_inputs_1s,
            full_tapes_1s,
            ms_ctx_opt,
            c1_out,
            subslot_idx,
            p1_buf,
            c1_bar,
            c1_full,
            x_dec,
            dec_tapes,
            out_e_proj,
            x_final,
            dh_aux,
        } = tape;
        let dl = self.model.cfg.d_local;
        let ds1 = self.model.cfg.d_stage1();
        let dt = self.model.cfg.d_trunk;
        let eg_in = 4 * self.model.cfg.engram_hd;
        let ks = self.model.cfg.dechunk_slots;
        let n_trunk = self.model.trunk_blocks.len();

        // === Analytical Backward ===
        let dx_final = backend::rmsnorm_backward(
            &x_final,
            &self.model.norm_f,
            dh_f,
            &mut self.g_norm_f,
            rows,
            dl,
            1e-6,
        );
        let (dx_dec_ctx, d_out_e_proj) = backend::ctx_gate_bwd(
            &x_dec,
            &out_e_proj,
            &self.model.out_engram_gate,
            &dx_final,
            &mut self.g_out_engram_gate,
            rows,
            dl,
        );
        let mut dx_dec = backend::axpy(&dx_final, &dx_dec_ctx, 1.0);
        let mut d_eraw = backend::linear_backward(
            &d_out_e_proj,
            &eraw,
            &self.model.out_engram_proj,
            &mut self.g_out_engram_proj,
            rows,
            eg_in,
            dl,
        );

        for idx in (0..self.model.dec_blocks.len()).rev() {
            dx_dec = FlagshipModel::bwd_local(
                &self.model.dec_blocks[idx],
                &eraw,
                &dec_tapes[idx],
                &dx_dec,
                &mut self.g_dec[idx],
                &mut d_eraw,
            );
        }
        backend::embed_backward(&dx_dec, &route1.chunk_pos, &mut self.g_chunk_pos_emb, dl);
        let d_c1_full = backend::vec_scale_bwd(
            &c1_full,
            &self.model.coarse_scale,
            &dx_dec,
            &mut self.g_coarse_scale,
            rows,
            dl,
        );
        let mut dx_enc = clone_buf(&dx_dec);

        if let Some(ref dha) = dh_aux {
            let dx_enc_aux = backend::rmsnorm_backward(
                &x_enc,
                &self.model.aux_norm,
                dha,
                &mut self.g_aux_norm,
                rows,
                dl,
                1e-6,
            );
            if !self.decouple_aux_opt {
                dx_enc = backend::axpy(&dx_enc, &dx_enc_aux, 1.0);
            }
        }

        let mut d_c1_bar_dl = Buf::zeros(total_m1 * ks * dl);
        backend::scatter_add_rows(&d_c1_full, &subslot_idx, &mut d_c1_bar_dl, dl);
        let d_c1_bar = backend::linear_backward_opt_bf16g(
            &d_c1_bar_dl,
            &c1_bar,
            &self.model.w_down,
            &mut self.g_w_down,
            total_m1,
            ds1,
            ks * dl,
            self.bf16_heavy_g,
        );
        let (dc1_out, _dp1) = backend::hnet_ema_bwd(
            &c1_out,
            &c1_bar,
            &p1_buf,
            &route1.seq_offs,
            &d_c1_bar,
            batch,
            total_m1,
            ds1,
        );

        // Trunk / Multiscale Stage-1 & Stage-2 analytical backward
        let dc1_in = if let Some(ref ms) = ms_ctx_opt {
            let dm = ms.dm;
            let ks2 = ms.ks2;
            let m2_step = ms.m2_step;
            let total_m2 = ms.total_m2;
            let n_me = self.model.mid_enc_blocks.len();
            let n_md = self.model.mid_dec_blocks.len();

            let mut dc1_dec = dc1_out;
            if self.grad_ckpt {
                for l in (0..n_md).rev() {
                    let mb = &self.model.mid_dec_blocks[l];
                    let (ref x_in_l, bal_snap) = ms.mid_dec_ckpt[l];
                    let post_bal = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                    mb.bal_fam.set(bal_snap[0]);
                    mb.bal_kv.set(bal_snap[1]);
                    mb.bal_tpr.set(bal_snap[2]);
                    let (_re, tp_opt) = mb.forward(x_in_l, batch, m1_step, true, None);
                    mb.bal_fam.set(post_bal[0]);
                    mb.bal_kv.set(post_bal[1]);
                    mb.bal_tpr.set(post_bal[2]);
                    dc1_dec = mb.backward(&dc1_dec, &tp_opt.unwrap(), &mut self.g_mid_dec[l]);
                }
            } else {
                for l in (0..n_md).rev() {
                    dc1_dec = self.model.mid_dec_blocks[l].backward(
                        &dc1_dec,
                        &ms.mid_dec_tapes[l],
                        &mut self.g_mid_dec[l],
                    );
                }
            }

            backend::embed_backward(
                &dc1_dec,
                &ms.route2.chunk2_pos,
                self.g_chunk2_pos_emb.as_mut().unwrap(),
                dm,
            );
            let d_c2_full = backend::vec_scale_bwd(
                &ms.c2_full,
                self.model.coarse_scale2.as_ref().unwrap(),
                &dc1_dec,
                self.g_coarse_scale2.as_mut().unwrap(),
                total_m1,
                dm,
            );
            let mut dc1_enc = clone_buf(&dc1_dec);

            let mut d_c2_bar_dm = Buf::zeros(total_m2 * ks2 * dm);
            backend::scatter_add_rows(&d_c2_full, &ms.subslot2_idx, &mut d_c2_bar_dm, dm);
            let d_c2_bar = backend::linear_backward_opt_bf16g(
                &d_c2_bar_dm,
                &ms.c2_bar,
                self.model.w_down2.as_ref().unwrap(),
                self.g_w_down2.as_mut().unwrap(),
                total_m2,
                dt,
                ks2 * dm,
                self.bf16_heavy_g,
            );
            let (mut dc2_cur, _dp2) = backend::hnet_ema_bwd(
                &ms.c2_out,
                &ms.c2_bar,
                &ms.p2_buf,
                &ms.route2.seq2_offs,
                &d_c2_bar,
                batch,
                total_m2,
                dt,
            );

            if self.grad_ckpt {
                for l in (0..n_trunk).rev() {
                    let tb = &self.model.trunk_blocks[l];
                    let (ref x_in_l, bal_snap) = ms.trunk_ckpt[l];
                    let post_bal = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                    tb.bal_fam.set(bal_snap[0]);
                    tb.bal_kv.set(bal_snap[1]);
                    tb.bal_tpr.set(bal_snap[2]);
                    let (_re, tp_opt) = tb.forward(x_in_l, batch, m2_step, true, None);
                    tb.bal_fam.set(post_bal[0]);
                    tb.bal_kv.set(post_bal[1]);
                    tb.bal_tpr.set(post_bal[2]);
                    dc2_cur = tb.backward(&dc2_cur, &tp_opt.unwrap(), &mut self.g_trunk[l]);
                }
            } else {
                for l in (0..n_trunk).rev() {
                    dc2_cur = self.model.trunk_blocks[l].backward(
                        &dc2_cur,
                        &ms.trunk_tapes[l],
                        &mut self.g_trunk[l],
                    );
                }
            }

            let (dc2_up_g, dsp2_proj) = backend::ctx_gate_bwd(
                &ms.c2_up,
                &ms.sp2_proj,
                self.model.span2_gate.as_ref().unwrap(),
                &dc2_cur,
                self.g_span2_gate.as_mut().unwrap(),
                total_m2,
                dt,
            );
            let dc2_up = backend::axpy(&dc2_cur, &dc2_up_g, 1.0);
            let dsp2_raw = backend::linear_backward(
                &dsp2_proj,
                &ms.sp2_raw,
                self.model.w_span2_proj.as_ref().unwrap(),
                self.g_w_span2_proj.as_mut().unwrap(),
                total_m2,
                2 * self.model.cfg.span_hd,
                dt,
            );
            let (dsp2_0, dsp2_1) =
                backend::split_halves(&dsp2_raw, total_m2, self.model.cfg.span_hd);
            backend::scatter_add_rows(
                &dsp2_0,
                &ms.route2.span2_h0,
                &mut self.g_span2_tables[0],
                self.model.cfg.span_hd,
            );
            backend::scatter_add_rows(
                &dsp2_1,
                &ms.route2.span2_h1,
                &mut self.g_span2_tables[1],
                self.model.cfg.span_hd,
            );

            let dc2_mid = backend::linear_backward_opt_bf16g(
                &dc2_up,
                &ms.c2_mid,
                self.model.w_up2.as_ref().unwrap(),
                self.g_w_up2.as_mut().unwrap(),
                total_m2,
                dm,
                dt,
                self.bf16_heavy_g,
            );
            let dc2_pool_norm = backend::vec_scale_bwd(
                &ms.c2_pool_norm,
                self.model.pool2_scale.as_ref().unwrap(),
                &dc2_mid,
                self.g_pool2_scale.as_mut().unwrap(),
                total_m2,
                dm,
            );
            let dc2_bnd = dc2_mid;
            let dc2_pool_active = backend::rmsnorm_backward(
                &ms.c2_pool_sum,
                self.model.pool2_norm.as_ref().unwrap(),
                &dc2_pool_norm,
                self.g_pool2_norm.as_mut().unwrap(),
                total_m2,
                dm,
                1e-6,
            );
            let mut dc2_pool_pad = Buf::zeros((total_m2 + 1) * dm);
            dc2_pool_pad.copy_range_from(0, &dc2_pool_active, 0, total_m2 * dm);
            let dc1_from_pool = backend::gather_rows(&dc2_pool_pad, &ms.route2.pool2_dst, dm);
            dc1_enc = backend::axpy(&dc1_enc, &dc1_from_pool, 1.0);
            backend::scatter_add_rows(&dc2_bnd, &ms.route2.sel2_idx, &mut dc1_enc, dm);

            if self.grad_ckpt {
                for l in (0..n_me).rev() {
                    let mb = &self.model.mid_enc_blocks[l];
                    let (ref x_in_l, bal_snap) = ms.mid_enc_ckpt[l];
                    let post_bal = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                    mb.bal_fam.set(bal_snap[0]);
                    mb.bal_kv.set(bal_snap[1]);
                    mb.bal_tpr.set(bal_snap[2]);
                    let (_re, tp_opt) = mb.forward(x_in_l, batch, m1_step, true, None);
                    mb.bal_fam.set(post_bal[0]);
                    mb.bal_kv.set(post_bal[1]);
                    mb.bal_tpr.set(post_bal[2]);
                    dc1_enc = mb.backward(&dc1_enc, &tp_opt.unwrap(), &mut self.g_mid_enc[l]);
                }
            } else {
                for l in (0..n_me).rev() {
                    dc1_enc = self.model.mid_enc_blocks[l].backward(
                        &dc1_enc,
                        &ms.mid_enc_tapes[l],
                        &mut self.g_mid_enc[l],
                    );
                }
            }
            dc1_enc
        } else {
            let mut dc_cur = dc1_out;
            if self.grad_ckpt {
                for l in (0..n_trunk).rev() {
                    let tb = &self.model.trunk_blocks[l];
                    let (ref x_in_l, bal_snap) = ckpt_inputs_1s[l];
                    let post_bal = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                    tb.bal_fam.set(bal_snap[0]);
                    tb.bal_kv.set(bal_snap[1]);
                    tb.bal_tpr.set(bal_snap[2]);
                    let (_re_out, tp_opt) = tb.forward(x_in_l, batch, m1_step, true, None);
                    tb.bal_fam.set(post_bal[0]);
                    tb.bal_kv.set(post_bal[1]);
                    tb.bal_tpr.set(post_bal[2]);
                    dc_cur = tb.backward(&dc_cur, &tp_opt.unwrap(), &mut self.g_trunk[l]);
                }
            } else {
                for l in (0..n_trunk).rev() {
                    dc_cur = self.model.trunk_blocks[l].backward(
                        &dc_cur,
                        &full_tapes_1s[l],
                        &mut self.g_trunk[l],
                    );
                }
            }
            dc_cur
        };

        let (dc1_up_g, ds_proj) = backend::ctx_gate_bwd(
            &c1_up,
            &s_proj,
            &self.model.span_gate,
            &dc1_in,
            &mut self.g_span_gate,
            total_m1,
            ds1,
        );
        let dc1_up = backend::axpy(&dc1_in, &dc1_up_g, 1.0);
        let ds_raw = backend::linear_backward(
            &ds_proj,
            &s_raw,
            &self.model.w_span_proj,
            &mut self.g_w_span_proj,
            total_m1,
            2 * self.model.cfg.span_hd,
            ds1,
        );
        let (ds0, ds1_h) = backend::split_halves(&ds_raw, total_m1, self.model.cfg.span_hd);
        backend::scatter_add_rows(
            &ds0,
            &route1.span_h0,
            &mut self.g_span_tables[0],
            self.model.cfg.span_hd,
        );
        backend::scatter_add_rows(
            &ds1_h,
            &route1.span_h1,
            &mut self.g_span_tables[1],
            self.model.cfg.span_hd,
        );

        let dc1_byte = backend::linear_backward_opt_bf16g(
            &dc1_up,
            &c1_byte,
            &self.model.w_up,
            &mut self.g_w_up,
            total_m1,
            dl,
            ds1,
            self.bf16_heavy_g,
        );
        let dc1_pool_norm = backend::vec_scale_bwd(
            &c1_pool_norm,
            &self.model.pool_scale,
            &dc1_byte,
            &mut self.g_pool_scale,
            total_m1,
            dl,
        );
        let dc1_bnd = dc1_byte;
        let dc1_pool_active = backend::rmsnorm_backward(
            &c1_pool_sum,
            &self.model.pool_norm,
            &dc1_pool_norm,
            &mut self.g_pool_norm,
            total_m1,
            dl,
            1e-6,
        );
        let mut dc1_pool_pad = Buf::zeros((total_m1 + 1) * dl);
        dc1_pool_pad.copy_range_from(0, &dc1_pool_active, 0, total_m1 * dl);
        let dx_from_pool = backend::gather_rows(&dc1_pool_pad, &route1.pool_dst, dl);
        dx_enc = backend::axpy(&dx_enc, &dx_from_pool, 1.0);
        backend::scatter_add_rows(&dc1_bnd, &route1.sel_idx, &mut dx_enc, dl);

        let dx0 = FlagshipModel::bwd_local(
            &self.model.enc_block,
            &eraw,
            &enc_tape,
            &dx_enc,
            &mut self.g_enc,
            &mut d_eraw,
        );
        if restage_tokens {
            let _ = backend::stage_tokens_targets_reuse(
                tokens,
                tokens,
                VOCAB_PAD,
                &mut self.tok_i32_scratch,
                &mut self.tgt_i32_scratch,
            );
            let _ = backend::engram4_build_and_gather_4tbl_staged(
                &self.model.engram_tables,
                tokens,
                batch,
                seq_len,
                self.model.cfg.engram_hd,
                self.model.cfg.engram_slots,
            );
        }
        backend::engram4_scatter_add_4tbl_staged(
            &mut self.g_engram_tables,
            tokens,
            &d_eraw,
            batch,
            seq_len,
            self.model.cfg.engram_hd,
            self.model.cfg.engram_slots,
        );
        backend::embed_bwd_staged(&dx0, tokens, &mut self.g_emb, rows, dl, IN_VOCAB);
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step_opt_ex(lr, wd, grad_scale, max_grad_norm, true)
    }
}
