#[allow(unused_imports)]
use super::*;

impl IceNetTrainer {
    pub fn forward_backward_batched_accum(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let dl = self.d_local;
        let dt = self.d_trunk;
        let eg_in = 4 * self.engram_hd;

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, batch, seq_len, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, rows, self.engram_hd);
        let (x_enc, enc_tape) = Self::fwd_local(&self.enc_block, &eraw, &x0, batch, seq_len);

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, rows, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, rows, dl, 256);
        let surp1_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, batch, seq_len);

        let r1_proj4 = if self.mode.toll1().is_some() {
            Some(backend::linear(&h_aux, &self.w_route1, rows, dl, 4).to_vec())
        } else {
            None
        };

        let route1 = self.run_router1(tokens, &surp1_cpu, r1_proj4.as_deref(), batch, seq_len);
        let m1_step = route1.m1_step;
        let total_m1 = batch * m1_step;
        self.last_m1_step = m1_step;
        self.last_c1_bytes = 1.0 / route1.uncapped_rate.max(1e-3);

        if let IceRouteMode::Pi1Stage { target_b } = self.mode {
            let cap_rate = 0.95f32 * (m1_step as f32) / (seq_len.max(1) as f32);
            let tgt_rate = (1.0f32 / target_b).min(cap_rate);
            let err = route1.uncapped_rate - tgt_rate;
            self.tau_pi1 = (self.tau_pi1 * (1.0 + 0.15 * err) + 0.8 * err).clamp(1.0, 192.0);
        }

        let c1_bnd = backend::gather_rows(&x_enc, &route1.sel_idx, dl);
        let mut c1_pool_sum = Buf::zeros((total_m1 + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route1.pool_dst, &mut c1_pool_sum, dl);
        let c1_pool_norm = backend::rmsnorm(&c1_pool_sum, &self.pool_norm, total_m1, dl, 1e-6);
        let c1_byte =
            backend::vec_scale_add_fwd(&c1_bnd, &c1_pool_norm, &self.pool_scale, total_m1, dl);
        let c1_up = backend::linear(&c1_byte, &self.w_up, total_m1, dl, dt);

        let s0 = backend::gather_rows(&self.span_tables[0], &route1.span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route1.span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_m1, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, total_m1, 2 * self.span_hd, dt);
        let c1_in =
            backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &self.span_gate, total_m1, dt);

        let (c_after_0, tape_l0, v0) =
            Self::fwd_trunk(&self.trunk_blocks[0], &c1_in, batch, m1_step, None);

        struct TwoStageTape {
            nf: usize,
            nb: usize,
            front_tapes: Vec<TrunkTape>,
            c_after_front: Buf,
            route2: Stage2Route,
            h_s2: Buf,
            s1_span_tgt: Vec<usize>,
            r2_proj4: Option<Vec<f32>>,
            c2_pool_sum: Buf,
            c2_pool_norm: Buf,
            v0_s2: Buf,
            deep_tapes: Vec<TrunkTape>,
            c2_out: Buf,
            p2_buf: Buf,
            c2_bar: Buf,
            c2_full: Buf,
            back_tapes: Vec<TrunkTape>,
        }

        let mut tapes_1stage: Option<Vec<TrunkTape>> = None;
        let mut tape_2stage: Option<TwoStageTape> = None;

        let c1_out = if !self.mode.is_two_stage() {
            self.last_m2_step = m1_step;
            self.last_c2_bytes = self.last_c1_bytes;
            let mut cur = clone_buf(&c_after_0);
            let mut dtapes = Vec::with_capacity(self.trunk_blocks.len().saturating_sub(1));
            for l in 1..self.trunk_blocks.len() {
                let vf = if self.trunk_blocks[l].mode != 1 {
                    Some(&v0)
                } else {
                    None
                };
                let (nx, tp, _) = Self::fwd_trunk(&self.trunk_blocks[l], &cur, batch, m1_step, vf);
                cur = nx;
                dtapes.push(tp);
            }
            tapes_1stage = Some(dtapes);
            cur
        } else {
            let (nf, nb) = self.effective_hg_split();
            let nt = self.trunk_blocks.len();
            let mut cur_f = clone_buf(&c_after_0);
            let mut front_tapes = Vec::with_capacity(nf.saturating_sub(1));
            for l in 1..nf {
                let vf = if self.trunk_blocks[l].mode != 1 {
                    Some(&v0)
                } else {
                    None
                };
                let (nx, tp, _) =
                    Self::fwd_trunk(&self.trunk_blocks[l], &cur_f, batch, m1_step, vf);
                cur_f = nx;
                front_tapes.push(tp);
            }
            let c_after_front = cur_f;

            let h_s2 = backend::rmsnorm(&c_after_front, &self.s2_norm, total_m1, dt, 1e-6);
            let s2_logits = backend::linear(&h_s2, &self.w_aux2, total_m1, dt, 256);
            let s1_span_tok: Vec<usize> =
                route1.span_h0.iter().map(|&h| (h & 255) as usize).collect();
            let surp2_cpu =
                backend::byte_surprisal_causal(&s2_logits, &s1_span_tok, batch, m1_step);

            let mut s1_span_tgt = vec![0usize; total_m1];
            for bi in 0..batch {
                let base = bi * m1_step;
                let n_act = route1.n_active[bi];
                for m in 0..m1_step {
                    s1_span_tgt[base + m] = if m + 1 < n_act {
                        s1_span_tok[base + m + 1]
                    } else {
                        s1_span_tok[base + n_act.saturating_sub(1)]
                    };
                }
            }

            let r2_proj4 = if self.mode.toll2().is_some() {
                Some(backend::linear(&h_s2, &self.w_route2, total_m1, dt, 4).to_vec())
            } else {
                None
            };

            let route2 = self.run_router2(&route1, &surp2_cpu, r2_proj4.as_deref(), batch, seq_len);
            let m2_step = route2.m2_step;
            let total_m2 = batch * m2_step;
            self.last_m2_step = m2_step;
            self.last_c2_bytes = 1.0 / route2.uncapped_byte_rate.max(1e-4);

            let c2_bnd = backend::gather_rows(&c_after_front, &route2.sel_idx, dt);
            let mut c2_pool_sum = Buf::zeros((total_m2 + 1) * dt);
            backend::scatter_add_rows(&c_after_front, &route2.pool_dst, &mut c2_pool_sum, dt);
            let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &self.pool_norm2, total_m2, dt, 1e-6);
            let c2_in =
                backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, &self.pool_scale2, total_m2, dt);

            let core_end = nt.saturating_sub(nb);
            let v0_s2 = backend::gather_rows(&v0, &route2.sel_idx, dt);
            let mut cur2 = clone_buf(&c2_in);
            let mut deep_tapes = Vec::with_capacity(core_end.saturating_sub(nf));
            for l in nf..core_end {
                let vf = if self.trunk_blocks[l].mode != 1 {
                    Some(&v0_s2)
                } else {
                    None
                };
                let (nx, tp, _) = Self::fwd_trunk(&self.trunk_blocks[l], &cur2, batch, m2_step, vf);
                cur2 = nx;
                deep_tapes.push(tp);
            }
            let c2_out = cur2;

            let p2_buf = Buf::from_slice(&route2.p_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2_out, &p2_buf, &route2.seq_offs, batch, dt);

            let mut c2_bar_pad = Buf::zeros((total_m2 + 1) * dt);
            c2_bar_pad.copy_range_from(0, &c2_bar, 0, total_m2 * dt);
            let c2_full = backend::gather_rows(&c2_bar_pad, &route2.s2_of_s1, dt);

            let c1_merged0 = backend::vec_scale_add_fwd(
                &c_after_front,
                &c2_full,
                &self.coarse_scale2,
                total_m1,
                dt,
            );
            let s2_pos = backend::embed_lookup(&self.s2_pos_emb, &route2.pos_in_s2, dt);
            let c1_merged = backend::axpy(&c1_merged0, &s2_pos, 1.0);

            let mut cur_b = c1_merged;
            let mut back_tapes = Vec::with_capacity(nb);
            for l in core_end..nt {
                let vf = if self.trunk_blocks[l].mode != 1 {
                    Some(&v0)
                } else {
                    None
                };
                let (nx, tp, _) =
                    Self::fwd_trunk(&self.trunk_blocks[l], &cur_b, batch, m1_step, vf);
                cur_b = nx;
                back_tapes.push(tp);
            }

            tape_2stage = Some(TwoStageTape {
                nf,
                nb,
                front_tapes,
                c_after_front,
                route2,
                h_s2,
                s1_span_tgt,
                r2_proj4,
                c2_pool_sum,
                c2_pool_norm,
                v0_s2,
                deep_tapes,
                c2_out,
                p2_buf,
                c2_bar,
                c2_full,
                back_tapes,
            });
            cur_b
        };

        let ks = self.dechunk_slots;
        let subslot_idx = self.subslot_indices(&route1);
        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, batch, dt);
        let c1_bar_dl = backend::linear(&c1_bar, &self.w_down, total_m1, dt, ks * dl);
        let c1_full = backend::gather_rows(&c1_bar_dl, &subslot_idx, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (mut x_dec, dec_tape) =
            Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, batch, seq_len);
        let mut extra_dec_tapes = Vec::with_capacity(self.extra_dec_blocks.len());
        for eb in &self.extra_dec_blocks {
            let (nx, etp) = Self::fwd_local(eb, &eraw, &x_dec, batch, seq_len);
            x_dec = nx;
            extra_dec_tapes.push(etp);
        }

        let (x_final, factor_cache, out_e_proj_opt) = if self.use_factor_engram {
            let h_q = backend::rmsnorm(&x_dec, &self.factor_q_norm, rows, dl, 1e-6);
            let g_raw = backend::linear(&h_q, &self.d_dict, rows, dl, eg_in);
            let z_tilde = backend::mul_silu_fwd(&eraw, &g_raw);
            let e_rec = backend::matmul_nn(&z_tilde, &self.d_dict, rows, eg_in, dl);
            let xf = backend::vec_scale_add_fwd(&x_dec, &e_rec, &self.factor_scale, rows, dl);
            (xf, Some((h_q, g_raw, z_tilde, e_rec)), None)
        } else {
            let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, rows, eg_in, dl);
            let xf = backend::ctx_gate_add_fwd(
                &x_dec,
                &x_dec,
                &out_e_proj,
                &self.out_engram_gate,
                rows,
                dl,
            );
            (xf, None, Some(out_e_proj))
        };

        let h_f = backend::rmsnorm(&x_final, &self.norm_f, rows, dl, 1e-6);

        // Online Profit-vs-Toll Supervision
        self.last_did_route1_sup = false;
        self.last_did_route2_sup = false;
        let do_route_sup = seq_len <= 512 || self.step < 240 || (self.step % 4 == 0);
        let mut d_h_s2_from_route2: Option<Buf> = None;

        if do_route_sup && (self.mode.toll1().is_some() || self.mode.toll2().is_some()) {
            let final_logits = backend::linear(&h_f, &self.lm_head, rows, dl, 256);
            let surp_final = backend::byte_surprisal_causal(&final_logits, tokens, batch, seq_len);
            let warm = (self.toll_warmup_frac / 0.15).clamp(0.0, 1.0);

            if let Some(l1_bits) = self.mode.toll1() {
                self.last_did_route1_sup = true;
                let eff_l1 = 0.05 * (1.0 - warm) + l1_bits * warm;
                let p4_vec = r1_proj4.as_ref().unwrap();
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

                        // MDL Uniform-Capped Recoverable Gain: only credit Trunk firing when final model
                        // compresses strictly below memoryless ASCII/byte uniform fallback ceiling (`MDL_UNIF_CAP_BITS`).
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

                        let p4 = &p4_vec[row * 4..row * 4 + 4];
                        let (feat, h, u_t) =
                            self.mlp1.eval(p4, s_bits, s_ema4, (run_l as f32) * 0.0625);
                        let dlogit = u_t - target_u;
                        gb2 += dlogit;
                        for j in 0..16 {
                            gw2[j] += dlogit * h[j];
                            let dz = dlogit * self.mlp1.w2[j] * (1.0 - h[j] * h[j]);
                            gb1[j] += dz;
                            let wbase = j * 7;
                            for k in 0..7 {
                                gw1[wbase + k] += dz * feat[k];
                            }
                            for k in 0..4 {
                                d_p4[row * 4 + k] += dz * self.mlp1.w1[wbase + k];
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
                    &self.w_route1,
                    &mut self.g_w_route1,
                    rows,
                    dl,
                    4,
                );
                self.mlp1.adam_step(&gw1, &gb1, &gw2, gb2, inv_n, self.step);
            }

            if let (Some(l2_bits), Some(ref ts2)) = (self.mode.toll2(), &tape_2stage) {
                self.last_did_route2_sup = true;
                let eff_l2 = 0.04 * (1.0 - warm) + l2_bits * warm;
                let b1_logits = backend::linear(&ts2.h_s2, &self.w_aux_b1, total_m1, dt, 256);
                let b1_vec = b1_logits.to_vec();
                let s1_span_tok: Vec<usize> =
                    route1.span_h0.iter().map(|&h| (h & 255) as usize).collect();
                let s2_logits_tmp = backend::linear(&ts2.h_s2, &self.w_aux2, total_m1, dt, 256);
                let surp2_tmp =
                    backend::byte_surprisal_causal(&s2_logits_tmp, &s1_span_tok, batch, m1_step);

                let p4_2 = ts2.r2_proj4.as_ref().unwrap();
                let mut d_p4_2 = vec![0.0f32; total_m1 * 4];
                let (mut gw1, mut gb1, mut gw2, mut gb2) =
                    ([0.0f32; 16 * 7], [0.0f32; 16], [0.0f32; 16], 0.0f32);
                let mut cnt2 = 0.0f32;

                for bi in 0..batch {
                    let s1_base = bi * m1_step;
                    let byte_base = bi * seq_len;
                    let n_act1 = route1.n_active[bi];
                    let ftimes = &route1.fire_times[bi];
                    let mut s2_ema4 = 4.0f32;
                    let mut last_fb = 0usize;

                    for m in 1..n_act1 {
                        let slot = s1_base + m;
                        let bt = ftimes[m];
                        if ts2.route2.fired_s1_mask[slot] {
                            last_fb = bt;
                        }
                        let bspan = bt.saturating_sub(last_fb);
                        let s2_b = surp2_tmp[slot] / LN2_F32;
                        s2_ema4 = 0.75 * s2_ema4 + 0.25 * s2_b;

                        if bt + 1 < seq_len {
                            let tgt_b = tokens[byte_base + bt + 1];
                            let row_lg = &b1_vec[slot * 256..(slot + 1) * 256];
                            let mut mx = f32::NEG_INFINITY;
                            for &v in row_lg {
                                if v > mx {
                                    mx = v;
                                }
                            }
                            let mut se = 0.0f32;
                            for &v in row_lg {
                                se += (v - mx).exp();
                            }
                            let nll_s1 = (mx + se.ln()) - row_lg[tgt_b];
                            let g2_bits = ((nll_s1 - surp_final[byte_base + bt + 1]) / LN2_F32)
                                .clamp(-1.0, 6.0);
                            let target_u2 = (1.0 / (1.0 + (-(g2_bits - eff_l2) / 0.14).exp()))
                                .clamp(0.02, 0.99);

                            let p4 = &p4_2[slot * 4..slot * 4 + 4];
                            let (feat, h, u2) =
                                self.mlp2.eval(p4, s2_b, s2_ema4, (bspan as f32) * 0.03125);
                            let dlogit = u2 - target_u2;
                            gb2 += dlogit;
                            for j in 0..16 {
                                gw2[j] += dlogit * h[j];
                                let dz = dlogit * self.mlp2.w2[j] * (1.0 - h[j] * h[j]);
                                gb1[j] += dz;
                                let wbase = j * 7;
                                for k in 0..7 {
                                    gw1[wbase + k] += dz * feat[k];
                                }
                                for k in 0..4 {
                                    d_p4_2[slot * 4 + k] += dz * self.mlp2.w1[wbase + k];
                                }
                            }
                            cnt2 += 1.0;
                        }
                    }
                }
                let inv_n2 = 1.0 / cnt2.max(1.0);
                for v in &mut d_p4_2 {
                    *v *= inv_n2;
                }
                let d_p4_2_buf = Buf::from_slice(&d_p4_2);
                let dh_r2 = backend::linear_backward(
                    &d_p4_2_buf,
                    &ts2.h_s2,
                    &self.w_route2,
                    &mut self.g_w_route2,
                    total_m1,
                    dt,
                    4,
                );
                d_h_s2_from_route2 = Some(dh_r2);
                self.mlp2
                    .adam_step(&gw1, &gb1, &gw2, gb2, inv_n2, self.step);
            }
        }

        backend::loss_reset();
        let (loss_cpu, dh_f) = backend::lm_head_cross_entropy_backward_accum(
            &h_f,
            &self.lm_head,
            targets,
            &mut self.g_lm_head,
            rows,
            dl,
            256,
            loss_scale,
        );
        let loss = if cfg!(feature = "cuda") {
            backend::loss_read()
        } else {
            loss_cpu
        };

        // === Backward ===
        let dx_final = backend::rmsnorm_backward(
            &x_final,
            &self.norm_f,
            &dh_f,
            &mut self.g_norm_f,
            rows,
            dl,
            1e-6,
        );

        let (dx_after_dec, mut d_eraw) = if let Some((h_q, g_raw, z_tilde, e_rec)) = &factor_cache {
            let de_rec = backend::vec_scale_bwd(
                e_rec,
                &self.factor_scale,
                &dx_final,
                &mut self.g_factor_scale,
                rows,
                dl,
            );
            let dz_tilde = backend::linear(&de_rec, &self.d_dict, rows, dl, eg_in);
            let _ = backend::linear_backward(
                z_tilde,
                &de_rec,
                &self.d_dict,
                &mut self.g_d_dict,
                rows,
                dl,
                eg_in,
            );
            let (dz, dg_raw) = backend::mul_silu_bwd(&eraw, g_raw, &dz_tilde);
            let dh_q = backend::linear_backward(
                &dg_raw,
                h_q,
                &self.d_dict,
                &mut self.g_d_dict,
                rows,
                dl,
                eg_in,
            );
            let dx_from_q = backend::rmsnorm_backward(
                &x_dec,
                &self.factor_q_norm,
                &dh_q,
                &mut self.g_factor_q_norm,
                rows,
                dl,
                1e-6,
            );
            (backend::axpy(&dx_final, &dx_from_q, 1.0), dz)
        } else {
            let out_e_proj = out_e_proj_opt.as_ref().unwrap();
            let (dx_dec_ctx, d_out_e_proj) = backend::ctx_gate_bwd(
                &x_dec,
                out_e_proj,
                &self.out_engram_gate,
                &dx_final,
                &mut self.g_out_engram_gate,
                rows,
                dl,
            );
            let d_er = backend::linear_backward(
                &d_out_e_proj,
                &eraw,
                &self.out_engram_proj,
                &mut self.g_out_engram_proj,
                rows,
                eg_in,
                dl,
            );
            (backend::axpy(&dx_final, &dx_dec_ctx, 1.0), d_er)
        };

        let mut dx_cur_dec = dx_after_dec;
        for idx in (0..extra_dec_tapes.len()).rev() {
            dx_cur_dec = Self::bwd_local(
                &self.extra_dec_blocks[idx],
                &eraw,
                &extra_dec_tapes[idx],
                &dx_cur_dec,
                &mut self.g_extra_dec[idx],
                &mut d_eraw,
            );
        }
        let dx_dec_in = Self::bwd_local(
            &self.dec_block,
            &eraw,
            &dec_tape,
            &dx_cur_dec,
            &mut self.g_dec,
            &mut d_eraw,
        );

        backend::embed_backward(&dx_dec_in, &route1.chunk_pos, &mut self.g_chunk_pos_emb, dl);
        let dc1_full = backend::vec_scale_bwd(
            &c1_full,
            &self.coarse_scale,
            &dx_dec_in,
            &mut self.g_coarse_scale,
            rows,
            dl,
        );
        let mut dc1_bar_dl = Buf::zeros(total_m1 * ks * dl);
        backend::scatter_add_rows(&dc1_full, &subslot_idx, &mut dc1_bar_dl, dl);
        let dc1_bar = backend::linear_backward(
            &dc1_bar_dl,
            &c1_bar,
            &self.w_down,
            &mut self.g_w_down,
            total_m1,
            dt,
            ks * dl,
        );
        let (dc1_out, _) = backend::hnet_ema_bwd(
            &c1_out,
            &c1_bar,
            &p1_buf,
            &route1.seq_offs,
            &dc1_bar,
            batch,
            total_m1,
            dt,
        );

        let dc1_in = if let Some(dtapes) = tapes_1stage {
            let mut dv0_acc = Buf::zeros(total_m1 * dt);
            let mut dcur = clone_buf(&dc1_out);
            for idx in (0..dtapes.len()).rev() {
                let l = idx + 1;
                if self.trunk_blocks[l].mode != 1 {
                    dcur = Self::bwd_trunk(
                        &self.trunk_blocks[l],
                        &dtapes[idx],
                        &dcur,
                        &mut self.g_trunk[l],
                        Some(&v0),
                        Some(&mut dv0_acc),
                        None,
                    );
                } else {
                    dcur = Self::bwd_trunk(
                        &self.trunk_blocks[l],
                        &dtapes[idx],
                        &dcur,
                        &mut self.g_trunk[l],
                        None,
                        None,
                        None,
                    );
                }
            }
            Self::bwd_trunk(
                &self.trunk_blocks[0],
                &tape_l0,
                &dcur,
                &mut self.g_trunk[0],
                None,
                None,
                Some(&dv0_acc),
            )
        } else {
            let ts2 = tape_2stage.unwrap();
            let nt = self.trunk_blocks.len();
            let core_end = nt.saturating_sub(ts2.nb);
            let total_m2 = batch * ts2.route2.m2_step;
            let mut dv0_m1 = Buf::zeros(total_m1 * dt);

            let mut dcur_b = clone_buf(&dc1_out);
            for idx in (0..ts2.back_tapes.len()).rev() {
                let l = core_end + idx;
                if self.trunk_blocks[l].mode != 1 {
                    dcur_b = Self::bwd_trunk(
                        &self.trunk_blocks[l],
                        &ts2.back_tapes[idx],
                        &dcur_b,
                        &mut self.g_trunk[l],
                        Some(&v0),
                        Some(&mut dv0_m1),
                        None,
                    );
                } else {
                    dcur_b = Self::bwd_trunk(
                        &self.trunk_blocks[l],
                        &ts2.back_tapes[idx],
                        &dcur_b,
                        &mut self.g_trunk[l],
                        None,
                        None,
                        None,
                    );
                }
            }
            let dc1_merged = dcur_b;

            backend::embed_backward(
                &dc1_merged,
                &ts2.route2.pos_in_s2,
                &mut self.g_s2_pos_emb,
                dt,
            );
            let dc2_full = backend::vec_scale_bwd(
                &ts2.c2_full,
                &self.coarse_scale2,
                &dc1_merged,
                &mut self.g_coarse_scale2,
                total_m1,
                dt,
            );
            let mut dc_after_front = clone_buf(&dc1_merged);

            let mut dc2_bar_pad = Buf::zeros((total_m2 + 1) * dt);
            backend::scatter_add_rows(&dc2_full, &ts2.route2.s2_of_s1, &mut dc2_bar_pad, dt);
            let mut dc2_bar = Buf::uninit(total_m2 * dt);
            dc2_bar.copy_range_from(0, &dc2_bar_pad, 0, total_m2 * dt);

            let (dc2_out, _) = backend::hnet_ema_bwd(
                &ts2.c2_out,
                &ts2.c2_bar,
                &ts2.p2_buf,
                &ts2.route2.seq_offs,
                &dc2_bar,
                batch,
                total_m2,
                dt,
            );
            let mut dv0_s2_acc = Buf::zeros(total_m2 * dt);
            let mut dcur2 = clone_buf(&dc2_out);
            for idx in (0..ts2.deep_tapes.len()).rev() {
                let l = ts2.nf + idx;
                if self.trunk_blocks[l].mode != 1 {
                    dcur2 = Self::bwd_trunk(
                        &self.trunk_blocks[l],
                        &ts2.deep_tapes[idx],
                        &dcur2,
                        &mut self.g_trunk[l],
                        Some(&ts2.v0_s2),
                        Some(&mut dv0_s2_acc),
                        None,
                    );
                } else {
                    dcur2 = Self::bwd_trunk(
                        &self.trunk_blocks[l],
                        &ts2.deep_tapes[idx],
                        &dcur2,
                        &mut self.g_trunk[l],
                        None,
                        None,
                        None,
                    );
                }
            }
            let dc2_in = dcur2;

            backend::scatter_add_rows(&dv0_s2_acc, &ts2.route2.sel_idx, &mut dv0_m1, dt);

            let dc2_pool_norm = backend::vec_scale_bwd(
                &ts2.c2_pool_norm,
                &self.pool_scale2,
                &dc2_in,
                &mut self.g_pool_scale2,
                total_m2,
                dt,
            );
            let dc2_pool_sum = backend::rmsnorm_backward(
                &ts2.c2_pool_sum,
                &self.pool_norm2,
                &dc2_pool_norm,
                &mut self.g_pool_norm2,
                total_m2,
                dt,
                1e-6,
            );
            let mut dc2_pool_pad = Buf::zeros((total_m2 + 1) * dt);
            dc2_pool_pad.copy_range_from(0, &dc2_pool_sum, 0, total_m2 * dt);
            let dc_pool2 = backend::gather_rows(&dc2_pool_pad, &ts2.route2.pool_dst, dt);
            dc_after_front = backend::axpy(&dc_after_front, &dc_pool2, 1.0);
            backend::scatter_add_rows(&dc2_in, &ts2.route2.sel_idx, &mut dc_after_front, dt);

            let (_, mut dh_s2) = backend::lm_head_cross_entropy_backward_accum(
                &ts2.h_s2,
                &self.w_aux2,
                &ts2.s1_span_tgt,
                &mut self.g_w_aux2,
                total_m1,
                dt,
                256,
                loss_scale * AUX_LOSS_WEIGHT,
            );
            if self.mode.toll2().is_some() {
                let s1_tgt_b: Vec<usize> = route1
                    .sel_idx
                    .iter()
                    .map(|&idx| targets[idx as usize])
                    .collect();
                let (_, dh_b1) = backend::lm_head_cross_entropy_backward_accum(
                    &ts2.h_s2,
                    &self.w_aux_b1,
                    &s1_tgt_b,
                    &mut self.g_w_aux_b1,
                    total_m1,
                    dt,
                    256,
                    loss_scale * 0.02,
                );
                dh_s2 = backend::axpy(&dh_s2, &dh_b1, 1.0);
            }
            if let Some(ref dhr2) = d_h_s2_from_route2 {
                dh_s2 = backend::axpy(&dh_s2, dhr2, 0.05);
            }
            let dc_aux2 = backend::rmsnorm_backward(
                &ts2.c_after_front,
                &self.s2_norm,
                &dh_s2,
                &mut self.g_s2_norm,
                total_m1,
                dt,
                1e-6,
            );
            let mut dcur_f = backend::axpy(&dc_after_front, &dc_aux2, 1.0);

            for idx in (0..ts2.front_tapes.len()).rev() {
                let l = 1 + idx;
                if self.trunk_blocks[l].mode != 1 {
                    dcur_f = Self::bwd_trunk(
                        &self.trunk_blocks[l],
                        &ts2.front_tapes[idx],
                        &dcur_f,
                        &mut self.g_trunk[l],
                        Some(&v0),
                        Some(&mut dv0_m1),
                        None,
                    );
                } else {
                    dcur_f = Self::bwd_trunk(
                        &self.trunk_blocks[l],
                        &ts2.front_tapes[idx],
                        &dcur_f,
                        &mut self.g_trunk[l],
                        None,
                        None,
                        None,
                    );
                }
            }

            Self::bwd_trunk(
                &self.trunk_blocks[0],
                &tape_l0,
                &dcur_f,
                &mut self.g_trunk[0],
                None,
                None,
                Some(&dv0_m1),
            )
        };

        let (dc1_up_ctx, ds_proj) = backend::ctx_gate_bwd(
            &c1_up,
            &s_proj,
            &self.span_gate,
            &dc1_in,
            &mut self.g_span_gate,
            total_m1,
            dt,
        );
        let ds_raw = backend::linear_backward(
            &ds_proj,
            &s_raw,
            &self.w_span_proj,
            &mut self.g_w_span_proj,
            total_m1,
            2 * self.span_hd,
            dt,
        );
        let (ds0, ds1) = backend::split_halves(&ds_raw, total_m1, self.span_hd);
        backend::scatter_add_rows(
            &ds0,
            &route1.span_h0,
            &mut self.g_span_tables[0],
            self.span_hd,
        );
        backend::scatter_add_rows(
            &ds1,
            &route1.span_h1,
            &mut self.g_span_tables[1],
            self.span_hd,
        );
        let dc1_up = backend::axpy(&dc1_in, &dc1_up_ctx, 1.0);

        let dc1_byte = backend::linear_backward(
            &dc1_up,
            &c1_byte,
            &self.w_up,
            &mut self.g_w_up,
            total_m1,
            dl,
            dt,
        );
        let dc1_pool_norm = backend::vec_scale_bwd(
            &c1_pool_norm,
            &self.pool_scale,
            &dc1_byte,
            &mut self.g_pool_scale,
            total_m1,
            dl,
        );
        let dc1_pool_sum = backend::rmsnorm_backward(
            &c1_pool_sum,
            &self.pool_norm,
            &dc1_pool_norm,
            &mut self.g_pool_norm,
            total_m1,
            dl,
            1e-6,
        );
        let mut dc1_pool_pad = Buf::zeros((total_m1 + 1) * dl);
        dc1_pool_pad.copy_range_from(0, &dc1_pool_sum, 0, total_m1 * dl);
        let dx_pool = backend::gather_rows(&dc1_pool_pad, &route1.pool_dst, dl);
        let mut dx_enc = backend::axpy(&dx_dec_in, &dx_pool, 1.0);
        backend::scatter_add_rows(&dc1_byte, &route1.sel_idx, &mut dx_enc, dl);

        let (_aux_loss, dh_aux_ce) = backend::lm_head_cross_entropy_backward_accum(
            &h_aux,
            &self.w_aux,
            targets,
            &mut self.g_w_aux,
            rows,
            dl,
            256,
            loss_scale * AUX_LOSS_WEIGHT,
        );
        let dx_aux = backend::rmsnorm_backward(
            &x_enc,
            &self.aux_norm,
            &dh_aux_ce,
            &mut self.g_aux_norm,
            rows,
            dl,
            1e-6,
        );
        let dx_e = backend::axpy(&dx_enc, &dx_aux, 1.0);

        let dx0 = Self::bwd_local(
            &self.enc_block,
            &eraw,
            &enc_tape,
            &dx_e,
            &mut self.g_enc,
            &mut d_eraw,
        );
        backend::engram4_scatter_add(
            &mut self.g_engram_tables,
            &eg_idx4,
            &d_eraw,
            rows,
            self.engram_hd,
        );
        backend::embed_backward(&dx0, tokens, &mut self.g_emb, dl);
        loss
    }
}
