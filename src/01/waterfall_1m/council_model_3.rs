#[allow(unused_imports)]
use super::*;

impl WaterfallCouncil1M {
    /// Extended Batched Joint-Pixel Byte-RGB Waterfall Generator returning per-sequence neural `mean_pixel_logprob`
    /// and optional Premise Span-Continuation Lock (`span_copy_bonus`) so multi-byte UTF-8 Kanji/terms copied from
    /// `Seats 1..K-1` stay phase-coherent across pixel boundaries without 1-byte mid-word drift.
    pub fn generate_batch_raw_seats_scored(
        &self,
        seat_batches: &[Vec<Vec<u8>>],
        l_sh_bytes: usize,
        max_pixels: usize,
        pmi_lambda: f32,
        early_exit_tau: f32,
        span_copy_bonus: f32,
    ) -> Vec<(String, bool, bool, f64, f32)> {
        if seat_batches.is_empty() {
            return Vec::new();
        }
        let d = self.d_model;
        let b = seat_batches.len();
        let max_k = seat_batches
            .iter()
            .map(|s| s.len().clamp(3, 8))
            .max()
            .unwrap_or(3);
        let n_prem = b * max_k;
        let dbgru_zero = Buf::zeros(3 * d);

        let mut prem_bk = vec![b' ' as usize; n_prem * l_sh_bytes];
        let mut ctx_spans: Vec<Vec<u8>> = vec![Vec::new(); b];
        for (bi, seats) in seat_batches.iter().enumerate() {
            for (j, raw_s) in seats.iter().take(max_k).enumerate() {
                let sj = left_align_seat_bytes(raw_s, l_sh_bytes, 0);
                let dst = (bi * max_k + j) * l_sh_bytes;
                prem_bk[dst..dst + l_sh_bytes].copy_from_slice(&sj);

                if span_copy_bonus > 0.0 && j >= 1 {
                    let cap = raw_s.len().min(l_sh_bytes);
                    let slice = &raw_s[..cap];
                    // Strip leading `<|...|>\n` tag so span continuation only locks onto real content bytes
                    let body = if slice.starts_with(b"<|") {
                        if let Some(nl) = slice.iter().position(|&ch| ch == b'\n') {
                            &slice[nl + 1..]
                        } else {
                            slice
                        }
                    } else {
                        slice
                    };
                    if !body.is_empty() {
                        ctx_spans[bi].extend_from_slice(body);
                        ctx_spans[bi].push(0u8);
                    }
                }
            }
        }

        // Encode all `B * K` Premise Seats ONCE in O(1) before the Chair generation loop!
        let (prem_rgb_v, s_sh) = pack_premise_rgb_f32(&prem_bk, n_prem, l_sh_bytes);
        let d_prem_rgb = Buf::from_slice(&prem_rgb_v);
        let rec_feats = build_recency_feats_dev(max_k);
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
            .emit_cards(&xp2, &tp1.x_in, &rec_feats, b, max_k, s_sh);
        let (xp3, _) = self.layers[2].forward_seq(xp2, n_prem, s_sh, &dbgru_zero);
        let (xp4, _) = self.layers[3].forward_seq(xp3, n_prem, s_sh, &dbgru_zero);
        let cb_top = self
            .top_emitter
            .emit_cards(&xp4, &tp1.x_mid, &rec_feats, b, max_k, s_sh);
        let ct_copy = self
            .copy_speller
            .emit_byte_keys(&xp4, &d_prem_rgb, n_prem, s_sh);
        let l_sh_eff = s_sh * 3;
        let dummy_bk = Buf::zeros(1);

        let c_r_host = self.c_r.w.to_vec();
        let c_g_host = self.c_g.w.to_vec();
        let ggb_host = self.gamma_gb.w.to_vec();

        // Pixel 0 starts at `[32, 32, '\n']` matching `pack_target_rgb_f32`!
        let mut pix_seq: Vec<[u8; 3]> = vec![[32u8, 32u8, b'\n']; b];
        let mut emitted: Vec<Vec<u8>> = vec![Vec::with_capacity(max_pixels * 3); b];
        let mut utf8_state = vec![0u8; b];
        let mut done_flags = vec![false; b];
        let mut lp_sum = vec![0.0f32; b];
        let mut lp_cnt = vec![0usize; b];
        let mut spk_sum = 0.0f64;
        let mut spk_steps = 0usize;

        let zero_top_vkq = Buf::zeros(n_prem * N_CARDS * 192);
        let zero_top_gate = Buf::zeros(n_prem * N_CARDS * 3);

        const KR: usize = 6;
        const KG: usize = 3;
        const KB_BEAM: usize = KR * KG;

        let ptr_gen_lp = |h_buf: &Buf,
                          w_v: &Buf,
                          w_gate: &Buf,
                          beam_w: usize,
                          c_ch: usize,
                          mute_flag: bool|
         -> Vec<f32> {
            let n_rows = b * beam_w;
            let logits = backend::rnn_batched_linear_fwd(h_buf, w_v, 1, n_rows, d, VOCAB_PAD);
            let q_raw = backend::rnn_batched_linear_fwd(
                h_buf,
                &self.copy_speller.w_q.w,
                1,
                n_rows,
                d,
                D_COPY,
            );
            let gl = backend::rnn_batched_linear_fwd(h_buf, w_gate, 1, n_rows, d, 1);
            let (bk_ref, vb_ref) = if mute_flag {
                (&dummy_bk, &dummy_bk)
            } else {
                (&ct_copy.byte_keys, &ct_copy.valid_bytes)
            };
            backend::wf3_ptr_gen_logprobs(
                &logits,
                &q_raw,
                &gl,
                &self.copy_speller.scale_q_rgb.w,
                &self.copy_speller.bias_q_rgb.w,
                &self.copy_speller.b_gate_rgb.w,
                &self.copy_speller.seat_bias.w,
                bk_ref,
                vb_ref,
                b,
                beam_w,
                max_k,
                l_sh_eff,
                max_k,
                VOCAB_PAD,
                c_ch,
                mute_flag,
            )
            .to_vec()
        };

        for cur_s in 0..max_pixels {
            let s_len = cur_s + 1;
            let mut rgb_in_v = vec![32.0f32; b * s_len * 3];
            for bi in 0..b {
                for s in 0..s_len {
                    let px = pix_seq[s * b + bi];
                    let off = (bi * s_len + s) * 3;
                    rgb_in_v[off] = px[0] as f32;
                    rgb_in_v[off + 1] = px[1] as f32;
                    rgb_in_v[off + 2] = px[2] as f32;
                }
            }
            let d_rgb_in = Buf::from_slice(&rgb_in_v);
            let pos_dev = build_sinusoidal_pixel_pos_dev(b, s_len, d);
            let rows_pix = b * s_len;

            let xc0_raw = backend::wf3_rgb_embed_conv4_fwd(
                &d_rgb_in,
                &self.e_rgb.w,
                &self.conv_w.w,
                &self.conv_b.w,
                &self.role_chair.w,
                b,
                s_len,
                d,
            );
            let xc0_pos = backend::rnn_vec_add(&xc0_raw, &pos_dev);

            let ct_stem = self.stem_speller.convene(
                &xc0_pos,
                &cb_top.cards_vkq,
                &cb_top.cards_gate,
                b,
                max_k,
                s_len,
                false,
                self.use_orth,
            );
            let (xc0, _, _) = self.stem_speller.spell_fwd(
                &xc0_pos,
                &ct_stem,
                b,
                max_k,
                s_len,
                max_k - 1,
                early_exit_tau,
            );
            let (xc1, _) = self.layers[0].forward_seq(xc0, b, s_len, &dbgru_zero);
            let (xc2_base, _) = self.layers[1].forward_seq(xc1, b, s_len, &dbgru_zero);
            let ct_mid = self.mid_speller.convene(
                &xc2_base,
                &cb_mid.cards_vkq,
                &cb_mid.cards_gate,
                b,
                max_k,
                s_len,
                false,
                self.use_orth,
            );
            let (xc2, _, _) = self.mid_speller.spell_fwd(
                &xc2_base,
                &ct_mid,
                b,
                max_k,
                s_len,
                max_k - 1,
                early_exit_tau,
            );
            let (xc3, _) = self.layers[2].forward_seq(xc2, b, s_len, &dbgru_zero);
            let (xc4, _) = self.layers[3].forward_seq(xc3, b, s_len, &dbgru_zero);
            let ct_top = self.top_speller.convene(
                &xc4,
                &cb_top.cards_vkq,
                &cb_top.cards_gate,
                b,
                max_k,
                s_len,
                false,
                self.use_orth,
            );
            let (x_norm_f, _) =
                backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_pix, d, 1e-5);
            let (y_res, _, avg_spk) = self.top_speller.spell_fwd(
                &x_norm_f,
                &ct_top,
                b,
                max_k,
                s_len,
                max_k - 1,
                early_exit_tau,
            );
            spk_sum += avg_spk;
            spk_steps += 1;

            let y_mute_opt = if pmi_lambda > 0.0 {
                let (xc1_m, _) = self.layers[0].forward_seq(xc0_pos, b, s_len, &dbgru_zero);
                let (xc2_m, _) = self.layers[1].forward_seq(xc1_m, b, s_len, &dbgru_zero);
                let (xc3_m, _) = self.layers[2].forward_seq(xc2_m, b, s_len, &dbgru_zero);
                let (xc4_m, _) = self.layers[3].forward_seq(xc3_m, b, s_len, &dbgru_zero);
                let (x_norm_fm, _) =
                    backend::rnn_batched_rmsnorm_fwd(&xc4_m, &self.ln_f.w, 1, rows_pix, d, 1e-5);
                let ct_tm = self.top_speller.convene(
                    &xc4_m,
                    &zero_top_vkq,
                    &zero_top_gate,
                    b,
                    max_k,
                    s_len,
                    true,
                    self.use_orth,
                );
                let (ym, _, _) =
                    self.top_speller
                        .spell_fwd(&x_norm_fm, &ct_tm, b, max_k, s_len, max_k - 1, 0.0);
                Some(ym)
            } else {
                None
            };

            let y_all = y_res.to_vec();
            let ym_all = y_mute_opt.as_ref().map(|ym| ym.to_vec());
            let mut hr_last = vec![0.0f32; b * d];
            let mut hrm_last = vec![0.0f32; b * d];
            for bi in 0..b {
                let row = (bi * s_len + cur_s) * d;
                hr_last[bi * d..(bi + 1) * d].copy_from_slice(&y_all[row..row + d]);
                if let Some(ref ymv) = ym_all {
                    hrm_last[bi * d..(bi + 1) * d].copy_from_slice(&ymv[row..row + d]);
                }
            }

            // Precompute active Premise span-continuation triples `(c0, c1, c2, weight)` per batch item `bi`
            let mut cont_triples: Vec<Vec<(u8, u8, u8, f32)>> = vec![Vec::new(); b];
            if span_copy_bonus > 0.0 {
                for bi in 0..b {
                    let hist_b = &emitted[bi];
                    let ctx = &ctx_spans[bi];
                    if done_flags[bi] || hist_b.len() < 6 || ctx.len() < 9 {
                        continue;
                    }
                    let hlen = hist_b.len();
                    let tail6 = &hist_b[hlen - 6..hlen];
                    for p in 6..=ctx.len().saturating_sub(3) {
                        if &ctx[p - 6..p] != tail6 {
                            continue;
                        }
                        let (c0, c1, c2) = (ctx[p], ctx[p + 1], ctx[p + 2]);
                        if c0 == 0 || c1 == 0 || c2 == 0 {
                            continue;
                        }
                        let probe9 = [
                            tail6[0], tail6[1], tail6[2], tail6[3], tail6[4], tail6[5], c0, c1, c2,
                        ];
                        if twoway_contains(hist_b, &probe9).is_some() {
                            continue;
                        }
                        let is_deep9 =
                            p >= 9 && hlen >= 9 && ctx[p - 9..p] == hist_b[hlen - 9..hlen];
                        let w = if is_deep9 {
                            span_copy_bonus
                        } else {
                            0.72 * span_copy_bonus
                        };
                        if let Some(existing) = cont_triples[bi]
                            .iter_mut()
                            .find(|t| t.0 == c0 && t.1 == c1 && t.2 == c2)
                        {
                            if w > existing.3 {
                                existing.3 = w;
                            }
                        } else if cont_triples[bi].len() < 16 {
                            cont_triples[bi].push((c0, c1, c2, w));
                        }
                    }
                }
            }

            // 1. Step R pointer-generator log-probabilities `[b, 256]` -> Top-KR UTF-8-legal `r` candidates
            let lp_r_all = ptr_gen_lp(
                &Buf::from_slice(&hr_last),
                &self.w_r.w,
                &self.copy_speller.w_gate_r.w,
                1,
                0,
                false,
            );
            let lpm_r_all = if pmi_lambda > 0.0 {
                Some(ptr_gen_lp(
                    &Buf::from_slice(&hrm_last),
                    &self.w_r.w,
                    &self.copy_speller.w_gate_r.w,
                    1,
                    0,
                    true,
                ))
            } else {
                None
            };

            let mut r_cands = vec![(b' ', 0u8, 0.0f32, 0.0f32); b * KR];
            let mut hg_beam = vec![0.0f32; b * KR * d];
            let mut hgm_beam = vec![0.0f32; b * KR * d];

            for bi in 0..b {
                let lp_r = &lp_r_all[bi * 256..(bi + 1) * 256];
                let lpm_r = lpm_r_all.as_ref().map(|m| &m[bi * 256..(bi + 1) * 256]);
                let st0 = utf8_state[bi];
                let ct_bi = &cont_triples[bi];
                let mut scored_r: Vec<(f32, u8, u8, f32)> = Vec::with_capacity(256);
                for v in 0..256u16 {
                    let bv = v as u8;
                    if let Some(st1) = utf8_next_state(st0, bv) {
                        let raw_r = lp_r[v as usize];
                        let mut sc = raw_r;
                        if let Some(mp) = lpm_r {
                            sc += pmi_lambda * (raw_r - mp[v as usize]);
                        }
                        if !ct_bi.is_empty() {
                            let mut bonus_r = 0.0f32;
                            for &(c0, _, _, w) in ct_bi {
                                if c0 == bv && w > bonus_r {
                                    bonus_r = w;
                                }
                            }
                            sc += bonus_r;
                        }
                        scored_r.push((sc, bv, st1, raw_r));
                    }
                }
                scored_r.sort_by(|a, b_item| {
                    b_item
                        .0
                        .partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                for ki in 0..KR {
                    let pick = scored_r[ki.min(scored_r.len() - 1)];
                    r_cands[bi * KR + ki] = (pick.1, pick.2, pick.0, pick.3);
                    let row_out = (bi * KR + ki) * d;
                    for dd in 0..d {
                        let h0 = hr_last[bi * d + dd];
                        let cr = c_r_host[(pick.1 as usize) * d + dd];
                        let g0 = ggb_host[dd];
                        hg_beam[row_out + dd] = h0 + cr * (1.0 + g0 * h0.tanh());
                        if pmi_lambda > 0.0 {
                            let hm0 = hrm_last[bi * d + dd];
                            hgm_beam[row_out + dd] = hm0 + cr * (1.0 + g0 * hm0.tanh());
                        }
                    }
                }
            }

            // 2. Step G pointer-generator log-probabilities `[b * KR, 256]` -> Top-KG legal `g` candidates per `r` (`KR * KG = 18`)
            let lp_g_all = ptr_gen_lp(
                &Buf::from_slice(&hg_beam),
                &self.w_g.w,
                &self.copy_speller.w_gate_g.w,
                KR,
                1,
                false,
            );
            let lpm_g_all = if pmi_lambda > 0.0 {
                Some(ptr_gen_lp(
                    &Buf::from_slice(&hgm_beam),
                    &self.w_g.w,
                    &self.copy_speller.w_gate_g.w,
                    KR,
                    1,
                    true,
                ))
            } else {
                None
            };

            let mut rg_cands = vec![(b' ', b' ', 0u8, 0.0f32, 0.0f32); b * KB_BEAM];
            let mut hb_beam = vec![0.0f32; b * KB_BEAM * d];
            let mut hbm_beam = vec![0.0f32; b * KB_BEAM * d];

            for bi in 0..b {
                let ct_bi = &cont_triples[bi];
                for ki in 0..KR {
                    let r_row = bi * KR + ki;
                    let (rb, st1, sc_r, raw_r) = r_cands[r_row];
                    let lp_g = &lp_g_all[r_row * 256..(r_row + 1) * 256];
                    let lpm_g = lpm_g_all
                        .as_ref()
                        .map(|m| &m[r_row * 256..(r_row + 1) * 256]);
                    let mut scored_g: Vec<(f32, u8, u8, f32)> = Vec::with_capacity(256);
                    for v in 0..256u16 {
                        let bv = v as u8;
                        if let Some(st2) = utf8_next_state(st1, bv) {
                            let raw_g = lp_g[v as usize];
                            let mut sc = raw_g;
                            if let Some(mp) = lpm_g {
                                sc += pmi_lambda * (raw_g - mp[v as usize]);
                            }
                            if !ct_bi.is_empty() {
                                let mut bonus_g = 0.0f32;
                                for &(c0, c1, _, w) in ct_bi {
                                    if c0 == rb && c1 == bv && w > bonus_g {
                                        bonus_g = w;
                                    }
                                }
                                sc += bonus_g;
                            }
                            scored_g.push((sc_r + sc, bv, st2, raw_r + raw_g));
                        }
                    }
                    scored_g.sort_by(|a, b_item| {
                        b_item
                            .0
                            .partial_cmp(&a.0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    for gi in 0..KG {
                        let pick_g = scored_g[gi.min(scored_g.len() - 1)];
                        let beam_idx = bi * KB_BEAM + ki * KG + gi;
                        rg_cands[beam_idx] = (rb, pick_g.1, pick_g.2, pick_g.0, pick_g.3);
                        let hg_off = r_row * d;
                        let hb_off = beam_idx * d;
                        for dd in 0..d {
                            let hg0 = hg_beam[hg_off + dd];
                            let cg = c_g_host[(pick_g.1 as usize) * d + dd];
                            let g1 = ggb_host[d + dd];
                            hb_beam[hb_off + dd] = hg0 + cg * (1.0 + g1 * hg0.tanh());
                            if pmi_lambda > 0.0 {
                                let hgm0 = hgm_beam[hg_off + dd];
                                hbm_beam[hb_off + dd] = hgm0 + cg * (1.0 + g1 * hgm0.tanh());
                            }
                        }
                    }
                }
            }

            // 3. Step B pointer-generator log-probabilities `[b * 18, 256]` -> Exact Joint 3-Byte Winner `(r*, g*, b*)`!
            let lp_b_all = ptr_gen_lp(
                &Buf::from_slice(&hb_beam),
                &self.w_b.w,
                &self.copy_speller.w_gate_b.w,
                KB_BEAM,
                2,
                false,
            );
            let lpm_b_all = if pmi_lambda > 0.0 {
                Some(ptr_gen_lp(
                    &Buf::from_slice(&hbm_beam),
                    &self.w_b.w,
                    &self.copy_speller.w_gate_b.w,
                    KB_BEAM,
                    2,
                    true,
                ))
            } else {
                None
            };

            let mut all_done = true;
            for bi in 0..b {
                if done_flags[bi] {
                    pix_seq.push([b' ', b' ', b' ']);
                    continue;
                }
                let mut best_px = [b' ', b' ', b' '];
                let mut best_st3 = 0u8;
                let mut best_tot = f32::NEG_INFINITY;
                let mut best_raw_lp = -15.0f32;
                let hist_b = &emitted[bi];
                let ct_bi = &cont_triples[bi];

                for bmi in 0..KB_BEAM {
                    let row_b = bi * KB_BEAM + bmi;
                    let (rb, gb, st2, sc_rg, raw_rg) = rg_cands[row_b];
                    if bmi > 0 && rg_cands[row_b - 1].0 == rb && rg_cands[row_b - 1].1 == gb {
                        continue;
                    }
                    let lp_b = &lp_b_all[row_b * 256..(row_b + 1) * 256];
                    let lpm_b = lpm_b_all
                        .as_ref()
                        .map(|m| &m[row_b * 256..(row_b + 1) * 256]);
                    for v in 0..256u16 {
                        let bb = v as u8;
                        if let Some(st3) = utf8_next_state(st2, bb) {
                            let raw_b = lp_b[v as usize];
                            let mut sc_b = raw_b;
                            if let Some(mp) = lpm_b {
                                sc_b += pmi_lambda * (raw_b - mp[v as usize]);
                            }
                            if !ct_bi.is_empty() {
                                let mut bonus_b = 0.0f32;
                                for &(c0, c1, c2, w) in ct_bi {
                                    if c0 == rb && c1 == gb && c2 == bb && w > bonus_b {
                                        bonus_b = w;
                                    }
                                }
                                sc_b += bonus_b;
                            }
                            let mut tot = sc_rg + sc_b;
                            // Anti-loop penalty (`6`-byte & `9`-byte phrase repetition prevention)
                            if span_copy_bonus > 0.0 && hist_b.len() >= 6 {
                                let probe6 = [
                                    hist_b[hist_b.len() - 3],
                                    hist_b[hist_b.len() - 2],
                                    hist_b[hist_b.len() - 1],
                                    rb,
                                    gb,
                                    bb,
                                ];
                                if twoway_contains(&hist_b[..hist_b.len() - 2], &probe6).is_some() {
                                    tot -= 5.5;
                                }
                            } else if hist_b.len() >= 9 {
                                let probe = [
                                    hist_b[hist_b.len() - 6],
                                    hist_b[hist_b.len() - 5],
                                    hist_b[hist_b.len() - 4],
                                    hist_b[hist_b.len() - 3],
                                    hist_b[hist_b.len() - 2],
                                    hist_b[hist_b.len() - 1],
                                    rb,
                                    gb,
                                    bb,
                                ];
                                if twoway_contains(&hist_b[..hist_b.len() - 3], &probe).is_some() {
                                    tot -= 3.2;
                                }
                            }
                            if tot > best_tot {
                                best_tot = tot;
                                best_px = [rb, gb, bb];
                                best_st3 = st3;
                                best_raw_lp = raw_rg + raw_b;
                            }
                        }
                    }
                }

                pix_seq.push(best_px);
                utf8_state[bi] = best_st3;
                emitted[bi].extend_from_slice(&best_px);
                lp_sum[bi] += best_raw_lp;
                lp_cnt[bi] += 1;
                if twoway_contains(&emitted[bi], END_MARKER).is_some() {
                    done_flags[bi] = true;
                } else {
                    all_done = false;
                }
            }
            if all_done {
                break;
            }
        }

        let avg_spk_final = spk_sum / (spk_steps.max(1) as f64);
        emitted
            .into_iter()
            .enumerate()
            .map(|(bi, raw)| {
                let (mut slice, has_end) = match twoway_contains(&raw, END_MARKER) {
                    Some(pos) => (&raw[..pos], true),
                    None => (raw.as_slice(), false),
                };
                // If truncated by `max_pixels` mid-character, strip 1..3 trailing incomplete UTF-8 bytes cleanly
                while !slice.is_empty() && std::str::from_utf8(slice).is_err() {
                    slice = &slice[..slice.len() - 1];
                }
                let valid_utf8 = std::str::from_utf8(slice).is_ok();
                let txt = String::from_utf8_lossy(slice).trim().to_string();
                let mean_lp = lp_sum[bi] / (lp_cnt[bi].max(1) as f32);
                (txt, has_end, valid_utf8, avg_spk_final, mean_lp)
            })
            .collect()
    }

    pub fn generate_batch_multiturn(
        &self,
        dialogs: &[(String, Vec<(String, String)>)],
        l_sh_bytes: usize,
        max_pixels: usize,
        pmi_lambda: f32,
        early_exit_tau: f32,
    ) -> Vec<(String, bool, bool, f64)> {
        let seat_batches: Vec<Vec<Vec<u8>>> = dialogs
            .iter()
            .map(|(q, hist)| {
                let mut seats = Vec::with_capacity(1 + hist.len());
                seats.push(format!("<|user|>\n{}\n<|assistant|>", q).into_bytes());
                for (uq, aa) in hist.iter().rev() {
                    seats.push(format!("<|user|>\n{}\n<|assistant|>\n{}", uq, aa).into_bytes());
                }
                seats
            })
            .collect();
        self.generate_batch_raw_seats(
            &seat_batches,
            l_sh_bytes,
            max_pixels,
            pmi_lambda,
            early_exit_tau,
        )
    }
}

#[allow(dead_code)]
pub(crate) fn log_softmax_256(logits: &[f32]) -> [f32; 256] {
    let mut mx = f32::NEG_INFINITY;
    for &v in &logits[..256] {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f32;
    let mut out = [0.0f32; 256];
    for i in 0..256 {
        let e = (logits[i] - mx).exp();
        out[i] = logits[i] - mx;
        sum += e;
    }
    let lse = sum.max(1e-20).ln();
    for v in &mut out {
        *v -= lse;
    }
    out
}

/// Exact RFC-3629 UTF-8 byte-level finite-state automaton across Byte-RGB pixel boundaries.
pub(crate) fn utf8_next_state(state: u8, b: u8) -> Option<u8> {
    match state {
        0 => match b {
            0x09 | 0x0A | 0x20..=0x7E => Some(0),
            0xC2..=0xDF => Some(1),
            0xE0 => Some(4),
            0xE1..=0xEC | 0xEE..=0xEF => Some(2),
            0xED => Some(5),
            0xF0 => Some(6),
            0xF1..=0xF3 => Some(3),
            0xF4 => Some(7),
            _ => None,
        },
        1 => (0x80..=0xBF).contains(&b).then_some(0),
        2 => (0x80..=0xBF).contains(&b).then_some(1),
        3 => (0x80..=0xBF).contains(&b).then_some(2),
        4 => (0xA0..=0xBF).contains(&b).then_some(1),
        5 => (0x80..=0x9F).contains(&b).then_some(1),
        6 => (0x90..=0xBF).contains(&b).then_some(2),
        7 => (0x80..=0x8F).contains(&b).then_some(2),
        _ => None,
    }
}

pub(crate) fn twoway_contains(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

pub(crate) fn left_align_seat_bytes(
    raw: &[u8],
    l_sh_bytes: usize,
    left_pad_spaces: usize,
) -> Vec<usize> {
    let mut buf = vec![b' ' as usize; l_sh_bytes];
    let pad = left_pad_spaces.min(l_sh_bytes / 4);
    let cap = l_sh_bytes.saturating_sub(pad);
    let take_n = raw.len().min(cap);
    for i in 0..take_n {
        buf[pad + i] = raw[i] as usize;
    }
    buf
}

/// Formats a single dialogue turn into a LEFT-ALIGNED `l_sh_bytes` Premise Seat buffer
/// so `Seat 0` and `Seat 1..K-1` share consistent spatial Card Slots `p = 0..7` regardless of suffix length!
pub(crate) fn format_seat_bytes(
    user_q: &str,
    asst_opt: Option<&str>,
    l_sh_bytes: usize,
) -> Vec<usize> {
    if let Some(ans) = asst_opt {
        let s = format!("<|user|>\n{}\n<|assistant|>\n{}", user_q, ans);
        left_align_seat_bytes(s.as_bytes(), l_sh_bytes, 0)
    } else {
        let s = format!("<|user|>\n{}\n<|assistant|>", user_q);
        left_align_seat_bytes(s.as_bytes(), l_sh_bytes, 0)
    }
}

pub(crate) fn format_raw_seat_record(
    raw_seat: &[u8],
    is_current_seat0: bool,
    l_sh_bytes: usize,
    jitter_prob: f32,
    rng: &mut Rng,
) -> Vec<usize> {
    let mut raw = raw_seat.to_vec();
    if is_current_seat0 && jitter_prob > 0.0 && rng.uniform_f32() < jitter_prob {
        const FILLERS: &[&[u8]] = &[
            "について".as_bytes(),
            "わかりやすく".as_bytes(),
            "簡潔に".as_bytes(),
            "簡単に".as_bytes(),
            "教えてください".as_bytes(),
            "説明してください".as_bytes(),
            "解説してください".as_bytes(),
        ];
        let pick = FILLERS[(rng.next_u64() as usize) % FILLERS.len()];
        if let Some(pos) = twoway_contains(&raw, pick) {
            if raw.len() > pick.len() + 26 {
                raw.splice(pos..pos + pick.len(), std::iter::repeat(b' ').take(3));
            }
        }
    }
    // Mod-3 space prefix shift (`0, 3, 6, 9, 12` bytes) preserves Byte-RGB phase lock while teaching Card Slot translation invariance!
    let pad_spaces = if jitter_prob > 0.0 && rng.uniform_f32() < jitter_prob {
        3 * ((rng.next_u64() as usize) % 5)
    } else {
        0
    };
    left_align_seat_bytes(&raw, l_sh_bytes, pad_spaces)
}

#[derive(Clone)]
pub(crate) struct MultiTurnEpisode {
    pub(crate) topic_id: u16,
    pub(crate) style_id: u8,
    pub(crate) seats: Vec<Vec<u8>>, // j=0 is current prompt, j>=1 are prior turns newest-first
    pub(crate) resp_with_end: Vec<u8>,
}

pub(crate) fn load_multiturn_bin(path: &str) -> Vec<MultiTurnEpisode> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("Failed to read `{}`: {}", path, e));
    assert!(
        &raw[0..8] == b"GAL1MMT1",
        "Invalid GAL1MMT1 header in `{}`",
        path
    );
    let n_rec = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let mut pos = 12usize;
    let mut out = Vec::with_capacity(n_rec);
    for _ in 0..n_rec {
        if pos + 4 > raw.len() {
            break;
        }
        let topic_id = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
        let style_id = raw[pos + 2];
        let n_seats = raw[pos + 3] as usize;
        pos += 4;
        let mut seats = Vec::with_capacity(n_seats);
        for _ in 0..n_seats {
            let slen = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as usize;
            pos += 2;
            seats.push(raw[pos..pos + slen].to_vec());
            pos += slen;
        }
        let rlen = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as usize;
        pos += 2;
        let resp_with_end = raw[pos..pos + rlen].to_vec();
        pos += rlen;
        out.push(MultiTurnEpisode {
            topic_id,
            style_id,
            seats,
            resp_with_end,
        });
    }
    out
}
