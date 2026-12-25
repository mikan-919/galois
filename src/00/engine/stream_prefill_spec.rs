#[allow(unused_imports)]
use super::*;

impl FlagshipStreamState {
    /// Parallel Batched `B_PREFILL = 2048` GPU-Resident Prompt Prefill:
    /// Evaluates up to 2,048 prompt bytes per sweep in parallel through `tok_emb + engram4 + enc_block + w_aux_route`,
    /// batches ALL triggered Trunk chunk fires (`m_fire`) in ONE parallel multi-step pass across all Trunk layers,
    /// batches ALL `blk` bytes through `dec_blocks` in ONE parallel pass, and computes `lm_head` ONLY on the final byte!
    pub fn prefill(&mut self, model: &FlagshipModel, toks: &[usize]) -> Vec<f32> {
        if toks.is_empty() {
            return vec![0.0f32; VOCAB_PAD];
        }
        let dl = model.cfg.d_local;
        let ds1 = model.cfg.d_stage1();
        let dt = model.cfg.d_trunk;
        let ks = model.cfg.dechunk_slots;
        let eg_hd = model.cfg.engram_hd;
        let eg_in = 4 * eg_hd;
        let mask_eg = (model.cfg.engram_slots - 1) as u64;

        let n = toks.len();
        let mut base = 0usize;
        let mut last_lg = Vec::new();

        while base < n {
            let blk = (n - base).min(B_PREFILL);
            let t_blk0 = self.byte_steps;
            let slice = &toks[base..base + blk];

            // 1. Parallel `[blk]` embedding + head-major `[4, blk]` engram4 + `enc_block` + `aux_route`
            let x0_blk = backend::embed_lookup(&model.tok_emb, slice, dl);
            let mut idx4 = vec![0i32; 4 * blk];
            for r in 0..blk {
                let tk = slice[r];
                let [h0, h1, h2, h3] = hash_byte_engram_step(
                    tk,
                    self.byte_hist[0],
                    self.byte_hist[1],
                    self.byte_hist[2],
                    self.byte_hist[3],
                    self.byte_hist[4],
                    mask_eg,
                );
                self.byte_hist[4] = self.byte_hist[3];
                self.byte_hist[3] = self.byte_hist[2];
                self.byte_hist[2] = self.byte_hist[1];
                self.byte_hist[1] = self.byte_hist[0];
                self.byte_hist[0] = Some(tk);
                idx4[r] = h0;
                idx4[blk + r] = h1;
                idx4[2 * blk + r] = h2;
                idx4[3 * blk + r] = h3;
            }
            let eraw_blk = backend::engram4_gather(&model.engram_tables, &idx4, blk, eg_hd);
            let xenc_blk =
                self.enc_state
                    .step_rows(&model.enc_block, &eraw_blk, &x0_blk, t_blk0, blk);
            let h_aux_blk = backend::rmsnorm(&xenc_blk, &model.aux_norm, blk, dl, 1e-6);
            let aux_p4_blk =
                backend::linear(&h_aux_blk, &self.w_aux_route, blk, dl, AUX_ROUTE_PAD).to_vec();

            // 2. Exact causal Router-1 scan on CPU across `blk` rows
            let had_prior_s1 = self.s1_calls > 0;
            let mut fire_rows: Vec<i32> = Vec::with_capacity(blk / 2 + 2);
            let mut fire_peff: Vec<f32> = Vec::with_capacity(blk / 2 + 2);
            let mut fire_ev_bits: Vec<f32> = Vec::with_capacity(blk / 2 + 2);
            let mut fire_byte_pos: Vec<usize> = Vec::with_capacity(blk / 2 + 2);
            let mut fire_sh0: Vec<i32> = Vec::with_capacity(blk / 2 + 2);
            let mut fire_sh1: Vec<i32> = Vec::with_capacity(blk / 2 + 2);
            let mut seg_starts: Vec<i32> = Vec::with_capacity(blk / 2 + 2);
            let mut seg_ends: Vec<i32> = Vec::with_capacity(blk / 2 + 2);
            let mut cur_seg_start = 0usize;
            let mut srow = vec![0i32; blk];
            let mut cpos = vec![0i32; blk];
            let mut cur_fire_idx = 0usize;

            for r in 0..blk {
                let t_cur = t_blk0 + r;
                let tk = slice[r];

                let s_nats = if let Some(ref prev_lg) = self.prev_aux_logits {
                    let mut mx = f32::NEG_INFINITY;
                    for &v in prev_lg {
                        if v > mx {
                            mx = v;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for &v in prev_lg {
                        sum_e += (v - mx).exp();
                    }
                    let tgt = tk & 0xFF;
                    (-(prev_lg[tgt] - mx - (sum_e + 1e-12).ln())).clamp(0.0, 8.0)
                } else {
                    0.0
                };

                let row_ap = &aux_p4_blk[r * AUX_ROUTE_PAD..(r + 1) * AUX_ROUTE_PAD];
                let mut next_aux = [0.0f32; 256];
                next_aux.copy_from_slice(&row_ap[..256]);
                self.prev_aux_logits = Some(next_aux);

                self.run_len += 1;
                self.dfa_state = UTF8_DFA_257.step_stream(self.dfa_state, tk);
                let char_ready = self.dfa_state == 0;
                let s_bits_cur = if t_cur == 0 { 0.0 } else { s_nats / LN2_F32 };
                self.raw_chunk_bits += s_bits_cur;
                if t_cur > 0 {
                    self.s_ema4 = 0.75 * self.s_ema4 + 0.25 * s_bits_cur;
                }

                let h1_bits = model.cfg.h1_bits;
                let (want_fire, p_raw) = if !model.cfg.use_toll {
                    let s_b = if t_cur == 0 { h1_bits } else { s_bits_cur };
                    self.accum += s_b;
                    let p = 1.0 / (1.0 + (-(self.accum - h1_bits) / 0.8).exp());
                    let fire = (t_cur == 0)
                        || (char_ready && self.accum >= h1_bits)
                        || (char_ready && self.run_len >= MAX_S1_CHUNK - 3)
                        || (self.run_len >= MAX_S1_CHUNK);
                    (fire, p)
                } else if t_cur == 0 {
                    (true, 1.0)
                } else {
                    let p4 = &row_ap[256..260];
                    let (_, _, u_t) = model.mlp1.eval(
                        p4,
                        s_bits_cur,
                        self.s_ema4,
                        (self.run_len as f32) * 0.0625,
                    );
                    self.accum += u_t * s_bits_cur;
                    let p = 1.0 / (1.0 + (-(self.accum - h1_bits) / 0.6).exp());
                    let fire = (char_ready && self.accum >= h1_bits)
                        || (char_ready && self.run_len >= MAX_S1_CHUNK - 3)
                        || (self.run_len >= MAX_S1_CHUNK);
                    (fire, p)
                };

                if want_fire {
                    if self.record_boundaries {
                        self.recorded_boundaries.push(t_cur);
                        if self.dfa_state != 0 && t_cur > 0 {
                            self.recorded_mid_utf8_splits += 1;
                        }
                    }
                    let m1_idx = self.s1_calls + cur_fire_idx;
                    let p_eff = if m1_idx == 0 {
                        1.0
                    } else {
                        p_raw.clamp(0.05, 0.995)
                    };
                    let ev_b = if m1_idx == 0 {
                        0.0
                    } else {
                        self.raw_chunk_bits
                    };
                    self.pending_span_toks.push(tk);
                    let (sh0, sh1) = hash_span_2head(&self.pending_span_toks, model.cfg.span_slots);
                    fire_rows.push(r as i32);
                    fire_peff.push(p_eff);
                    fire_ev_bits.push(ev_b);
                    fire_byte_pos.push(t_cur);
                    fire_sh0.push(sh0);
                    fire_sh1.push(sh1);
                    seg_starts.push(cur_seg_start as i32);
                    seg_ends.push(r as i32);

                    self.accum = 0.0;
                    self.raw_chunk_bits = 0.0;
                    self.run_len = 0;
                    self.cur_chunk_pos = 0;
                    cur_fire_idx += 1;

                    srow[r] = cur_fire_idx as i32;
                    cpos[r] = 0;
                    if t_cur == 0 {
                        // At byte 0, `pending_pool_sum` seeds `x_enc[0]` for fire 1 and `pending_span_toks` retains `tok[0]`.
                        cur_seg_start = 0;
                    } else {
                        cur_seg_start = r + 1;
                        self.pending_span_toks.clear();
                    }
                } else {
                    self.cur_chunk_pos = (self.cur_chunk_pos + 1).min(MAX_S1_CHUNK - 1);
                    self.pending_span_toks.push(tk);
                    srow[r] = cur_fire_idx as i32;
                    cpos[r] = self.cur_chunk_pos as i32;
                }
            }
            seg_starts.push(cur_seg_start as i32);
            seg_ends.push(blk as i32);

            // 3. Deterministic Sequential-Order GPU Pool Accumulation + Batched Stage-1 & Stage-2 Trunk Pass!
            let m_fire = cur_fire_idx;
            let pool_sums = backend::flagship_prefill_pool_segs(
                &xenc_blk,
                &self.pending_pool_sum,
                &seg_starts,
                &seg_ends,
                m_fire + 1,
                dl,
                had_prior_s1,
            );
            self.pending_pool_sum
                .copy_range_from(0, &pool_sums, m_fire * dl, dl);

            let dechunk_table = if m_fire > 0 {
                let c1_bnd = backend::gather_rows(&xenc_blk, &fire_rows, dl);
                let c1_pool_norm = backend::rmsnorm(&pool_sums, &model.pool_norm, m_fire, dl, 1e-6);
                let c1_byte = backend::vec_scale_add_fwd(
                    &c1_bnd,
                    &c1_pool_norm,
                    &model.pool_scale,
                    m_fire,
                    dl,
                );
                let c1_up = backend::linear(&c1_byte, &model.w_up, m_fire, dl, ds1);

                let s0 = backend::gather_rows(&model.span_tables[0], &fire_sh0, model.cfg.span_hd);
                let s1 = backend::gather_rows(&model.span_tables[1], &fire_sh1, model.cfg.span_hd);
                let s_raw = backend::concat_halves(&s0, &s1, m_fire, model.cfg.span_hd);
                let s_proj = backend::linear(
                    &s_raw,
                    &model.w_span_proj,
                    m_fire,
                    2 * model.cfg.span_hd,
                    ds1,
                );
                let c1_in = backend::ctx_gate_add_fwd(
                    &c1_up,
                    &c1_up,
                    &s_proj,
                    &model.span_gate,
                    m_fire,
                    ds1,
                );

                let m1_start = self.s1_calls;
                let c1_out = if !model.cfg.is_multiscale() {
                    let mut c_cur = c1_in;
                    for (l_idx, tb) in model.trunk_blocks.iter().enumerate() {
                        c_cur = Self::step_trunk_layer_rows(
                            &mut self.trunk_states[l_idx],
                            tb,
                            &c_cur,
                            m1_start,
                            m_fire,
                        );
                    }
                    self.trunk_calls += m_fire;
                    c_cur
                } else {
                    let dm = model.cfg.d_mid;
                    let ks2 = model.cfg.dechunk2_slots.max(1);
                    let mut c1_enc = c1_in;
                    for (l_idx, mb) in model.mid_enc_blocks.iter().enumerate() {
                        c1_enc = Self::step_trunk_layer_rows(
                            &mut self.mid_enc_states[l_idx],
                            mb,
                            &c1_enc,
                            m1_start,
                            m_fire,
                        );
                    }

                    let p8_blk = if model.cfg.use_toll {
                        let hr2 = backend::rmsnorm(
                            &c1_enc,
                            model.route2_norm.as_ref().unwrap(),
                            m_fire,
                            dm,
                            1e-6,
                        );
                        Some(
                            backend::linear(&hr2, model.w_route2.as_ref().unwrap(), m_fire, dm, 8)
                                .to_vec(),
                        )
                    } else {
                        None
                    };

                    let had_prior_s2 = self.trunk_calls > 0;
                    let mut fire2_rows: Vec<i32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut fire2_peff: Vec<f32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut fire2_sh0: Vec<i32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut fire2_sh1: Vec<i32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut seg2_starts: Vec<i32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut seg2_ends: Vec<i32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut cur_seg2_start = 0usize;
                    let mut s2row = vec![0i32; m_fire];
                    let mut c2pos = vec![0i32; m_fire];
                    let mut cur_fire2_idx = 0usize;

                    for fi in 0..m_fire {
                        let m1_cur = m1_start + fi;
                        let p8_opt = p8_blk.as_ref().map(|p| &p[fi * 8..fi * 8 + 8]);
                        let (want_fire2, p2_raw, _, _) = model.eval_router2_step(
                            m1_cur,
                            fire_ev_bits[fi],
                            p8_opt,
                            &mut self.prev_z4_s2,
                            &mut self.accum2,
                            &mut self.run_len2,
                            &mut self.s2_ema4,
                        );
                        if want_fire2 {
                            if self.record_boundaries {
                                self.recorded_s2_boundaries.push(fire_byte_pos[fi]);
                            }
                            let m2_idx = self.trunk_calls + cur_fire2_idx;
                            let p2_eff = if m2_idx == 0 {
                                1.0
                            } else {
                                p2_raw.clamp(0.05, 0.995)
                            };
                            self.pending_span2_pairs.push((fire_sh0[fi], fire_sh1[fi]));
                            let (sh2_0, sh2_1) = hash_super_span_2head(
                                &self.pending_span2_pairs,
                                model.cfg.span_slots,
                            );
                            fire2_rows.push(fi as i32);
                            fire2_peff.push(p2_eff);
                            fire2_sh0.push(sh2_0);
                            fire2_sh1.push(sh2_1);
                            seg2_starts.push(cur_seg2_start as i32);
                            seg2_ends.push(fi as i32);

                            self.accum2 = 0.0;
                            self.run_len2 = 0;
                            self.cur_chunk2_pos = 0;
                            cur_fire2_idx += 1;
                            s2row[fi] = cur_fire2_idx as i32;
                            c2pos[fi] = 0;
                            if m1_cur == 0 {
                                cur_seg2_start = 0;
                            } else {
                                cur_seg2_start = fi + 1;
                                self.pending_span2_pairs.clear();
                            }
                        } else {
                            self.cur_chunk2_pos = (self.cur_chunk2_pos + 1).min(MAX_S2_CHUNK - 1);
                            self.pending_span2_pairs.push((fire_sh0[fi], fire_sh1[fi]));
                            s2row[fi] = cur_fire2_idx as i32;
                            c2pos[fi] = self.cur_chunk2_pos as i32;
                        }
                    }
                    seg2_starts.push(cur_seg2_start as i32);
                    seg2_ends.push(m_fire as i32);

                    let m2_fire = cur_fire2_idx;
                    let pool2_sums = backend::flagship_prefill_pool_segs(
                        &c1_enc,
                        &self.pending_pool2_sum,
                        &seg2_starts,
                        &seg2_ends,
                        m2_fire + 1,
                        dm,
                        had_prior_s2,
                    );
                    self.pending_pool2_sum
                        .copy_range_from(0, &pool2_sums, m2_fire * dm, dm);

                    let dechunk2_table = if m2_fire > 0 {
                        let c2_bnd = backend::gather_rows(&c1_enc, &fire2_rows, dm);
                        let c2_pool_norm = backend::rmsnorm(
                            &pool2_sums,
                            model.pool2_norm.as_ref().unwrap(),
                            m2_fire,
                            dm,
                            1e-6,
                        );
                        let c2_mid = backend::vec_scale_add_fwd(
                            &c2_bnd,
                            &c2_pool_norm,
                            model.pool2_scale.as_ref().unwrap(),
                            m2_fire,
                            dm,
                        );
                        let c2_up = backend::linear(
                            &c2_mid,
                            model.w_up2.as_ref().unwrap(),
                            m2_fire,
                            dm,
                            dt,
                        );

                        let sp2_0 = backend::gather_rows(
                            &model.span2_tables[0],
                            &fire2_sh0,
                            model.cfg.span_hd,
                        );
                        let sp2_1 = backend::gather_rows(
                            &model.span2_tables[1],
                            &fire2_sh1,
                            model.cfg.span_hd,
                        );
                        let sp2_raw =
                            backend::concat_halves(&sp2_0, &sp2_1, m2_fire, model.cfg.span_hd);
                        let sp2_proj = backend::linear(
                            &sp2_raw,
                            model.w_span2_proj.as_ref().unwrap(),
                            m2_fire,
                            2 * model.cfg.span_hd,
                            dt,
                        );
                        let mut c2_cur = backend::ctx_gate_add_fwd(
                            &c2_up,
                            &c2_up,
                            &sp2_proj,
                            model.span2_gate.as_ref().unwrap(),
                            m2_fire,
                            dt,
                        );

                        let m2_start = self.trunk_calls;
                        for (l_idx, tb) in model.trunk_blocks.iter().enumerate() {
                            c2_cur = Self::step_trunk_layer_rows(
                                &mut self.trunk_states[l_idx],
                                tb,
                                &c2_cur,
                                m2_start,
                                m2_fire,
                            );
                        }

                        let p2_eff_buf = Buf::from_slice(&fire2_peff);
                        let c2_bar_all = backend::flagship_c1_ema_scan(
                            &c2_cur,
                            &p2_eff_buf,
                            &mut self.c2_bar_state,
                            m2_fire,
                            dt,
                        );
                        let new_dechunks2 = backend::linear(
                            &c2_bar_all,
                            model.w_down2.as_ref().unwrap(),
                            m2_fire,
                            dt,
                            ks2 * dm,
                        );

                        let mut dtab2 = Buf::uninit((1 + m2_fire) * ks2 * dm);
                        dtab2.copy_range_from(0, &self.cur_dechunk2_slots, 0, ks2 * dm);
                        dtab2.copy_range_from(ks2 * dm, &new_dechunks2, 0, m2_fire * ks2 * dm);
                        self.cur_dechunk2_slots.copy_range_from(
                            0,
                            &new_dechunks2,
                            (m2_fire - 1) * ks2 * dm,
                            ks2 * dm,
                        );
                        self.trunk_calls += m2_fire;
                        dtab2
                    } else {
                        let mut dtab2 = Buf::uninit(ks2 * dm);
                        dtab2.copy_range_from(0, &self.cur_dechunk2_slots, 0, ks2 * dm);
                        dtab2
                    };

                    let mut c1_dec = backend::flagship_dechunk_pos_batched(
                        &c1_enc,
                        &dechunk2_table,
                        model.coarse_scale2.as_ref().unwrap(),
                        model.chunk2_pos_emb.as_ref().unwrap(),
                        &s2row,
                        &c2pos,
                        m_fire,
                        dm,
                        ks2,
                    );
                    for (l_idx, mb) in model.mid_dec_blocks.iter().enumerate() {
                        c1_dec = Self::step_trunk_layer_rows(
                            &mut self.mid_dec_states[l_idx],
                            mb,
                            &c1_dec,
                            m1_start,
                            m_fire,
                        );
                    }
                    c1_dec
                };

                let p_eff_buf = Buf::from_slice(&fire_peff);
                let c1_bar_all = backend::flagship_c1_ema_scan(
                    &c1_out,
                    &p_eff_buf,
                    &mut self.c1_bar_state,
                    m_fire,
                    ds1,
                );
                let new_dechunks =
                    backend::linear(&c1_bar_all, &model.w_down, m_fire, ds1, ks * dl);

                let mut dtab = Buf::uninit((1 + m_fire) * ks * dl);
                dtab.copy_range_from(0, &self.cur_dechunk_slots, 0, ks * dl);
                dtab.copy_range_from(ks * dl, &new_dechunks, 0, m_fire * ks * dl);
                self.cur_dechunk_slots.copy_range_from(
                    0,
                    &new_dechunks,
                    (m_fire - 1) * ks * dl,
                    ks * dl,
                );
                self.s1_calls += m_fire;
                dtab
            } else {
                let mut dtab = Buf::uninit(ks * dl);
                dtab.copy_range_from(0, &self.cur_dechunk_slots, 0, ks * dl);
                dtab
            };

            // 4. Parallel `[blk]` Decoder Sweep + Final-Byte `lm_head` Only at End of Prompt!
            let mut x_dec = backend::flagship_dechunk_pos_batched(
                &xenc_blk,
                &dechunk_table,
                &model.coarse_scale,
                &model.chunk_pos_emb,
                &srow,
                &cpos,
                blk,
                dl,
                ks,
            );
            for (d_idx, db) in model.dec_blocks.iter().enumerate() {
                x_dec = self.dec_states[d_idx].step_rows(db, &eraw_blk, &x_dec, t_blk0, blk);
            }

            if base + blk == n {
                let mut last_x = Buf::uninit(dl);
                last_x.copy_range_from(0, &x_dec, (blk - 1) * dl, dl);
                let mut last_e = Buf::uninit(eg_in);
                last_e.copy_range_from(0, &eraw_blk, (blk - 1) * eg_in, eg_in);
                let out_e_proj = backend::linear(&last_e, &model.out_engram_proj, 1, eg_in, dl);
                let x_final = backend::ctx_gate_add_fwd(
                    &last_x,
                    &last_x,
                    &out_e_proj,
                    &model.out_engram_gate,
                    1,
                    dl,
                );
                let h_f = backend::rmsnorm(&x_final, &model.norm_f, 1, dl, 1e-6);
                last_lg = backend::linear(&h_f, &model.lm_head, 1, dl, VOCAB_PAD).to_vec();
            }

            self.byte_steps += blk;
            base += blk;
        }
        last_lg
    }

    /// Exact Intra-Chunk Multi-Byte Speculative Generation (`spec_k = 1..=8`).
    /// Uses `w_aux` + `UTF8_DFA_257` to draft non-boundary intra-chunk bytes and verifies them in a single
    /// batched `dec_blocks + lm_head` GPU pass with O(1) zero-copy ring rollback — producing 100.00%
    /// byte-for-byte identical output to `spec_k = 1` for ANY `temp`, `top_p`, `rep_pen`, and `seed`!
    #[allow(clippy::too_many_arguments)]
    pub fn generate_speculative<F: FnMut(&str)>(
        &mut self,
        model: &FlagshipModel,
        init_logits: &[f32],
        max_bytes: usize,
        spec_k: usize,
        temp: f32,
        top_p: f32,
        rep_pen: f32,
        allow_eos: bool,
        stop_user_tag: bool,
        consume_newline_on_eos: bool,
        rng: &mut Rng,
        mut on_utf8_str: F,
    ) -> (Vec<u8>, SpecDecodeStats) {
        let mut stats = SpecDecodeStats::default();
        if max_bytes == 0 {
            return (Vec::new(), stats);
        }

        let dl = model.cfg.d_local;
        let eg_in = 4 * model.cfg.engram_hd;
        let k_cap = spec_k.clamp(1, 8);

        let mut out_bytes: Vec<u8> = Vec::with_capacity(max_bytes);
        let mut char_buf: Vec<u8> = Vec::with_capacity(4);

        let nx0 = sample_utf8_token(
            init_logits,
            self.dfa_state,
            temp,
            top_p,
            rep_pen,
            &out_bytes,
            allow_eos,
            rng,
        );
        if nx0 == EOS_TOKEN {
            if consume_newline_on_eos {
                let _ = self.step_byte(model, b'\n' as usize);
            }
            return (out_bytes, stats);
        }
        out_bytes.push(nx0 as u8);
        char_buf.push(nx0 as u8);
        if UTF8_DFA_257.step_stream(self.dfa_state, nx0) == 0 {
            if let Ok(s) = std::str::from_utf8(&char_buf) {
                on_utf8_str(s);
            }
            char_buf.clear();
        }

        let mut cur_tok_opt = Some(nx0);
        let mut xenc_batch = Buf::uninit(k_cap * dl);
        let mut eraw_batch = Buf::uninit(k_cap * eg_in);
        let mut pool_backups: Vec<Buf> = (0..k_cap).map(|_| Buf::uninit(dl)).collect();
        let mut snaps: Vec<OuterDraftSnap> = Vec::with_capacity(k_cap);
        let mut draft_toks = [0usize; 8];
        let mut cpos_batch = [0i32; 16];
        let mut sim_recent: Vec<u8> = Vec::with_capacity(max_bytes + 8);
        let mut last_lg = vec![0.0f32; VOCAB_PAD];

        while let Some(cur_tok) = cur_tok_opt.take() {
            let hit_stop =
                (stop_user_tag && out_bytes.ends_with(b"<|user|>")) || out_bytes.len() >= max_bytes;
            if hit_stop || k_cap == 1 {
                let (lg, _) = self.step_byte(model, cur_tok);
                stats.dec_batches += 1;
                last_lg = lg;
                if hit_stop {
                    break;
                }
                let nx = sample_utf8_token(
                    &last_lg,
                    self.dfa_state,
                    temp,
                    top_p,
                    rep_pen,
                    &out_bytes,
                    allow_eos,
                    rng,
                );
                if nx == EOS_TOKEN {
                    if consume_newline_on_eos {
                        let _ = self.step_byte(model, b'\n' as usize);
                    }
                    break;
                }
                out_bytes.push(nx as u8);
                char_buf.push(nx as u8);
                if UTF8_DFA_257.step_stream(self.dfa_state, nx) == 0 {
                    if let Ok(s) = std::str::from_utf8(&char_buf) {
                        on_utf8_str(s);
                    }
                    char_buf.clear();
                }
                cur_tok_opt = Some(nx);
                continue;
            }

            let t0 = self.byte_steps;
            let (eraw0, xenc0, fire0, p0) = self.step_enc_and_router(model, cur_tok, t0);
            if fire0 {
                self.execute_trunk_fire(model, &xenc0, cur_tok, t0, p0);
                cpos_batch[0] = self.cur_chunk_pos as i32;
                last_lg = self.run_dec_batch(model, &xenc0, &eraw0, &cpos_batch[..1], t0, 1, 2);
                self.byte_steps += 1;
                stats.dec_batches += 1;

                let nx = sample_utf8_token(
                    &last_lg,
                    self.dfa_state,
                    temp,
                    top_p,
                    rep_pen,
                    &out_bytes,
                    allow_eos,
                    rng,
                );
                if nx == EOS_TOKEN {
                    if consume_newline_on_eos {
                        let _ = self.step_byte(model, b'\n' as usize);
                    }
                    break;
                }
                out_bytes.push(nx as u8);
                char_buf.push(nx as u8);
                if UTF8_DFA_257.step_stream(self.dfa_state, nx) == 0 {
                    if let Ok(s) = std::str::from_utf8(&char_buf) {
                        on_utf8_str(s);
                    }
                    char_buf.clear();
                }
                cur_tok_opt = Some(nx);
                continue;
            }

            // Commit row 0 (`cur_tok`) to intra-chunk pool and draft up to `k_cap - 1` intra-chunk bytes via `prev_aux_logits`!
            self.execute_non_fire_pool(&xenc0, cur_tok, dl);
            xenc_batch.copy_range_from(0, &xenc0, 0, dl);
            eraw_batch.copy_range_from(0, &eraw0, 0, eg_in);
            cpos_batch[0] = self.cur_chunk_pos as i32;
            draft_toks[0] = cur_tok;

            snaps.clear();
            snaps.push(self.snap_outer_scalars());
            pool_backups[0].copy_range_from(0, &self.pending_pool_sum, 0, dl);

            sim_recent.clear();
            sim_recent.extend_from_slice(&out_bytes);

            let max_rows = k_cap.min(max_bytes - out_bytes.len() + 1);
            let mut k_eff = 1usize;
            while k_eff < max_rows {
                let Some(aux_lg) = self.prev_aux_logits else {
                    break;
                };
                let Some(hat_tok) =
                    draft_greedy_utf8_aux(&aux_lg, self.dfa_state, rep_pen, &sim_recent)
                else {
                    break;
                };
                let pre_draft_snap = self.snap_outer_scalars();

                let tr = t0 + k_eff;
                let (erawr, xencr, firer, _) = self.step_enc_and_router(model, hat_tok, tr);
                if firer {
                    // Halt right BEFORE chunk boundary so Trunk never needs rollback!
                    self.dfa_state = pre_draft_snap.dfa_state;
                    self.byte_hist = pre_draft_snap.byte_hist;
                    self.prev_aux_logits = pre_draft_snap.prev_aux_logits;
                    self.accum = pre_draft_snap.accum;
                    self.raw_chunk_bits = pre_draft_snap.raw_chunk_bits;
                    self.run_len = pre_draft_snap.run_len;
                    self.s_ema4 = pre_draft_snap.s_ema4;
                    break;
                }

                self.execute_non_fire_pool(&xencr, hat_tok, dl);
                xenc_batch.copy_range_from(k_eff * dl, &xencr, 0, dl);
                eraw_batch.copy_range_from(k_eff * eg_in, &erawr, 0, eg_in);
                cpos_batch[k_eff] = self.cur_chunk_pos as i32;
                draft_toks[k_eff] = hat_tok;
                sim_recent.push(hat_tok as u8);
                stats.draft_proposed += 1;

                snaps.push(self.snap_outer_scalars());
                pool_backups[k_eff].copy_range_from(0, &self.pending_pool_sum, 0, dl);
                k_eff += 1;
            }

            // Verify all `k_eff` (`1..=8`) intra-chunk rows in ONE batched `dec_blocks + lm_head` GPU pass!
            let batch_logits = self.run_dec_batch(
                model,
                &xenc_batch,
                &eraw_batch,
                &cpos_batch[..k_eff],
                t0,
                k_eff,
                2,
            );
            stats.dec_batches += 1;

            for r in 0..k_eff {
                let row_lg = &batch_logits[r * VOCAB_PAD..(r + 1) * VOCAB_PAD];
                let dfa_r = snaps[r].dfa_state;
                let true_nx = sample_utf8_token(
                    row_lg, dfa_r, temp, top_p, rep_pen, &out_bytes, allow_eos, rng,
                );

                if true_nx == EOS_TOKEN {
                    self.restore_outer_scalars(&snaps[r], &pool_backups[r], t0 + r + 1);
                    if consume_newline_on_eos {
                        let _ = self.step_byte(model, b'\n' as usize);
                    }
                    cur_tok_opt = None;
                    break;
                }

                out_bytes.push(true_nx as u8);
                char_buf.push(true_nx as u8);
                if UTF8_DFA_257.step_stream(dfa_r, true_nx) == 0 {
                    if let Ok(s) = std::str::from_utf8(&char_buf) {
                        on_utf8_str(s);
                    }
                    char_buf.clear();
                }

                last_lg.copy_from_slice(row_lg);
                let stop_now = (stop_user_tag && out_bytes.ends_with(b"<|user|>"))
                    || out_bytes.len() >= max_bytes;

                if r + 1 < k_eff && true_nx == draft_toks[r + 1] {
                    stats.draft_accepted += 1;
                    if stop_now {
                        // `true_nx` was already stepped at `r + 1` inside this batch!
                        self.restore_outer_scalars(&snaps[r + 1], &pool_backups[r + 1], t0 + r + 2);
                        let last_row = &batch_logits[(r + 1) * VOCAB_PAD..(r + 2) * VOCAB_PAD];
                        last_lg.copy_from_slice(last_row);
                        cur_tok_opt = None;
                        break;
                    }
                    continue;
                } else {
                    self.restore_outer_scalars(&snaps[r], &pool_backups[r], t0 + r + 1);
                    cur_tok_opt = Some(true_nx);
                    break;
                }
            }
        }

        // Flush any trailing incomplete UTF-8 codepoint (up to 3 continuation bytes) so output is 100% valid UTF-8!
        let mut guard = 0;
        while self.dfa_state != 0 && guard < 4 {
            let nx = sample_utf8_token(
                &last_lg,
                self.dfa_state,
                temp,
                top_p,
                1.0,
                &out_bytes,
                false,
                rng,
            );
            if nx < 256 {
                out_bytes.push(nx as u8);
                char_buf.push(nx as u8);
                let (lg, _) = self.step_byte(model, nx);
                last_lg = lg;
            } else {
                break;
            }
            guard += 1;
        }
        if !char_buf.is_empty() {
            on_utf8_str(&String::from_utf8_lossy(&char_buf));
        }

        (out_bytes, stats)
    }
}
