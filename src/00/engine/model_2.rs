#[allow(unused_imports)]
use super::*;

impl FlagshipModel {
    pub fn run_router1(
        &self,
        tokens: &[usize],
        surp1_cpu: &[f32],
        r1_proj4: Option<&[f32]>,
        batch: usize,
        seq_len: usize,
    ) -> Stage1Route {
        let rows = batch * seq_len;
        let mut fired_mask = vec![false; rows];
        struct FireEv {
            t: usize,
            p: f32,
            start_t: usize,
            s_bits: f32,
        }
        let mut batch_events: Vec<Vec<FireEv>> = Vec::with_capacity(batch);
        let mut uncapped_fires = 0usize;
        let h1_bits = self.cfg.h1_bits;

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let mut evs = Vec::with_capacity(seq_len / 2);
            let mut accum = 0.0f32;
            let mut raw_chunk_bits = 0.0f32;
            let mut run_len = 0usize;
            let mut chunk_start = 0usize;
            let mut s_ema4 = 3.0f32;
            let mut dfa_state = 0u8;

            for t in 0..seq_len {
                let row = row_base + t;
                run_len += 1;
                dfa_state = UTF8_DFA_257.step_stream(dfa_state, tokens[row]);
                let char_ready = dfa_state == 0;

                let s_bits_cur = if t == 0 {
                    0.0
                } else {
                    surp1_cpu[row] / LN2_F32
                };
                raw_chunk_bits += s_bits_cur;
                if t > 0 {
                    s_ema4 = 0.75 * s_ema4 + 0.25 * s_bits_cur;
                }

                let (want_fire, p_t) = if !self.cfg.use_toll {
                    let s_b = if t == 0 { h1_bits } else { s_bits_cur };
                    accum += s_b;
                    let p = 1.0 / (1.0 + (-(accum - h1_bits) / 0.8).exp());
                    let fire = (t == 0)
                        || (char_ready && accum >= h1_bits)
                        || (char_ready && run_len >= MAX_S1_CHUNK - 3)
                        || (run_len >= MAX_S1_CHUNK);
                    (fire, p)
                } else if t == 0 {
                    (true, 1.0)
                } else {
                    let p4 = &r1_proj4.unwrap()[row * 4..row * 4 + 4];
                    let (_, _, u_t) =
                        self.mlp1
                            .eval(p4, s_bits_cur, s_ema4, (run_len as f32) * 0.0625);
                    accum += u_t * s_bits_cur;
                    let p = 1.0 / (1.0 + (-(accum - h1_bits) / 0.6).exp());
                    let fire = (char_ready && accum >= h1_bits)
                        || (char_ready && run_len >= MAX_S1_CHUNK - 3)
                        || (run_len >= MAX_S1_CHUNK);
                    (fire, p)
                };

                if want_fire {
                    uncapped_fires += 1;
                    fired_mask[row] = true;
                    evs.push(FireEv {
                        t,
                        p: if evs.is_empty() {
                            1.0
                        } else {
                            p_t.clamp(0.05, 0.995)
                        },
                        start_t: chunk_start,
                        s_bits: if evs.is_empty() { 0.0 } else { raw_chunk_bits },
                    });
                    chunk_start = if t == 0 { 0 } else { (t + 1).min(seq_len - 1) };
                    accum = 0.0;
                    raw_chunk_bits = 0.0;
                    run_len = 0;
                }
            }
            batch_events.push(evs);
        }

        let align = if self.cfg.is_multiscale() {
            self.cfg.mid_chunk_kv.max(16)
        } else {
            self.cfg.chunk_kv.max(16)
        };
        let max_seq_aligned = (((seq_len + align - 1) / align) * align).max(align);
        let max_f = batch_events.iter().map(|e| e.len()).max().unwrap_or(1);
        let m1_step = (((max_f + align - 1) / align) * align).clamp(align, max_seq_aligned);

        let total_m1 = batch * m1_step;
        let mut n_active = Vec::with_capacity(batch);
        let mut sel_idx = vec![0i32; total_m1];
        let mut p_sel = vec![0.0f32; total_m1];
        let mut ev_s_bits = vec![0.0f32; total_m1];
        let mut chunk_of_tok = vec![0i32; rows];
        let mut chunk_pos = vec![0usize; rows];
        let mut pool_dst = vec![total_m1 as i32; rows];
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut span_h0 = vec![0i32; total_m1];
        let mut span_h1 = vec![0i32; total_m1];

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let slot_base = bi * m1_step;
            seq_offs.push(slot_base as i32);
            let evs = &batch_events[bi];
            let n_act = evs.len().min(m1_step);
            n_active.push(n_act);

            for m in 0..n_act {
                let ev = &evs[m];
                let slot = slot_base + m;
                let row = row_base + ev.t;
                sel_idx[slot] = row as i32;
                p_sel[slot] = ev.p;
                ev_s_bits[slot] = ev.s_bits;
                if m > 0 {
                    for r_prev in (row_base + ev.start_t)..row {
                        pool_dst[r_prev] = slot as i32;
                    }
                }
                let (sh0, sh1) =
                    hash_span_2head(&tokens[row_base + ev.start_t..=row], self.cfg.span_slots);
                span_h0[slot] = sh0;
                span_h1[slot] = sh1;

                let next_t = if m + 1 < n_act { evs[m + 1].t } else { seq_len };
                for tt in ev.t..next_t {
                    chunk_of_tok[row_base + tt] = slot as i32;
                    chunk_pos[row_base + tt] = (tt - ev.t).min(MAX_S1_CHUNK - 1);
                }
            }
            let last_tok = (row_base + seq_len - 1) as i32;
            for pad in n_act..m1_step {
                sel_idx[slot_base + pad] = last_tok;
                p_sel[slot_base + pad] = 0.0;
                ev_s_bits[slot_base + pad] = 0.0;
            }
        }
        seq_offs.push(total_m1 as i32);

        Stage1Route {
            m1_step,
            n_active,
            sel_idx,
            p_sel,
            ev_s_bits,
            chunk_of_tok,
            chunk_pos,
            pool_dst,
            seq_offs,
            span_h0,
            span_h1,
            fired_mask,
            uncapped_rate: (uncapped_fires as f32) / (rows.max(1) as f32),
        }
    }

    #[inline]
    pub fn eval_router2_step(
        &self,
        m1_idx: usize,
        ev_bits: f32,
        p8_opt: Option<&[f32]>,
        prev_z4: &mut [f32; 4],
        accum2: &mut f32,
        run_len2: &mut usize,
        s2_ema4: &mut f32,
    ) -> (bool, f32, f32, f32) {
        *run_len2 += 1;
        let h2_bits = self.cfg.h2_bits;
        if !self.cfg.use_toll {
            let s_b = if m1_idx == 0 { h2_bits } else { ev_bits };
            *accum2 += s_b;
            let p = 1.0 / (1.0 + (-(*accum2 - h2_bits) / 0.8).exp());
            let fire = (m1_idx == 0) || (*accum2 >= h2_bits) || (*run_len2 >= MAX_S2_RUN);
            return (fire, p, if m1_idx == 0 { 0.0 } else { ev_bits }, 0.0);
        }
        let p8 = p8_opt.unwrap();
        let n2 = p8[4] * p8[4] + p8[5] * p8[5] + p8[6] * p8[6] + p8[7] * p8[7] + 1e-12;
        let inv = 1.0 / n2.sqrt();
        let z4 = [p8[4] * inv, p8[5] * inv, p8[6] * inv, p8[7] * inv];
        if m1_idx == 0 {
            *prev_z4 = z4;
            return (true, 1.0, 0.0, 0.0);
        }
        let cos_m =
            (z4[0] * prev_z4[0] + z4[1] * prev_z4[1] + z4[2] * prev_z4[2] + z4[3] * prev_z4[3])
                .clamp(-1.0, 1.0);
        *prev_z4 = z4;
        let d_cos = 1.0 - cos_m;
        let ev_rel = (ev_bits / self.cfg.h1_bits.max(1.0)).clamp(0.25, 2.5);
        let s2_bits_cur = 1.25 * d_cos + 1.0 * ev_rel;
        *s2_ema4 = 0.75 * (*s2_ema4) + 0.25 * s2_bits_cur;
        let (_, _, u2) = self.mlp2.as_ref().unwrap().eval(
            &p8[..4],
            s2_bits_cur,
            *s2_ema4,
            (*run_len2 as f32) * 0.125,
        );
        *accum2 += u2 * s2_bits_cur;
        let p = 1.0 / (1.0 + (-(*accum2 - h2_bits) / 0.6).exp());
        let fire = (*accum2 >= h2_bits) || (*run_len2 >= MAX_S2_RUN);
        (fire, p, s2_bits_cur, d_cos)
    }

    pub fn run_router2(
        &self,
        route1: &Stage1Route,
        r2_proj8: Option<&[f32]>,
        batch: usize,
    ) -> Stage2Route {
        let m1_step = route1.m1_step;
        let total_m1 = batch * m1_step;
        let mut fired2_mask = vec![false; total_m1];
        let mut s2_bits_trace = vec![0.0f32; total_m1];
        let mut dcos_trace = vec![0.0f32; total_m1];
        struct FireEv2 {
            m: usize,
            p: f32,
            start_m: usize,
        }
        let mut batch_events2: Vec<Vec<FireEv2>> = Vec::with_capacity(batch);
        let mut uncapped_fires2 = 0usize;
        let mut tot_act1 = 0usize;

        for bi in 0..batch {
            let m1_base = bi * m1_step;
            let n_act1 = route1.n_active[bi].max(1);
            tot_act1 += n_act1;
            let mut evs2 = Vec::with_capacity(n_act1 / 2 + 2);
            let mut prev_z4 = [0.0f32; 4];
            let mut accum2 = 0.0f32;
            let mut run_len2 = 0usize;
            let mut s2_ema4 = 2.0f32;
            let mut chunk2_start = 0usize;

            for m in 0..n_act1 {
                let slot1 = m1_base + m;
                let p8_opt = r2_proj8.map(|p| &p[slot1 * 8..slot1 * 8 + 8]);
                let (want_fire2, p2_t, s2_b, dc) = self.eval_router2_step(
                    m,
                    route1.ev_s_bits[slot1],
                    p8_opt,
                    &mut prev_z4,
                    &mut accum2,
                    &mut run_len2,
                    &mut s2_ema4,
                );
                s2_bits_trace[slot1] = s2_b;
                dcos_trace[slot1] = dc;
                if want_fire2 {
                    uncapped_fires2 += 1;
                    fired2_mask[slot1] = true;
                    evs2.push(FireEv2 {
                        m,
                        p: if evs2.is_empty() {
                            1.0
                        } else {
                            p2_t.clamp(0.05, 0.995)
                        },
                        start_m: chunk2_start,
                    });
                    chunk2_start = if m == 0 {
                        0
                    } else {
                        (m + 1).min(n_act1.saturating_sub(1))
                    };
                    accum2 = 0.0;
                    run_len2 = 0;
                }
            }
            batch_events2.push(evs2);
        }

        let align2 = self.cfg.chunk_kv.max(16);
        let max_m1_aligned = (((m1_step + align2 - 1) / align2) * align2).max(align2);
        let max_f2 = batch_events2.iter().map(|e| e.len()).max().unwrap_or(1);
        let m2_step = (((max_f2 + align2 - 1) / align2) * align2).clamp(align2, max_m1_aligned);

        let total_m2 = batch * m2_step;
        let mut n_active2 = Vec::with_capacity(batch);
        let mut sel2_idx = vec![0i32; total_m2];
        let mut p2_sel = vec![0.0f32; total_m2];
        let mut chunk2_of_c1 = vec![0i32; total_m1];
        let mut chunk2_pos = vec![0usize; total_m1];
        let mut pool2_dst = vec![total_m2 as i32; total_m1];
        let mut seq2_offs = Vec::with_capacity(batch + 1);
        let mut span2_h0 = vec![0i32; total_m2];
        let mut span2_h1 = vec![0i32; total_m2];
        let mut pair_scratch = Vec::with_capacity(MAX_S2_CHUNK + 2);

        for bi in 0..batch {
            let m1_base = bi * m1_step;
            let slot2_base = bi * m2_step;
            seq2_offs.push(slot2_base as i32);
            let n_act1 = route1.n_active[bi].max(1);
            let evs2 = &batch_events2[bi];
            let n_act2 = evs2.len().min(m2_step);
            n_active2.push(n_act2);

            for m2 in 0..n_act2 {
                let ev2 = &evs2[m2];
                let slot2 = slot2_base + m2;
                let row_m1 = m1_base + ev2.m;
                sel2_idx[slot2] = row_m1 as i32;
                p2_sel[slot2] = ev2.p;
                if m2 > 0 {
                    for r_prev in (m1_base + ev2.start_m)..row_m1 {
                        pool2_dst[r_prev] = slot2 as i32;
                    }
                }
                pair_scratch.clear();
                for k in (m1_base + ev2.start_m)..=row_m1 {
                    pair_scratch.push((route1.span_h0[k], route1.span_h1[k]));
                }
                let (sh2_0, sh2_1) = hash_super_span_2head(&pair_scratch, self.cfg.span_slots);
                span2_h0[slot2] = sh2_0;
                span2_h1[slot2] = sh2_1;

                let next_m = if m2 + 1 < n_act2 {
                    evs2[m2 + 1].m
                } else {
                    n_act1
                };
                for mm in ev2.m..next_m {
                    chunk2_of_c1[m1_base + mm] = slot2 as i32;
                    chunk2_pos[m1_base + mm] = (mm - ev2.m).min(MAX_S2_CHUNK - 1);
                }
            }
            let last_s2 = (slot2_base + n_act2.saturating_sub(1)) as i32;
            for mm in n_act1..m1_step {
                chunk2_of_c1[m1_base + mm] = last_s2;
                chunk2_pos[m1_base + mm] = 0;
            }
            let last_m1 = (m1_base + n_act1.saturating_sub(1)) as i32;
            for pad2 in n_act2..m2_step {
                sel2_idx[slot2_base + pad2] = last_m1;
                p2_sel[slot2_base + pad2] = 0.0;
            }
        }
        seq2_offs.push(total_m2 as i32);

        Stage2Route {
            m2_step,
            n_active2,
            sel2_idx,
            p2_sel,
            chunk2_of_c1,
            chunk2_pos,
            pool2_dst,
            seq2_offs,
            span2_h0,
            span2_h1,
            fired2_mask,
            s2_bits_trace,
            dcos_trace,
            uncapped_rate2: (uncapped_fires2 as f32) / (tot_act1.max(1) as f32),
        }
    }

    #[inline]
    pub(crate) fn subslot_indices(&self, route1: &Stage1Route) -> Vec<i32> {
        let ks = self.cfg.dechunk_slots;
        if ks <= 1 {
            return route1.chunk_of_tok.clone();
        }
        let ks_i = ks as i32;
        route1
            .chunk_of_tok
            .iter()
            .zip(route1.chunk_pos.iter())
            .map(|(&c, &p)| c * ks_i + (p.min(ks - 1) as i32))
            .collect()
    }

    #[inline]
    pub(crate) fn subslot2_indices(&self, route2: &Stage2Route) -> Vec<i32> {
        let ks2 = self.cfg.dechunk2_slots.max(1);
        if ks2 <= 1 {
            return route2.chunk2_of_c1.clone();
        }
        let ks_i = ks2 as i32;
        route2
            .chunk2_of_c1
            .iter()
            .zip(route2.chunk2_pos.iter())
            .map(|(&c, &p)| c * ks_i + (p.min(ks2 - 1) as i32))
            .collect()
    }

    /// Parallel forward evaluation returning pre-head normalized byte features `[batch * seq_len, d_local]` and `Stage1Route`.
    #[allow(dead_code)]
    pub fn forward_hidden(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> (Buf, Stage1Route) {
        let rows = batch * seq_len;
        let dl = self.cfg.d_local;
        let ds1 = self.cfg.d_stage1();
        let dt = self.cfg.d_trunk;
        let eg_in = 4 * self.cfg.engram_hd;

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, batch, seq_len, self.cfg.engram_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, rows, self.cfg.engram_hd);
        let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, batch, seq_len, false);

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, rows, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, rows, dl, 256);
        let surp1_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, batch, seq_len);
        let r1_proj4 = if self.cfg.use_toll {
            Some(backend::linear(&h_aux, &self.w_route1, rows, dl, 4).to_vec())
        } else {
            None
        };

        let route1 = self.run_router1(tokens, &surp1_cpu, r1_proj4.as_deref(), batch, seq_len);
        let m1_step = route1.m1_step;
        let total_m1 = batch * m1_step;

        let c1_bnd = backend::gather_rows(&x_enc, &route1.sel_idx, dl);
        let mut c1_pool_sum = Buf::zeros((total_m1 + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route1.pool_dst, &mut c1_pool_sum, dl);
        let c1_pool_norm = backend::rmsnorm(&c1_pool_sum, &self.pool_norm, total_m1, dl, 1e-6);
        let c1_byte =
            backend::vec_scale_add_fwd(&c1_bnd, &c1_pool_norm, &self.pool_scale, total_m1, dl);
        let c1_up = backend::linear(&c1_byte, &self.w_up, total_m1, dl, ds1);

        let s0 = backend::gather_rows(&self.span_tables[0], &route1.span_h0, self.cfg.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route1.span_h1, self.cfg.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_m1, self.cfg.span_hd);
        let s_proj = backend::linear(
            &s_raw,
            &self.w_span_proj,
            total_m1,
            2 * self.cfg.span_hd,
            ds1,
        );
        let c1_in =
            backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &self.span_gate, total_m1, ds1);

        let c1_out = if !self.cfg.is_multiscale() {
            let mut c_cur = c1_in;
            for tb in &self.trunk_blocks {
                let (nx, _) = tb.forward(&c_cur, batch, m1_step, false, None);
                c_cur = nx;
            }
            c_cur
        } else {
            let dm = self.cfg.d_mid;
            let ks2 = self.cfg.dechunk2_slots.max(1);
            let mut c1_enc = c1_in;
            for mb in &self.mid_enc_blocks {
                let (nx, _) = mb.forward(&c1_enc, batch, m1_step, false, None);
                c1_enc = nx;
            }
            let r2_proj8 = if self.cfg.use_toll {
                let h_r2 = backend::rmsnorm(
                    &c1_enc,
                    self.route2_norm.as_ref().unwrap(),
                    total_m1,
                    dm,
                    1e-6,
                );
                Some(
                    backend::linear(&h_r2, self.w_route2.as_ref().unwrap(), total_m1, dm, 8)
                        .to_vec(),
                )
            } else {
                None
            };
            let route2 = self.run_router2(&route1, r2_proj8.as_deref(), batch);
            let m2_step = route2.m2_step;
            let total_m2 = batch * m2_step;

            let c2_bnd = backend::gather_rows(&c1_enc, &route2.sel2_idx, dm);
            let mut c2_pool_sum = Buf::zeros((total_m2 + 1) * dm);
            backend::scatter_add_rows(&c1_enc, &route2.pool2_dst, &mut c2_pool_sum, dm);
            let c2_pool_norm = backend::rmsnorm(
                &c2_pool_sum,
                self.pool2_norm.as_ref().unwrap(),
                total_m2,
                dm,
                1e-6,
            );
            let c2_mid = backend::vec_scale_add_fwd(
                &c2_bnd,
                &c2_pool_norm,
                self.pool2_scale.as_ref().unwrap(),
                total_m2,
                dm,
            );
            let c2_up = backend::linear(&c2_mid, self.w_up2.as_ref().unwrap(), total_m2, dm, dt);

            let sp2_0 =
                backend::gather_rows(&self.span2_tables[0], &route2.span2_h0, self.cfg.span_hd);
            let sp2_1 =
                backend::gather_rows(&self.span2_tables[1], &route2.span2_h1, self.cfg.span_hd);
            let sp2_raw = backend::concat_halves(&sp2_0, &sp2_1, total_m2, self.cfg.span_hd);
            let sp2_proj = backend::linear(
                &sp2_raw,
                self.w_span2_proj.as_ref().unwrap(),
                total_m2,
                2 * self.cfg.span_hd,
                dt,
            );
            let mut c2_cur = backend::ctx_gate_add_fwd(
                &c2_up,
                &c2_up,
                &sp2_proj,
                self.span2_gate.as_ref().unwrap(),
                total_m2,
                dt,
            );

            for tb in &self.trunk_blocks {
                let (nx, _) = tb.forward(&c2_cur, batch, m2_step, false, None);
                c2_cur = nx;
            }

            let p2_buf = Buf::from_slice(&route2.p2_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2_cur, &p2_buf, &route2.seq2_offs, batch, dt);
            let c2_bar_dm = backend::linear(
                &c2_bar,
                self.w_down2.as_ref().unwrap(),
                total_m2,
                dt,
                ks2 * dm,
            );
            let subslot2_idx = self.subslot2_indices(&route2);
            let c2_full = backend::gather_rows(&c2_bar_dm, &subslot2_idx, dm);

            let c1_dec0 = backend::vec_scale_add_fwd(
                &c1_enc,
                &c2_full,
                self.coarse_scale2.as_ref().unwrap(),
                total_m1,
                dm,
            );
            let pos2_emb = backend::embed_lookup(
                self.chunk2_pos_emb.as_ref().unwrap(),
                &route2.chunk2_pos,
                dm,
            );
            let mut c1_dec = backend::axpy(&c1_dec0, &pos2_emb, 1.0);
            for mb in &self.mid_dec_blocks {
                let (nx, _) = mb.forward(&c1_dec, batch, m1_step, false, None);
                c1_dec = nx;
            }
            c1_dec
        };

        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, batch, ds1);
        let c1_bar_dl = backend::linear(
            &c1_bar,
            &self.w_down,
            total_m1,
            ds1,
            self.cfg.dechunk_slots * dl,
        );
        let subslot_idx = self.subslot_indices(&route1);
        let c1_full = backend::gather_rows(&c1_bar_dl, &subslot_idx, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
        let mut x_dec = backend::axpy(&x_dec0, &pos_emb, 1.0);
        for db in &self.dec_blocks {
            let (nx, _) = Self::fwd_local(db, &eraw, &x_dec, batch, seq_len, false);
            x_dec = nx;
        }

        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, rows, eg_in, dl);
        let x_final =
            backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, rows, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, rows, dl, 1e-6);
        (h_f, route1)
    }

    /// Parallel forward evaluation returning `[batch * seq_len, VOCAB_PAD]` logits and Stage1Route.
    pub fn forward_logits(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> (Buf, Stage1Route) {
        let (h_f, route1) = self.forward_hidden(tokens, batch, seq_len);
        let logits = backend::linear(
            &h_f,
            &self.lm_head,
            batch * seq_len,
            self.cfg.d_local,
            VOCAB_PAD,
        );
        (logits, route1)
    }
}
