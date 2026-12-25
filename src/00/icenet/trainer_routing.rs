#[allow(unused_imports)]
use super::*;

impl IceNetTrainer {
    pub(crate) fn bwd_trunk(
        b: &TrunkBlock,
        t: &TrunkTape,
        dout: &Buf,
        g: &mut TrunkGrads,
        v_first: Option<&Buf>,
        mut dv_acc: Option<&mut Buf>,
        dv_in: Option<&Buf>,
    ) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let dh2 = if t.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(
                dout,
                &t.h2,
                &t.ffn_u,
                &b.w1,
                &b.w2,
                &mut g.w1,
                &mut g.w2,
                rows,
                d,
                3 * d,
            )
        } else {
            let da = backend::linear_backward(
                dout,
                t.ffn_a.as_ref().unwrap(),
                &b.w2,
                &mut g.w2,
                rows,
                3 * d,
                d,
            );
            let du = backend::relu2_backward(&t.ffn_u, &da);
            backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 3 * d)
        };
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        if b.mode == 1 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let dt = t.dtpr.as_ref().unwrap();
            let dy_out = backend::linear_backward(
                &dx1,
                &dt.y_out,
                &b.out_proj_w,
                &mut g.out_proj_w,
                rows,
                d_tpr,
                d,
            );
            let (dr1_eff, dr2_n, mut dq1_n, dq2_n, df, dgam, dbet) = backend::tri_delta_tpr_bwd(
                &dt.r1_sh, &dt.r2, &dt.q1, &dt.q2, &dt.f, &dt.gamma, &dt.beta, &dt.s_ckpt, &dy_out,
                t.batch, t.seq_len, h_tpr,
            );
            let (dr1_n, dgv_qaks) = backend::qaks_swiglu_bwd_accum(
                &dt.r1,
                &dt.q1,
                &dt.r1_sh,
                &dt.r1_sh_inv,
                &dt.gv_qaks,
                None,
                &dr1_eff,
                &mut dq1_n,
                None,
                t.batch,
                t.seq_len,
                h_tpr,
            );
            let (dproj, dgates) = backend::tpr_prep_bwd(
                &dt.r1, &dt.r1_inv, &dt.r2, &dt.r2_inv, &dt.q1, &dt.q1_inv, &dt.q2, &dt.q2_inv,
                &dt.gamma, &dt.beta, &dr1_n, &dr2_n, &dq1_n, &dq2_n, &df, &dgam, &dbet, rows,
                h_tpr, 1, 0,
            );
            let dh_proj =
                backend::linear_backward(&dproj, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 5 * d_tpr);
            let dh_g =
                backend::linear_backward(&dgates, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, 2 * h_tpr);
            let dh_qaks = backend::linear_backward(
                &dgv_qaks,
                &t.h1,
                &b.qaks_w,
                &mut g.qaks_w,
                rows,
                d,
                2 * h_tpr,
            );
            let dh1 = backend::axpy(&backend::axpy(&dh_proj, &dh_g, 1.0), &dh_qaks, 1.0);
            let dx_attn =
                backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
            return backend::axpy(&dx1, &dx_attn, 1.0);
        }

        let d_comb = backend::linear_backward(
            &dx1,
            &t.attn_comb,
            &b.out_proj_w,
            &mut g.out_proj_w,
            rows,
            d,
            d,
        );
        let pre_gate_ref = if let Some(ref ms) = t.mes {
            &ms.o_merged
        } else {
            &t.o_swa
        };
        let (do_pre_gate, dg_swa) =
            backend::head_gate_bwd(pre_gate_ref, &t.g_swa, &d_comb, rows, nh, hd);
        let mut dh1 =
            backend::linear_backward(&dg_swa, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, nh);

        let win = match b.mode {
            0 => None,
            2 => Some(MES_SWA_CHUNK),
            _ => Some(SWA_ONLY_WIN),
        };
        let (mut dq_n, dk_ks, dv_eff) = if let Some(ref ms) = t.mes {
            let (_o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                &t.o_swa,
                &t.lse_swa,
                &ms.o_lm,
                &ms.lse_lm,
                &ms.gloc,
                &ms.gglb,
                &do_pre_gate,
                t.batch,
                t.seq_len,
                nh,
                hd,
            );
            let (mut dq_rope, mut dk_rope, dv_swa) = backend::online_sdpa_backward_batched(
                &t.q_rope, &t.k_rope, &t.v_eff, &t.o_swa, &do_swa, &t.lse_swa, t.batch, t.seq_len,
                nh, hd, win,
            );
            backend::rope_qk_backward_inplace_batched(
                &mut dq_rope,
                &mut dk_rope,
                t.batch,
                t.seq_len,
                nh,
                hd,
                0,
                10000.0,
            );

            let mut dk_mes = Buf::zeros(rows * d);
            let mut dv_mes = Buf::zeros(rows * d);
            let (dq_mes, dbeta) = backend::mes_kv_bwd(
                &t.q_n,
                &t.k_ks,
                &t.v_eff,
                &ms.beta_logit,
                &ms.mes_tape,
                &ms.o_lm,
                &do_lm,
                &ms.lse_lm,
                &mut dk_mes,
                &mut dv_mes,
                t.batch,
                t.seq_len,
                nh,
                hd,
            );
            let dh_beta =
                backend::linear_backward(&dbeta, &t.h1, &b.beta_w, &mut g.beta_w, rows, d, nh);
            let dh_gl =
                backend::linear_backward(&dgloc, &t.h1, &b.gloc_w, &mut g.gloc_w, rows, d, nh);
            let dh_gg =
                backend::linear_backward(&dgglb, &t.h1, &b.gglb_w, &mut g.gglb_w, rows, d, nh);
            dh1 = backend::axpy(&dh1, &dh_beta, 1.0);
            dh1 = backend::axpy(&dh1, &dh_gl, 1.0);
            dh1 = backend::axpy(&dh1, &dh_gg, 1.0);

            (
                backend::axpy(&dq_rope, &dq_mes, 1.0),
                backend::axpy(&dk_rope, &dk_mes, 1.0),
                backend::axpy(&dv_swa, &dv_mes, 1.0),
            )
        } else {
            let (mut dq_rope, mut dk_rope, dv_swa) = backend::online_sdpa_backward_batched(
                &t.q_rope,
                &t.k_rope,
                &t.v_eff,
                &t.o_swa,
                &do_pre_gate,
                &t.lse_swa,
                t.batch,
                t.seq_len,
                nh,
                hd,
                win,
            );
            backend::rope_qk_backward_inplace_batched(
                &mut dq_rope,
                &mut dk_rope,
                t.batch,
                t.seq_len,
                nh,
                hd,
                0,
                10000.0,
            );
            (dq_rope, dk_rope, dv_swa)
        };

        let mut dk_n = Buf::zeros(rows * d);
        let dks_logit = backend::mes_key_shift_bwd(
            &t.k_n,
            &t.q_n,
            &t.ks_logit,
            &dk_ks,
            &mut dk_n,
            &mut dq_n,
            t.batch,
            t.seq_len,
            nh,
            hd,
        );
        let dh1_ks = backend::linear_backward(&dks_logit, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, nh);
        dh1 = backend::axpy(&dh1, &dh1_ks, 1.0);

        let dq_raw = backend::rmsnorm_backward(
            &t.q_raw,
            &b.q_norm,
            &dq_n,
            &mut g.q_norm,
            rows * nh,
            hd,
            1e-6,
        );
        let dk_raw = backend::rmsnorm_backward(
            &t.k_raw,
            &b.k_norm,
            &dk_n,
            &mut g.k_norm,
            rows * nh,
            hd,
            1e-6,
        );

        let mut dv_raw = if let Some(v1) = v_first {
            let dv1 = backend::scaled_diff_backward(
                v1,
                &t.v_raw,
                &b.v_res_alpha,
                &dv_eff,
                &mut g.v_res_alpha,
                rows,
                d,
            );
            if let Some(acc) = dv_acc.as_deref_mut() {
                *acc = backend::axpy(acc, &dv1, 1.0);
            }
            backend::axpy(&dv_eff, &dv1, -1.0)
        } else {
            dv_eff
        };
        if let Some(dvi) = dv_in {
            dv_raw = backend::axpy(&dv_raw, dvi, 1.0);
        }

        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
        let dh1_qkv =
            backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
        dh1 = backend::axpy(&dh1, &dh1_qkv, 1.0);
        let dx_attn =
            backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_attn, 1.0)
    }

    // =========================================================================
    // Stage-1 Router (`T -> M1`): Strictly Causal
    // =========================================================================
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
        }
        let mut batch_events: Vec<Vec<FireEv>> = Vec::with_capacity(batch);
        let mut uncapped_fires = 0usize;

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let mut evs = Vec::with_capacity(seq_len / 2);
            let mut accum = 0.0f32;
            let mut run_len = 0usize;
            let mut chunk_start = 0usize;
            let mut s_ema4 = 3.0f32;
            let mut dfa_state = 0u8;

            for t in 0..seq_len {
                let row = row_base + t;
                run_len += 1;
                let b_u8 = (tokens[row] & 0xFF) as u8;
                dfa_state = UTF8_DFA.step_stream(dfa_state, b_u8);
                let char_ready = !self.utf8_dfa || (dfa_state == 0);

                let s_bits_cur = if t == 0 {
                    0.0
                } else {
                    surp1_cpu[row] / LN2_F32
                };
                if t > 0 {
                    s_ema4 = 0.75 * s_ema4 + 0.25 * s_bits_cur;
                }

                let (want_fire, p_t) = match self.mode {
                    IceRouteMode::FixedStride { k } => {
                        let fire = (t == 0) || (run_len >= k);
                        (fire, 1.0)
                    }
                    IceRouteMode::Pi1Stage { .. } => {
                        let s_t = if t == 0 { self.tau_pi1 } else { surp1_cpu[row] };
                        accum += s_t;
                        let p = 1.0 / (1.0 + (-(accum - self.tau_pi1) / LIF_KAPPA).exp());
                        let fire = (t == 0)
                            || (char_ready && accum >= self.tau_pi1)
                            || (char_ready && run_len >= 15)
                            || (run_len >= 18);
                        (fire, p)
                    }
                    IceRouteMode::Auto1StageIso { h1_bits }
                    | IceRouteMode::Auto2StageIso { h1_bits, .. } => {
                        let s_b = if t == 0 { h1_bits } else { s_bits_cur };
                        accum += s_b;
                        let p = 1.0 / (1.0 + (-(accum - h1_bits) / 0.8).exp());
                        let fire = (t == 0)
                            || (char_ready && accum >= h1_bits)
                            || (char_ready && run_len >= MAX_S1_CHUNK - 3)
                            || (run_len >= MAX_S1_CHUNK);
                        (fire, p)
                    }
                    IceRouteMode::Auto1StageToll { h1_bits, .. }
                    | IceRouteMode::Auto2StageToll { h1_bits, .. } => {
                        if t == 0 {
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
                        }
                    }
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
                    });
                    chunk_start = if t == 0 { 0 } else { (t + 1).min(seq_len - 1) };
                    accum = 0.0;
                    run_len = 0;
                }
            }
            batch_events.push(evs);
        }

        let max_seq_aligned = (((seq_len + 63) / 64) * 64).max(64);
        let m1_step = match self.mode {
            IceRouteMode::Pi1Stage { target_b } => {
                let raw = ((seq_len as f32) / target_b).ceil() as usize;
                (((raw + 63) / 64) * 64).clamp(64, max_seq_aligned)
            }
            _ => {
                let max_f = batch_events.iter().map(|e| e.len()).max().unwrap_or(1);
                (((max_f + 63) / 64) * 64).clamp(64, max_seq_aligned)
            }
        };

        let total_m1 = batch * m1_step;
        let mut n_active_vec = Vec::with_capacity(batch);
        let mut fire_times_vec = Vec::with_capacity(batch);
        let mut sel_idx = vec![0i32; total_m1];
        let mut p_sel = vec![0.0f32; total_m1];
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
            n_active_vec.push(n_act);
            let mut ftimes = Vec::with_capacity(n_act);

            for m in 0..n_act {
                let ev = &evs[m];
                ftimes.push(ev.t);
                let slot = slot_base + m;
                let row = row_base + ev.t;
                sel_idx[slot] = row as i32;
                p_sel[slot] = ev.p;
                if m > 0 {
                    for r_prev in (row_base + ev.start_t)..row {
                        pool_dst[r_prev] = slot as i32;
                    }
                }
                let (sh0, sh1) =
                    hash_span_2head(&tokens[row_base + ev.start_t..=row], self.span_n_slots);
                span_h0[slot] = sh0;
                span_h1[slot] = sh1;

                let next_t = if m + 1 < n_act { evs[m + 1].t } else { seq_len };
                for tt in ev.t..next_t {
                    chunk_of_tok[row_base + tt] = slot as i32;
                    chunk_pos[row_base + tt] = (tt - ev.t).min(MAX_S1_CHUNK - 1);
                }
            }
            fire_times_vec.push(ftimes);

            let last_tok = (row_base + seq_len - 1) as i32;
            let last_sh0 = if n_act > 0 {
                span_h0[slot_base + n_act - 1]
            } else {
                0
            };
            let last_sh1 = if n_act > 0 {
                span_h1[slot_base + n_act - 1]
            } else {
                0
            };
            for pad in n_act..m1_step {
                sel_idx[slot_base + pad] = last_tok;
                p_sel[slot_base + pad] = 0.0;
                span_h0[slot_base + pad] = last_sh0;
                span_h1[slot_base + pad] = last_sh1;
            }
        }
        seq_offs.push(total_m1 as i32);
        let uncapped_rate = (uncapped_fires as f32) / (rows.max(1) as f32);

        Stage1Route {
            m1_step,
            n_active: n_active_vec,
            fire_times: fire_times_vec,
            sel_idx,
            p_sel,
            chunk_of_tok,
            chunk_pos,
            pool_dst,
            seq_offs,
            span_h0,
            span_h1,
            fired_mask,
            uncapped_rate,
        }
    }

    // =========================================================================
    // Stage-2 Router (`M1 -> M2`): Strictly Causal over Active Stage-1 Slots
    // =========================================================================
    pub fn run_router2(
        &self,
        r1: &Stage1Route,
        surp2_cpu: &[f32],
        r2_proj4: Option<&[f32]>,
        batch: usize,
        seq_len: usize,
    ) -> Stage2Route {
        let m1_step = r1.m1_step;
        let total_m1 = batch * m1_step;
        let rows = batch * seq_len;
        let mut fired_s1_mask = vec![false; total_m1];
        let mut fired_byte_mask = vec![false; rows];

        struct FireEv2 {
            m: usize,
            p: f32,
            start_m: usize,
        }
        let mut batch_ev2: Vec<Vec<FireEv2>> = Vec::with_capacity(batch);
        let mut uncapped_fires2 = 0usize;

        for bi in 0..batch {
            let s1_base = bi * m1_step;
            let byte_base = bi * seq_len;
            let n_act1 = r1.n_active[bi];
            let ftimes = &r1.fire_times[bi];
            let mut evs2 = Vec::with_capacity(n_act1 / 2 + 1);
            let mut accum2 = 0.0f32;
            let mut run_m = 0usize;
            let mut start_m = 0usize;
            let mut last_fire_byte = 0usize;
            let mut s2_ema4 = 4.0f32;

            for m in 0..n_act1 {
                let s1_slot = s1_base + m;
                let byte_t = ftimes[m];
                run_m += 1;
                let s2_bits_cur = if m == 0 {
                    0.0
                } else {
                    surp2_cpu[s1_slot] / LN2_F32
                };
                if m > 0 {
                    s2_ema4 = 0.75 * s2_ema4 + 0.25 * s2_bits_cur;
                }
                let byte_span = byte_t.saturating_sub(last_fire_byte);

                let (want_fire, p_m) = match self.mode {
                    IceRouteMode::Auto2StageIso { h2_bits, .. } => {
                        let sb = if m == 0 { h2_bits } else { s2_bits_cur };
                        accum2 += sb;
                        let p = 1.0 / (1.0 + (-(accum2 - h2_bits) / 1.0).exp());
                        let fire = (m == 0) || (accum2 >= h2_bits) || (run_m >= MAX_M1_PER_S2);
                        (fire, p)
                    }
                    IceRouteMode::Auto2StageToll { h2_bits, .. } => {
                        if m == 0 {
                            (true, 1.0)
                        } else {
                            let p4 = &r2_proj4.unwrap()[s1_slot * 4..s1_slot * 4 + 4];
                            let (_, _, u_m) = self.mlp2.eval(
                                p4,
                                s2_bits_cur,
                                s2_ema4,
                                (byte_span as f32) * 0.03125,
                            );
                            accum2 += u_m * s2_bits_cur;
                            let p = 1.0 / (1.0 + (-(accum2 - h2_bits) / 0.8).exp());
                            let fire = (accum2 >= h2_bits) || (run_m >= MAX_M1_PER_S2);
                            (fire, p)
                        }
                    }
                    _ => unreachable!(),
                };

                if want_fire {
                    uncapped_fires2 += 1;
                    fired_s1_mask[s1_slot] = true;
                    fired_byte_mask[byte_base + byte_t] = true;
                    evs2.push(FireEv2 {
                        m,
                        p: if evs2.is_empty() {
                            1.0
                        } else {
                            p_m.clamp(0.05, 0.995)
                        },
                        start_m,
                    });
                    start_m = m;
                    last_fire_byte = byte_t;
                    accum2 = 0.0;
                    run_m = 0;
                }
            }
            batch_ev2.push(evs2);
        }

        let max_f2 = batch_ev2.iter().map(|e| e.len()).max().unwrap_or(1);
        let m2_step = (((max_f2 + 63) / 64) * 64).clamp(64, m1_step);

        let total_m2 = batch * m2_step;
        let mut sel_idx = vec![0i32; total_m2];
        let mut p_sel = vec![0.0f32; total_m2];
        let mut s2_of_s1 = vec![total_m2 as i32; total_m1];
        let mut pos_in_s2 = vec![0usize; total_m1];
        let mut pool_dst = vec![total_m2 as i32; total_m1];
        let mut seq_offs = Vec::with_capacity(batch + 1);

        for bi in 0..batch {
            let s1_base = bi * m1_step;
            let s2_base = bi * m2_step;
            let n_act1 = r1.n_active[bi];
            seq_offs.push(s2_base as i32);
            let evs2 = &batch_ev2[bi];
            let n_act2 = evs2.len().min(m2_step);

            for k in 0..n_act2 {
                let ev = &evs2[k];
                let slot2 = s2_base + k;
                let slot1 = s1_base + ev.m;
                sel_idx[slot2] = slot1 as i32;
                p_sel[slot2] = ev.p;
                if k > 0 {
                    for m_prev in (s1_base + ev.start_m)..slot1 {
                        pool_dst[m_prev] = slot2 as i32;
                    }
                }
                let next_m = if k + 1 < n_act2 {
                    evs2[k + 1].m
                } else {
                    n_act1
                };
                for mm in ev.m..next_m {
                    s2_of_s1[s1_base + mm] = slot2 as i32;
                    pos_in_s2[s1_base + mm] = (mm - ev.m).min(MAX_M1_PER_S2 - 1);
                }
            }
            let last_act_s1 = (s1_base + n_act1.saturating_sub(1)) as i32;
            for pad2 in n_act2..m2_step {
                sel_idx[s2_base + pad2] = last_act_s1;
                p_sel[s2_base + pad2] = 0.0;
            }
        }
        seq_offs.push(total_m2 as i32);
        let uncapped_byte_rate = (uncapped_fires2 as f32) / (rows.max(1) as f32);

        Stage2Route {
            m2_step,
            sel_idx,
            p_sel,
            s2_of_s1,
            pos_in_s2,
            pool_dst,
            seq_offs,
            fired_s1_mask,
            fired_byte_mask,
            uncapped_byte_rate,
        }
    }
}
