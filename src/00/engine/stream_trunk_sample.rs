#[allow(unused_imports)]
use super::*;

impl FlagshipStreamState {
    pub fn extract_memory_snapshot(&self) -> MemoryDiagnosticSnapshot {
        let mut mes_kv_active_keys = Vec::new();
        let mut tpr_states = Vec::new();

        for ts in &self.trunk_states {
            match ts {
                TrunkStreamLayer::MesMoe {
                    bk,
                    act_i32_bits,
                    h_kv,
                    hd_kv,
                    cap_kv,
                    tpr_s,
                    ..
                } => {
                    let bk_v = bk.to_vec();
                    let act_v = act_i32_bits.to_vec();
                    let mut layer_keys = Vec::new();
                    for h in 0..*h_kv {
                        let act = (act_v[h].to_bits() as i32).max(0) as usize;
                        for m in 0..act.min(*cap_kv) {
                            let off = (h * cap_kv + m) * hd_kv;
                            layer_keys.push(bk_v[off..off + hd_kv].to_vec());
                        }
                    }
                    mes_kv_active_keys.push(layer_keys);
                    tpr_states.push(tpr_s.to_vec());
                }
                TrunkStreamLayer::PureSpinMesKv {
                    bk,
                    act_i32_bits,
                    h_kv,
                    hd_kv,
                    cap_kv,
                    ..
                } => {
                    let bk_v = bk.to_vec();
                    let act_v = act_i32_bits.to_vec();
                    let mut layer_keys = Vec::new();
                    for h in 0..*h_kv {
                        let act = (act_v[h].to_bits() as i32).max(0) as usize;
                        for m in 0..act.min(*cap_kv) {
                            let off = (h * cap_kv + m) * hd_kv;
                            layer_keys.push(bk_v[off..off + hd_kv].to_vec());
                        }
                    }
                    mes_kv_active_keys.push(layer_keys);
                    tpr_states.push(Vec::new());
                }
                TrunkStreamLayer::Swa { .. } => {}
            }
        }

        MemoryDiagnosticSnapshot {
            chunk_boundaries: self.recorded_boundaries.clone(),
            s2_boundaries: self.recorded_s2_boundaries.clone(),
            mid_utf8_splits: self.recorded_mid_utf8_splits,
            mes_kv_active_keys,
            tpr_states,
        }
    }

    #[inline]
    pub(crate) fn step_trunk_layer(
        st: &mut TrunkStreamLayer,
        tb: &FlagshipTrunkBlock,
        x_1: &Buf,
        m_pos: usize,
    ) -> Buf {
        Self::step_trunk_layer_rows(st, tb, x_1, m_pos, 1)
    }

    pub(crate) fn step_trunk_layer_rows(
        st: &mut TrunkStreamLayer,
        tb: &FlagshipTrunkBlock,
        x_in: &Buf,
        m_start: usize,
        rows: usize,
    ) -> Buf {
        let d = tb.dim;
        let nh = tb.n_heads;
        let hd = d / nh;
        let h1 = backend::rmsnorm(x_in, &tb.norm1, rows, d, 1e-6);

        let y_comb = match st {
            TrunkStreamLayer::Swa {
                k_ring,
                v_ring,
                ring_cap,
                spin_stream,
            } => {
                let qkv = backend::linear(&h1, tb.swa_qkv.as_ref().unwrap(), rows, d, 3 * d);
                if let (Some(sc), Some((conv_buf, spin_state))) =
                    (tb.spin_conn.as_ref(), spin_stream.as_mut())
                {
                    let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
                    let q_n =
                        backend::rmsnorm(&q_pre, tb.swa_qn.as_ref().unwrap(), rows * nh, hd, 1e-6);
                    let k_n =
                        backend::rmsnorm(&k_pre, tb.swa_kn.as_ref().unwrap(), rows * nh, hd, 1e-6);
                    let (q_sp, k_sp, v_sp, spin_tape) = sc.fwd_stream(
                        &h1, &q_n, &k_n, &v_pre, conv_buf, spin_state, m_start, rows, d, nh, hd,
                        10000.0, true, 1.0,
                    );
                    let o_attn = if rows == 1 {
                        let q_ring = backend::flagship_trunk_ring_write(
                            &q_sp, &k_sp, &v_sp, k_ring, v_ring, m_start, d, hd, *ring_cap, false,
                        );
                        backend::flagship_ring_sdpa(
                            &q_ring, k_ring, v_ring, m_start, 1, nh, hd, tb.swa_win, *ring_cap,
                            false,
                        )
                        .0
                    } else {
                        let pcnt = m_start.min(tb.swa_win.saturating_sub(1));
                        if let Some((ke, ve)) = backend::flagship_ring_kv_prefill_prep(
                            &k_sp, &v_sp, k_ring, v_ring, m_start, pcnt, rows, d, *ring_cap,
                        ) {
                            backend::flagship_ring_sdpa_prefill(
                                &q_sp, &ke, &ve, None, pcnt, rows, nh, hd, tb.swa_win, false,
                            )
                            .0
                        } else {
                            backend::flagship_ring_sdpa_prefill(
                                &q_sp, &k_sp, &v_sp, None, 0, rows, nh, hd, tb.swa_win, false,
                            )
                            .0
                        }
                    };
                    backend::spin_o_pullback_fwd(&o_attn, &spin_tape, 1, rows, nh, hd)
                } else if rows == 1 {
                    let q_attn = backend::flagship_trunk_swa_single_ring(
                        &qkv,
                        tb.swa_qn.as_ref().unwrap(),
                        tb.swa_kn.as_ref().unwrap(),
                        k_ring,
                        v_ring,
                        m_start,
                        d,
                        nh,
                        hd,
                        *ring_cap,
                        1e-6,
                    );
                    backend::flagship_ring_sdpa(
                        &q_attn, k_ring, v_ring, m_start, 1, nh, hd, tb.swa_win, *ring_cap, false,
                    )
                    .0
                } else {
                    let pcnt = m_start.min(tb.swa_win.saturating_sub(1));
                    let (q_attn, ke, ve) = backend::flagship_trunk_swa_prefill_ring(
                        &qkv,
                        tb.swa_qn.as_ref().unwrap(),
                        tb.swa_kn.as_ref().unwrap(),
                        k_ring,
                        v_ring,
                        m_start,
                        pcnt,
                        rows,
                        d,
                        nh,
                        hd,
                        *ring_cap,
                        1e-6,
                    );
                    backend::flagship_ring_sdpa_prefill(
                        &q_attn, &ke, &ve, None, pcnt, rows, nh, hd, tb.swa_win, false,
                    )
                    .0
                }
            }
            TrunkStreamLayer::PureSpinMesKv {
                swa_k_ring,
                swa_v_ring,
                swa_ring_cap,
                bk,
                bv,
                bk16,
                bv16,
                bmass,
                butil,
                udelta,
                bpos_i32_bits,
                act_i32_bits,
                pend_k,
                pend_v,
                pend_beta,
                h_kv,
                hd_kv,
                cap_kv,
                prev_q_ks,
                conv_buf,
                spin_state,
            } => {
                let d_kv = d;
                let h_kv = *h_kv;
                let hd_kv = *hd_kv;
                let cap_kv = *cap_kv;
                let ckv = tb.chunk_kv;

                let qkv_kv = backend::linear(&h1, tb.kv_qkv.as_ref().unwrap(), rows, d, 3 * d_kv);
                let (q_pre_kv, k_pre_kv, v_pre_kv) = backend::qkv_split(&qkv_kv, rows, d_kv);
                let ks_logit = backend::linear(&h1, tb.kv_ks_w.as_ref().unwrap(), rows, d, h_kv);
                let beta_kv_raw = backend::linear(&h1, tb.kv_beta.as_ref().unwrap(), rows, d, h_kv);
                let gloc_kv = backend::linear(&h1, tb.kv_gloc.as_ref().unwrap(), rows, d, h_kv);
                let gglb_kv = backend::linear(&h1, tb.kv_gglb.as_ref().unwrap(), rows, d, h_kv);

                let q_norm_kv = backend::rmsnorm(
                    &q_pre_kv,
                    tb.kv_qn.as_ref().unwrap(),
                    rows * h_kv,
                    hd_kv,
                    1e-6,
                );
                let k_norm_kv = backend::rmsnorm(
                    &k_pre_kv,
                    tb.kv_kn.as_ref().unwrap(),
                    rows * h_kv,
                    hd_kv,
                    1e-6,
                );
                let k_ks_kv = if m_start == 0 {
                    let ks = backend::mes_key_shift_fwd(
                        &k_norm_kv, &q_norm_kv, &ks_logit, 1, rows, h_kv, hd_kv,
                    );
                    prev_q_ks.copy_range_from(0, &q_norm_kv, (rows - 1) * d_kv, d_kv);
                    ks
                } else {
                    let mut k_cat = Buf::zeros((1 + rows) * d_kv);
                    k_cat.copy_range_from(d_kv, &k_norm_kv, 0, rows * d_kv);
                    let mut q_cat = Buf::uninit((1 + rows) * d_kv);
                    q_cat.copy_range_from(0, prev_q_ks, 0, d_kv);
                    q_cat.copy_range_from(d_kv, &q_norm_kv, 0, rows * d_kv);
                    let mut s_cat = Buf::zeros((1 + rows) * h_kv);
                    s_cat.copy_range_from(h_kv, &ks_logit, 0, rows * h_kv);
                    let k_cat_out = backend::mes_key_shift_fwd(
                        &k_cat,
                        &q_cat,
                        &s_cat,
                        1,
                        1 + rows,
                        h_kv,
                        hd_kv,
                    );
                    let mut ks = Buf::uninit(rows * d_kv);
                    ks.copy_range_from(0, &k_cat_out, d_kv, rows * d_kv);
                    prev_q_ks.copy_range_from(0, &q_norm_kv, (rows - 1) * d_kv, d_kv);
                    ks
                };

                let sc = tb.spin_conn.as_ref().unwrap();
                let (q_sp, k_sp, v_sp, spin_tape) = sc.fwd_stream(
                    &h1, &q_norm_kv, &k_ks_kv, &v_pre_kv, conv_buf, spin_state, m_start, rows, d,
                    h_kv, hd_kv, 10000.0, false, 0.50,
                );
                let (o_swa_kv, lse_swa_opt) = if rows == 1 {
                    let q_kv_ring = backend::flagship_trunk_ring_write(
                        &q_sp,
                        &k_sp,
                        &v_sp,
                        swa_k_ring,
                        swa_v_ring,
                        m_start,
                        d_kv,
                        hd_kv,
                        *swa_ring_cap,
                        false,
                    );
                    backend::flagship_ring_sdpa(
                        &q_kv_ring,
                        swa_k_ring,
                        swa_v_ring,
                        m_start,
                        1,
                        h_kv,
                        hd_kv,
                        ckv,
                        *swa_ring_cap,
                        true,
                    )
                } else {
                    let pcnt = m_start.min(ckv.saturating_sub(1));
                    if let Some((ke, ve)) = backend::flagship_ring_kv_prefill_prep(
                        &k_sp,
                        &v_sp,
                        swa_k_ring,
                        swa_v_ring,
                        m_start,
                        pcnt,
                        rows,
                        d_kv,
                        *swa_ring_cap,
                    ) {
                        backend::flagship_ring_sdpa_prefill(
                            &q_sp, &ke, &ve, None, pcnt, rows, h_kv, hd_kv, ckv, true,
                        )
                    } else {
                        backend::flagship_ring_sdpa_prefill(
                            &q_sp, &k_sp, &v_sp, None, 0, rows, h_kv, hd_kv, ckv, true,
                        )
                    }
                };
                let (o_lm_kv, lse_lm_kv) = backend::flagship_mes_bank_steps(
                    &q_sp,
                    &k_sp,
                    &v_sp,
                    &beta_kv_raw,
                    bk,
                    bv,
                    bk16,
                    bv16,
                    bmass,
                    butil,
                    udelta,
                    bpos_i32_bits,
                    act_i32_bits,
                    pend_k,
                    pend_v,
                    pend_beta,
                    m_start,
                    rows,
                    h_kv,
                    hd_kv,
                    ckv,
                    cap_kv,
                    tb.tau_kv,
                );
                let y_kv_gauge = backend::mes_lse_merge_fwd(
                    &o_swa_kv,
                    lse_swa_opt.as_ref().unwrap(),
                    &o_lm_kv,
                    &lse_lm_kv,
                    &gloc_kv,
                    &gglb_kv,
                    1,
                    rows,
                    h_kv,
                    hd_kv,
                );
                backend::spin_o_pullback_fwd(&y_kv_gauge, &spin_tape, 1, rows, h_kv, hd_kv)
            }
            TrunkStreamLayer::MesMoe {
                w_moe_all,
                moe_stride,
                swa_k_ring,
                swa_v_ring,
                swa_ring_cap,
                bk,
                bv,
                bk16,
                bv16,
                bmass,
                butil,
                udelta,
                bpos_i32_bits,
                act_i32_bits,
                pend_k,
                pend_v,
                pend_beta,
                h_kv,
                hd_kv,
                cap_kv,
                prev_q1,
                tpr_s,
                kv_spin_stream,
            } => {
                let d_kv = d;
                let h_kv = *h_kv;
                let hd_kv = *hd_kv;
                let cap_kv = *cap_kv;
                let d_tpr = d / 2;
                let h_tpr = d_tpr / 16;
                let ckv = tb.chunk_kv;

                let pm = backend::linear(&h1, w_moe_all, rows, d, *moe_stride);
                let (
                    q_norm_kv,
                    k_norm_kv,
                    v_pre_kv,
                    beta_kv_raw,
                    gloc_kv,
                    gglb_kv,
                    proj_tpr,
                    gates_tpr,
                    gv_tpr,
                    z_fam_raw,
                ) = backend::flagship_moe_unpack_norm(
                    &pm,
                    tb.kv_qn.as_ref().unwrap(),
                    tb.kv_kn.as_ref().unwrap(),
                    rows,
                    d_kv,
                    h_kv,
                    hd_kv,
                    d_tpr,
                    h_tpr,
                    *moe_stride,
                    1e-6,
                );

                let (r1_b, _, r2_b, _, q1_b, _, q2_b, _, f_b, gam_b, bet_b) =
                    backend::tpr_prep_fwd(&proj_tpr, &gates_tpr, rows, h_tpr, 1, 0);

                let (probs4, beta_kv_routed, _) = backend::moe4_prep_fwd(
                    &z_fam_raw,
                    tb.r_bfam.as_ref().unwrap(),
                    &k_norm_kv,
                    &q_norm_kv,
                    &beta_kv_raw,
                    &q1_b,
                    tb.r_wkv_sh.as_ref().unwrap(),
                    tb.r_wtpr_sh.as_ref().unwrap(),
                    tb.bal_fam.get(),
                    tb.bal_kv.get(),
                    tb.bal_tpr.get(),
                    false,
                    rows,
                    d_kv,
                    h_kv,
                    d_tpr,
                );

                // KV Expert #0 + #1: 100% GPU-resident NoPE or Spin(4) SWA(chunk_kv) + multi-step MES-KV Bank query & commit
                let y_kv = if let (Some(sc), Some((conv_buf, spin_state))) =
                    (tb.spin_conn.as_ref(), kv_spin_stream.as_mut())
                {
                    let (q_sp, k_sp, v_sp, spin_tape) = sc.fwd_stream(
                        &h1, &q_norm_kv, &k_norm_kv, &v_pre_kv, conv_buf, spin_state, m_start,
                        rows, d, h_kv, hd_kv, 10000.0, false, 0.50,
                    );
                    let (o_swa_kv, lse_swa_opt) = if rows == 1 {
                        let q_kv_ring = backend::flagship_trunk_ring_write(
                            &q_sp,
                            &k_sp,
                            &v_sp,
                            swa_k_ring,
                            swa_v_ring,
                            m_start,
                            d_kv,
                            hd_kv,
                            *swa_ring_cap,
                            false,
                        );
                        backend::flagship_ring_sdpa(
                            &q_kv_ring,
                            swa_k_ring,
                            swa_v_ring,
                            m_start,
                            1,
                            h_kv,
                            hd_kv,
                            ckv,
                            *swa_ring_cap,
                            true,
                        )
                    } else {
                        let pcnt = m_start.min(ckv.saturating_sub(1));
                        if let Some((ke, ve)) = backend::flagship_ring_kv_prefill_prep(
                            &k_sp,
                            &v_sp,
                            swa_k_ring,
                            swa_v_ring,
                            m_start,
                            pcnt,
                            rows,
                            d_kv,
                            *swa_ring_cap,
                        ) {
                            backend::flagship_ring_sdpa_prefill(
                                &q_sp, &ke, &ve, None, pcnt, rows, h_kv, hd_kv, ckv, true,
                            )
                        } else {
                            backend::flagship_ring_sdpa_prefill(
                                &q_sp, &k_sp, &v_sp, None, 0, rows, h_kv, hd_kv, ckv, true,
                            )
                        }
                    };
                    let (o_lm_kv, lse_lm_kv) = backend::flagship_mes_bank_steps(
                        &q_sp,
                        &k_sp,
                        &v_sp,
                        &beta_kv_routed,
                        bk,
                        bv,
                        bk16,
                        bv16,
                        bmass,
                        butil,
                        udelta,
                        bpos_i32_bits,
                        act_i32_bits,
                        pend_k,
                        pend_v,
                        pend_beta,
                        m_start,
                        rows,
                        h_kv,
                        hd_kv,
                        ckv,
                        cap_kv,
                        tb.tau_kv,
                    );
                    let y_gauge = backend::mes_lse_merge_fwd(
                        &o_swa_kv,
                        lse_swa_opt.as_ref().unwrap(),
                        &o_lm_kv,
                        &lse_lm_kv,
                        &gloc_kv,
                        &gglb_kv,
                        1,
                        rows,
                        h_kv,
                        hd_kv,
                    );
                    backend::spin_o_pullback_fwd(&y_gauge, &spin_tape, 1, rows, h_kv, hd_kv)
                } else {
                    let (o_swa_kv, lse_swa_opt) = if rows == 1 {
                        let q_kv_ring = backend::flagship_trunk_ring_write(
                            &q_norm_kv,
                            &k_norm_kv,
                            &v_pre_kv,
                            swa_k_ring,
                            swa_v_ring,
                            m_start,
                            d_kv,
                            hd_kv,
                            *swa_ring_cap,
                            false,
                        );
                        backend::flagship_ring_sdpa(
                            &q_kv_ring,
                            swa_k_ring,
                            swa_v_ring,
                            m_start,
                            1,
                            h_kv,
                            hd_kv,
                            ckv,
                            *swa_ring_cap,
                            true,
                        )
                    } else {
                        let pcnt = m_start.min(ckv.saturating_sub(1));
                        if let Some((ke, ve)) = backend::flagship_ring_kv_prefill_prep(
                            &k_norm_kv,
                            &v_pre_kv,
                            swa_k_ring,
                            swa_v_ring,
                            m_start,
                            pcnt,
                            rows,
                            d_kv,
                            *swa_ring_cap,
                        ) {
                            backend::flagship_ring_sdpa_prefill(
                                &q_norm_kv, &ke, &ve, None, pcnt, rows, h_kv, hd_kv, ckv, true,
                            )
                        } else {
                            backend::flagship_ring_sdpa_prefill(
                                &q_norm_kv, &k_norm_kv, &v_pre_kv, None, 0, rows, h_kv, hd_kv, ckv,
                                true,
                            )
                        }
                    };
                    let (o_lm_kv, lse_lm_kv) = backend::flagship_mes_bank_steps(
                        &q_norm_kv,
                        &k_norm_kv,
                        &v_pre_kv,
                        &beta_kv_routed,
                        bk,
                        bv,
                        bk16,
                        bv16,
                        bmass,
                        butil,
                        udelta,
                        bpos_i32_bits,
                        act_i32_bits,
                        pend_k,
                        pend_v,
                        pend_beta,
                        m_start,
                        rows,
                        h_kv,
                        hd_kv,
                        ckv,
                        cap_kv,
                        tb.tau_kv,
                    );
                    backend::mes_lse_merge_fwd(
                        &o_swa_kv,
                        lse_swa_opt.as_ref().unwrap(),
                        &o_lm_kv,
                        &lse_lm_kv,
                        &gloc_kv,
                        &gglb_kv,
                        1,
                        rows,
                        h_kv,
                        hd_kv,
                    )
                };

                // TPR Expert #0 + #1: 100% GPU-resident multi-step QAKS-R1Only + 16x16x16 Householder-Delta update
                let y_tpr = backend::flagship_qaks_tpr_steps(
                    &r1_b, &r2_b, &q1_b, &q2_b, &f_b, &gam_b, &bet_b, &gv_tpr, prev_q1, tpr_s,
                    m_start, rows, h_tpr,
                );
                backend::moe4_combine_fwd(&y_kv, &y_tpr, &probs4, rows, d_kv, h_kv, d_tpr)
            }
        };

        let o_in_d = tb.o_in_dim();
        let o_proj = backend::linear(&y_comb, &tb.o_w, rows, o_in_d, d);
        let (x_mid, h2) = backend::flagship_rmsnorm_add_dual(
            &o_proj,
            &tb.post_norm1,
            x_in,
            &tb.norm2,
            rows,
            d,
            1e-6,
        );
        let f1 = backend::linear(&h2, &tb.ffn_w1, rows, d, tb.ffn_d);
        let f_act = backend::relu2(&f1);
        let f2 = backend::linear(&f_act, &tb.ffn_w2, rows, tb.ffn_d, d);
        backend::flagship_rmsnorm_add(&f2, &tb.post_norm2, &x_mid, rows, d, 1e-6)
    }
}

pub(crate) fn draft_greedy_utf8_aux(
    aux_logits: &[f32; 256],
    dfa_state: u8,
    rep_pen: f32,
    recent: &[u8],
) -> Option<usize> {
    let mut seen = [false; 256];
    if rep_pen > 1.0001 && !recent.is_empty() {
        let win_start = recent.len().saturating_sub(96);
        for &b in &recent[win_start..] {
            seen[b as usize] = true;
        }
    }
    let mut vals = [f32::NEG_INFINITY; 256];
    let mut best_b = b' ' as usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    for b in 0..256 {
        if UTF8_DFA_257.table[(dfa_state as usize) & 7][b] >= 0 {
            let mut v = aux_logits[b];
            if seen[b] {
                if v > 0.0 {
                    v /= rep_pen;
                } else {
                    v *= rep_pen;
                }
            }
            vals[b] = v;
            if v > best_v {
                best_v = v;
                best_b = b;
            }
            if v < min_v {
                min_v = v;
            }
        }
    }
    // On trained checkpoints (`best_v - min_v > 1.0`), skip low-confidence speculative drafts (`p_top1 < 0.56`)
    // so WDDM PCIe syncs are never wasted on doomed drafts while keeping untrained random-init Gate 5b active!
    if best_v - min_v > 1.0 {
        let mut sum_e = 0.0f32;
        for &v in &vals {
            if v > f32::NEG_INFINITY {
                sum_e += (v - best_v).exp();
            }
        }
        let p_top1 = 1.0 / sum_e.max(1.0);
        if p_top1 < 0.56 {
            return None;
        }
    }
    Some(best_b)
}

pub fn sample_utf8_token(
    logits: &[f32],
    dfa_state: u8,
    temp: f32,
    top_p: f32,
    rep_pen: f32,
    recent: &[u8],
    allow_eos: bool,
    rng: &mut Rng,
) -> usize {
    let mut lg = logits[..VOCAB_PAD].to_vec();
    if rep_pen > 1.0001 && !recent.is_empty() {
        let mut seen = [false; 256];
        for &b in recent.iter().rev().take(96) {
            if !seen[b as usize] {
                seen[b as usize] = true;
                let v = &mut lg[b as usize];
                if *v > 0.0 {
                    *v /= rep_pen;
                } else {
                    *v *= rep_pen;
                }
            }
        }
    }
    UTF8_DFA_257.mask_logits_272(dfa_state, &mut lg, allow_eos);

    if temp <= 1e-4 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in lg[..=EOS_TOKEN].iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i;
    }

    let inv_t = 1.0 / temp;
    let mut mx = f32::NEG_INFINITY;
    for &v in &lg[..=EOS_TOKEN] {
        if v.is_finite() && v * inv_t > mx {
            mx = v * inv_t;
        }
    }
    let mut items: Vec<(usize, f32)> = Vec::with_capacity(257);
    let mut sum = 0.0f32;
    for (i, &v) in lg[..=EOS_TOKEN].iter().enumerate() {
        if v.is_finite() {
            let p = (v * inv_t - mx).exp();
            items.push((i, p));
            sum += p;
        }
    }
    if sum <= 0.0 || items.is_empty() {
        return b' ' as usize;
    }
    for it in &mut items {
        it.1 /= sum;
    }
    if top_p < 0.999 {
        items.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &items {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        items.truncate(keep.max(1));
        let renorm: f32 = items.iter().map(|x| x.1).sum();
        for it in &mut items {
            it.1 /= renorm.max(1e-12);
        }
    }

    let r = rng.uniform_f32();
    let mut acc = 0.0f32;
    for &(idx, p) in &items {
        acc += p;
        if r <= acc {
            return idx;
        }
    }
    items.last().unwrap().0
}
