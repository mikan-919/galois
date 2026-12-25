#[allow(unused_imports)]
use super::*;

impl FlagshipTrunkBlock {
    pub(crate) fn backward(
        &self,
        dx_out: &Buf,
        tp: &TrunkBlockTape,
        g: &mut TrunkBlockGrads,
    ) -> Buf {
        let rows = tp.rows;
        let batch = tp.batch;
        let seq_len = tp.seq_len;
        let d = self.dim;
        let nh = self.n_heads;
        let hd = d / nh;

        let df2 = backend::rmsnorm_backward(
            &tp.f2,
            &self.post_norm2,
            dx_out,
            &mut g.post_norm2,
            rows,
            d,
            1e-6,
        );
        let dh2 = if let Some(ref u_b) = tp.u_bf16 {
            backend::ffn_relu2_nores_bwd_bf16_ex(
                &df2,
                &tp.h2,
                u_b,
                &self.ffn_w1,
                &self.ffn_w2,
                &mut g.ffn_w1,
                &mut g.ffn_w2,
                rows,
                d,
                self.ffn_d,
                g.bf16_heavy,
            )
        } else {
            let df_act = backend::linear_backward_opt_bf16g(
                &df2,
                tp.f_act.as_ref().unwrap(),
                &self.ffn_w2,
                &mut g.ffn_w2,
                rows,
                self.ffn_d,
                d,
                g.bf16_heavy,
            );
            let df1 = backend::relu2_backward(tp.f1.as_ref().unwrap(), &df_act);
            backend::linear_backward_opt_bf16g(
                &df1,
                &tp.h2,
                &self.ffn_w1,
                &mut g.ffn_w1,
                rows,
                d,
                self.ffn_d,
                g.bf16_heavy,
            )
        };
        let dx_mid_n =
            backend::rmsnorm_backward(&tp.x_mid, &self.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx_mid = backend::axpy(dx_out, &dx_mid_n, 1.0);

        let o_in_d = self.o_in_dim();
        let do_proj = backend::rmsnorm_backward(
            &tp.o_proj,
            &self.post_norm1,
            &dx_mid,
            &mut g.post_norm1,
            rows,
            d,
            1e-6,
        );
        let dy_comb = backend::linear_backward_opt_bf16g(
            &do_proj,
            &tp.y_comb,
            &self.o_w,
            &mut g.o_w,
            rows,
            o_in_d,
            d,
            g.bf16_heavy,
        );

        let dh1 = match &tp.mixer_tape {
            TrunkMixerTape::Swa {
                q_pre,
                k_pre,
                v_pre,
                q_attn,
                k_attn,
                o_attn,
                lse,
            } => {
                let (mut dq, mut dk, dv) = backend::online_sdpa_backward_batched(
                    q_attn,
                    k_attn,
                    v_pre,
                    o_attn,
                    &dy_comb,
                    lse,
                    batch,
                    seq_len,
                    nh,
                    hd,
                    Some(self.swa_win),
                );
                backend::rope_qk_backward_inplace_batched(
                    &mut dq, &mut dk, batch, seq_len, nh, hd, 0, 10000.0,
                );
                let dq_pre = backend::rmsnorm_backward(
                    q_pre,
                    self.swa_qn.as_ref().unwrap(),
                    &dq,
                    g.swa_qn.as_mut().unwrap(),
                    rows * nh,
                    hd,
                    1e-6,
                );
                let dk_pre = backend::rmsnorm_backward(
                    k_pre,
                    self.swa_kn.as_ref().unwrap(),
                    &dk,
                    g.swa_kn.as_mut().unwrap(),
                    rows * nh,
                    hd,
                    1e-6,
                );
                let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv, rows, d);
                backend::linear_backward_opt_bf16g(
                    &dqkv,
                    &tp.h1,
                    self.swa_qkv.as_ref().unwrap(),
                    g.swa_qkv.as_mut().unwrap(),
                    rows,
                    d,
                    3 * d,
                    g.bf16_heavy,
                )
            }
            TrunkMixerTape::SwaSpin {
                q_pre,
                k_pre,
                v_pre,
                q_n,
                k_n,
                q_sp,
                k_sp,
                v_sp,
                o_attn,
                lse,
                conn_tape,
            } => {
                let do_attn = backend::spin_o_pullback_bwd_pre(
                    &dy_comb,
                    &conn_tape.spin_tape,
                    batch,
                    seq_len,
                    nh,
                    hd,
                );
                let (dq_sp, dk_sp, dv_sp) = backend::online_sdpa_backward_batched(
                    q_sp,
                    k_sp,
                    v_sp,
                    o_attn,
                    &do_attn,
                    lse,
                    batch,
                    seq_len,
                    nh,
                    hd,
                    Some(self.swa_win),
                );
                let sc = self.spin_conn.as_ref().unwrap();
                let (dq_n, dk_n, dv_pre, dh1_sp) = sc.bwd(
                    &tp.h1,
                    q_n,
                    k_n,
                    v_pre,
                    o_attn,
                    &dy_comb,
                    conn_tape,
                    &dq_sp,
                    &dk_sp,
                    &dv_sp,
                    g.spin_conv_w.as_mut().unwrap(),
                    g.spin_conv_scale.as_mut().unwrap(),
                    g.spin_w_omega.as_mut().unwrap(),
                    batch,
                    seq_len,
                    d,
                    nh,
                    hd,
                    10000.0,
                    true,
                    1.0,
                );
                let dq_pre = backend::rmsnorm_backward(
                    q_pre,
                    self.swa_qn.as_ref().unwrap(),
                    &dq_n,
                    g.swa_qn.as_mut().unwrap(),
                    rows * nh,
                    hd,
                    1e-6,
                );
                let dk_pre = backend::rmsnorm_backward(
                    k_pre,
                    self.swa_kn.as_ref().unwrap(),
                    &dk_n,
                    g.swa_kn.as_mut().unwrap(),
                    rows * nh,
                    hd,
                    1e-6,
                );
                let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv_pre, rows, d);
                let dh1_qkv = backend::linear_backward_opt_bf16g(
                    &dqkv,
                    &tp.h1,
                    self.swa_qkv.as_ref().unwrap(),
                    g.swa_qkv.as_mut().unwrap(),
                    rows,
                    d,
                    3 * d,
                    g.bf16_heavy,
                );
                backend::axpy(&dh1_qkv, &dh1_sp, 1.0)
            }
            TrunkMixerTape::PureSpinMesKv {
                d_kv,
                h_kv,
                hd_kv,
                q_pre_kv,
                k_pre_kv,
                v_pre_kv,
                q_norm_kv,
                k_norm_kv,
                ks_logit,
                k_ks_kv,
                q_sp_kv,
                k_sp_kv,
                v_sp_kv,
                beta_kv_raw,
                gloc_kv,
                gglb_kv,
                o_swa_kv,
                lse_swa_kv,
                o_lm_kv,
                lse_lm_kv,
                mes_tape,
                y_kv_gauge,
                conn_tape,
            } => {
                let dy_gauge = backend::spin_o_pullback_bwd_pre(
                    &dy_comb,
                    &conn_tape.spin_tape,
                    batch,
                    seq_len,
                    *h_kv,
                    *hd_kv,
                );
                let (o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                    o_swa_kv, lse_swa_kv, o_lm_kv, lse_lm_kv, gloc_kv, gglb_kv, &dy_gauge, batch,
                    seq_len, *h_kv, *hd_kv,
                );
                let (dq_swa, mut dk_sp_g, mut dv_sp_g) = backend::online_sdpa_backward_batched(
                    q_sp_kv,
                    k_sp_kv,
                    v_sp_kv,
                    &o_union,
                    &do_swa,
                    lse_swa_kv,
                    batch,
                    seq_len,
                    *h_kv,
                    *hd_kv,
                    Some(self.chunk_kv),
                );
                let (dq_mes, dbeta_kv_raw) = backend::mes_kv_bwd(
                    q_sp_kv,
                    k_sp_kv,
                    v_sp_kv,
                    beta_kv_raw,
                    mes_tape,
                    &o_union,
                    &do_lm,
                    lse_lm_kv,
                    &mut dk_sp_g,
                    &mut dv_sp_g,
                    batch,
                    seq_len,
                    *h_kv,
                    *hd_kv,
                );
                let dq_sp_g = backend::axpy(&dq_swa, &dq_mes, 1.0);

                let sc = self.spin_conn.as_ref().unwrap();
                let (mut dq_norm_kv_g, dk_ks_g, dv_kv_g, dh1_sp) = sc.bwd(
                    &tp.h1,
                    q_norm_kv,
                    k_ks_kv,
                    v_pre_kv,
                    y_kv_gauge,
                    &dy_comb,
                    conn_tape,
                    &dq_sp_g,
                    &dk_sp_g,
                    &dv_sp_g,
                    g.spin_conv_w.as_mut().unwrap(),
                    g.spin_conv_scale.as_mut().unwrap(),
                    g.spin_w_omega.as_mut().unwrap(),
                    batch,
                    seq_len,
                    d,
                    *h_kv,
                    *hd_kv,
                    10000.0,
                    false,
                    0.50,
                );
                let mut dk_norm_kv_g = Buf::zeros(k_norm_kv.len());
                let dks_logit = backend::mes_key_shift_bwd(
                    k_norm_kv,
                    q_norm_kv,
                    ks_logit,
                    &dk_ks_g,
                    &mut dk_norm_kv_g,
                    &mut dq_norm_kv_g,
                    batch,
                    seq_len,
                    *h_kv,
                    *hd_kv,
                );
                let dq_pre_kv_g = backend::rmsnorm_backward(
                    q_pre_kv,
                    self.kv_qn.as_ref().unwrap(),
                    &dq_norm_kv_g,
                    g.kv_qn.as_mut().unwrap(),
                    rows * *h_kv,
                    *hd_kv,
                    1e-6,
                );
                let dk_pre_kv_g = backend::rmsnorm_backward(
                    k_pre_kv,
                    self.kv_kn.as_ref().unwrap(),
                    &dk_norm_kv_g,
                    g.kv_kn.as_mut().unwrap(),
                    rows * *h_kv,
                    *hd_kv,
                    1e-6,
                );

                let dh1_lin = if backend::is_fast_gemm() {
                    let mut dh = Buf::uninit(rows * d);
                    let mut wg = [
                        (
                            self.kv_qkv.as_ref().unwrap(),
                            g.kv_qkv.as_mut().unwrap(),
                            3 * *d_kv,
                        ),
                        (
                            self.kv_ks_w.as_ref().unwrap(),
                            g.kv_ks_w.as_mut().unwrap(),
                            *h_kv,
                        ),
                        (
                            self.kv_beta.as_ref().unwrap(),
                            g.kv_beta.as_mut().unwrap(),
                            *h_kv,
                        ),
                        (
                            self.kv_gloc.as_ref().unwrap(),
                            g.kv_gloc.as_mut().unwrap(),
                            *h_kv,
                        ),
                        (
                            self.kv_gglb.as_ref().unwrap(),
                            g.kv_gglb.as_mut().unwrap(),
                            *h_kv,
                        ),
                    ];
                    let douts = [
                        (&dq_pre_kv_g, *d_kv),
                        (&dk_pre_kv_g, *d_kv),
                        (&dv_kv_g, *d_kv),
                        (&dks_logit, *h_kv),
                        (&dbeta_kv_raw, *h_kv),
                        (&dgloc, *h_kv),
                        (&dgglb, *h_kv),
                    ];
                    let dw_mask = if g.bf16_heavy { 1u32 << 0 } else { 0u32 };
                    backend::multi_linear_bwd_bf16_ex(
                        &tp.h1, &mut wg, &douts, &mut dh, 0.0, rows, d, dw_mask,
                    );
                    dh
                } else {
                    let dqkv_kv_g =
                        backend::qkv_merge(&dq_pre_kv_g, &dk_pre_kv_g, &dv_kv_g, rows, *d_kv);
                    let mut dh1_acc = backend::linear_backward(
                        &dqkv_kv_g,
                        &tp.h1,
                        self.kv_qkv.as_ref().unwrap(),
                        g.kv_qkv.as_mut().unwrap(),
                        rows,
                        d,
                        3 * *d_kv,
                    );
                    for tmp in [
                        backend::linear_backward(
                            &dks_logit,
                            &tp.h1,
                            self.kv_ks_w.as_ref().unwrap(),
                            g.kv_ks_w.as_mut().unwrap(),
                            rows,
                            d,
                            *h_kv,
                        ),
                        backend::linear_backward(
                            &dbeta_kv_raw,
                            &tp.h1,
                            self.kv_beta.as_ref().unwrap(),
                            g.kv_beta.as_mut().unwrap(),
                            rows,
                            d,
                            *h_kv,
                        ),
                        backend::linear_backward(
                            &dgloc,
                            &tp.h1,
                            self.kv_gloc.as_ref().unwrap(),
                            g.kv_gloc.as_mut().unwrap(),
                            rows,
                            d,
                            *h_kv,
                        ),
                        backend::linear_backward(
                            &dgglb,
                            &tp.h1,
                            self.kv_gglb.as_ref().unwrap(),
                            g.kv_gglb.as_mut().unwrap(),
                            rows,
                            d,
                            *h_kv,
                        ),
                    ] {
                        dh1_acc = backend::axpy(&dh1_acc, &tmp, 1.0);
                    }
                    dh1_acc
                };
                backend::axpy(&dh1_lin, &dh1_sp, 1.0)
            }
            TrunkMixerTape::MesMoe {
                d_kv,
                h_kv,
                hd_kv,
                d_tpr,
                h_tpr,
                q_pre_kv,
                k_pre_kv,
                v_pre_kv,
                q_norm_kv,
                k_norm_kv,
                gloc_kv,
                gglb_kv,
                o_swa_kv,
                lse_swa_kv,
                o_lm_kv,
                lse_lm_kv,
                mes_tape,
                y_kv,
                kv_spin_saved,
                r1,
                r1_inv,
                r2,
                r2_inv,
                r1_sh,
                r1_sh_inv,
                gv_tpr,
                q1,
                q1_inv,
                q2,
                q2_inv,
                f,
                gamma,
                beta_tpr_raw,
                s_ckpt_tpr,
                y_tpr,
                probs4,
                beta_kv_routed,
            } => {
                let (dy_kv_buf, dy_tpr_buf) =
                    backend::moe4_split_dy(&dy_comb, probs4, rows, *d_kv, *h_kv, *d_tpr);

                let (
                    mut dq_norm_kv_g,
                    mut dk_norm_kv_g,
                    dv_kv_g,
                    dgloc,
                    dgglb,
                    dbeta_kv_routed,
                    dh1_sp_opt,
                ) = if let Some((q_sp, k_sp, v_sp, y_gauge, conn_tape)) = kv_spin_saved {
                    let dy_gauge = backend::spin_o_pullback_bwd_pre(
                        &dy_kv_buf,
                        &conn_tape.spin_tape,
                        batch,
                        seq_len,
                        *h_kv,
                        *hd_kv,
                    );
                    let (o_union, do_swa, do_lm, dgl, dgg) = backend::mes_lse_merge_bwd(
                        o_swa_kv, lse_swa_kv, o_lm_kv, lse_lm_kv, gloc_kv, gglb_kv, &dy_gauge,
                        batch, seq_len, *h_kv, *hd_kv,
                    );
                    let (dq_swa, mut dk_sp_g, mut dv_sp_g) = backend::online_sdpa_backward_batched(
                        q_sp,
                        k_sp,
                        v_sp,
                        &o_union,
                        &do_swa,
                        lse_swa_kv,
                        batch,
                        seq_len,
                        *h_kv,
                        *hd_kv,
                        Some(self.chunk_kv),
                    );
                    let (dq_mes, dbeta_r) = backend::mes_kv_bwd(
                        q_sp,
                        k_sp,
                        v_sp,
                        beta_kv_routed,
                        mes_tape,
                        &o_union,
                        &do_lm,
                        lse_lm_kv,
                        &mut dk_sp_g,
                        &mut dv_sp_g,
                        batch,
                        seq_len,
                        *h_kv,
                        *hd_kv,
                    );
                    let dq_sp_g = backend::axpy(&dq_swa, &dq_mes, 1.0);
                    let sc = self.spin_conn.as_ref().unwrap();
                    let (dqn, dkn, dvr, dh1_sp) = sc.bwd(
                        &tp.h1,
                        q_norm_kv,
                        k_norm_kv,
                        v_pre_kv,
                        y_gauge,
                        &dy_kv_buf,
                        conn_tape,
                        &dq_sp_g,
                        &dk_sp_g,
                        &dv_sp_g,
                        g.spin_conv_w.as_mut().unwrap(),
                        g.spin_conv_scale.as_mut().unwrap(),
                        g.spin_w_omega.as_mut().unwrap(),
                        batch,
                        seq_len,
                        d,
                        *h_kv,
                        *hd_kv,
                        10000.0,
                        false,
                        0.50,
                    );
                    (dqn, dkn, dvr, dgl, dgg, dbeta_r, Some(dh1_sp))
                } else {
                    let (o_union, do_swa, do_lm, dgl, dgg) = backend::mes_lse_merge_bwd(
                        o_swa_kv, lse_swa_kv, o_lm_kv, lse_lm_kv, gloc_kv, gglb_kv, &dy_kv_buf,
                        batch, seq_len, *h_kv, *hd_kv,
                    );
                    let (dq_swa, mut dkn, mut dvr) = backend::online_sdpa_backward_batched(
                        q_norm_kv,
                        k_norm_kv,
                        v_pre_kv,
                        &o_union,
                        &do_swa,
                        lse_swa_kv,
                        batch,
                        seq_len,
                        *h_kv,
                        *hd_kv,
                        Some(self.chunk_kv),
                    );
                    let (dq_mes, dbeta_r) = backend::mes_kv_bwd(
                        q_norm_kv,
                        k_norm_kv,
                        v_pre_kv,
                        beta_kv_routed,
                        mes_tape,
                        &o_union,
                        &do_lm,
                        lse_lm_kv,
                        &mut dkn,
                        &mut dvr,
                        batch,
                        seq_len,
                        *h_kv,
                        *hd_kv,
                    );
                    let dqn = backend::axpy(&dq_swa, &dq_mes, 1.0);
                    (dqn, dkn, dvr, dgl, dgg, dbeta_r, None)
                };

                let (dr1_eff_g, dr2_g, mut dq1_g, dq2_g, df_g, dgam_g, dbeta_tpr_raw) =
                    backend::tri_delta_tpr_bwd(
                        r1_sh,
                        r2,
                        q1,
                        q2,
                        f,
                        gamma,
                        beta_tpr_raw,
                        s_ckpt_tpr,
                        &dy_tpr_buf,
                        batch,
                        seq_len,
                        *h_tpr,
                    );

                let dz_fam = backend::moe4_router_bwd(
                    &dy_comb,
                    y_kv,
                    y_tpr,
                    probs4,
                    k_norm_kv,
                    q_norm_kv,
                    q1,
                    &dbeta_kv_routed,
                    self.r_wkv_sh.as_ref().unwrap(),
                    self.r_wtpr_sh.as_ref().unwrap(),
                    g.r_bfam.as_mut().unwrap(),
                    g.r_wkv_sh.as_mut().unwrap(),
                    g.r_wtpr_sh.as_mut().unwrap(),
                    &mut dq_norm_kv_g,
                    &mut dk_norm_kv_g,
                    &mut dq1_g,
                    rows,
                    *d_kv,
                    *h_kv,
                    *d_tpr,
                );

                let dq_pre_kv_g = backend::rmsnorm_backward(
                    q_pre_kv,
                    self.kv_qn.as_ref().unwrap(),
                    &dq_norm_kv_g,
                    g.kv_qn.as_mut().unwrap(),
                    rows * *h_kv,
                    *hd_kv,
                    1e-6,
                );
                let dk_pre_kv_g = backend::rmsnorm_backward(
                    k_pre_kv,
                    self.kv_kn.as_ref().unwrap(),
                    &dk_norm_kv_g,
                    g.kv_kn.as_mut().unwrap(),
                    rows * *h_kv,
                    *hd_kv,
                    1e-6,
                );
                let (dr1_n, dgv_tpr) = backend::qaks_swiglu_bwd_accum(
                    r1, q1, r1_sh, r1_sh_inv, gv_tpr, None, &dr1_eff_g, &mut dq1_g, None, batch,
                    seq_len, *h_tpr,
                );
                let (dproj_tpr, dgates_tpr) = backend::tpr_prep_bwd(
                    r1,
                    r1_inv,
                    r2,
                    r2_inv,
                    q1,
                    q1_inv,
                    q2,
                    q2_inv,
                    gamma,
                    beta_tpr_raw,
                    &dr1_n,
                    &dr2_g,
                    &dq1_g,
                    &dq2_g,
                    &df_g,
                    &dgam_g,
                    &dbeta_tpr_raw,
                    rows,
                    *h_tpr,
                    1,
                    0,
                );

                let dh1_lin = if backend::is_fast_gemm() {
                    let mut dh = Buf::uninit(rows * d);
                    let mut wg = [
                        (
                            self.kv_qkv.as_ref().unwrap(),
                            g.kv_qkv.as_mut().unwrap(),
                            3 * *d_kv,
                        ),
                        (
                            self.kv_beta.as_ref().unwrap(),
                            g.kv_beta.as_mut().unwrap(),
                            *h_kv,
                        ),
                        (
                            self.kv_gloc.as_ref().unwrap(),
                            g.kv_gloc.as_mut().unwrap(),
                            *h_kv,
                        ),
                        (
                            self.kv_gglb.as_ref().unwrap(),
                            g.kv_gglb.as_mut().unwrap(),
                            *h_kv,
                        ),
                        (
                            self.tpr_main.as_ref().unwrap(),
                            g.tpr_main.as_mut().unwrap(),
                            5 * *d_tpr,
                        ),
                        (
                            self.tpr_gates.as_ref().unwrap(),
                            g.tpr_gates.as_mut().unwrap(),
                            2 * *h_tpr,
                        ),
                        (
                            self.tpr_qaks.as_ref().unwrap(),
                            g.tpr_qaks.as_mut().unwrap(),
                            2 * *h_tpr,
                        ),
                        (self.r_wfam.as_ref().unwrap(), g.r_wfam.as_mut().unwrap(), 1),
                    ];
                    let douts = [
                        (&dq_pre_kv_g, *d_kv),
                        (&dk_pre_kv_g, *d_kv),
                        (&dv_kv_g, *d_kv),
                        (&dbeta_kv_routed, *h_kv),
                        (&dgloc, *h_kv),
                        (&dgglb, *h_kv),
                        (&dproj_tpr, 5 * *d_tpr),
                        (&dgates_tpr, 2 * *h_tpr),
                        (&dgv_tpr, 2 * *h_tpr),
                        (&dz_fam, 1),
                    ];
                    let dw_mask = if g.bf16_heavy {
                        (1u32 << 0) | (1u32 << 4)
                    } else {
                        0u32
                    };
                    backend::multi_linear_bwd_bf16_ex(
                        &tp.h1, &mut wg, &douts, &mut dh, 0.0, rows, d, dw_mask,
                    );
                    dh
                } else {
                    let dqkv_kv_g =
                        backend::qkv_merge(&dq_pre_kv_g, &dk_pre_kv_g, &dv_kv_g, rows, *d_kv);
                    let mut dh1_acc = backend::linear_backward(
                        &dqkv_kv_g,
                        &tp.h1,
                        self.kv_qkv.as_ref().unwrap(),
                        g.kv_qkv.as_mut().unwrap(),
                        rows,
                        d,
                        3 * *d_kv,
                    );
                    for tmp in [
                        backend::linear_backward(
                            &dbeta_kv_routed,
                            &tp.h1,
                            self.kv_beta.as_ref().unwrap(),
                            g.kv_beta.as_mut().unwrap(),
                            rows,
                            d,
                            *h_kv,
                        ),
                        backend::linear_backward(
                            &dgloc,
                            &tp.h1,
                            self.kv_gloc.as_ref().unwrap(),
                            g.kv_gloc.as_mut().unwrap(),
                            rows,
                            d,
                            *h_kv,
                        ),
                        backend::linear_backward(
                            &dgglb,
                            &tp.h1,
                            self.kv_gglb.as_ref().unwrap(),
                            g.kv_gglb.as_mut().unwrap(),
                            rows,
                            d,
                            *h_kv,
                        ),
                        backend::linear_backward(
                            &dproj_tpr,
                            &tp.h1,
                            self.tpr_main.as_ref().unwrap(),
                            g.tpr_main.as_mut().unwrap(),
                            rows,
                            d,
                            5 * *d_tpr,
                        ),
                        backend::linear_backward(
                            &dgates_tpr,
                            &tp.h1,
                            self.tpr_gates.as_ref().unwrap(),
                            g.tpr_gates.as_mut().unwrap(),
                            rows,
                            d,
                            2 * *h_tpr,
                        ),
                        backend::linear_backward(
                            &dgv_tpr,
                            &tp.h1,
                            self.tpr_qaks.as_ref().unwrap(),
                            g.tpr_qaks.as_mut().unwrap(),
                            rows,
                            d,
                            2 * *h_tpr,
                        ),
                        backend::linear_backward(
                            &dz_fam,
                            &tp.h1,
                            self.r_wfam.as_ref().unwrap(),
                            g.r_wfam.as_mut().unwrap(),
                            rows,
                            d,
                            1,
                        ),
                    ] {
                        dh1_acc = backend::axpy(&dh1_acc, &tmp, 1.0);
                    }
                    dh1_acc
                };
                if let Some(ref dh1_sp) = dh1_sp_opt {
                    backend::axpy(&dh1_lin, dh1_sp, 1.0)
                } else {
                    dh1_lin
                }
            }
        };

        let dx_in_n =
            backend::rmsnorm_backward(&tp.x_in, &self.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx_mid, &dx_in_n, 1.0)
    }
}

pub(crate) enum TrunkMixerTape {
    Swa {
        q_pre: Buf,
        k_pre: Buf,
        v_pre: Buf,
        q_attn: Buf,
        k_attn: Buf,
        o_attn: Buf,
        lse: Buf,
    },
    SwaSpin {
        q_pre: Buf,
        k_pre: Buf,
        v_pre: Buf,
        q_n: Buf,
        k_n: Buf,
        q_sp: Buf,
        k_sp: Buf,
        v_sp: Buf,
        o_attn: Buf,
        lse: Buf,
        conn_tape: SpinTrunkConnTape,
    },
    PureSpinMesKv {
        d_kv: usize,
        h_kv: usize,
        hd_kv: usize,
        q_pre_kv: Buf,
        k_pre_kv: Buf,
        v_pre_kv: Buf,
        q_norm_kv: Buf,
        k_norm_kv: Buf,
        ks_logit: Buf,
        k_ks_kv: Buf,
        q_sp_kv: Buf,
        k_sp_kv: Buf,
        v_sp_kv: Buf,
        beta_kv_raw: Buf,
        gloc_kv: Buf,
        gglb_kv: Buf,
        o_swa_kv: Buf,
        lse_swa_kv: Buf,
        o_lm_kv: Buf,
        lse_lm_kv: Buf,
        mes_tape: MesKvTape,
        y_kv_gauge: Buf,
        conn_tape: SpinTrunkConnTape,
    },
    MesMoe {
        d_kv: usize,
        h_kv: usize,
        hd_kv: usize,
        d_tpr: usize,
        h_tpr: usize,
        q_pre_kv: Buf,
        k_pre_kv: Buf,
        v_pre_kv: Buf,
        q_norm_kv: Buf,
        k_norm_kv: Buf,
        gloc_kv: Buf,
        gglb_kv: Buf,
        o_swa_kv: Buf,
        lse_swa_kv: Buf,
        o_lm_kv: Buf,
        lse_lm_kv: Buf,
        mes_tape: MesKvTape,
        y_kv: Buf,
        kv_spin_saved: Option<(Buf, Buf, Buf, Buf, SpinTrunkConnTape)>,
        r1: Buf,
        r1_inv: Buf,
        r2: Buf,
        r2_inv: Buf,
        r1_sh: Buf,
        r1_sh_inv: Buf,
        gv_tpr: Buf,
        q1: Buf,
        q1_inv: Buf,
        q2: Buf,
        q2_inv: Buf,
        f: Buf,
        gamma: Buf,
        beta_tpr_raw: Buf,
        s_ckpt_tpr: Buf,
        y_tpr: Buf,
        probs4: Buf,
        beta_kv_routed: Buf,
    },
}

pub(crate) struct TrunkBlockTape {
    pub(crate) rows: usize,
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
    pub(crate) x_in: Buf,
    pub(crate) h1: Buf,
    pub(crate) mixer_tape: TrunkMixerTape,
    pub(crate) y_comb: Buf,
    pub(crate) o_proj: Buf,
    pub(crate) x_mid: Buf,
    pub(crate) h2: Buf,
    pub(crate) u_bf16: Option<Buf>,
    pub(crate) f1: Option<Buf>,
    pub(crate) f_act: Option<Buf>,
    pub(crate) f2: Buf,
}

pub(crate) struct TrunkBlockGrads {
    pub(crate) bf16_heavy: bool,
    pub(crate) norm1: Buf,
    pub(crate) post_norm1: Buf,
    pub(crate) norm2: Buf,
    pub(crate) post_norm2: Buf,
    pub(crate) swa_qkv: Option<Buf>,
    pub(crate) swa_qn: Option<Buf>,
    pub(crate) swa_kn: Option<Buf>,
    pub(crate) kv_ks_w: Option<Buf>,
    pub(crate) kv_qkv: Option<Buf>,
    pub(crate) kv_qn: Option<Buf>,
    pub(crate) kv_kn: Option<Buf>,
    pub(crate) kv_beta: Option<Buf>,
    pub(crate) kv_gloc: Option<Buf>,
    pub(crate) kv_gglb: Option<Buf>,
    pub(crate) tpr_main: Option<Buf>,
    pub(crate) tpr_gates: Option<Buf>,
    pub(crate) tpr_qaks: Option<Buf>,
    pub(crate) r_wfam: Option<Buf>,
    pub(crate) r_bfam: Option<Buf>,
    pub(crate) r_wkv_sh: Option<Buf>,
    pub(crate) r_wtpr_sh: Option<Buf>,
    pub(crate) spin_conv_w: Option<Buf>,
    pub(crate) spin_conv_scale: Option<Buf>,
    pub(crate) spin_w_omega: Option<Buf>,
    pub(crate) o_w: Buf,
    pub(crate) ffn_w1: Buf,
    pub(crate) ffn_w2: Buf,
}

impl TrunkBlockGrads {
    pub(crate) fn new_ex(b: &FlagshipTrunkBlock, bf16_heavy: bool) -> Self {
        let zb = |opt: &Option<Buf>| opt.as_ref().map(|x| Buf::zeros(x.len()));
        let zb_h = |opt: &Option<Buf>| {
            opt.as_ref().map(|x| {
                Buf::zeros(if bf16_heavy {
                    (x.len() + 1) / 2
                } else {
                    x.len()
                })
            })
        };
        let z_h = |n: usize| Buf::zeros(if bf16_heavy { (n + 1) / 2 } else { n });
        let (spin_conv_w, spin_conv_scale, spin_w_omega) = if let Some(ref sc) = b.spin_conn {
            (
                Some(Buf::zeros(sc.conv_w.len())),
                Some(Buf::zeros(sc.conv_scale.len())),
                Some(Buf::zeros(sc.w_omega.len())),
            )
        } else {
            (None, None, None)
        };
        Self {
            bf16_heavy,
            norm1: Buf::zeros(b.norm1.len()),
            post_norm1: Buf::zeros(b.post_norm1.len()),
            norm2: Buf::zeros(b.norm2.len()),
            post_norm2: Buf::zeros(b.post_norm2.len()),
            swa_qkv: zb_h(&b.swa_qkv),
            swa_qn: zb(&b.swa_qn),
            swa_kn: zb(&b.swa_kn),
            kv_ks_w: zb(&b.kv_ks_w),
            kv_qkv: zb_h(&b.kv_qkv),
            kv_qn: zb(&b.kv_qn),
            kv_kn: zb(&b.kv_kn),
            kv_beta: zb(&b.kv_beta),
            kv_gloc: zb(&b.kv_gloc),
            kv_gglb: zb(&b.kv_gglb),
            tpr_main: zb_h(&b.tpr_main),
            tpr_gates: zb(&b.tpr_gates),
            tpr_qaks: zb(&b.tpr_qaks),
            r_wfam: zb(&b.r_wfam),
            r_bfam: zb(&b.r_bfam),
            r_wkv_sh: zb(&b.r_wkv_sh),
            r_wtpr_sh: zb(&b.r_wtpr_sh),
            spin_conv_w,
            spin_conv_scale,
            spin_w_omega,
            o_w: z_h(b.o_w.len()),
            ffn_w1: z_h(b.ffn_w1.len()),
            ffn_w2: z_h(b.ffn_w2.len()),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn push_norm_descs(
        &self,
        b: &FlagshipTrunkBlock,
        ptrs: &mut Vec<*const f32>,
        lens: &mut Vec<i32>,
    ) {
        let p_f32 = |buf: &Buf, ptrs: &mut Vec<*const f32>, lens: &mut Vec<i32>| {
            ptrs.push(buf.as_ptr());
            lens.push(buf.len() as i32);
        };
        let p_h = |buf: &Buf, true_n: usize, ptrs: &mut Vec<*const f32>, lens: &mut Vec<i32>| {
            ptrs.push(buf.as_ptr());
            lens.push(if self.bf16_heavy {
                -(true_n as i32)
            } else {
                buf.len() as i32
            });
        };
        for x in [&self.norm1, &self.post_norm1, &self.norm2, &self.post_norm2] {
            p_f32(x, ptrs, lens);
        }
        if let (Some(g), Some(w)) = (&self.swa_qkv, &b.swa_qkv) {
            p_h(g, w.len(), ptrs, lens);
        }
        for opt in [
            &self.swa_qn,
            &self.swa_kn,
            &self.kv_ks_w,
            &self.kv_qn,
            &self.kv_kn,
            &self.kv_beta,
            &self.kv_gloc,
            &self.kv_gglb,
            &self.tpr_gates,
            &self.tpr_qaks,
            &self.r_wfam,
            &self.r_bfam,
            &self.r_wkv_sh,
            &self.r_wtpr_sh,
            &self.spin_conv_w,
            &self.spin_conv_scale,
            &self.spin_w_omega,
        ] {
            if let Some(ref x) = opt {
                p_f32(x, ptrs, lens);
            }
        }
        if let (Some(g), Some(w)) = (&self.kv_qkv, &b.kv_qkv) {
            p_h(g, w.len(), ptrs, lens);
        }
        if let (Some(g), Some(w)) = (&self.tpr_main, &b.tpr_main) {
            p_h(g, w.len(), ptrs, lens);
        }
        p_h(&self.o_w, b.o_w.len(), ptrs, lens);
        p_h(&self.ffn_w1, b.ffn_w1.len(), ptrs, lens);
        p_h(&self.ffn_w2, b.ffn_w2.len(), ptrs, lens);
    }

    #[allow(dead_code)]
    pub(crate) fn zero_fill(&mut self) {
        self.norm1.zero_fill();
        self.post_norm1.zero_fill();
        self.norm2.zero_fill();
        self.post_norm2.zero_fill();
        for opt in [
            &mut self.swa_qkv,
            &mut self.swa_qn,
            &mut self.swa_kn,
            &mut self.kv_ks_w,
            &mut self.kv_qkv,
            &mut self.kv_qn,
            &mut self.kv_kn,
            &mut self.kv_beta,
            &mut self.kv_gloc,
            &mut self.kv_gglb,
            &mut self.tpr_main,
            &mut self.tpr_gates,
            &mut self.tpr_qaks,
            &mut self.r_wfam,
            &mut self.r_bfam,
            &mut self.r_wkv_sh,
            &mut self.r_wtpr_sh,
            &mut self.spin_conv_w,
            &mut self.spin_conv_scale,
            &mut self.spin_w_omega,
        ] {
            if let Some(ref mut x) = opt {
                x.zero_fill();
            }
        }
        self.o_w.zero_fill();
        self.ffn_w1.zero_fill();
        self.ffn_w2.zero_fill();
    }

    pub(crate) fn collect<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.extend([&self.norm1, &self.post_norm1, &self.norm2, &self.post_norm2]);
        for opt in [
            &self.swa_qkv,
            &self.swa_qn,
            &self.swa_kn,
            &self.kv_ks_w,
            &self.kv_qkv,
            &self.kv_qn,
            &self.kv_kn,
            &self.kv_beta,
            &self.kv_gloc,
            &self.kv_gglb,
            &self.tpr_main,
            &self.tpr_gates,
            &self.tpr_qaks,
            &self.r_wfam,
            &self.r_bfam,
            &self.r_wkv_sh,
            &self.r_wtpr_sh,
            &self.spin_conv_w,
            &self.spin_conv_scale,
            &self.spin_w_omega,
        ] {
            if let Some(ref x) = opt {
                out.push(x);
            }
        }
        out.extend([&self.o_w, &self.ffn_w1, &self.ffn_w2]);
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn collect_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.extend([
            &mut self.norm1,
            &mut self.post_norm1,
            &mut self.norm2,
            &mut self.post_norm2,
        ]);
        for opt in [
            &mut self.swa_qkv,
            &mut self.swa_qn,
            &mut self.swa_kn,
            &mut self.kv_ks_w,
            &mut self.kv_qkv,
            &mut self.kv_qn,
            &mut self.kv_kn,
            &mut self.kv_beta,
            &mut self.kv_gloc,
            &mut self.kv_gglb,
            &mut self.tpr_main,
            &mut self.tpr_gates,
            &mut self.tpr_qaks,
            &mut self.r_wfam,
            &mut self.r_bfam,
            &mut self.r_wkv_sh,
            &mut self.r_wtpr_sh,
            &mut self.spin_conv_w,
            &mut self.spin_conv_scale,
            &mut self.spin_w_omega,
        ] {
            if let Some(ref mut x) = opt {
                out.push(x);
            }
        }
        out.extend([&mut self.o_w, &mut self.ffn_w1, &mut self.ffn_w2]);
    }
}

pub(crate) struct TrunkBlockOpt {
    pub(crate) norm1: Opt1D,
    pub(crate) post_norm1: Opt1D,
    pub(crate) norm2: Opt1D,
    pub(crate) post_norm2: Opt1D,
    pub(crate) swa_qkv: Option<Opt2D>,
    pub(crate) swa_qn: Option<Opt1D>,
    pub(crate) swa_kn: Option<Opt1D>,
    pub(crate) kv_ks_w: Option<Opt2D>,
    pub(crate) kv_qkv: Option<Opt2D>,
    pub(crate) kv_qn: Option<Opt1D>,
    pub(crate) kv_kn: Option<Opt1D>,
    pub(crate) kv_beta: Option<Opt2D>,
    pub(crate) kv_gloc: Option<Opt2D>,
    pub(crate) kv_gglb: Option<Opt2D>,
    pub(crate) tpr_main: Option<Opt2D>,
    pub(crate) tpr_gates: Option<Opt2D>,
    pub(crate) tpr_qaks: Option<Opt2D>,
    pub(crate) r_wfam: Option<Opt1D>,
    pub(crate) r_bfam: Option<Opt1D>,
    pub(crate) r_wkv_sh: Option<Opt1D>,
    pub(crate) r_wtpr_sh: Option<Opt1D>,
    pub(crate) spin_conv_w: Option<Opt1D>,
    pub(crate) spin_conv_scale: Option<Opt1D>,
    pub(crate) spin_w_omega: Option<Opt2D>,
    pub(crate) o_w: Opt2D,
    pub(crate) ffn_w1: Opt2D,
    pub(crate) ffn_w2: Opt2D,
}

impl TrunkBlockOpt {
    pub(crate) fn new(b: &FlagshipTrunkBlock, use_nm: bool) -> Self {
        let d = b.dim;
        let hd = d / b.n_heads;
        let o_in_d = b.o_in_dim();
        let (spin_conv_w, spin_conv_scale, spin_w_omega) = if let Some(ref sc) = b.spin_conn {
            (
                Some(Opt1D::new(sc.conv_w.len())),
                Some(Opt1D::new(sc.conv_scale.len())),
                Some(Opt2D::new(sc.omega_dim, d, false)),
            )
        } else {
            (None, None, None)
        };
        if !b.is_moe {
            return Self {
                norm1: Opt1D::new(d),
                post_norm1: Opt1D::new(d),
                norm2: Opt1D::new(d),
                post_norm2: Opt1D::new(d),
                swa_qkv: Some(Opt2D::new(3 * d, d, use_nm)),
                swa_qn: Some(Opt1D::new(hd)),
                swa_kn: Some(Opt1D::new(hd)),
                kv_ks_w: None,
                kv_qkv: None,
                kv_qn: None,
                kv_kn: None,
                kv_beta: None,
                kv_gloc: None,
                kv_gglb: None,
                tpr_main: None,
                tpr_gates: None,
                tpr_qaks: None,
                r_wfam: None,
                r_bfam: None,
                r_wkv_sh: None,
                r_wtpr_sh: None,
                spin_conv_w,
                spin_conv_scale,
                spin_w_omega,
                o_w: Opt2D::new(d, o_in_d, use_nm),
                ffn_w1: Opt2D::new(b.ffn_d, d, use_nm),
                ffn_w2: Opt2D::new(d, b.ffn_d, use_nm),
            };
        }
        let d_kv = d;
        let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 {
            64
        } else {
            32
        };
        let h_kv = d_kv / hd_kv;
        if b.mem_kind == 2 {
            return Self {
                norm1: Opt1D::new(d),
                post_norm1: Opt1D::new(d),
                norm2: Opt1D::new(d),
                post_norm2: Opt1D::new(d),
                swa_qkv: None,
                swa_qn: None,
                swa_kn: None,
                kv_ks_w: Some(Opt2D::new(h_kv, d, false)),
                kv_qkv: Some(Opt2D::new(3 * d_kv, d, use_nm)),
                kv_qn: Some(Opt1D::new(hd_kv)),
                kv_kn: Some(Opt1D::new(hd_kv)),
                kv_beta: Some(Opt2D::new(h_kv, d, false)),
                kv_gloc: Some(Opt2D::new(h_kv, d, false)),
                kv_gglb: Some(Opt2D::new(h_kv, d, false)),
                tpr_main: None,
                tpr_gates: None,
                tpr_qaks: None,
                r_wfam: None,
                r_bfam: None,
                r_wkv_sh: None,
                r_wtpr_sh: None,
                spin_conv_w,
                spin_conv_scale,
                spin_w_omega,
                o_w: Opt2D::new(d, o_in_d, use_nm),
                ffn_w1: Opt2D::new(b.ffn_d, d, use_nm),
                ffn_w2: Opt2D::new(d, b.ffn_d, use_nm),
            };
        }
        let d_tpr = d / 2;
        let h_tpr = d_tpr / 16;
        Self {
            norm1: Opt1D::new(d),
            post_norm1: Opt1D::new(d),
            norm2: Opt1D::new(d),
            post_norm2: Opt1D::new(d),
            swa_qkv: None,
            swa_qn: None,
            swa_kn: None,
            kv_ks_w: None,
            kv_qkv: Some(Opt2D::new(3 * d_kv, d, use_nm)),
            kv_qn: Some(Opt1D::new(hd_kv)),
            kv_kn: Some(Opt1D::new(hd_kv)),
            kv_beta: Some(Opt2D::new(h_kv, d, false)),
            kv_gloc: Some(Opt2D::new(h_kv, d, false)),
            kv_gglb: Some(Opt2D::new(h_kv, d, false)),
            tpr_main: Some(Opt2D::new(5 * d_tpr, d, use_nm)),
            tpr_gates: Some(Opt2D::new(2 * h_tpr, d, false)),
            tpr_qaks: Some(Opt2D::new(2 * h_tpr, d, false)),
            r_wfam: Some(Opt1D::new(d)),
            r_bfam: Some(Opt1D::new(1)),
            r_wkv_sh: Some(Opt1D::new(d_kv / 2)),
            r_wtpr_sh: Some(Opt1D::new(d_tpr / 2)),
            spin_conv_w,
            spin_conv_scale,
            spin_w_omega,
            o_w: Opt2D::new(d, o_in_d, use_nm),
            ffn_w1: Opt2D::new(b.ffn_d, d, use_nm),
            ffn_w2: Opt2D::new(d, b.ffn_d, use_nm),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn step_non_batched(
        &mut self,
        b: &mut FlagshipTrunkBlock,
        g: &TrunkBlockGrads,
        lr: f32,
        wd: f32,
        s: usize,
        eff: f32,
        skip_batched_nm: bool,
    ) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        self.post_norm1
            .step(&mut b.post_norm1, &g.post_norm1, lr, 0.0, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        self.post_norm2
            .step(&mut b.post_norm2, &g.post_norm2, lr, 0.0, s, eff);

        if !b.is_moe {
            if !skip_batched_nm {
                self.swa_qkv.as_mut().unwrap().step(
                    b.swa_qkv.as_mut().unwrap(),
                    g.swa_qkv.as_ref().unwrap(),
                    lr,
                    wd,
                    s,
                    eff,
                );
                self.o_w.step(&mut b.o_w, &g.o_w, lr, wd, s, eff);
            }
            self.swa_qn.as_mut().unwrap().step(
                b.swa_qn.as_mut().unwrap(),
                g.swa_qn.as_ref().unwrap(),
                lr,
                0.0,
                s,
                eff,
            );
            self.swa_kn.as_mut().unwrap().step(
                b.swa_kn.as_mut().unwrap(),
                g.swa_kn.as_ref().unwrap(),
                lr,
                0.0,
                s,
                eff,
            );
        } else if b.mem_kind == 2 {
            if !skip_batched_nm {
                self.kv_qkv.as_mut().unwrap().step(
                    b.kv_qkv.as_mut().unwrap(),
                    g.kv_qkv.as_ref().unwrap(),
                    lr,
                    wd,
                    s,
                    eff,
                );
                self.o_w.step(&mut b.o_w, &g.o_w, lr, wd, s, eff);
            }
            self.kv_ks_w.as_mut().unwrap().step(
                b.kv_ks_w.as_mut().unwrap(),
                g.kv_ks_w.as_ref().unwrap(),
                lr,
                wd,
                s,
                eff,
            );
            self.kv_qn.as_mut().unwrap().step(
                b.kv_qn.as_mut().unwrap(),
                g.kv_qn.as_ref().unwrap(),
                lr,
                0.0,
                s,
                eff,
            );
            self.kv_kn.as_mut().unwrap().step(
                b.kv_kn.as_mut().unwrap(),
                g.kv_kn.as_ref().unwrap(),
                lr,
                0.0,
                s,
                eff,
            );
            self.kv_beta.as_mut().unwrap().step(
                b.kv_beta.as_mut().unwrap(),
                g.kv_beta.as_ref().unwrap(),
                lr,
                wd,
                s,
                eff,
            );
            self.kv_gloc.as_mut().unwrap().step(
                b.kv_gloc.as_mut().unwrap(),
                g.kv_gloc.as_ref().unwrap(),
                lr,
                wd,
                s,
                eff,
            );
            self.kv_gglb.as_mut().unwrap().step(
                b.kv_gglb.as_mut().unwrap(),
                g.kv_gglb.as_ref().unwrap(),
                lr,
                wd,
                s,
                eff,
            );
        } else {
            if !skip_batched_nm {
                self.kv_qkv.as_mut().unwrap().step(
                    b.kv_qkv.as_mut().unwrap(),
                    g.kv_qkv.as_ref().unwrap(),
                    lr,
                    wd,
                    s,
                    eff,
                );
                self.tpr_main.as_mut().unwrap().step(
                    b.tpr_main.as_mut().unwrap(),
                    g.tpr_main.as_ref().unwrap(),
                    lr,
                    wd,
                    s,
                    eff,
                );
                self.o_w.step(&mut b.o_w, &g.o_w, lr, wd, s, eff);
            }
            self.kv_qn.as_mut().unwrap().step(
                b.kv_qn.as_mut().unwrap(),
                g.kv_qn.as_ref().unwrap(),
                lr,
                0.0,
                s,
                eff,
            );
            self.kv_kn.as_mut().unwrap().step(
                b.kv_kn.as_mut().unwrap(),
                g.kv_kn.as_ref().unwrap(),
                lr,
                0.0,
                s,
                eff,
            );
            self.kv_beta.as_mut().unwrap().step(
                b.kv_beta.as_mut().unwrap(),
                g.kv_beta.as_ref().unwrap(),
                lr,
                wd,
                s,
                eff,
            );
            self.kv_gloc.as_mut().unwrap().step(
                b.kv_gloc.as_mut().unwrap(),
                g.kv_gloc.as_ref().unwrap(),
                lr,
                wd,
                s,
                eff,
            );
            self.kv_gglb.as_mut().unwrap().step(
                b.kv_gglb.as_mut().unwrap(),
                g.kv_gglb.as_ref().unwrap(),
                lr,
                wd,
                s,
                eff,
            );
            self.tpr_gates.as_mut().unwrap().step(
                b.tpr_gates.as_mut().unwrap(),
                g.tpr_gates.as_ref().unwrap(),
                lr,
                wd,
                s,
                eff,
            );
            self.tpr_qaks.as_mut().unwrap().step(
                b.tpr_qaks.as_mut().unwrap(),
                g.tpr_qaks.as_ref().unwrap(),
                lr,
                wd,
                s,
                eff,
            );
            self.r_wfam.as_mut().unwrap().step(
                b.r_wfam.as_mut().unwrap(),
                g.r_wfam.as_ref().unwrap(),
                lr * 4.0,
                0.0,
                s,
                eff,
            );
            self.r_bfam.as_mut().unwrap().step(
                b.r_bfam.as_mut().unwrap(),
                g.r_bfam.as_ref().unwrap(),
                lr * 4.0,
                0.0,
                s,
                eff,
            );
            self.r_wkv_sh.as_mut().unwrap().step(
                b.r_wkv_sh.as_mut().unwrap(),
                g.r_wkv_sh.as_ref().unwrap(),
                lr * 2.0,
                0.0,
                s,
                eff,
            );
            self.r_wtpr_sh.as_mut().unwrap().step(
                b.r_wtpr_sh.as_mut().unwrap(),
                g.r_wtpr_sh.as_ref().unwrap(),
                lr * 2.0,
                0.0,
                s,
                eff,
            );
        }

        if let Some(ref mut sc) = b.spin_conn {
            self.spin_conv_w.as_mut().unwrap().step(
                &mut sc.conv_w,
                g.spin_conv_w.as_ref().unwrap(),
                lr * 2.0,
                0.0,
                s,
                eff,
            );
            self.spin_conv_scale.as_mut().unwrap().step(
                &mut sc.conv_scale,
                g.spin_conv_scale.as_ref().unwrap(),
                lr,
                0.0,
                s,
                eff,
            );
            self.spin_w_omega.as_mut().unwrap().step(
                &mut sc.w_omega,
                g.spin_w_omega.as_ref().unwrap(),
                lr * 1.5,
                0.01,
                s,
                eff,
            );
        }

        if !skip_batched_nm {
            self.ffn_w1.step(&mut b.ffn_w1, &g.ffn_w1, lr, wd, s, eff);
            self.ffn_w2.step(&mut b.ffn_w2, &g.ffn_w2, lr, wd, s, eff);
        }
    }
}
