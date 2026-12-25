#[allow(unused_imports)]
use super::*;

impl WfMesMoeLayer {
    pub(crate) fn backward_seq(
        &mut self,
        dx_out: &Buf,
        tp: &WfMesLayerTape,
        accum_weights: bool,
    ) -> Buf {
        let d = self.d_model;
        let rows = tp.rows;
        let batch = tp.batch;
        let seq_len = tp.seq_len;
        let o_in_d = self.d_kv + self.d_tpr;

        if accum_weights {
            let df2 = backend::rmsnorm_backward(
                &tp.f2,
                &self.post_norm2.w,
                dx_out,
                &mut self.post_norm2.g,
                rows,
                d,
                1e-6,
            );
            let df_act = backend::linear_backward(
                &df2,
                &tp.f_act,
                &self.ffn_w2.w,
                &mut self.ffn_w2.g,
                rows,
                self.ffn_d,
                d,
            );
            let df1 = backend::relu2_backward(&tp.f1, &df_act);
            let dh2 = backend::linear_backward(
                &df1,
                &tp.h2,
                &self.ffn_w1.w,
                &mut self.ffn_w1.g,
                rows,
                d,
                self.ffn_d,
            );
            let dx_mid_n = backend::rmsnorm_backward(
                &tp.x_mid,
                &self.norm2.w,
                &dh2,
                &mut self.norm2.g,
                rows,
                d,
                1e-6,
            );
            let dx_mid = backend::axpy(dx_out, &dx_mid_n, 1.0);

            let do_proj = backend::rmsnorm_backward(
                &tp.o_proj,
                &self.post_norm1.w,
                &dx_mid,
                &mut self.post_norm1.g,
                rows,
                d,
                1e-6,
            );
            let dy_comb = backend::linear_backward(
                &do_proj,
                &tp.y_comb,
                &self.o_w.w,
                &mut self.o_w.g,
                rows,
                o_in_d,
                d,
            );

            let (dy_kv_buf, dy_tpr_buf) = backend::moe4_split_dy(
                &dy_comb, &tp.probs4, rows, self.d_kv, self.h_kv, self.d_tpr,
            );

            let (o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                &tp.o_swa_kv,
                &tp.lse_swa_kv,
                &tp.o_lm_kv,
                &tp.lse_lm_kv,
                &tp.gloc_kv,
                &tp.gglb_kv,
                &dy_kv_buf,
                batch,
                seq_len,
                self.h_kv,
                self.hd_kv,
            );
            let (dq_swa, mut dk_norm_kv_g, mut dv_kv_g) = backend::online_sdpa_backward_batched(
                &tp.q_norm_kv,
                &tp.k_norm_kv,
                &tp.v_pre_kv,
                &o_union,
                &do_swa,
                &tp.lse_swa_kv,
                batch,
                seq_len,
                self.h_kv,
                self.hd_kv,
                Some(self.chunk_kv),
            );
            let (dq_mes, dbeta_kv_routed) = backend::mes_kv_bwd(
                &tp.q_norm_kv,
                &tp.k_norm_kv,
                &tp.v_pre_kv,
                &tp.beta_kv_routed,
                &tp.mes_tape,
                &o_union,
                &do_lm,
                &tp.lse_lm_kv,
                &mut dk_norm_kv_g,
                &mut dv_kv_g,
                batch,
                seq_len,
                self.h_kv,
                self.hd_kv,
            );
            let mut dq_norm_kv_g = backend::axpy(&dq_swa, &dq_mes, 1.0);

            let (dr1_eff_g, dr2_g, mut dq1_g, dq2_g, df_g, dgam_g, dbeta_tpr_raw) =
                backend::tri_delta_tpr_bwd(
                    &tp.r1_sh,
                    &tp.r2,
                    &tp.q1,
                    &tp.q2,
                    &tp.f,
                    &tp.gamma,
                    &tp.beta_tpr_raw,
                    &tp.s_ckpt_tpr,
                    &dy_tpr_buf,
                    batch,
                    seq_len,
                    self.h_tpr,
                );

            let dz_fam = backend::moe4_router_bwd(
                &dy_comb,
                &tp.y_kv,
                &tp.y_tpr,
                &tp.probs4,
                &tp.k_norm_kv,
                &tp.q_norm_kv,
                &tp.q1,
                &dbeta_kv_routed,
                &self.r_wkv_sh.w,
                &self.r_wtpr_sh.w,
                &mut self.r_bfam.g,
                &mut self.r_wkv_sh.g,
                &mut self.r_wtpr_sh.g,
                &mut dq_norm_kv_g,
                &mut dk_norm_kv_g,
                &mut dq1_g,
                rows,
                self.d_kv,
                self.h_kv,
                self.d_tpr,
            );
            let dh1_router = backend::linear_backward(
                &dz_fam,
                &tp.h1,
                &self.r_wfam.w,
                &mut self.r_wfam.g,
                rows,
                d,
                1,
            );

            let dq_pre_kv_g = backend::rmsnorm_backward(
                &tp.q_pre_kv,
                &self.kv_qn.w,
                &dq_norm_kv_g,
                &mut self.kv_qn.g,
                rows * self.h_kv,
                self.hd_kv,
                1e-6,
            );
            let dk_pre_kv_g = backend::rmsnorm_backward(
                &tp.k_pre_kv,
                &self.kv_kn.w,
                &dk_norm_kv_g,
                &mut self.kv_kn.g,
                rows * self.h_kv,
                self.hd_kv,
                1e-6,
            );
            let dqkv_kv_g =
                backend::qkv_merge(&dq_pre_kv_g, &dk_pre_kv_g, &dv_kv_g, rows, self.d_kv);
            let mut dh1_acc = backend::linear_backward(
                &dqkv_kv_g,
                &tp.h1,
                &self.kv_qkv.w,
                &mut self.kv_qkv.g,
                rows,
                d,
                3 * self.d_kv,
            );

            let dh1_bkv = backend::linear_backward(
                &dbeta_kv_routed,
                &tp.h1,
                &self.kv_beta.w,
                &mut self.kv_beta.g,
                rows,
                d,
                self.h_kv,
            );
            let dh1_gl = backend::linear_backward(
                &dgloc,
                &tp.h1,
                &self.kv_gloc.w,
                &mut self.kv_gloc.g,
                rows,
                d,
                self.h_kv,
            );
            let dh1_gg = backend::linear_backward(
                &dgglb,
                &tp.h1,
                &self.kv_gglb.w,
                &mut self.kv_gglb.g,
                rows,
                d,
                self.h_kv,
            );
            dh1_acc = backend::axpy(&dh1_acc, &dh1_bkv, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_gl, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_gg, 1.0);

            let (dr1_n, dgv_tpr) = backend::qaks_swiglu_bwd_accum(
                &tp.r1,
                &tp.q1,
                &tp.r1_sh,
                &tp.r1_sh_inv,
                &tp.gv_tpr,
                None,
                &dr1_eff_g,
                &mut dq1_g,
                None,
                batch,
                seq_len,
                self.h_tpr,
            );
            let (dproj_tpr, dgates_tpr) = backend::tpr_prep_bwd(
                &tp.r1,
                &tp.r1_inv,
                &tp.r2,
                &tp.r2_inv,
                &tp.q1,
                &tp.q1_inv,
                &tp.q2,
                &tp.q2_inv,
                &tp.gamma,
                &tp.beta_tpr_raw,
                &dr1_n,
                &dr2_g,
                &dq1_g,
                &dq2_g,
                &df_g,
                &dgam_g,
                &dbeta_tpr_raw,
                rows,
                self.h_tpr,
                1,
                0,
            );
            let dh1_tm = backend::linear_backward(
                &dproj_tpr,
                &tp.h1,
                &self.tpr_main.w,
                &mut self.tpr_main.g,
                rows,
                d,
                5 * self.d_tpr,
            );
            let dh1_tg = backend::linear_backward(
                &dgates_tpr,
                &tp.h1,
                &self.tpr_gates.w,
                &mut self.tpr_gates.g,
                rows,
                d,
                2 * self.h_tpr,
            );
            let dh1_tq = backend::linear_backward(
                &dgv_tpr,
                &tp.h1,
                &self.tpr_qaks.w,
                &mut self.tpr_qaks.g,
                rows,
                d,
                2 * self.h_tpr,
            );

            dh1_acc = backend::axpy(&dh1_acc, &dh1_tm, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_tg, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_tq, 1.0);
            let dh1 = backend::axpy(&dh1_acc, &dh1_router, 1.0);

            let dx_in_n = backend::rmsnorm_backward(
                &tp.x_in,
                &self.norm1.w,
                &dh1,
                &mut self.norm1.g,
                rows,
                d,
                1e-6,
            );
            backend::axpy(&dx_mid, &dx_in_n, 1.0)
        } else {
            // Activation-only backward for Shuffled Counterfactual `PragMI` Hinge (zero trunk weight pollution!)
            let mut dm_d = Buf::zeros(d);
            let mut dm_hd = Buf::zeros(self.hd_kv);
            let mut dm_fw2 = Buf::zeros(self.ffn_w2.len());
            let mut dm_fw1 = Buf::zeros(self.ffn_w1.len());
            let mut dm_ow = Buf::zeros(self.o_w.len());
            let mut dm_1 = Buf::zeros(1);
            let mut dm_kvs = Buf::zeros(self.r_wkv_sh.len());
            let mut dm_tps = Buf::zeros(self.r_wtpr_sh.len());
            let mut dm_qkv = Buf::zeros(self.kv_qkv.len());
            let mut dm_hkv = Buf::zeros(self.kv_beta.len());
            let mut dm_tm = Buf::zeros(self.tpr_main.len());
            let mut dm_tg = Buf::zeros(self.tpr_gates.len());

            let df2 = backend::rmsnorm_backward(
                &tp.f2,
                &self.post_norm2.w,
                dx_out,
                &mut dm_d,
                rows,
                d,
                1e-6,
            );
            let df_act = backend::linear_backward(
                &df2,
                &tp.f_act,
                &self.ffn_w2.w,
                &mut dm_fw2,
                rows,
                self.ffn_d,
                d,
            );
            let df1 = backend::relu2_backward(&tp.f1, &df_act);
            let dh2 = backend::linear_backward(
                &df1,
                &tp.h2,
                &self.ffn_w1.w,
                &mut dm_fw1,
                rows,
                d,
                self.ffn_d,
            );
            let dx_mid_n =
                backend::rmsnorm_backward(&tp.x_mid, &self.norm2.w, &dh2, &mut dm_d, rows, d, 1e-6);
            let dx_mid = backend::axpy(dx_out, &dx_mid_n, 1.0);

            let do_proj = backend::rmsnorm_backward(
                &tp.o_proj,
                &self.post_norm1.w,
                &dx_mid,
                &mut dm_d,
                rows,
                d,
                1e-6,
            );
            let dy_comb = backend::linear_backward(
                &do_proj,
                &tp.y_comb,
                &self.o_w.w,
                &mut dm_ow,
                rows,
                o_in_d,
                d,
            );
            let (dy_kv_buf, dy_tpr_buf) = backend::moe4_split_dy(
                &dy_comb, &tp.probs4, rows, self.d_kv, self.h_kv, self.d_tpr,
            );

            let (o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                &tp.o_swa_kv,
                &tp.lse_swa_kv,
                &tp.o_lm_kv,
                &tp.lse_lm_kv,
                &tp.gloc_kv,
                &tp.gglb_kv,
                &dy_kv_buf,
                batch,
                seq_len,
                self.h_kv,
                self.hd_kv,
            );
            let (dq_swa, mut dk_norm_kv_g, mut dv_kv_g) = backend::online_sdpa_backward_batched(
                &tp.q_norm_kv,
                &tp.k_norm_kv,
                &tp.v_pre_kv,
                &o_union,
                &do_swa,
                &tp.lse_swa_kv,
                batch,
                seq_len,
                self.h_kv,
                self.hd_kv,
                Some(self.chunk_kv),
            );
            let (dq_mes, dbeta_kv_routed) = backend::mes_kv_bwd(
                &tp.q_norm_kv,
                &tp.k_norm_kv,
                &tp.v_pre_kv,
                &tp.beta_kv_routed,
                &tp.mes_tape,
                &o_union,
                &do_lm,
                &tp.lse_lm_kv,
                &mut dk_norm_kv_g,
                &mut dv_kv_g,
                batch,
                seq_len,
                self.h_kv,
                self.hd_kv,
            );
            let mut dq_norm_kv_g = backend::axpy(&dq_swa, &dq_mes, 1.0);

            let (dr1_eff_g, dr2_g, mut dq1_g, dq2_g, df_g, dgam_g, dbeta_tpr_raw) =
                backend::tri_delta_tpr_bwd(
                    &tp.r1_sh,
                    &tp.r2,
                    &tp.q1,
                    &tp.q2,
                    &tp.f,
                    &tp.gamma,
                    &tp.beta_tpr_raw,
                    &tp.s_ckpt_tpr,
                    &dy_tpr_buf,
                    batch,
                    seq_len,
                    self.h_tpr,
                );

            let dz_fam = backend::moe4_router_bwd(
                &dy_comb,
                &tp.y_kv,
                &tp.y_tpr,
                &tp.probs4,
                &tp.k_norm_kv,
                &tp.q_norm_kv,
                &tp.q1,
                &dbeta_kv_routed,
                &self.r_wkv_sh.w,
                &self.r_wtpr_sh.w,
                &mut dm_1,
                &mut dm_kvs,
                &mut dm_tps,
                &mut dq_norm_kv_g,
                &mut dk_norm_kv_g,
                &mut dq1_g,
                rows,
                self.d_kv,
                self.h_kv,
                self.d_tpr,
            );
            let dh1_router =
                backend::linear_backward(&dz_fam, &tp.h1, &self.r_wfam.w, &mut dm_d, rows, d, 1);

            let dq_pre_kv_g = backend::rmsnorm_backward(
                &tp.q_pre_kv,
                &self.kv_qn.w,
                &dq_norm_kv_g,
                &mut dm_hd,
                rows * self.h_kv,
                self.hd_kv,
                1e-6,
            );
            let dk_pre_kv_g = backend::rmsnorm_backward(
                &tp.k_pre_kv,
                &self.kv_kn.w,
                &dk_norm_kv_g,
                &mut dm_hd,
                rows * self.h_kv,
                self.hd_kv,
                1e-6,
            );
            let dqkv_kv_g =
                backend::qkv_merge(&dq_pre_kv_g, &dk_pre_kv_g, &dv_kv_g, rows, self.d_kv);
            let mut dh1_acc = backend::linear_backward(
                &dqkv_kv_g,
                &tp.h1,
                &self.kv_qkv.w,
                &mut dm_qkv,
                rows,
                d,
                3 * self.d_kv,
            );
            let dh1_bkv = backend::linear_backward(
                &dbeta_kv_routed,
                &tp.h1,
                &self.kv_beta.w,
                &mut dm_hkv,
                rows,
                d,
                self.h_kv,
            );
            let dh1_gl = backend::linear_backward(
                &dgloc,
                &tp.h1,
                &self.kv_gloc.w,
                &mut dm_hkv,
                rows,
                d,
                self.h_kv,
            );
            let dh1_gg = backend::linear_backward(
                &dgglb,
                &tp.h1,
                &self.kv_gglb.w,
                &mut dm_hkv,
                rows,
                d,
                self.h_kv,
            );
            dh1_acc = backend::axpy(&dh1_acc, &dh1_bkv, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_gl, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_gg, 1.0);

            let (dr1_n, dgv_tpr) = backend::qaks_swiglu_bwd_accum(
                &tp.r1,
                &tp.q1,
                &tp.r1_sh,
                &tp.r1_sh_inv,
                &tp.gv_tpr,
                None,
                &dr1_eff_g,
                &mut dq1_g,
                None,
                batch,
                seq_len,
                self.h_tpr,
            );
            let (dproj_tpr, dgates_tpr) = backend::tpr_prep_bwd(
                &tp.r1,
                &tp.r1_inv,
                &tp.r2,
                &tp.r2_inv,
                &tp.q1,
                &tp.q1_inv,
                &tp.q2,
                &tp.q2_inv,
                &tp.gamma,
                &tp.beta_tpr_raw,
                &dr1_n,
                &dr2_g,
                &dq1_g,
                &dq2_g,
                &df_g,
                &dgam_g,
                &dbeta_tpr_raw,
                rows,
                self.h_tpr,
                1,
                0,
            );
            let dh1_tm = backend::linear_backward(
                &dproj_tpr,
                &tp.h1,
                &self.tpr_main.w,
                &mut dm_tm,
                rows,
                d,
                5 * self.d_tpr,
            );
            let dh1_tg = backend::linear_backward(
                &dgates_tpr,
                &tp.h1,
                &self.tpr_gates.w,
                &mut dm_tg,
                rows,
                d,
                2 * self.h_tpr,
            );
            let dh1_tq = backend::linear_backward(
                &dgv_tpr,
                &tp.h1,
                &self.tpr_qaks.w,
                &mut dm_tg,
                rows,
                d,
                2 * self.h_tpr,
            );

            dh1_acc = backend::axpy(&dh1_acc, &dh1_tm, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_tg, 1.0);
            dh1_acc = backend::axpy(&dh1_acc, &dh1_tq, 1.0);
            let dh1 = backend::axpy(&dh1_acc, &dh1_router, 1.0);

            let dx_in_n =
                backend::rmsnorm_backward(&tp.x_in, &self.norm1.w, &dh1, &mut dm_d, rows, d, 1e-6);
            backend::axpy(&dx_mid, &dx_in_n, 1.0)
        }
    }
}
