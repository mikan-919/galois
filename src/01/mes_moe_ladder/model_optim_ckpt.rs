#[allow(unused_imports)]
use super::*;

impl WaterfallMesMoe {
    pub fn step_opt(&mut self, lr: f32, step_bytes: usize, muon_mult: f32, wd: f32) {
        self.step += 1;
        let d = self.spec.d_model;
        let dtau = ((step_bytes as f32) / (self.ref_step_bytes as f32)).clamp(0.125, 16.0);
        self.tau_data_cum += dtau as f64;

        #[cfg(feature = "cuda")]
        {
            let (g_ptrs, g_lens) = self.collect_grad_ptrs();
            let g_cptrs: Vec<*const f32> = g_ptrs.iter().map(|&p| p as *const f32).collect();
            let norm_sq_dev = backend::multi_grad_norm2_ptrs(&g_cptrs, &g_lens, &[], &[]);

            let lr_dt = dtau.sqrt();
            let scale_wd = |w: f32| if w > 0.0 { w * (dtau / lr_dt) } else { 0.0 };
            let b1_a = 0.90f32.powf(dtau);
            let b2_a = 0.95f32.powf(dtau);
            let bc1 = (1.0 - 0.90f64.powf(self.tau_data_cum)).max(1e-6) as f32;
            let bc2 = (1.0 - 0.95f64.powf(self.tau_data_cum)).max(1e-6) as f32;

            let mut adam_descs = Vec::with_capacity(140);
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.e_rgb.w,
                &self.e_rgb.g,
                &mut self.e_rgb.m,
                &mut self.e_rgb.v,
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.conv_w.w,
                &self.conv_w.g,
                &mut self.conv_w.m,
                &mut self.conv_w.v,
                lr * 1.4 * lr_dt,
                scale_wd(wd * 0.5),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.conv_b.w,
                &self.conv_b.g,
                &mut self.conv_b.m,
                &mut self.conv_b.v,
                lr * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.role_chair.w,
                &self.role_chair.g,
                &mut self.role_chair.m,
                &mut self.role_chair.v,
                lr * 1.4 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.ln_f.w,
                &self.ln_f.g,
                &mut self.ln_f.m,
                &mut self.ln_f.v,
                lr * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.c_r.w,
                &self.c_r.g,
                &mut self.c_r.m,
                &mut self.c_r.v,
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.c_g.w,
                &self.c_g.g,
                &mut self.c_g.m,
                &mut self.c_g.v,
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.gamma_gb.w,
                &self.gamma_gb.g,
                &mut self.gamma_gb.m,
                &mut self.gamma_gb.v,
                lr * 1.4 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.w_r.w,
                &self.w_r.g,
                &mut self.w_r.m,
                &mut self.w_r.v,
                lr * 1.6 * lr_dt,
                scale_wd(wd),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.w_g.w,
                &self.w_g.g,
                &mut self.w_g.m,
                &mut self.w_g.v,
                lr * 1.6 * lr_dt,
                scale_wd(wd),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.w_b.w,
                &self.w_b.g,
                &mut self.w_b.m,
                &mut self.w_b.v,
                lr * 1.6 * lr_dt,
                scale_wd(wd),
                0,
            ));

            for em in [&mut self.mid_emitter, &mut self.top_emitter] {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut em.slot_emb.w,
                    &em.slot_emb.g,
                    &mut em.slot_emb.m,
                    &mut em.slot_emb.v,
                    lr * 1.6 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut em.w_rec.w,
                    &em.w_rec.g,
                    &mut em.w_rec.m,
                    &mut em.w_rec.v,
                    lr * 1.6 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut em.ln_card.w,
                    &em.ln_card.g,
                    &mut em.ln_card.m,
                    &mut em.ln_card.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut em.w_vkq.w,
                    &em.w_vkq.g,
                    &mut em.w_vkq.m,
                    &mut em.w_vkq.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut em.w_gate.w,
                    &em.w_gate.g,
                    &mut em.w_gate.m,
                    &mut em.w_gate.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
            }
            for sp in [
                &mut self.stem_speller,
                &mut self.mid_speller,
                &mut self.top_speller,
            ] {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.pos_emb16.w,
                    &sp.pos_emb16.g,
                    &mut sp.pos_emb16.m,
                    &mut sp.pos_emb16.v,
                    lr * 1.5 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.ln_chair.w,
                    &sp.ln_chair.g,
                    &mut sp.ln_chair.m,
                    &mut sp.ln_chair.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.w_qu.w,
                    &sp.w_qu.g,
                    &mut sp.w_qu.m,
                    &mut sp.w_qu.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.bias5.w,
                    &sp.bias5.g,
                    &mut sp.bias5.m,
                    &mut sp.bias5.v,
                    lr * 2.0 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.b_ctx.w,
                    &sp.b_ctx.g,
                    &mut sp.b_ctx.m,
                    &mut sp.b_ctx.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.w_ev.w,
                    &sp.w_ev.g,
                    &mut sp.w_ev.m,
                    &mut sp.w_ev.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut sp.gamma.w,
                    &sp.gamma.g,
                    &mut sp.gamma.m,
                    &mut sp.gamma.v,
                    lr * 1.8 * lr_dt,
                    0.0,
                    0,
                ));
            }
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.scale_q_rgb.w,
                &self.copy_speller.scale_q_rgb.g,
                &mut self.copy_speller.scale_q_rgb.m,
                &mut self.copy_speller.scale_q_rgb.v,
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.bias_q_rgb.w,
                &self.copy_speller.bias_q_rgb.g,
                &mut self.copy_speller.bias_q_rgb.m,
                &mut self.copy_speller.bias_q_rgb.v,
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.w_gate_r.w,
                &self.copy_speller.w_gate_r.g,
                &mut self.copy_speller.w_gate_r.m,
                &mut self.copy_speller.w_gate_r.v,
                lr * 2.0 * lr_dt,
                scale_wd(wd * 0.25),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.w_gate_g.w,
                &self.copy_speller.w_gate_g.g,
                &mut self.copy_speller.w_gate_g.m,
                &mut self.copy_speller.w_gate_g.v,
                lr * 2.0 * lr_dt,
                scale_wd(wd * 0.25),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.w_gate_b.w,
                &self.copy_speller.w_gate_b.g,
                &mut self.copy_speller.w_gate_b.m,
                &mut self.copy_speller.w_gate_b.v,
                lr * 2.0 * lr_dt,
                scale_wd(wd * 0.25),
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.b_gate_rgb.w,
                &self.copy_speller.b_gate_rgb.g,
                &mut self.copy_speller.b_gate_rgb.m,
                &mut self.copy_speller.b_gate_rgb.v,
                lr * 2.0 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.copy_speller.seat_bias.w,
                &self.copy_speller.seat_bias.g,
                &mut self.copy_speller.seat_bias.m,
                &mut self.copy_speller.seat_bias.v,
                lr * 1.8 * lr_dt,
                0.0,
                0,
            ));

            let nl = self.spec.n_layers;
            let (mut qkv_p, mut qkv_g, mut qkv_m, mut qkv_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut tpr_p, mut tpr_g, mut tpr_m, mut tpr_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut ow_p, mut ow_g, mut ow_m, mut ow_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut f1_p, mut f1_g, mut f1_m, mut f1_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut f2_p, mut f2_g, mut f2_m, mut f2_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );

            for l in &mut self.layers {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.norm1.w,
                    &l.norm1.g,
                    &mut l.norm1.m,
                    &mut l.norm1.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.post_norm1.w,
                    &l.post_norm1.g,
                    &mut l.post_norm1.m,
                    &mut l.post_norm1.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.norm2.w,
                    &l.norm2.g,
                    &mut l.norm2.m,
                    &mut l.norm2.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.post_norm2.w,
                    &l.post_norm2.g,
                    &mut l.post_norm2.m,
                    &mut l.post_norm2.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.kv_qn.w,
                    &l.kv_qn.g,
                    &mut l.kv_qn.m,
                    &mut l.kv_qn.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.kv_kn.w,
                    &l.kv_kn.g,
                    &mut l.kv_kn.m,
                    &mut l.kv_kn.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.kv_beta.w,
                    &l.kv_beta.g,
                    &mut l.kv_beta.m,
                    &mut l.kv_beta.v,
                    lr * 1.5 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.kv_gloc.w,
                    &l.kv_gloc.g,
                    &mut l.kv_gloc.m,
                    &mut l.kv_gloc.v,
                    lr * 1.5 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.kv_gglb.w,
                    &l.kv_gglb.g,
                    &mut l.kv_gglb.m,
                    &mut l.kv_gglb.v,
                    lr * 1.5 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.tpr_gates.w,
                    &l.tpr_gates.g,
                    &mut l.tpr_gates.m,
                    &mut l.tpr_gates.v,
                    lr * 1.5 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.tpr_qaks.w,
                    &l.tpr_qaks.g,
                    &mut l.tpr_qaks.m,
                    &mut l.tpr_qaks.v,
                    lr * 1.5 * lr_dt,
                    scale_wd(wd * 0.25),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.r_wfam.w,
                    &l.r_wfam.g,
                    &mut l.r_wfam.m,
                    &mut l.r_wfam.v,
                    lr * 3.0 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.r_bfam.w,
                    &l.r_bfam.g,
                    &mut l.r_bfam.m,
                    &mut l.r_bfam.v,
                    lr * 3.0 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.r_wkv_sh.w,
                    &l.r_wkv_sh.g,
                    &mut l.r_wkv_sh.m,
                    &mut l.r_wkv_sh.v,
                    lr * 2.0 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.r_wtpr_sh.w,
                    &l.r_wtpr_sh.g,
                    &mut l.r_wtpr_sh.m,
                    &mut l.r_wtpr_sh.v,
                    lr * 2.0 * lr_dt,
                    0.0,
                    0,
                ));

                qkv_p.push(l.kv_qkv.w.as_mut_ptr());
                qkv_g.push(l.kv_qkv.g.as_ptr());
                qkv_m.push(l.kv_qkv.m.as_mut_ptr());
                qkv_v.push(l.kv_qkv.v.as_mut_ptr());
                tpr_p.push(l.tpr_main.w.as_mut_ptr());
                tpr_g.push(l.tpr_main.g.as_ptr());
                tpr_m.push(l.tpr_main.m.as_mut_ptr());
                tpr_v.push(l.tpr_main.v.as_mut_ptr());
                ow_p.push(l.o_w.w.as_mut_ptr());
                ow_g.push(l.o_w.g.as_ptr());
                ow_m.push(l.o_w.m.as_mut_ptr());
                ow_v.push(l.o_w.v.as_mut_ptr());
                f1_p.push(l.ffn_w1.w.as_mut_ptr());
                f1_g.push(l.ffn_w1.g.as_ptr());
                f1_m.push(l.ffn_w1.m.as_mut_ptr());
                f1_v.push(l.ffn_w1.v.as_mut_ptr());
                f2_p.push(l.ffn_w2.w.as_mut_ptr());
                f2_g.push(l.ffn_w2.g.as_ptr());
                f2_m.push(l.ffn_w2.m.as_mut_ptr());
                f2_v.push(l.ffn_w2.v.as_mut_ptr());
            }

            backend::multi_adamw_clipped_bc(
                &adam_descs,
                norm_sq_dev,
                b1_a,
                b2_a,
                1e-8,
                bc1,
                bc2,
                1.0,
                1.0,
                0.0,
                1.0,
            );

            let nm_lr = lr * muon_mult.max(0.5);
            let o_in_d = self.spec.d_kv + self.spec.d_tpr;
            let ow_scale = ((d as f32) / (o_in_d as f32)).sqrt().min(1.0);
            let f2_scale = ((d as f32) / (self.spec.ffn_d as f32)).sqrt().min(1.0);
            let dtau_vec = vec![dtau; nl];

            backend::rc_muon_step_multi_dtau_clipped_ex(
                &qkv_p,
                &qkv_g,
                &qkv_m,
                &qkv_v,
                &dtau_vec,
                3 * self.spec.d_kv,
                d,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &tpr_p,
                &tpr_g,
                &tpr_m,
                &tpr_v,
                &dtau_vec,
                5 * self.spec.d_tpr,
                d,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &ow_p,
                &ow_g,
                &ow_m,
                &ow_v,
                &dtau_vec,
                d,
                o_in_d,
                nm_lr * ow_scale,
                nm_lr * ow_scale,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &f1_p,
                &f1_g,
                &f1_m,
                &f1_v,
                &dtau_vec,
                self.spec.ffn_d,
                d,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &f2_p,
                &f2_g,
                &f2_m,
                &f2_v,
                &dtau_vec,
                d,
                self.spec.ffn_d,
                nm_lr * f2_scale,
                nm_lr * f2_scale,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );

            let dtau_1 = [dtau];
            for sp in [
                &mut self.stem_speller,
                &mut self.mid_speller,
                &mut self.top_speller,
            ] {
                let dsp = sp.d_spell;
                let sp_out_scale = ((d as f32) / (dsp as f32)).sqrt().min(1.0);
                backend::rc_muon_step_multi_dtau_clipped_ex(
                    &[sp.w_ctx.w.as_mut_ptr()],
                    &[sp.w_ctx.g.as_ptr()],
                    &[sp.w_ctx.m.as_mut_ptr()],
                    &[sp.w_ctx.v.as_mut_ptr()],
                    &dtau_1,
                    dsp,
                    d,
                    nm_lr,
                    nm_lr,
                    wd,
                    self.rc_mode,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::rc_muon_step_multi_dtau_clipped_ex(
                    &[sp.w_out.w.as_mut_ptr()],
                    &[sp.w_out.g.as_ptr()],
                    &[sp.w_out.m.as_mut_ptr()],
                    &[sp.w_out.v.as_mut_ptr()],
                    &dtau_1,
                    d,
                    dsp,
                    nm_lr * sp_out_scale,
                    nm_lr * sp_out_scale,
                    wd,
                    self.rc_mode,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
            }
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.copy_speller.w_k_cur.w.as_mut_ptr()],
                &[self.copy_speller.w_k_cur.g.as_ptr()],
                &[self.copy_speller.w_k_cur.m.as_mut_ptr()],
                &[self.copy_speller.w_k_cur.v.as_mut_ptr()],
                &dtau_1,
                3 * D_COPY,
                d,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.copy_speller.w_k_prev.w.as_mut_ptr()],
                &[self.copy_speller.w_k_prev.g.as_ptr()],
                &[self.copy_speller.w_k_prev.m.as_mut_ptr()],
                &[self.copy_speller.w_k_prev.v.as_mut_ptr()],
                &dtau_1,
                D_COPY,
                d,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.copy_speller.w_q.w.as_mut_ptr()],
                &[self.copy_speller.w_q.g.as_ptr()],
                &[self.copy_speller.w_q.m.as_mut_ptr()],
                &[self.copy_speller.w_q.v.as_mut_ptr()],
                &dtau_1,
                D_COPY,
                d,
                nm_lr,
                nm_lr,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::invalidate_multi_w_cache();
        }
    }

    pub fn save_checkpoint(&self, dir: &str, tag: &str, val_bpb: f64) -> io::Result<()> {
        fs::create_dir_all(dir)?;
        let path = format!("{}/{}_wf_mes_moe.bin", dir, tag);
        let tmp_path = format!("{}.tmp", path);
        let mut f = File::create(&tmp_path)?;
        f.write_all(b"GALWFMES")?;
        let name_b = self.spec.name.as_bytes();
        f.write_all(&((name_b.len() as u32).to_le_bytes()))?;
        f.write_all(name_b)?;
        f.write_all(&((self.step as u64).to_le_bytes()))?;
        f.write_all(&(val_bpb.to_le_bytes()))?;

        let write_buf = |file: &mut File, buf: &Buf| -> io::Result<()> {
            let v = buf.to_vec();
            file.write_all(&((v.len() as u64).to_le_bytes()))?;
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            file.write_all(bytes)
        };

        write_buf(&mut f, &self.e_rgb.w)?;
        write_buf(&mut f, &self.conv_w.w)?;
        write_buf(&mut f, &self.conv_b.w)?;
        write_buf(&mut f, &self.role_chair.w)?;
        write_buf(&mut f, &self.ln_f.w)?;
        write_buf(&mut f, &self.c_r.w)?;
        write_buf(&mut f, &self.c_g.w)?;
        write_buf(&mut f, &self.gamma_gb.w)?;
        write_buf(&mut f, &self.w_r.w)?;
        write_buf(&mut f, &self.w_g.w)?;
        write_buf(&mut f, &self.w_b.w)?;
        for em in [&self.mid_emitter, &self.top_emitter] {
            write_buf(&mut f, &em.slot_emb.w)?;
            write_buf(&mut f, &em.w_rec.w)?;
            write_buf(&mut f, &em.ln_card.w)?;
            write_buf(&mut f, &em.w_vkq.w)?;
            write_buf(&mut f, &em.w_gate.w)?;
        }
        for sp in [&self.stem_speller, &self.mid_speller, &self.top_speller] {
            write_buf(&mut f, &sp.pos_emb16.w)?;
            write_buf(&mut f, &sp.ln_chair.w)?;
            write_buf(&mut f, &sp.w_qu.w)?;
            write_buf(&mut f, &sp.bias5.w)?;
            write_buf(&mut f, &sp.w_ctx.w)?;
            write_buf(&mut f, &sp.b_ctx.w)?;
            write_buf(&mut f, &sp.w_ev.w)?;
            write_buf(&mut f, &sp.w_out.w)?;
            write_buf(&mut f, &sp.gamma.w)?;
        }
        write_buf(&mut f, &self.copy_speller.w_k_cur.w)?;
        write_buf(&mut f, &self.copy_speller.w_k_prev.w)?;
        write_buf(&mut f, &self.copy_speller.w_q.w)?;
        write_buf(&mut f, &self.copy_speller.scale_q_rgb.w)?;
        write_buf(&mut f, &self.copy_speller.bias_q_rgb.w)?;
        write_buf(&mut f, &self.copy_speller.w_gate_r.w)?;
        write_buf(&mut f, &self.copy_speller.w_gate_g.w)?;
        write_buf(&mut f, &self.copy_speller.w_gate_b.w)?;
        write_buf(&mut f, &self.copy_speller.b_gate_rgb.w)?;
        write_buf(&mut f, &self.copy_speller.seat_bias.w)?;
        for l in &self.layers {
            write_buf(&mut f, &l.norm1.w)?;
            write_buf(&mut f, &l.post_norm1.w)?;
            write_buf(&mut f, &l.norm2.w)?;
            write_buf(&mut f, &l.post_norm2.w)?;
            write_buf(&mut f, &l.kv_qkv.w)?;
            write_buf(&mut f, &l.kv_qn.w)?;
            write_buf(&mut f, &l.kv_kn.w)?;
            write_buf(&mut f, &l.kv_beta.w)?;
            write_buf(&mut f, &l.kv_gloc.w)?;
            write_buf(&mut f, &l.kv_gglb.w)?;
            write_buf(&mut f, &l.tpr_main.w)?;
            write_buf(&mut f, &l.tpr_gates.w)?;
            write_buf(&mut f, &l.tpr_qaks.w)?;
            write_buf(&mut f, &l.r_wfam.w)?;
            write_buf(&mut f, &l.r_bfam.w)?;
            write_buf(&mut f, &l.r_wkv_sh.w)?;
            write_buf(&mut f, &l.r_wtpr_sh.w)?;
            write_buf(&mut f, &l.o_w.w)?;
            write_buf(&mut f, &l.ffn_w1.w)?;
            write_buf(&mut f, &l.ffn_w2.w)?;
            let bal = Buf::from_slice(&[l.bal_fam.get(), l.bal_kv.get(), l.bal_tpr.get()]);
            write_buf(&mut f, &bal)?;
        }
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, &path)?;
        Ok(())
    }

    pub fn load_checkpoint(
        dir: &str,
        tag: &str,
        ref_step_bytes: usize,
    ) -> io::Result<(Self, usize, f64)> {
        let path = format!("{}/{}_wf_mes_moe.bin", dir, tag);
        let mut f = File::open(&path)?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != b"GALWFMES" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid GALWFMES magic",
            ));
        }
        let mut b4 = [0u8; 4];
        f.read_exact(&mut b4)?;
        let nlen = u32::from_le_bytes(b4) as usize;
        let mut nb = vec![0u8; nlen];
        f.read_exact(&mut nb)?;
        let spec_name = String::from_utf8_lossy(&nb).to_string();
        let spec = find_scale_spec(&spec_name);
        let mut b8 = [0u8; 8];
        f.read_exact(&mut b8)?;
        let step = u64::from_le_bytes(b8) as usize;
        f.read_exact(&mut b8)?;
        let val_bpb = f64::from_le_bytes(b8);

        let mut model = Self::new(spec, ref_step_bytes, 42);
        model.step = step;

        let read_into = |file: &mut File, buf: &mut Buf| -> io::Result<()> {
            let mut lb = [0u8; 8];
            file.read_exact(&mut lb)?;
            let len = u64::from_le_bytes(lb) as usize;
            if len != buf.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "GALWFMES tensor len mismatch",
                ));
            }
            let mut v = vec![0.0f32; len];
            let bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 4) };
            file.read_exact(bytes)?;
            *buf = Buf::from_slice(&v);
            Ok(())
        };

        read_into(&mut f, &mut model.e_rgb.w)?;
        read_into(&mut f, &mut model.conv_w.w)?;
        read_into(&mut f, &mut model.conv_b.w)?;
        read_into(&mut f, &mut model.role_chair.w)?;
        read_into(&mut f, &mut model.ln_f.w)?;
        read_into(&mut f, &mut model.c_r.w)?;
        read_into(&mut f, &mut model.c_g.w)?;
        read_into(&mut f, &mut model.gamma_gb.w)?;
        read_into(&mut f, &mut model.w_r.w)?;
        read_into(&mut f, &mut model.w_g.w)?;
        read_into(&mut f, &mut model.w_b.w)?;
        for em in [&mut model.mid_emitter, &mut model.top_emitter] {
            read_into(&mut f, &mut em.slot_emb.w)?;
            read_into(&mut f, &mut em.w_rec.w)?;
            read_into(&mut f, &mut em.ln_card.w)?;
            read_into(&mut f, &mut em.w_vkq.w)?;
            read_into(&mut f, &mut em.w_gate.w)?;
        }
        for sp in [
            &mut model.stem_speller,
            &mut model.mid_speller,
            &mut model.top_speller,
        ] {
            read_into(&mut f, &mut sp.pos_emb16.w)?;
            read_into(&mut f, &mut sp.ln_chair.w)?;
            read_into(&mut f, &mut sp.w_qu.w)?;
            read_into(&mut f, &mut sp.bias5.w)?;
            read_into(&mut f, &mut sp.w_ctx.w)?;
            read_into(&mut f, &mut sp.b_ctx.w)?;
            read_into(&mut f, &mut sp.w_ev.w)?;
            read_into(&mut f, &mut sp.w_out.w)?;
            read_into(&mut f, &mut sp.gamma.w)?;
        }
        read_into(&mut f, &mut model.copy_speller.w_k_cur.w)?;
        read_into(&mut f, &mut model.copy_speller.w_k_prev.w)?;
        read_into(&mut f, &mut model.copy_speller.w_q.w)?;
        read_into(&mut f, &mut model.copy_speller.scale_q_rgb.w)?;
        read_into(&mut f, &mut model.copy_speller.bias_q_rgb.w)?;
        read_into(&mut f, &mut model.copy_speller.w_gate_r.w)?;
        read_into(&mut f, &mut model.copy_speller.w_gate_g.w)?;
        read_into(&mut f, &mut model.copy_speller.w_gate_b.w)?;
        read_into(&mut f, &mut model.copy_speller.b_gate_rgb.w)?;
        read_into(&mut f, &mut model.copy_speller.seat_bias.w)?;
        for l in &mut model.layers {
            read_into(&mut f, &mut l.norm1.w)?;
            read_into(&mut f, &mut l.post_norm1.w)?;
            read_into(&mut f, &mut l.norm2.w)?;
            read_into(&mut f, &mut l.post_norm2.w)?;
            read_into(&mut f, &mut l.kv_qkv.w)?;
            read_into(&mut f, &mut l.kv_qn.w)?;
            read_into(&mut f, &mut l.kv_kn.w)?;
            read_into(&mut f, &mut l.kv_beta.w)?;
            read_into(&mut f, &mut l.kv_gloc.w)?;
            read_into(&mut f, &mut l.kv_gglb.w)?;
            read_into(&mut f, &mut l.tpr_main.w)?;
            read_into(&mut f, &mut l.tpr_gates.w)?;
            read_into(&mut f, &mut l.tpr_qaks.w)?;
            read_into(&mut f, &mut l.r_wfam.w)?;
            read_into(&mut f, &mut l.r_bfam.w)?;
            read_into(&mut f, &mut l.r_wkv_sh.w)?;
            read_into(&mut f, &mut l.r_wtpr_sh.w)?;
            read_into(&mut f, &mut l.o_w.w)?;
            read_into(&mut f, &mut l.ffn_w1.w)?;
            read_into(&mut f, &mut l.ffn_w2.w)?;
            let mut bal = Buf::zeros(3);
            read_into(&mut f, &mut bal)?;
            let bv = bal.to_vec();
            l.bal_fam.set(bv[0]);
            l.bal_kv.set(bv[1]);
            l.bal_tpr.set(bv[2]);
        }
        Ok((model, step, val_bpb))
    }

    pub fn generate_batch_raw_seats(
        &self,
        seat_batches: &[Vec<Vec<u8>>],
        l_sh_bytes: usize,
        max_pixels: usize,
        pmi_lambda: f32,
        early_exit_tau: f32,
    ) -> Vec<(String, bool, bool, f64)> {
        self.generate_batch_raw_seats_scored(
            seat_batches,
            l_sh_bytes,
            max_pixels,
            pmi_lambda,
            early_exit_tau,
            0.0,
        )
        .into_iter()
        .map(|(txt, eos, utf8, spk, _lp)| (txt, eos, utf8, spk))
        .collect()
    }
}
