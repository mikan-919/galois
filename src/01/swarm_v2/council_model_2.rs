#[allow(unused_imports)]
use super::*;

impl WaterfallCouncilV2 {
    pub fn step_opt(&mut self, lr: f32, step_bytes: usize) {
        self.step += 1;
        let wd = 0.02f32;
        let dtau = ((step_bytes as f32) / (self.ref_step_bytes as f32)).clamp(0.125, 32.0);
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

            let mut adam_descs = Vec::with_capacity(64);
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.tok_emb.w,
                &self.tok_emb.g,
                &mut self.tok_emb.m,
                &mut self.tok_emb.v,
                lr * 2.0 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.conv_w.w,
                &self.conv_w.g,
                &mut self.conv_w.m,
                &mut self.conv_w.v,
                lr * 1.5 * lr_dt,
                scale_wd(0.01),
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
                lr * 1.5 * lr_dt,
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
                &mut self.lm_head.w,
                &self.lm_head.g,
                &mut self.lm_head.m,
                &mut self.lm_head.v,
                lr * 1.8 * lr_dt,
                scale_wd(wd),
                0,
            ));

            for ch in [&mut self.mid_chamber, &mut self.top_chamber] {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.slot_emb.w,
                    &ch.slot_emb.g,
                    &mut ch.slot_emb.m,
                    &mut ch.slot_emb.v,
                    lr * 1.6 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_rec.w,
                    &ch.w_rec.g,
                    &mut ch.w_rec.m,
                    &mut ch.w_rec.v,
                    lr * 1.6 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.ln_card.w,
                    &ch.ln_card.g,
                    &mut ch.ln_card.m,
                    &mut ch.ln_card.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_vkq.w,
                    &ch.w_vkq.g,
                    &mut ch.w_vkq.m,
                    &mut ch.w_vkq.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(0.005),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_gate.w,
                    &ch.w_gate.g,
                    &mut ch.w_gate.m,
                    &mut ch.w_gate.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(0.005),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.pos_emb16.w,
                    &ch.pos_emb16.g,
                    &mut ch.pos_emb16.m,
                    &mut ch.pos_emb16.v,
                    lr * 1.6 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.ln_chair.w,
                    &ch.ln_chair.g,
                    &mut ch.ln_chair.m,
                    &mut ch.ln_chair.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_qu.w,
                    &ch.w_qu.g,
                    &mut ch.w_qu.m,
                    &mut ch.w_qu.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(0.005),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.bias4.w,
                    &ch.bias4.g,
                    &mut ch.bias4.m,
                    &mut ch.bias4.v,
                    lr * 2.0 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.b_ctx.w,
                    &ch.b_ctx.g,
                    &mut ch.b_ctx.m,
                    &mut ch.b_ctx.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_ev.w,
                    &ch.w_ev.g,
                    &mut ch.w_ev.m,
                    &mut ch.w_ev.v,
                    lr * 2.0 * lr_dt,
                    scale_wd(0.005),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.gamma.w,
                    &ch.gamma.g,
                    &mut ch.gamma.m,
                    &mut ch.gamma.v,
                    lr * 1.8 * lr_dt,
                    0.0,
                    0,
                ));
            }

            let nl = self.n_layers;
            let (mut wx_p, mut wx_g, mut wx_m, mut wx_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wo_p, mut wo_g, mut wo_m, mut wo_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wu_p, mut wu_g, mut wu_m, mut wu_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wd_p, mut wd_g, mut wd_m, mut wd_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );

            for l in &mut self.layers {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.ln1.w,
                    &l.ln1.g,
                    &mut l.ln1.m,
                    &mut l.ln1.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.r_gru.w,
                    &l.r_gru.g,
                    &mut l.r_gru.m,
                    &mut l.r_gru.v,
                    lr * 1.5 * lr_dt,
                    scale_wd(0.005),
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.b_gru.w,
                    &l.b_gru.g,
                    &mut l.b_gru.m,
                    &mut l.b_gru.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.ln2.w,
                    &l.ln2.g,
                    &mut l.ln2.m,
                    &mut l.ln2.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));

                wx_p.push(l.w_x.w.as_mut_ptr());
                wx_g.push(l.w_x.g.as_ptr());
                wx_m.push(l.w_x.m.as_mut_ptr());
                wx_v.push(l.w_x.v.as_mut_ptr());
                wo_p.push(l.w_o.w.as_mut_ptr());
                wo_g.push(l.w_o.g.as_ptr());
                wo_m.push(l.w_o.m.as_mut_ptr());
                wo_v.push(l.w_o.v.as_mut_ptr());
                wu_p.push(l.w_up.w.as_mut_ptr());
                wu_g.push(l.w_up.g.as_ptr());
                wu_m.push(l.w_up.m.as_mut_ptr());
                wu_v.push(l.w_up.v.as_mut_ptr());
                wd_p.push(l.w_down.w.as_mut_ptr());
                wd_g.push(l.w_down.g.as_ptr());
                wd_m.push(l.w_down.m.as_mut_ptr());
                wd_v.push(l.w_down.v.as_mut_ptr());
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

            let nm_lr = lr * 6.0;
            let ffn_down_scale = ((D_MODEL as f32) / (self.d_ffn as f32)).sqrt();
            let ffn_up_scale = (448.0f32 / (self.d_ffn.max(448) as f32)).sqrt().max(0.50);
            let nm_lr_up = nm_lr * ffn_up_scale;
            let nm_lr_down = nm_lr * ffn_down_scale;
            let dtau_vec = vec![dtau; nl];
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &wx_p,
                &wx_g,
                &wx_m,
                &wx_v,
                &dtau_vec,
                3 * D_MODEL,
                D_MODEL,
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
                &wo_p,
                &wo_g,
                &wo_m,
                &wo_v,
                &dtau_vec,
                D_MODEL,
                D_MODEL,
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
                &wu_p,
                &wu_g,
                &wu_m,
                &wu_v,
                &dtau_vec,
                2 * self.d_ffn,
                D_MODEL,
                nm_lr_up,
                nm_lr_up,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &wd_p,
                &wd_g,
                &wd_m,
                &wd_v,
                &dtau_vec,
                D_MODEL,
                self.d_ffn,
                nm_lr_down,
                nm_lr_down,
                wd,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );

            // RC-Muon on Bilinear Spelling 2D matrices (`w_ctx`, `w_out`) in Mid and Top Chambers
            let dtau_1 = [dtau];
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.mid_chamber.w_ctx.w.as_mut_ptr()],
                &[self.mid_chamber.w_ctx.g.as_ptr()],
                &[self.mid_chamber.w_ctx.m.as_mut_ptr()],
                &[self.mid_chamber.w_ctx.v.as_mut_ptr()],
                &dtau_1,
                D_SPELL_MID,
                D_MODEL,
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
                &[self.mid_chamber.w_out.w.as_mut_ptr()],
                &[self.mid_chamber.w_out.g.as_ptr()],
                &[self.mid_chamber.w_out.m.as_mut_ptr()],
                &[self.mid_chamber.w_out.v.as_mut_ptr()],
                &dtau_1,
                D_MODEL,
                D_SPELL_MID,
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
                &[self.top_chamber.w_ctx.w.as_mut_ptr()],
                &[self.top_chamber.w_ctx.g.as_ptr()],
                &[self.top_chamber.w_ctx.m.as_mut_ptr()],
                &[self.top_chamber.w_ctx.v.as_mut_ptr()],
                &dtau_1,
                D_SPELL_TOP,
                D_MODEL,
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
                &[self.top_chamber.w_out.w.as_mut_ptr()],
                &[self.top_chamber.w_out.g.as_ptr()],
                &[self.top_chamber.w_out.m.as_mut_ptr()],
                &[self.top_chamber.w_out.v.as_mut_ptr()],
                &dtau_1,
                D_MODEL,
                D_SPELL_TOP,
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

    /// Calibrated Post-Training Optimizer (`Stage-2 SFT` & `Stage-3 DPO`):
    ///   1. Eliminates the aggressive `6.0x` pretraining RC-Muon multiplier (`muon_mult ~ 1.15..1.25`)
    ///      and `2.0x` `tok_emb`/`lm_head` multipliers that sharpen output logit norms on finite data.
    ///   2. Disables decay-to-zero (`wd = 0.0`) so pretrained knowledge is never shrunk toward origin,
    ///      replacing it with decoupled L2 trust-region anchoring `w += alpha * (w_anchor - w)` toward `anchor`.
    pub fn step_opt_finetune(
        &mut self,
        anchor: Option<&Self>,
        lr: f32,
        step_bytes: usize,
        muon_mult: f32,
        l2_anchor: f32,
    ) {
        self.step += 1;
        let dtau = ((step_bytes as f32) / (self.ref_step_bytes as f32)).clamp(0.125, 16.0);
        self.tau_data_cum += dtau as f64;

        #[cfg(feature = "cuda")]
        {
            let (g_ptrs, g_lens) = self.collect_grad_ptrs();
            let g_cptrs: Vec<*const f32> = g_ptrs.iter().map(|&p| p as *const f32).collect();
            let norm_sq_dev = backend::multi_grad_norm2_ptrs(&g_cptrs, &g_lens, &[], &[]);

            let lr_dt = dtau.sqrt();
            let b1_a = 0.90f32.powf(dtau);
            let b2_a = 0.95f32.powf(dtau);
            let bc1 = (1.0 - 0.90f64.powf(self.tau_data_cum)).max(1e-6) as f32;
            let bc2 = (1.0 - 0.95f64.powf(self.tau_data_cum)).max(1e-6) as f32;

            let mut adam_descs = Vec::with_capacity(64);
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.tok_emb.w,
                &self.tok_emb.g,
                &mut self.tok_emb.m,
                &mut self.tok_emb.v,
                lr * 1.10 * lr_dt,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.conv_w.w,
                &self.conv_w.g,
                &mut self.conv_w.m,
                &mut self.conv_w.v,
                lr * 1.05 * lr_dt,
                0.0,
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
                lr * 1.05 * lr_dt,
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
                &mut self.lm_head.w,
                &self.lm_head.g,
                &mut self.lm_head.m,
                &mut self.lm_head.v,
                lr * 1.10 * lr_dt,
                0.0,
                0,
            ));

            for ch in [&mut self.mid_chamber, &mut self.top_chamber] {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.slot_emb.w,
                    &ch.slot_emb.g,
                    &mut ch.slot_emb.m,
                    &mut ch.slot_emb.v,
                    lr * 1.10 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_rec.w,
                    &ch.w_rec.g,
                    &mut ch.w_rec.m,
                    &mut ch.w_rec.v,
                    lr * 1.10 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.ln_card.w,
                    &ch.ln_card.g,
                    &mut ch.ln_card.m,
                    &mut ch.ln_card.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_vkq.w,
                    &ch.w_vkq.g,
                    &mut ch.w_vkq.m,
                    &mut ch.w_vkq.v,
                    lr * 1.15 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_gate.w,
                    &ch.w_gate.g,
                    &mut ch.w_gate.m,
                    &mut ch.w_gate.v,
                    lr * 1.15 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.pos_emb16.w,
                    &ch.pos_emb16.g,
                    &mut ch.pos_emb16.m,
                    &mut ch.pos_emb16.v,
                    lr * 1.10 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.ln_chair.w,
                    &ch.ln_chair.g,
                    &mut ch.ln_chair.m,
                    &mut ch.ln_chair.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_qu.w,
                    &ch.w_qu.g,
                    &mut ch.w_qu.m,
                    &mut ch.w_qu.v,
                    lr * 1.15 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.bias4.w,
                    &ch.bias4.g,
                    &mut ch.bias4.m,
                    &mut ch.bias4.v,
                    lr * 1.10 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.b_ctx.w,
                    &ch.b_ctx.g,
                    &mut ch.b_ctx.m,
                    &mut ch.b_ctx.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.w_ev.w,
                    &ch.w_ev.g,
                    &mut ch.w_ev.m,
                    &mut ch.w_ev.v,
                    lr * 1.15 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut ch.gamma.w,
                    &ch.gamma.g,
                    &mut ch.gamma.m,
                    &mut ch.gamma.v,
                    lr * 1.10 * lr_dt,
                    0.0,
                    0,
                ));
            }

            let nl = self.n_layers;
            let (mut wx_p, mut wx_g, mut wx_m, mut wx_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wo_p, mut wo_g, mut wo_m, mut wo_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wu_p, mut wu_g, mut wu_m, mut wu_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wd_p, mut wd_g, mut wd_m, mut wd_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );

            for l in &mut self.layers {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.ln1.w,
                    &l.ln1.g,
                    &mut l.ln1.m,
                    &mut l.ln1.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.r_gru.w,
                    &l.r_gru.g,
                    &mut l.r_gru.m,
                    &mut l.r_gru.v,
                    lr * 1.05 * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.b_gru.w,
                    &l.b_gru.g,
                    &mut l.b_gru.m,
                    &mut l.b_gru.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.ln2.w,
                    &l.ln2.g,
                    &mut l.ln2.m,
                    &mut l.ln2.v,
                    lr * lr_dt,
                    0.0,
                    0,
                ));

                wx_p.push(l.w_x.w.as_mut_ptr());
                wx_g.push(l.w_x.g.as_ptr());
                wx_m.push(l.w_x.m.as_mut_ptr());
                wx_v.push(l.w_x.v.as_mut_ptr());
                wo_p.push(l.w_o.w.as_mut_ptr());
                wo_g.push(l.w_o.g.as_ptr());
                wo_m.push(l.w_o.m.as_mut_ptr());
                wo_v.push(l.w_o.v.as_mut_ptr());
                wu_p.push(l.w_up.w.as_mut_ptr());
                wu_g.push(l.w_up.g.as_ptr());
                wu_m.push(l.w_up.m.as_mut_ptr());
                wu_v.push(l.w_up.v.as_mut_ptr());
                wd_p.push(l.w_down.w.as_mut_ptr());
                wd_g.push(l.w_down.g.as_ptr());
                wd_m.push(l.w_down.m.as_mut_ptr());
                wd_v.push(l.w_down.v.as_mut_ptr());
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

            let nm_lr = lr * muon_mult.max(0.25);
            let ffn_down_scale = ((D_MODEL as f32) / (self.d_ffn as f32)).sqrt();
            let ffn_up_scale = (448.0f32 / (self.d_ffn.max(448) as f32)).sqrt().max(0.55);
            let nm_lr_up = nm_lr * ffn_up_scale;
            let nm_lr_down = nm_lr * ffn_down_scale;
            let dtau_vec = vec![dtau; nl];
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &wx_p,
                &wx_g,
                &wx_m,
                &wx_v,
                &dtau_vec,
                3 * D_MODEL,
                D_MODEL,
                nm_lr,
                nm_lr,
                0.0,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &wo_p,
                &wo_g,
                &wo_m,
                &wo_v,
                &dtau_vec,
                D_MODEL,
                D_MODEL,
                nm_lr,
                nm_lr,
                0.0,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &wu_p,
                &wu_g,
                &wu_m,
                &wu_v,
                &dtau_vec,
                2 * self.d_ffn,
                D_MODEL,
                nm_lr_up,
                nm_lr_up,
                0.0,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &wd_p,
                &wd_g,
                &wd_m,
                &wd_v,
                &dtau_vec,
                D_MODEL,
                self.d_ffn,
                nm_lr_down,
                nm_lr_down,
                0.0,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );

            let dtau_1 = [dtau];
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.mid_chamber.w_ctx.w.as_mut_ptr()],
                &[self.mid_chamber.w_ctx.g.as_ptr()],
                &[self.mid_chamber.w_ctx.m.as_mut_ptr()],
                &[self.mid_chamber.w_ctx.v.as_mut_ptr()],
                &dtau_1,
                D_SPELL_MID,
                D_MODEL,
                nm_lr,
                nm_lr,
                0.0,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.mid_chamber.w_out.w.as_mut_ptr()],
                &[self.mid_chamber.w_out.g.as_ptr()],
                &[self.mid_chamber.w_out.m.as_mut_ptr()],
                &[self.mid_chamber.w_out.v.as_mut_ptr()],
                &dtau_1,
                D_MODEL,
                D_SPELL_MID,
                nm_lr,
                nm_lr,
                0.0,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.top_chamber.w_ctx.w.as_mut_ptr()],
                &[self.top_chamber.w_ctx.g.as_ptr()],
                &[self.top_chamber.w_ctx.m.as_mut_ptr()],
                &[self.top_chamber.w_ctx.v.as_mut_ptr()],
                &dtau_1,
                D_SPELL_TOP,
                D_MODEL,
                nm_lr,
                nm_lr,
                0.0,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );
            backend::rc_muon_step_multi_dtau_clipped_ex(
                &[self.top_chamber.w_out.w.as_mut_ptr()],
                &[self.top_chamber.w_out.g.as_ptr()],
                &[self.top_chamber.w_out.m.as_mut_ptr()],
                &[self.top_chamber.w_out.v.as_mut_ptr()],
                &dtau_1,
                D_MODEL,
                D_SPELL_TOP,
                nm_lr,
                nm_lr,
                0.0,
                self.rc_mode,
                norm_sq_dev,
                1.0,
                1.0,
                false,
                false,
            );

            if let Some(ref_m) = anchor {
                let alpha = (lr * l2_anchor * lr_dt).clamp(0.0, 0.02);
                if alpha > 0.0 {
                    backend::wf_l2_anchor_pull(&mut self.tok_emb.w, &ref_m.tok_emb.w, alpha);
                    backend::wf_l2_anchor_pull(&mut self.conv_w.w, &ref_m.conv_w.w, alpha);
                    backend::wf_l2_anchor_pull(&mut self.lm_head.w, &ref_m.lm_head.w, alpha);
                    for (ch, rch) in [
                        (&mut self.mid_chamber, &ref_m.mid_chamber),
                        (&mut self.top_chamber, &ref_m.top_chamber),
                    ] {
                        backend::wf_l2_anchor_pull(&mut ch.w_vkq.w, &rch.w_vkq.w, alpha);
                        backend::wf_l2_anchor_pull(&mut ch.w_gate.w, &rch.w_gate.w, alpha);
                        backend::wf_l2_anchor_pull(&mut ch.w_qu.w, &rch.w_qu.w, alpha);
                        backend::wf_l2_anchor_pull(&mut ch.w_ctx.w, &rch.w_ctx.w, alpha);
                        backend::wf_l2_anchor_pull(&mut ch.w_ev.w, &rch.w_ev.w, alpha);
                        backend::wf_l2_anchor_pull(&mut ch.w_out.w, &rch.w_out.w, alpha);
                    }
                    for (l, rl) in self.layers.iter_mut().zip(ref_m.layers.iter()) {
                        backend::wf_l2_anchor_pull(&mut l.w_x.w, &rl.w_x.w, alpha);
                        backend::wf_l2_anchor_pull(&mut l.r_gru.w, &rl.r_gru.w, alpha);
                        backend::wf_l2_anchor_pull(&mut l.w_o.w, &rl.w_o.w, alpha);
                        backend::wf_l2_anchor_pull(&mut l.w_up.w, &rl.w_up.w, alpha);
                        backend::wf_l2_anchor_pull(&mut l.w_down.w, &rl.w_down.w, alpha);
                    }
                }
            }
            backend::invalidate_multi_w_cache();
        }
    }

    pub fn save_checkpoint(&self, dir: &str, tag: &str, val_bpb: f64) -> io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let path = format!("{}/{}_waterfall_swarm_v2.bin", dir, tag);
        let tmp_path = format!("{}.tmp", path);
        let mut f = File::create(&tmp_path)?;
        f.write_all(b"GALWFSW2")?;
        f.write_all(&((self.n_layers as u32).to_le_bytes()))?;
        f.write_all(&((self.d_ffn as u32).to_le_bytes()))?;
        f.write_all(&((self.step as u64).to_le_bytes()))?;
        f.write_all(&(val_bpb.to_le_bytes()))?;
        f.write_all(&(self.tau_data_cum.to_le_bytes()))?;

        let write_buf = |file: &mut File, buf: &Buf| -> io::Result<()> {
            let v = buf.to_vec();
            file.write_all(&((v.len() as u64).to_le_bytes()))?;
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            file.write_all(bytes)
        };

        write_buf(&mut f, &self.tok_emb.w)?;
        write_buf(&mut f, &self.conv_w.w)?;
        write_buf(&mut f, &self.conv_b.w)?;
        write_buf(&mut f, &self.role_chair.w)?;
        write_buf(&mut f, &self.ln_f.w)?;
        write_buf(&mut f, &self.lm_head.w)?;
        for ch in [&self.mid_chamber, &self.top_chamber] {
            write_buf(&mut f, &ch.slot_emb.w)?;
            write_buf(&mut f, &ch.w_rec.w)?;
            write_buf(&mut f, &ch.ln_card.w)?;
            write_buf(&mut f, &ch.w_vkq.w)?;
            write_buf(&mut f, &ch.w_gate.w)?;
            write_buf(&mut f, &ch.pos_emb16.w)?;
            write_buf(&mut f, &ch.ln_chair.w)?;
            write_buf(&mut f, &ch.w_qu.w)?;
            write_buf(&mut f, &ch.bias4.w)?;
            write_buf(&mut f, &ch.w_ctx.w)?;
            write_buf(&mut f, &ch.b_ctx.w)?;
            write_buf(&mut f, &ch.w_ev.w)?;
            write_buf(&mut f, &ch.w_out.w)?;
            write_buf(&mut f, &ch.gamma.w)?;
        }
        for l in &self.layers {
            write_buf(&mut f, &l.ln1.w)?;
            write_buf(&mut f, &l.w_x.w)?;
            write_buf(&mut f, &l.r_gru.w)?;
            write_buf(&mut f, &l.b_gru.w)?;
            write_buf(&mut f, &l.w_o.w)?;
            write_buf(&mut f, &l.ln2.w)?;
            write_buf(&mut f, &l.w_up.w)?;
            write_buf(&mut f, &l.w_down.w)?;
        }
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp_path, &path)?;
        Ok(())
    }

    pub fn load_checkpoint(
        dir: &str,
        tag: &str,
        ref_step_bytes: usize,
    ) -> io::Result<(Self, usize, f64)> {
        let path = format!("{}/{}_waterfall_swarm_v2.bin", dir, tag);
        let mut f = File::open(&path)?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != b"GALWFSW2" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid GALWFSW2 checkpoint magic",
            ));
        }
        let read_u32 = |file: &mut File| -> io::Result<u32> {
            let mut b = [0u8; 4];
            file.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let read_u64 = |file: &mut File| -> io::Result<u64> {
            let mut b = [0u8; 8];
            file.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let read_f64 = |file: &mut File| -> io::Result<f64> {
            let mut b = [0u8; 8];
            file.read_exact(&mut b)?;
            Ok(f64::from_le_bytes(b))
        };
        let n_layers = read_u32(&mut f)? as usize;
        let d_ffn = read_u32(&mut f)? as usize;
        let step = read_u64(&mut f)? as usize;
        let val_bpb = read_f64(&mut f)?;
        let _tau_data_saved = read_f64(&mut f)?;

        let mut model = Self::new_with_ffn(d_ffn, ref_step_bytes, 42);
        assert_eq!(model.n_layers, n_layers);
        assert_eq!(model.d_ffn, d_ffn);
        model.step = step;
        // Moment buffers `m` and `v` start fresh on load; reset bias-correction clock `tau_data_cum` to match.
        model.tau_data_cum = 0.0;

        let read_into_buf = |file: &mut File, buf: &mut Buf| -> io::Result<()> {
            let len = read_u64(file)? as usize;
            if len != buf.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Buffer length mismatch in GALWFSW2",
                ));
            }
            let mut v = vec![0.0f32; len];
            let bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 4) };
            file.read_exact(bytes)?;
            *buf = Buf::from_slice(&v);
            Ok(())
        };

        read_into_buf(&mut f, &mut model.tok_emb.w)?;
        read_into_buf(&mut f, &mut model.conv_w.w)?;
        read_into_buf(&mut f, &mut model.conv_b.w)?;
        read_into_buf(&mut f, &mut model.role_chair.w)?;
        read_into_buf(&mut f, &mut model.ln_f.w)?;
        read_into_buf(&mut f, &mut model.lm_head.w)?;
        for ch in [&mut model.mid_chamber, &mut model.top_chamber] {
            read_into_buf(&mut f, &mut ch.slot_emb.w)?;
            read_into_buf(&mut f, &mut ch.w_rec.w)?;
            read_into_buf(&mut f, &mut ch.ln_card.w)?;
            read_into_buf(&mut f, &mut ch.w_vkq.w)?;
            read_into_buf(&mut f, &mut ch.w_gate.w)?;
            read_into_buf(&mut f, &mut ch.pos_emb16.w)?;
            read_into_buf(&mut f, &mut ch.ln_chair.w)?;
            read_into_buf(&mut f, &mut ch.w_qu.w)?;
            read_into_buf(&mut f, &mut ch.bias4.w)?;
            read_into_buf(&mut f, &mut ch.w_ctx.w)?;
            read_into_buf(&mut f, &mut ch.b_ctx.w)?;
            read_into_buf(&mut f, &mut ch.w_ev.w)?;
            read_into_buf(&mut f, &mut ch.w_out.w)?;
            read_into_buf(&mut f, &mut ch.gamma.w)?;
        }
        for l in &mut model.layers {
            read_into_buf(&mut f, &mut l.ln1.w)?;
            read_into_buf(&mut f, &mut l.w_x.w)?;
            read_into_buf(&mut f, &mut l.r_gru.w)?;
            read_into_buf(&mut f, &mut l.b_gru.w)?;
            read_into_buf(&mut f, &mut l.w_o.w)?;
            read_into_buf(&mut f, &mut l.ln2.w)?;
            read_into_buf(&mut f, &mut l.w_up.w)?;
            read_into_buf(&mut f, &mut l.w_down.w)?;
        }
        Ok((model, step, val_bpb))
    }

    pub fn reset_opt_state_for_sft(&mut self, ref_sft_bytes: usize) {
        self.tau_data_cum = 0.0;
        self.ref_step_bytes = ref_sft_bytes.max(64);
    }

    /// Evaluates masked 257-class (`0..255` UTF-8 + `256` EOS) SFT response BPB + mean speaking gate.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_sft_masked(
        &self,
        prem_bk: &[usize],
        tgt_x: &[usize],
        tgt_y: &[usize],
        row_mask: &[f32],
        b: usize,
        k: usize,
        l_sh: usize,
        l_tgt: usize,
        mute: bool,
        orth_logits: Option<(f32, f32)>,
    ) -> (f64, f32) {
        let k_use = k.max(1);
        let n_prem = b * k_use;
        let rows_tgt = b * l_tgt;
        let dbgru_zero = Buf::zeros(3 * D_MODEL);

        let d_tgt_x = backend::swarm_stage_targets_i32(tgt_x);
        let d_tgt_y = backend::swarm_stage_targets_i32(tgt_y);
        let d_mask = Buf::from_slice(row_mask);
        let active_sum: f32 = row_mask.iter().copied().sum::<f32>().max(1.0);
        let inv_denom = 1.0f32 / active_sum;

        let (cards_mid_vkq, cards_mid_gate, cards_top_vkq, cards_top_gate) = if mute {
            (
                Buf::zeros(n_prem * N_CARDS * 192),
                Buf::zeros(n_prem * N_CARDS * 3),
                Buf::zeros(n_prem * N_CARDS * 192),
                Buf::zeros(n_prem * N_CARDS * 3),
            )
        } else {
            let d_prem = backend::swarm_stage_targets_i32(prem_bk);
            let rec_feats = build_recency_feats_dev(k_use);
            let xp0 = backend::delta_embed_conv4_fwd(
                &d_prem,
                &self.tok_emb.w,
                &self.conv_w.w,
                &self.conv_b.w,
                &self.role_zero,
                n_prem,
                l_sh,
                D_MODEL,
            );
            let (xp1, _) = self.layers[0].forward_seq(xp0, n_prem, l_sh, &dbgru_zero, self.d_ffn);
            let (xp2, tp1) = self.layers[1].forward_seq(xp1, n_prem, l_sh, &dbgru_zero, self.d_ffn);
            let cb_mid = self
                .mid_chamber
                .emit_cards(&xp2, &tp1.x_in, &rec_feats, b, k_use, l_sh);
            let (xp3, _) = self.layers[2].forward_seq(xp2, n_prem, l_sh, &dbgru_zero, self.d_ffn);
            let (xp4, _) = self.layers[3].forward_seq(xp3, n_prem, l_sh, &dbgru_zero, self.d_ffn);
            let cb_top = self
                .top_chamber
                .emit_cards(&xp4, &tp1.x_mid, &rec_feats, b, k_use, l_sh);
            (
                cb_mid.cards_vkq,
                cb_mid.cards_gate,
                cb_top.cards_vkq,
                cb_top.cards_gate,
            )
        };

        let xc0 = backend::delta_embed_conv4_fwd(
            &d_tgt_x,
            &self.tok_emb.w,
            &self.conv_w.w,
            &self.conv_b.w,
            &self.role_chair.w,
            b,
            l_tgt,
            D_MODEL,
        );
        let (xc1, _) = self.layers[0].forward_seq(xc0, b, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc2_base, _) = self.layers[1].forward_seq(xc1, b, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_mid = self.mid_chamber.convene_council_ex(
            &xc2_base,
            &cards_mid_vkq,
            &cards_mid_gate,
            b,
            k_use,
            l_tgt,
            mute,
            orth_logits.map(|o| o.0),
        );
        let (xc2, _, _) =
            self.mid_chamber
                .spell_stage_fwd(&xc2_base, &ct_mid, b, k_use, l_tgt, k_use - 1, 0.0);

        let (xc3, _) = self.layers[2].forward_seq(xc2, b, l_tgt, &dbgru_zero, self.d_ffn);
        let (xc4, _) = self.layers[3].forward_seq(xc3, b, l_tgt, &dbgru_zero, self.d_ffn);

        let ct_top = self.top_chamber.convene_council_ex(
            &xc4,
            &cards_top_vkq,
            &cards_top_gate,
            b,
            k_use,
            l_tgt,
            mute,
            orth_logits.map(|o| o.1),
        );
        let (x_norm_f, _) =
            backend::rnn_batched_rmsnorm_fwd(&xc4, &self.ln_f.w, 1, rows_tgt, D_MODEL, 1e-5);
        let (y_res, _, _) =
            self.top_chamber
                .spell_stage_fwd(&x_norm_f, &ct_top, b, k_use, l_tgt, k_use - 1, 0.0);
        let logits = backend::rnn_batched_linear_fwd(
            &y_res,
            &self.lm_head.w,
            1,
            rows_tgt,
            D_MODEL,
            VOCAB_PAD,
        );

        let mut loss_acc = Buf::zeros(4);
        let _ = backend::wf_weighted_ce_vocab_dev(
            &logits,
            &d_tgt_y,
            Some(&d_mask),
            Some((&mut loss_acc, 0)),
            rows_tgt,
            VOCAB_PAD,
            257,
            1,
            0,
            inv_denom,
            0.0,
            false,
        );
        let ce_nats = backend::swarm_unpack_losses_f64(&loss_acc, 1)[0];
        let bpb = ce_nats / std::f64::consts::LN_2;

        let gate_mean = if mute {
            0.0
        } else {
            let act_vec = ct_top.act_stages.to_vec();
            let sum: f64 = act_vec.iter().map(|&v| v as f64).sum();
            (sum / ((b * k_use * l_tgt).max(1) as f64)) as f32
        };
        (bpb, gate_mean)
    }
}
