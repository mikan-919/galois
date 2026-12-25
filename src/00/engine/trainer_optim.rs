use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};

pub static S4_STATIC_1D_KAPPA_BITS: AtomicU32 = AtomicU32::new(0x3f80_0000); // 1.0f32

pub fn set_s4_static_1d_kappa(kappa: f32) {
    S4_STATIC_1D_KAPPA_BITS.store(kappa.to_bits(), AtomicOrdering::Relaxed);
}

#[allow(unused_imports)]
use super::*;

impl FlagshipTrainer {
    pub fn step_opt_ex(
        &mut self,
        lr: f32,
        wd: f32,
        grad_scale: f32,
        max_grad_norm: f32,
        read_gnorm: bool,
    ) -> f32 {
        self.step += 1;
        let s = self.step;
        self.model.sync_and_update_moe_balances();

        let dtau = if self.rc_muon {
            let dt = if let Some(k) = self.fixed_dtau_override {
                k.clamp(1e-3, 64.0)
            } else if self.rc_mode >= 5 {
                ((self.last_step_bytes.max(1) as f32) / (self.ref_step_bytes.max(1) as f32))
                    .clamp(1e-3, 64.0)
            } else {
                ((self.last_step_bytes.max(1) as f32) / (self.ref_step_bytes.max(1) as f32))
                    .clamp(0.25, 16.0)
            };
            self.tau_data_cum += dt as f64;
            dt
        } else {
            1.0f32
        };
        if self.per_stage_chunk_clock && self.c1_cal_ref <= 0.0 {
            self.c1_cal_ref = self.last_c1_bytes.clamp(1.0, 32.0);
            self.c2_cal_ref = if self.model.cfg.is_multiscale() {
                self.last_c2_bytes.clamp(1.0, 64.0)
            } else {
                self.c1_cal_ref
            };
        }
        let (psi_0, psi_1) = if let Some(pair) = self.custom_stage_psi {
            pair
        } else {
            match self.stage_mod_kind {
                1 => {
                    // Original RC-Muon damped live compression ratio
                    let c1 = self.last_c1_bytes.clamp(1.0, 32.0);
                    let c2 = if self.model.cfg.is_multiscale() {
                        self.last_c2_bytes.clamp(c1, 64.0)
                    } else {
                        c1
                    };
                    let p1 = if self.model.cfg.is_multiscale() {
                        (c2 / c1).powf(0.22).clamp(1.0, 1.35)
                    } else {
                        1.0
                    };
                    let p0 = c2.powf(0.16).clamp(1.0, 1.45);
                    (p0, p1)
                }
                2 => {
                    // H-Net Appendix C empirical stage multipliers (Hwang et al., 2025): (2.0, 1.5, 1.0)
                    if self.model.cfg.is_multiscale() {
                        (2.0f32, 1.5f32)
                    } else {
                        (1.5f32, 1.0f32)
                    }
                }
                3 => {
                    // H-Net Appendix C Eq. (11) normalized to Core Stage S=2: lambda^s / lambda^S = sqrt(N_{s->S} * D_S / D_s)
                    let d_s = self.model.cfg.d_trunk as f32;
                    let d_0 = self.model.cfg.d_local.max(1) as f32;
                    let c1 = self.last_c1_bytes.clamp(1.0, 32.0);
                    if self.model.cfg.is_multiscale() {
                        let d_1 = self.model.cfg.d_mid.max(1) as f32;
                        let c2 = self.last_c2_bytes.clamp(c1, 64.0);
                        ((c2 * (d_s / d_0)).sqrt(), ((c2 / c1) * (d_s / d_1)).sqrt())
                    } else {
                        ((c1 * (d_s / d_0)).sqrt(), 1.0f32)
                    }
                }
                _ => (1.0f32, 1.0f32),
            }
        };
        let lr_s0_ffn = lr * psi_0;
        let lr_s1_mid = lr * psi_1;

        #[cfg(feature = "cuda")]
        {
            self.opt_scratch.clear_step();
            {
                let gh = self.bf16_heavy_g;
                let mut main_f32: Vec<&Buf> = Vec::with_capacity(256);
                main_f32.push(&self.g_emb);
                for g in &self.g_engram_tables {
                    main_f32.push(g);
                }
                for g in &self.g_span_tables {
                    main_f32.push(g);
                }
                for g in &self.g_span2_tables {
                    main_f32.push(g);
                }
                self.g_enc.collect(&mut main_f32);
                if !self.decouple_aux_opt {
                    main_f32.extend([&self.g_aux_norm, &self.g_w_aux]);
                }
                main_f32.extend([
                    &self.g_w_span_proj,
                    &self.g_span_gate,
                    &self.g_pool_norm,
                    &self.g_pool_scale,
                    &self.g_coarse_scale,
                    &self.g_chunk_pos_emb,
                ]);
                for opt in [
                    &self.g_w_span2_proj,
                    &self.g_span2_gate,
                    &self.g_pool2_norm,
                    &self.g_pool2_scale,
                    &self.g_coarse_scale2,
                    &self.g_chunk2_pos_emb,
                ] {
                    if let Some(ref b) = opt {
                        main_f32.push(b);
                    }
                }
                for dg in &self.g_dec {
                    dg.collect(&mut main_f32);
                }
                main_f32.extend([
                    &self.g_out_engram_proj,
                    &self.g_out_engram_gate,
                    &self.g_norm_f,
                    &self.g_lm_head,
                ]);
                for b in main_f32 {
                    self.opt_scratch.main_g_ptrs.push(b.as_ptr());
                    self.opt_scratch.main_g_lens.push(b.len() as i32);
                }
                for (gb, wb) in [
                    (&self.g_w_up, &self.model.w_up),
                    (&self.g_w_down, &self.model.w_down),
                ] {
                    self.opt_scratch.main_g_ptrs.push(gb.as_ptr());
                    self.opt_scratch.main_g_lens.push(if gh {
                        -(wb.len() as i32)
                    } else {
                        gb.len() as i32
                    });
                }
                for (g_opt, w_opt) in [
                    (&self.g_w_up2, &self.model.w_up2),
                    (&self.g_w_down2, &self.model.w_down2),
                ] {
                    if let (Some(gb), Some(wb)) = (g_opt, w_opt) {
                        self.opt_scratch.main_g_ptrs.push(gb.as_ptr());
                        self.opt_scratch.main_g_lens.push(if gh {
                            -(wb.len() as i32)
                        } else {
                            gb.len() as i32
                        });
                    }
                }
                for (mg, mb) in self.g_mid_enc.iter().zip(&self.model.mid_enc_blocks) {
                    mg.push_norm_descs(
                        mb,
                        &mut self.opt_scratch.main_g_ptrs,
                        &mut self.opt_scratch.main_g_lens,
                    );
                }
                for (tg, tb) in self.g_trunk.iter().zip(&self.model.trunk_blocks) {
                    tg.push_norm_descs(
                        tb,
                        &mut self.opt_scratch.main_g_ptrs,
                        &mut self.opt_scratch.main_g_lens,
                    );
                }
                for (mg, mb) in self.g_mid_dec.iter().zip(&self.model.mid_dec_blocks) {
                    mg.push_norm_descs(
                        mb,
                        &mut self.opt_scratch.main_g_ptrs,
                        &mut self.opt_scratch.main_g_lens,
                    );
                }
                if self.decouple_aux_opt {
                    self.opt_scratch
                        .aux_g_ptrs
                        .extend([self.g_aux_norm.as_ptr(), self.g_w_aux.as_ptr()]);
                    self.opt_scratch
                        .aux_g_lens
                        .extend([self.g_aux_norm.len() as i32, self.g_w_aux.len() as i32]);
                }
            }

            let norm_sq_dev = backend::multi_grad_norm2_ptrs(
                &self.opt_scratch.main_g_ptrs,
                &self.opt_scratch.main_g_lens,
                &self.opt_scratch.aux_g_ptrs,
                &self.opt_scratch.aux_g_lens,
            );

            let sc = &mut self.opt_scratch;
            sc.push_1d(
                &mut self.o_emb,
                &mut self.model.tok_emb,
                &self.g_emb,
                lr * 2.0,
                0.0,
                0,
            );
            for i in 0..self.model.engram_tables.len() {
                sc.push_1d(
                    &mut self.o_engram[i],
                    &mut self.model.engram_tables[i],
                    &self.g_engram_tables[i],
                    lr * 3.5,
                    0.005,
                    0,
                );
            }
            for i in 0..self.model.span_tables.len() {
                sc.push_1d(
                    &mut self.o_span[i],
                    &mut self.model.span_tables[i],
                    &self.g_span_tables[i],
                    lr * 3.5,
                    0.005,
                    0,
                );
            }
            for i in 0..self.model.span2_tables.len() {
                sc.push_1d(
                    &mut self.o_span2[i],
                    &mut self.model.span2_tables[i],
                    &self.g_span2_tables[i],
                    lr * 3.5,
                    0.005,
                    0,
                );
            }
            sc.push_local_ex(
                &mut self.o_enc,
                &mut self.model.enc_block,
                &self.g_enc,
                lr,
                lr_s0_ffn,
                wd,
            );

            if self.decouple_aux_opt {
                let lr_aux = (lr * 4.0).max(2.0e-3);
                sc.push_1d(
                    &mut self.o_aux_norm,
                    &mut self.model.aux_norm,
                    &self.g_aux_norm,
                    lr_aux,
                    0.0,
                    1,
                );
                sc.push_2d(
                    &mut self.o_w_aux,
                    &mut self.model.w_aux,
                    &self.g_w_aux,
                    lr_aux,
                    wd,
                    1,
                );
            } else {
                sc.push_1d(
                    &mut self.o_aux_norm,
                    &mut self.model.aux_norm,
                    &self.g_aux_norm,
                    lr,
                    0.0,
                    0,
                );
                sc.push_2d(
                    &mut self.o_w_aux,
                    &mut self.model.w_aux,
                    &self.g_w_aux,
                    lr * 2.0,
                    wd,
                    0,
                );
            }
            if self.last_did_route1_sup {
                sc.push_1d(
                    &mut self.o_w_route1,
                    &mut self.model.w_route1,
                    &self.g_w_route1,
                    lr * 5.0,
                    0.01,
                    2,
                );
            }

            let gh = self.bf16_heavy_g;
            sc.push_2d(
                &mut self.o_w_span_proj,
                &mut self.model.w_span_proj,
                &self.g_w_span_proj,
                lr_s0_ffn,
                wd,
                0,
            );
            sc.push_1d(
                &mut self.o_span_gate,
                &mut self.model.span_gate,
                &self.g_span_gate,
                lr,
                0.0,
                0,
            );
            sc.push_1d(
                &mut self.o_pool_norm,
                &mut self.model.pool_norm,
                &self.g_pool_norm,
                lr,
                0.0,
                0,
            );
            sc.push_1d(
                &mut self.o_pool_scale,
                &mut self.model.pool_scale,
                &self.g_pool_scale,
                lr,
                0.0,
                0,
            );
            sc.push_2d_ex(
                &mut self.o_w_up,
                &mut self.model.w_up,
                &self.g_w_up,
                lr_s0_ffn,
                wd,
                0,
                gh,
            );

            if self.model.cfg.is_multiscale() {
                sc.cur_stage_id = 1;
                for i in 0..self.model.mid_enc_blocks.len() {
                    sc.push_trunk(
                        &mut self.o_mid_enc[i],
                        &mut self.model.mid_enc_blocks[i],
                        &self.g_mid_enc[i],
                        lr_s1_mid,
                        wd,
                    );
                }
                if self.last_did_route2_sup {
                    sc.push_1d(
                        self.o_route2_norm.as_mut().unwrap(),
                        self.model.route2_norm.as_mut().unwrap(),
                        self.g_route2_norm.as_ref().unwrap(),
                        lr * 3.0,
                        0.0,
                        2,
                    );
                    sc.push_1d(
                        self.o_w_route2.as_mut().unwrap(),
                        self.model.w_route2.as_mut().unwrap(),
                        self.g_w_route2.as_ref().unwrap(),
                        lr * 5.0,
                        0.01,
                        2,
                    );
                }
                sc.push_2d(
                    self.o_w_span2_proj.as_mut().unwrap(),
                    self.model.w_span2_proj.as_mut().unwrap(),
                    self.g_w_span2_proj.as_ref().unwrap(),
                    lr_s1_mid,
                    wd,
                    0,
                );
                sc.push_1d(
                    self.o_span2_gate.as_mut().unwrap(),
                    self.model.span2_gate.as_mut().unwrap(),
                    self.g_span2_gate.as_ref().unwrap(),
                    lr_s1_mid,
                    0.0,
                    0,
                );
                sc.push_1d(
                    self.o_pool2_norm.as_mut().unwrap(),
                    self.model.pool2_norm.as_mut().unwrap(),
                    self.g_pool2_norm.as_ref().unwrap(),
                    lr_s1_mid,
                    0.0,
                    0,
                );
                sc.push_1d(
                    self.o_pool2_scale.as_mut().unwrap(),
                    self.model.pool2_scale.as_mut().unwrap(),
                    self.g_pool2_scale.as_ref().unwrap(),
                    lr_s1_mid,
                    0.0,
                    0,
                );
                sc.push_2d_ex(
                    self.o_w_up2.as_mut().unwrap(),
                    self.model.w_up2.as_mut().unwrap(),
                    self.g_w_up2.as_ref().unwrap(),
                    lr_s1_mid,
                    wd,
                    0,
                    gh,
                );
                sc.push_2d_ex(
                    self.o_w_down2.as_mut().unwrap(),
                    self.model.w_down2.as_mut().unwrap(),
                    self.g_w_down2.as_ref().unwrap(),
                    lr_s1_mid,
                    wd,
                    0,
                    gh,
                );
                sc.push_1d(
                    self.o_coarse_scale2.as_mut().unwrap(),
                    self.model.coarse_scale2.as_mut().unwrap(),
                    self.g_coarse_scale2.as_ref().unwrap(),
                    lr_s1_mid,
                    0.0,
                    0,
                );
                sc.push_1d(
                    self.o_chunk2_pos_emb.as_mut().unwrap(),
                    self.model.chunk2_pos_emb.as_mut().unwrap(),
                    self.g_chunk2_pos_emb.as_ref().unwrap(),
                    lr_s1_mid * 2.0,
                    0.0,
                    0,
                );
                for i in 0..self.model.mid_dec_blocks.len() {
                    sc.push_trunk(
                        &mut self.o_mid_dec[i],
                        &mut self.model.mid_dec_blocks[i],
                        &self.g_mid_dec[i],
                        lr_s1_mid,
                        wd,
                    );
                }
                sc.cur_stage_id = 0;
            }

            sc.push_2d_ex(
                &mut self.o_w_down,
                &mut self.model.w_down,
                &self.g_w_down,
                lr_s0_ffn,
                wd,
                0,
                gh,
            );
            sc.push_1d(
                &mut self.o_coarse_scale,
                &mut self.model.coarse_scale,
                &self.g_coarse_scale,
                lr,
                0.0,
                0,
            );
            sc.push_1d(
                &mut self.o_chunk_pos_emb,
                &mut self.model.chunk_pos_emb,
                &self.g_chunk_pos_emb,
                lr * 2.0,
                0.0,
                0,
            );

            sc.cur_stage_id = 2;
            for i in 0..self.model.trunk_blocks.len() {
                sc.push_trunk(
                    &mut self.o_trunk[i],
                    &mut self.model.trunk_blocks[i],
                    &self.g_trunk[i],
                    lr,
                    wd,
                );
            }
            sc.cur_stage_id = 0;
            for i in 0..self.model.dec_blocks.len() {
                sc.push_local_ex(
                    &mut self.o_dec[i],
                    &mut self.model.dec_blocks[i],
                    &self.g_dec[i],
                    lr,
                    lr_s0_ffn,
                    wd,
                );
            }
            sc.push_2d(
                &mut self.o_out_engram_proj,
                &mut self.model.out_engram_proj,
                &self.g_out_engram_proj,
                lr_s0_ffn,
                wd,
                0,
            );
            sc.push_1d(
                &mut self.o_out_engram_gate,
                &mut self.model.out_engram_gate,
                &self.g_out_engram_gate,
                lr,
                0.0,
                0,
            );
            sc.push_1d(
                &mut self.o_norm_f,
                &mut self.model.norm_f,
                &self.g_norm_f,
                lr,
                0.0,
                0,
            );
            sc.push_2d(
                &mut self.o_lm_head,
                &mut self.model.lm_head,
                &self.g_lm_head,
                lr * 2.0,
                wd,
                0,
            );

            if self.rc_muon {
                let rc_m = self.rc_mode;
                let s_i32 = s.max(1) as i32;
                let s4_k1d = f32::from_bits(S4_STATIC_1D_KAPPA_BITS.load(AtomicOrdering::Relaxed))
                    .clamp(1e-3, 64.0);
                let (b1_adam, b2_adam, bc1_adam, bc2_adam) = if matches!(rc_m, 21..=25) {
                    match rc_m {
                        23 => {
                            // (i) 1D Unscaled: 1.0x LR, step beta (0.90, 0.95), step WD
                            (
                                0.90f32,
                                0.95f32,
                                (1.0 - 0.90f32.powi(s_i32)).max(1e-6),
                                (1.0 - 0.95f32.powi(s_i32)).max(1e-6),
                            )
                        }
                        24 => {
                            // (ii) 1D LR-Only Sqrt(kappa_1d): sqrt(k1d) LR, step beta (0.90, 0.95), step/unclocked WD
                            let lr_dt = s4_k1d.sqrt();
                            for d in &mut sc.adam_descs {
                                if d.use_aux_norm == 0 {
                                    d.lr *= lr_dt;
                                }
                            }
                            (
                                0.90f32,
                                0.95f32,
                                (1.0 - 0.90f32.powi(s_i32)).max(1e-6),
                                (1.0 - 0.95f32.powi(s_i32)).max(1e-6),
                            )
                        }
                        22 | 25 => {
                            // (iii) 1D Full Stationary Malladi(kappa_1d): sqrt(k1d) LR, beta^k1d, bc=1-beta^(k1d*t), per-token WD
                            let lr_dt = s4_k1d.sqrt();
                            for d in &mut sc.adam_descs {
                                if d.use_aux_norm == 0 {
                                    let wd_orig = d.wd;
                                    d.lr *= lr_dt;
                                    if wd_orig > 0.0 {
                                        d.wd = wd_orig * (s4_k1d / lr_dt);
                                    }
                                }
                            }
                            let tau_1d = (s4_k1d as f64) * (s.max(1) as f64);
                            (
                                0.90f32.powf(s4_k1d),
                                0.95f32.powf(s4_k1d),
                                (1.0 - 0.90f64.powf(tau_1d)).max(1e-6) as f32,
                                (1.0 - 0.95f64.powf(tau_1d)).max(1e-6) as f32,
                            )
                        }
                        21 => {
                            // (iiib) 1D Causal Online (k1d_t = tau_t / t): parameter-free online Malladi scaling
                            let k1d_onl =
                                ((self.tau_data_cum / (s.max(1) as f64)) as f32).clamp(1e-3, 64.0);
                            let lr_dt = k1d_onl.sqrt();
                            for d in &mut sc.adam_descs {
                                if d.use_aux_norm == 0 {
                                    let wd_orig = d.wd;
                                    d.lr *= lr_dt;
                                    if wd_orig > 0.0 {
                                        d.wd = wd_orig * (k1d_onl / lr_dt);
                                    }
                                }
                            }
                            (
                                0.90f32.powf(k1d_onl),
                                0.95f32.powf(k1d_onl),
                                (1.0 - 0.90f64.powf(self.tau_data_cum)).max(1e-6) as f32,
                                (1.0 - 0.95f64.powf(self.tau_data_cum)).max(1e-6) as f32,
                            )
                        }
                        _ => unreachable!(),
                    }
                } else {
                    let lr_dt = match rc_m {
                        1 | 7 | 9 | 11 | 12 | 13 | 14 => 1.0f32,
                        2 | 5 | 6 | 8 | 10 | 19 | 20 => dtau.sqrt(),
                        _ => dtau.powf(0.68),
                    };
                    let wd_clocked = matches!(rc_m, 0..=8 | 13 | 14 | 20);
                    for d in &mut sc.adam_descs {
                        if d.use_aux_norm == 0 {
                            let wd_orig = d.wd;
                            d.lr *= lr_dt;
                            if wd_orig > 0.0 && wd_clocked {
                                d.wd = wd_orig * (dtau / lr_dt);
                            }
                        }
                    }
                    let b1_clocked = matches!(rc_m, 0..=8 | 11 | 20);
                    let b2_clocked = matches!(rc_m, 0..=8 | 12 | 14 | 20);
                    let b1_a = if !b1_clocked {
                        0.90f32
                    } else if rc_m >= 5 {
                        0.90f32.powf(dtau)
                    } else {
                        0.90f32.powf(dtau).clamp(0.45, 0.95)
                    };
                    let b2_a = if !b2_clocked {
                        0.95f32
                    } else if rc_m >= 5 {
                        0.95f32.powf(dtau)
                    } else {
                        0.95f32.powf(dtau).clamp(0.55, 0.995)
                    };
                    let bc1_a = if !b1_clocked {
                        (1.0 - 0.90f32.powi(s_i32)).max(1e-6)
                    } else {
                        (1.0 - 0.90f64.powf(self.tau_data_cum)).max(1e-6) as f32
                    };
                    let bc2_a = if !b2_clocked {
                        (1.0 - 0.95f32.powi(s_i32)).max(1e-6)
                    } else {
                        (1.0 - 0.95f64.powf(self.tau_data_cum)).max(1e-6) as f32
                    };
                    (b1_a, b2_a, bc1_a, bc2_a)
                };
                let token_sum_1d = matches!(rc_m, 9 | 10 | 14);
                let (gs_1d, mgn_1d) = if token_sum_1d {
                    (grad_scale * dtau, max_grad_norm * dtau)
                } else {
                    (grad_scale, max_grad_norm)
                };
                backend::multi_adamw_clipped_bc(
                    &sc.adam_descs,
                    norm_sq_dev,
                    b1_adam,
                    b2_adam,
                    1e-8,
                    bc1_adam,
                    bc2_adam,
                    gs_1d,
                    mgn_1d,
                    AUX_LOSS_WEIGHT,
                    1.0,
                );
                let wd_base_nm_lr = lr * 6.0;
                let kern_m = match rc_m {
                    19 | 21 | 22 | 23 | 24 => 8,
                    20 => 10,
                    25 => 5,
                    _ => rc_m,
                };
                let stage_dtaus = if self.per_stage_chunk_clock && self.model.cfg.is_multiscale() {
                    let dt1 = (dtau
                        * (self.c1_cal_ref.max(1.0) / self.last_c1_bytes.clamp(1.0, 32.0)))
                    .clamp(1e-3, 64.0);
                    let dt2 = (dtau
                        * (self.c2_cal_ref.max(1.0) / self.last_c2_bytes.clamp(1.0, 64.0)))
                    .clamp(1e-3, 64.0);
                    [dtau, dt1, dt2]
                } else {
                    [dtau, dtau, dtau]
                };
                if read_gnorm {
                    let mut stg_sum = [(0.0f32, 0.0f32, 0.0f32, 0.0f32); 3];
                    let mut tot_sum = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for grp in &sc.nm_groups {
                        if !grp.p_ptrs.is_empty() {
                            let stg = (grp.stage_id as usize).min(2);
                            let grp_dt = stage_dtaus[stg];
                            backend::rc_muon_reset_telemetry();
                            let dtau_vec = vec![grp_dt; grp.p_ptrs.len()];
                            backend::rc_muon_step_multi_dtau_clipped_ex(
                                &grp.p_ptrs,
                                &grp.g_ptrs,
                                &grp.m_ptrs,
                                &grp.v_ptrs,
                                &dtau_vec,
                                grp.rows,
                                grp.cols,
                                grp.lr,
                                wd_base_nm_lr,
                                grp.wd,
                                kern_m,
                                norm_sq_dev,
                                grad_scale,
                                max_grad_norm,
                                grp.g_is_bf16,
                                grp.m_is_bf16,
                            );
                            let (gm, gc, ga) = backend::rc_muon_read_telemetry();
                            let w = grp.p_ptrs.len() as f32;
                            tot_sum.0 += gm * w;
                            tot_sum.1 += gc * w;
                            tot_sum.2 += ga * w;
                            tot_sum.3 += w;
                            stg_sum[stg].0 += gm * w;
                            stg_sum[stg].1 += gc * w;
                            stg_sum[stg].2 += ga * w;
                            stg_sum[stg].3 += w;
                        }
                    }
                    let tc = tot_sum.3.max(1.0);
                    self.last_rc_telem = (tot_sum.0 / tc, tot_sum.1 / tc, tot_sum.2 / tc);
                    for k in 0..3 {
                        let sc_k = stg_sum[k].3;
                        self.last_stage_rc_telem[k] = if sc_k > 0.0 {
                            (
                                stg_sum[k].0 / sc_k,
                                stg_sum[k].1 / sc_k,
                                stg_sum[k].2 / sc_k,
                            )
                        } else {
                            self.last_rc_telem
                        };
                    }
                } else {
                    for grp in &sc.nm_groups {
                        if !grp.p_ptrs.is_empty() {
                            let stg = (grp.stage_id as usize).min(2);
                            let grp_dt = stage_dtaus[stg];
                            let dtau_vec = vec![grp_dt; grp.p_ptrs.len()];
                            backend::rc_muon_step_multi_dtau_clipped_ex(
                                &grp.p_ptrs,
                                &grp.g_ptrs,
                                &grp.m_ptrs,
                                &grp.v_ptrs,
                                &dtau_vec,
                                grp.rows,
                                grp.cols,
                                grp.lr,
                                wd_base_nm_lr,
                                grp.wd,
                                kern_m,
                                norm_sq_dev,
                                grad_scale,
                                max_grad_norm,
                                grp.g_is_bf16,
                                grp.m_is_bf16,
                            );
                        }
                    }
                }
            } else {
                backend::multi_adamw_clipped(
                    &sc.adam_descs,
                    norm_sq_dev,
                    0.9,
                    0.95,
                    1e-8,
                    s,
                    grad_scale,
                    max_grad_norm,
                    AUX_LOSS_WEIGHT,
                    1.0,
                );
                for grp in &sc.nm_groups {
                    if !grp.p_ptrs.is_empty() {
                        backend::normuon_step_batched_clipped_ex(
                            &grp.p_ptrs,
                            &grp.g_ptrs,
                            &grp.m_ptrs,
                            &grp.v_ptrs,
                            grp.rows,
                            grp.cols,
                            grp.lr,
                            grp.wd,
                            s,
                            norm_sq_dev,
                            grad_scale,
                            max_grad_norm,
                            grp.g_is_bf16,
                            grp.m_is_bf16,
                        );
                    }
                }
            }
            backend::invalidate_multi_w_cache();
            if read_gnorm {
                backend::read_grad_norm2(grad_scale).0
            } else {
                0.0
            }
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = read_gnorm;
            let mut all_g: Vec<&Buf> = Vec::with_capacity(512);
            all_g.push(&self.g_emb);
            for g in &self.g_engram_tables {
                all_g.push(g);
            }
            for g in &self.g_span_tables {
                all_g.push(g);
            }
            for g in &self.g_span2_tables {
                all_g.push(g);
            }
            self.g_enc.collect(&mut all_g);
            if !self.decouple_aux_opt {
                all_g.extend([&self.g_aux_norm, &self.g_w_aux]);
            }
            all_g.extend([
                &self.g_w_span_proj,
                &self.g_span_gate,
                &self.g_pool_norm,
                &self.g_pool_scale,
                &self.g_w_up,
                &self.g_w_down,
                &self.g_coarse_scale,
                &self.g_chunk_pos_emb,
            ]);
            for mg in &self.g_mid_enc {
                mg.collect(&mut all_g);
            }
            for opt in [
                &self.g_w_span2_proj,
                &self.g_span2_gate,
                &self.g_pool2_norm,
                &self.g_pool2_scale,
                &self.g_w_up2,
                &self.g_w_down2,
                &self.g_coarse_scale2,
                &self.g_chunk2_pos_emb,
            ] {
                if let Some(ref b) = opt {
                    all_g.push(b);
                }
            }
            for tg in &self.g_trunk {
                tg.collect(&mut all_g);
            }
            for mg in &self.g_mid_dec {
                mg.collect(&mut all_g);
            }
            for dg in &self.g_dec {
                dg.collect(&mut all_g);
            }
            all_g.extend([
                &self.g_out_engram_proj,
                &self.g_out_engram_gate,
                &self.g_norm_f,
                &self.g_lm_head,
            ]);

            let gnorm = backend::global_grad_norm(&all_g, grad_scale);
            let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
                max_grad_norm / gnorm
            } else {
                1.0
            };
            let eff = grad_scale * clip;

            self.o_emb
                .step(&mut self.model.tok_emb, &self.g_emb, lr * 2.0, 0.0, s, eff);
            for i in 0..self.model.engram_tables.len() {
                self.o_engram[i].step(
                    &mut self.model.engram_tables[i],
                    &self.g_engram_tables[i],
                    lr * 3.5,
                    0.005,
                    s,
                    eff,
                );
            }
            for i in 0..self.model.span_tables.len() {
                self.o_span[i].step(
                    &mut self.model.span_tables[i],
                    &self.g_span_tables[i],
                    lr * 3.5,
                    0.005,
                    s,
                    eff,
                );
            }
            for i in 0..self.model.span2_tables.len() {
                self.o_span2[i].step(
                    &mut self.model.span2_tables[i],
                    &self.g_span2_tables[i],
                    lr * 3.5,
                    0.005,
                    s,
                    eff,
                );
            }
            self.o_enc
                .step(&mut self.model.enc_block, &self.g_enc, lr, wd, s, eff);

            if self.decouple_aux_opt {
                let aux_gn =
                    (backend::global_grad_norm(&[&self.g_aux_norm, &self.g_w_aux], grad_scale)
                        / AUX_LOSS_WEIGHT)
                        .max(1e-6);
                let aux_clip = if aux_gn > 1.0 { 1.0 / aux_gn } else { 1.0 };
                let eff_aux = (grad_scale / AUX_LOSS_WEIGHT) * aux_clip;
                let lr_aux = (lr * 4.0).max(2.0e-3);
                self.o_aux_norm.step(
                    &mut self.model.aux_norm,
                    &self.g_aux_norm,
                    lr_aux,
                    0.0,
                    s,
                    eff_aux,
                );
                self.o_w_aux
                    .step(&mut self.model.w_aux, &self.g_w_aux, lr_aux, wd, s, eff_aux);
            } else {
                self.o_aux_norm
                    .step(&mut self.model.aux_norm, &self.g_aux_norm, lr, 0.0, s, eff);
                self.o_w_aux
                    .step(&mut self.model.w_aux, &self.g_w_aux, lr * 2.0, wd, s, eff);
            }
            if self.last_did_route1_sup {
                self.o_w_route1.step(
                    &mut self.model.w_route1,
                    &self.g_w_route1,
                    lr * 5.0,
                    0.01,
                    s,
                    1.0,
                );
            }

            self.o_w_span_proj.step(
                &mut self.model.w_span_proj,
                &self.g_w_span_proj,
                lr,
                wd,
                s,
                eff,
            );
            self.o_span_gate.step(
                &mut self.model.span_gate,
                &self.g_span_gate,
                lr,
                0.0,
                s,
                eff,
            );
            self.o_pool_norm.step(
                &mut self.model.pool_norm,
                &self.g_pool_norm,
                lr,
                0.0,
                s,
                eff,
            );
            self.o_pool_scale.step(
                &mut self.model.pool_scale,
                &self.g_pool_scale,
                lr,
                0.0,
                s,
                eff,
            );
            self.o_w_up
                .step(&mut self.model.w_up, &self.g_w_up, lr, wd, s, eff);

            if self.model.cfg.is_multiscale() {
                for i in 0..self.model.mid_enc_blocks.len() {
                    self.o_mid_enc[i].step_non_batched(
                        &mut self.model.mid_enc_blocks[i],
                        &self.g_mid_enc[i],
                        lr,
                        wd,
                        s,
                        eff,
                        false,
                    );
                }
                if self.last_did_route2_sup {
                    self.o_route2_norm.as_mut().unwrap().step(
                        self.model.route2_norm.as_mut().unwrap(),
                        self.g_route2_norm.as_ref().unwrap(),
                        lr * 3.0,
                        0.0,
                        s,
                        1.0,
                    );
                    self.o_w_route2.as_mut().unwrap().step(
                        self.model.w_route2.as_mut().unwrap(),
                        self.g_w_route2.as_ref().unwrap(),
                        lr * 5.0,
                        0.01,
                        s,
                        1.0,
                    );
                }
                self.o_w_span2_proj.as_mut().unwrap().step(
                    self.model.w_span2_proj.as_mut().unwrap(),
                    self.g_w_span2_proj.as_ref().unwrap(),
                    lr,
                    wd,
                    s,
                    eff,
                );
                self.o_span2_gate.as_mut().unwrap().step(
                    self.model.span2_gate.as_mut().unwrap(),
                    self.g_span2_gate.as_ref().unwrap(),
                    lr,
                    0.0,
                    s,
                    eff,
                );
                self.o_pool2_norm.as_mut().unwrap().step(
                    self.model.pool2_norm.as_mut().unwrap(),
                    self.g_pool2_norm.as_ref().unwrap(),
                    lr,
                    0.0,
                    s,
                    eff,
                );
                self.o_pool2_scale.as_mut().unwrap().step(
                    self.model.pool2_scale.as_mut().unwrap(),
                    self.g_pool2_scale.as_ref().unwrap(),
                    lr,
                    0.0,
                    s,
                    eff,
                );
                self.o_w_up2.as_mut().unwrap().step(
                    self.model.w_up2.as_mut().unwrap(),
                    self.g_w_up2.as_ref().unwrap(),
                    lr,
                    wd,
                    s,
                    eff,
                );
                self.o_w_down2.as_mut().unwrap().step(
                    self.model.w_down2.as_mut().unwrap(),
                    self.g_w_down2.as_ref().unwrap(),
                    lr,
                    wd,
                    s,
                    eff,
                );
                self.o_coarse_scale2.as_mut().unwrap().step(
                    self.model.coarse_scale2.as_mut().unwrap(),
                    self.g_coarse_scale2.as_ref().unwrap(),
                    lr,
                    0.0,
                    s,
                    eff,
                );
                self.o_chunk2_pos_emb.as_mut().unwrap().step(
                    self.model.chunk2_pos_emb.as_mut().unwrap(),
                    self.g_chunk2_pos_emb.as_ref().unwrap(),
                    lr * 2.0,
                    0.0,
                    s,
                    eff,
                );
                for i in 0..self.model.mid_dec_blocks.len() {
                    self.o_mid_dec[i].step_non_batched(
                        &mut self.model.mid_dec_blocks[i],
                        &self.g_mid_dec[i],
                        lr,
                        wd,
                        s,
                        eff,
                        false,
                    );
                }
            }

            self.o_w_down
                .step(&mut self.model.w_down, &self.g_w_down, lr, wd, s, eff);
            self.o_coarse_scale.step(
                &mut self.model.coarse_scale,
                &self.g_coarse_scale,
                lr,
                0.0,
                s,
                eff,
            );
            self.o_chunk_pos_emb.step(
                &mut self.model.chunk_pos_emb,
                &self.g_chunk_pos_emb,
                lr * 2.0,
                0.0,
                s,
                eff,
            );

            for i in 0..self.model.trunk_blocks.len() {
                self.o_trunk[i].step_non_batched(
                    &mut self.model.trunk_blocks[i],
                    &self.g_trunk[i],
                    lr,
                    wd,
                    s,
                    eff,
                    false,
                );
            }
            for i in 0..self.model.dec_blocks.len() {
                self.o_dec[i].step(
                    &mut self.model.dec_blocks[i],
                    &self.g_dec[i],
                    lr,
                    wd,
                    s,
                    eff,
                );
            }
            self.o_out_engram_proj.step(
                &mut self.model.out_engram_proj,
                &self.g_out_engram_proj,
                lr,
                wd,
                s,
                eff,
            );
            self.o_out_engram_gate.step(
                &mut self.model.out_engram_gate,
                &self.g_out_engram_gate,
                lr,
                0.0,
                s,
                eff,
            );
            self.o_norm_f
                .step(&mut self.model.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
            self.o_lm_head.step(
                &mut self.model.lm_head,
                &self.g_lm_head,
                lr * 2.0,
                wd,
                s,
                eff,
            );
            gnorm
        }
    }
}
