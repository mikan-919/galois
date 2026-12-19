#[allow(unused_imports)]
use super::*;

impl IceNetTrainer {
    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step += 1;
        let s = self.step;

        let mut all_g: Vec<&Buf> = Vec::with_capacity(128);
        all_g.push(&self.g_emb);
        for g in &self.g_engram_tables {
            all_g.push(g);
        }
        for g in &self.g_span_tables {
            all_g.push(g);
        }
        all_g.extend([
            &self.g_enc.norm1,
            &self.g_enc.canon_w,
            &self.g_enc.norm2,
            &self.g_enc.engram_proj,
            &self.g_enc.engram_gate,
        ]);
        all_g.extend([
            &self.g_aux_norm,
            &self.g_w_aux,
            &self.g_w_span_proj,
            &self.g_span_gate,
            &self.g_pool_norm,
            &self.g_pool_scale,
            &self.g_w_up,
            &self.g_w_down,
            &self.g_coarse_scale,
            &self.g_chunk_pos_emb,
        ]);
        if self.mode.is_two_stage() {
            all_g.extend([
                &self.g_s2_norm,
                &self.g_w_aux2,
                &self.g_pool_norm2,
                &self.g_pool_scale2,
                &self.g_coarse_scale2,
                &self.g_s2_pos_emb,
            ]);
            if self.mode.toll2().is_some() {
                all_g.push(&self.g_w_aux_b1);
            }
        }
        for (b, g) in self.trunk_blocks.iter().zip(self.g_trunk.iter()) {
            if b.mode == 1 {
                all_g.extend([
                    &g.norm1,
                    &g.qkv_w,
                    &g.ks_w,
                    &g.qaks_w,
                    &g.out_proj_w,
                    &g.norm2,
                    &g.w1,
                    &g.w2,
                ]);
            } else {
                all_g.extend([
                    &g.norm1,
                    &g.qkv_w,
                    &g.q_norm,
                    &g.k_norm,
                    &g.v_res_alpha,
                    &g.ks_w,
                    &g.gate_w,
                    &g.out_proj_w,
                    &g.norm2,
                    &g.w1,
                    &g.w2,
                ]);
                if b.mode == 2 {
                    all_g.extend([&g.beta_w, &g.gloc_w, &g.gglb_w]);
                }
            }
        }
        all_g.extend([
            &self.g_dec.norm1,
            &self.g_dec.canon_w,
            &self.g_dec.norm2,
            &self.g_dec.w1,
            &self.g_dec.w2,
            &self.g_dec.engram_proj,
            &self.g_dec.engram_gate,
            &self.g_norm_f,
            &self.g_lm_head,
        ]);
        if self.use_factor_engram {
            all_g.extend([&self.g_factor_q_norm, &self.g_d_dict, &self.g_factor_scale]);
        } else {
            all_g.extend([&self.g_out_engram_proj, &self.g_out_engram_gate]);
        }
        if self.dec_block.swa_window > 0 {
            all_g.extend([
                &self.g_dec.qkv_w,
                &self.g_dec.q_norm,
                &self.g_dec.k_norm,
                &self.g_dec.ks_w,
                &self.g_dec.gate_w,
                &self.g_dec.out_proj_w,
            ]);
        }
        for (eb, eg) in self.extra_dec_blocks.iter().zip(self.g_extra_dec.iter()) {
            all_g.extend([
                &eg.norm1,
                &eg.canon_w,
                &eg.norm2,
                &eg.w1,
                &eg.w2,
                &eg.engram_proj,
                &eg.engram_gate,
            ]);
            if eb.swa_window > 0 {
                all_g.extend([
                    &eg.qkv_w,
                    &eg.q_norm,
                    &eg.k_norm,
                    &eg.ks_w,
                    &eg.gate_w,
                    &eg.out_proj_w,
                ]);
            }
        }

        let gnorm = backend::global_grad_norm(&all_g, grad_scale);
        let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            max_grad_norm / gnorm
        } else {
            1.0
        };
        let eff = grad_scale * clip;
        let use_batched_nm = backend::is_fast_gemm() && self.trunk_blocks.len() > 1;

        self.o_emb
            .step(&mut self.tok_emb, &self.g_emb, lr * 2.0, 0.0, s, eff);
        for i in 0..self.engram_tables.len() {
            self.o_engram[i].step(
                &mut self.engram_tables[i],
                &self.g_engram_tables[i],
                lr * 3.5,
                0.005,
                s,
                eff,
            );
        }
        for i in 0..self.span_tables.len() {
            self.o_span[i].step(
                &mut self.span_tables[i],
                &self.g_span_tables[i],
                lr * 3.5,
                0.005,
                s,
                eff,
            );
        }
        self.o_enc.step(
            &mut self.enc_block,
            &self.g_enc,
            lr,
            wd,
            s,
            eff,
            use_batched_nm,
        );
        if self.decouple_aux_opt {
            let aux_gn =
                (backend::global_grad_norm(&[&self.g_aux_norm, &self.g_w_aux], grad_scale)
                    / AUX_LOSS_WEIGHT)
                    .max(1e-6);
            let aux_clip = if aux_gn > 1.0 { 1.0 / aux_gn } else { 1.0 };
            let eff_aux = (grad_scale / AUX_LOSS_WEIGHT) * aux_clip;
            let lr_aux = (lr * 4.0).max(2.0e-3);
            self.o_aux_norm.step(
                &mut self.aux_norm,
                &self.g_aux_norm,
                lr_aux,
                0.0,
                s,
                eff_aux,
            );
            self.o_w_aux
                .step(&mut self.w_aux, &self.g_w_aux, lr_aux, wd, s, eff_aux);
        } else {
            self.o_aux_norm
                .step(&mut self.aux_norm, &self.g_aux_norm, lr, 0.0, s, eff);
            self.o_w_aux
                .step(&mut self.w_aux, &self.g_w_aux, lr * 2.0, wd, s, eff);
        }
        if self.last_did_route1_sup {
            self.o_w_route1
                .step(&mut self.w_route1, &self.g_w_route1, lr * 5.0, 0.01, s, 1.0);
        }
        self.o_w_span_proj
            .step(&mut self.w_span_proj, &self.g_w_span_proj, lr, wd, s, eff);
        self.o_span_gate
            .step(&mut self.span_gate, &self.g_span_gate, lr, 0.0, s, eff);
        self.o_pool_norm
            .step(&mut self.pool_norm, &self.g_pool_norm, lr, 0.0, s, eff);
        self.o_pool_scale
            .step(&mut self.pool_scale, &self.g_pool_scale, lr, 0.0, s, eff);
        if !use_batched_nm {
            self.o_w_up
                .step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
            self.o_w_down
                .step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
            if !self.use_factor_engram {
                self.o_out_engram_proj.step(
                    &mut self.out_engram_proj,
                    &self.g_out_engram_proj,
                    lr,
                    wd,
                    s,
                    eff,
                );
            }
        }
        for i in 0..self.trunk_blocks.len() {
            self.o_trunk[i].step(
                &mut self.trunk_blocks[i],
                &self.g_trunk[i],
                lr,
                wd,
                s,
                eff,
                use_batched_nm,
            );
        }
        if self.mode.is_two_stage() {
            if self.decouple_aux_opt {
                let aux2_gn =
                    (backend::global_grad_norm(&[&self.g_s2_norm, &self.g_w_aux2], grad_scale)
                        / AUX_LOSS_WEIGHT)
                        .max(1e-6);
                let aux2_clip = if aux2_gn > 1.0 { 1.0 / aux2_gn } else { 1.0 };
                let eff_aux2 = (grad_scale / AUX_LOSS_WEIGHT) * aux2_clip;
                let lr_aux2 = (lr * 4.0).max(1.5e-3);
                self.o_s2_norm.step(
                    &mut self.s2_norm,
                    &self.g_s2_norm,
                    lr_aux2,
                    0.0,
                    s,
                    eff_aux2,
                );
                self.o_w_aux2
                    .step(&mut self.w_aux2, &self.g_w_aux2, lr_aux2, wd, s, eff_aux2);
            } else {
                self.o_s2_norm
                    .step(&mut self.s2_norm, &self.g_s2_norm, lr, 0.0, s, eff);
                self.o_w_aux2
                    .step(&mut self.w_aux2, &self.g_w_aux2, lr * 2.0, wd, s, eff);
            }
            if self.mode.toll2().is_some() {
                self.o_w_aux_b1
                    .step(&mut self.w_aux_b1, &self.g_w_aux_b1, lr * 2.0, wd, s, eff);
            }
            if self.last_did_route2_sup {
                self.o_w_route2
                    .step(&mut self.w_route2, &self.g_w_route2, lr * 5.0, 0.01, s, 1.0);
            }
            self.o_pool_norm2
                .step(&mut self.pool_norm2, &self.g_pool_norm2, lr, 0.0, s, eff);
            self.o_pool_scale2
                .step(&mut self.pool_scale2, &self.g_pool_scale2, lr, 0.0, s, eff);
            self.o_coarse_scale2.step(
                &mut self.coarse_scale2,
                &self.g_coarse_scale2,
                lr,
                0.0,
                s,
                eff,
            );
            self.o_s2_pos_emb.step(
                &mut self.s2_pos_emb,
                &self.g_s2_pos_emb,
                lr * 2.0,
                0.0,
                s,
                eff,
            );
        }
        self.o_coarse_scale.step(
            &mut self.coarse_scale,
            &self.g_coarse_scale,
            lr,
            0.0,
            s,
            eff,
        );
        self.o_chunk_pos_emb.step(
            &mut self.chunk_pos_emb,
            &self.g_chunk_pos_emb,
            lr * 2.0,
            0.0,
            s,
            eff,
        );
        self.o_dec.step(
            &mut self.dec_block,
            &self.g_dec,
            lr,
            wd,
            s,
            eff,
            use_batched_nm,
        );
        for i in 0..self.extra_dec_blocks.len() {
            // Pass `skip_nm = false` so `Opt2D::step` runs `normuon_step` (with `lr * 6.0`) directly on `w1`, `w2`, and `engram_proj`!
            self.o_extra_dec[i].step(
                &mut self.extra_dec_blocks[i],
                &self.g_extra_dec[i],
                lr,
                wd,
                s,
                eff,
                false,
            );
        }

        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);

            for ((o, b), g) in self
                .o_trunk
                .iter_mut()
                .zip(self.trunk_blocks.iter_mut())
                .zip(self.g_trunk.iter())
            {
                if b.mode != 1 && o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr());
                    gp.push(g.qkv_w.as_ptr());
                    mp.push(o.qkv_w.m.as_mut_ptr());
                    vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() {
                backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
            }

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            for ((o, b), g) in self
                .o_trunk
                .iter_mut()
                .zip(self.trunk_blocks.iter_mut())
                .zip(self.g_trunk.iter())
            {
                if b.mode != 1 && o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr());
                    gp.push(g.out_proj_w.as_ptr());
                    mp.push(o.out_proj_w.m.as_mut_ptr());
                    vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() {
                backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
            }

            for ((o, b), g) in self
                .o_trunk
                .iter_mut()
                .zip(self.trunk_blocks.iter_mut())
                .zip(self.g_trunk.iter())
            {
                if b.mode == 1 {
                    o.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
                    o.out_proj_w
                        .step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
                }
            }

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            for ((o, b), g) in self
                .o_trunk
                .iter_mut()
                .zip(self.trunk_blocks.iter_mut())
                .zip(self.g_trunk.iter())
            {
                sh = (o.w1.rows, o.w1.cols);
                pp.push(b.w1.as_mut_ptr());
                gp.push(g.w1.as_ptr());
                mp.push(o.w1.m.as_mut_ptr());
                vp.push(o.w1.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            for ((o, b), g) in self
                .o_trunk
                .iter_mut()
                .zip(self.trunk_blocks.iter_mut())
                .zip(self.g_trunk.iter())
            {
                sh = (o.w2.rows, o.w2.cols);
                pp.push(b.w2.as_mut_ptr());
                gp.push(g.w2.as_ptr());
                mp.push(o.w2.m.as_mut_ptr());
                vp.push(o.w2.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            sh = (self.o_dec.w1.rows, self.o_dec.w1.cols);
            pp.push(self.dec_block.w1.as_mut_ptr());
            gp.push(self.g_dec.w1.as_ptr());
            mp.push(self.o_dec.w1.m.as_mut_ptr());
            vp.push(self.o_dec.w1.v.as_mut_ptr());
            if (self.o_w_up.rows, self.o_w_up.cols) == sh {
                pp.push(self.w_up.as_mut_ptr());
                gp.push(self.g_w_up.as_ptr());
                mp.push(self.o_w_up.m.as_mut_ptr());
                vp.push(self.o_w_up.v.as_mut_ptr());
            } else {
                self.o_w_up
                    .step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            sh = (self.o_dec.w2.rows, self.o_dec.w2.cols);
            pp.push(self.dec_block.w2.as_mut_ptr());
            gp.push(self.g_dec.w2.as_ptr());
            mp.push(self.o_dec.w2.m.as_mut_ptr());
            vp.push(self.o_dec.w2.v.as_mut_ptr());
            if (self.o_w_down.rows, self.o_w_down.cols) == sh {
                pp.push(self.w_down.as_mut_ptr());
                gp.push(self.g_w_down.as_ptr());
                mp.push(self.o_w_down.m.as_mut_ptr());
                vp.push(self.o_w_down.v.as_mut_ptr());
            } else {
                self.o_w_down
                    .step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            sh = (self.o_enc.engram_proj.rows, self.o_enc.engram_proj.cols);
            pp.push(self.enc_block.engram_proj.as_mut_ptr());
            gp.push(self.g_enc.engram_proj.as_ptr());
            mp.push(self.o_enc.engram_proj.m.as_mut_ptr());
            vp.push(self.o_enc.engram_proj.v.as_mut_ptr());
            pp.push(self.dec_block.engram_proj.as_mut_ptr());
            gp.push(self.g_dec.engram_proj.as_ptr());
            mp.push(self.o_dec.engram_proj.m.as_mut_ptr());
            vp.push(self.o_dec.engram_proj.v.as_mut_ptr());
            if !self.use_factor_engram {
                pp.push(self.out_engram_proj.as_mut_ptr());
                gp.push(self.g_out_engram_proj.as_ptr());
                mp.push(self.o_out_engram_proj.m.as_mut_ptr());
                vp.push(self.o_out_engram_proj.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
        }

        if self.use_factor_engram {
            self.o_factor_q_norm.step(
                &mut self.factor_q_norm,
                &self.g_factor_q_norm,
                lr,
                0.0,
                s,
                eff,
            );
            self.o_d_dict
                .step(&mut self.d_dict, &self.g_d_dict, lr, wd, s, eff);
            self.o_factor_scale.step(
                &mut self.factor_scale,
                &self.g_factor_scale,
                lr,
                0.0,
                s,
                eff,
            );
        } else {
            self.o_out_engram_gate.step(
                &mut self.out_engram_gate,
                &self.g_out_engram_gate,
                lr,
                0.0,
                s,
                eff,
            );
        }
        self.o_norm_f
            .step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        self.o_lm_head
            .step(&mut self.lm_head, &self.g_lm_head, lr * 2.0, wd, s, eff);
        gnorm
    }

    pub fn eval_logits_and_routes(
        &self,
        tokens: &[usize],
    ) -> (Buf, Stage1Route, Option<Stage2Route>) {
        let l = tokens.len();
        let dl = self.d_local;
        let dt = self.d_trunk;
        let eg_in = 4 * self.engram_hd;

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, 1, l, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, l, self.engram_hd);
        let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, 1, l);

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, l, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, l, dl, 256);
        let surp1_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, 1, l);
        let r1_proj4 = if self.mode.toll1().is_some() {
            Some(backend::linear(&h_aux, &self.w_route1, l, dl, 4).to_vec())
        } else {
            None
        };
        let route1 = self.run_router1(tokens, &surp1_cpu, r1_proj4.as_deref(), 1, l);
        let m1_step = route1.m1_step;

        let c1_bnd = backend::gather_rows(&x_enc, &route1.sel_idx, dl);
        let mut c1_pool_sum = Buf::zeros((m1_step + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route1.pool_dst, &mut c1_pool_sum, dl);
        let c1_pool_norm = backend::rmsnorm(&c1_pool_sum, &self.pool_norm, m1_step, dl, 1e-6);
        let c1_byte =
            backend::vec_scale_add_fwd(&c1_bnd, &c1_pool_norm, &self.pool_scale, m1_step, dl);
        let c1_up = backend::linear(&c1_byte, &self.w_up, m1_step, dl, dt);

        let s0 = backend::gather_rows(&self.span_tables[0], &route1.span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route1.span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, m1_step, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, m1_step, 2 * self.span_hd, dt);
        let c1_in =
            backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &self.span_gate, m1_step, dt);

        let (c_after_0, _, v0) = Self::fwd_trunk(&self.trunk_blocks[0], &c1_in, 1, m1_step, None);

        let (c1_out, route2_opt) = if !self.mode.is_two_stage() {
            let mut cur = clone_buf(&c_after_0);
            for l in 1..self.trunk_blocks.len() {
                let vf = if self.trunk_blocks[l].mode != 1 {
                    Some(&v0)
                } else {
                    None
                };
                let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l], &cur, 1, m1_step, vf);
                cur = nx;
            }
            (cur, None)
        } else {
            let (nf, nb) = self.effective_hg_split();
            let nt = self.trunk_blocks.len();
            let core_end = nt.saturating_sub(nb);
            let mut cur_f = clone_buf(&c_after_0);
            for l_idx in 1..nf {
                let vf = if self.trunk_blocks[l_idx].mode != 1 {
                    Some(&v0)
                } else {
                    None
                };
                let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur_f, 1, m1_step, vf);
                cur_f = nx;
            }
            let c_after_front = cur_f;

            let h_s2 = backend::rmsnorm(&c_after_front, &self.s2_norm, m1_step, dt, 1e-6);
            let s2_logits = backend::linear(&h_s2, &self.w_aux2, m1_step, dt, 256);
            let s1_span_tok: Vec<usize> =
                route1.span_h0.iter().map(|&h| (h & 255) as usize).collect();
            let surp2_cpu = backend::byte_surprisal_causal(&s2_logits, &s1_span_tok, 1, m1_step);
            let r2_proj4 = if self.mode.toll2().is_some() {
                Some(backend::linear(&h_s2, &self.w_route2, m1_step, dt, 4).to_vec())
            } else {
                None
            };
            let route2 = self.run_router2(&route1, &surp2_cpu, r2_proj4.as_deref(), 1, l);
            let m2_step = route2.m2_step;

            let c2_bnd = backend::gather_rows(&c_after_front, &route2.sel_idx, dt);
            let mut c2_pool_sum = Buf::zeros((m2_step + 1) * dt);
            backend::scatter_add_rows(&c_after_front, &route2.pool_dst, &mut c2_pool_sum, dt);
            let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &self.pool_norm2, m2_step, dt, 1e-6);
            let c2_in =
                backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, &self.pool_scale2, m2_step, dt);

            let v0_s2 = backend::gather_rows(&v0, &route2.sel_idx, dt);
            let mut cur2 = clone_buf(&c2_in);
            for l_idx in nf..core_end {
                let vf = if self.trunk_blocks[l_idx].mode != 1 {
                    Some(&v0_s2)
                } else {
                    None
                };
                let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur2, 1, m2_step, vf);
                cur2 = nx;
            }
            let c2_out = cur2;

            let p2_buf = Buf::from_slice(&route2.p_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2_out, &p2_buf, &route2.seq_offs, 1, dt);
            let mut c2_bar_pad = Buf::zeros((m2_step + 1) * dt);
            c2_bar_pad.copy_range_from(0, &c2_bar, 0, m2_step * dt);
            let c2_full = backend::gather_rows(&c2_bar_pad, &route2.s2_of_s1, dt);

            let c1_merged0 = backend::vec_scale_add_fwd(
                &c_after_front,
                &c2_full,
                &self.coarse_scale2,
                m1_step,
                dt,
            );
            let s2_pos = backend::embed_lookup(&self.s2_pos_emb, &route2.pos_in_s2, dt);
            let mut cur_b = backend::axpy(&c1_merged0, &s2_pos, 1.0);
            for l_idx in core_end..nt {
                let vf = if self.trunk_blocks[l_idx].mode != 1 {
                    Some(&v0)
                } else {
                    None
                };
                let (nx, _, _) = Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur_b, 1, m1_step, vf);
                cur_b = nx;
            }
            (cur_b, Some(route2))
        };

        let ks = self.dechunk_slots;
        let subslot_idx = self.subslot_indices(&route1);
        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, 1, dt);
        let c1_bar_dl = backend::linear(&c1_bar, &self.w_down, m1_step, dt, ks * dl);
        let c1_full = backend::gather_rows(&c1_bar_dl, &subslot_idx, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, l, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (mut x_dec, _) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, 1, l);
        for eb in &self.extra_dec_blocks {
            let (nx, _) = Self::fwd_local(eb, &eraw, &x_dec, 1, l);
            x_dec = nx;
        }
        let x_final = if self.use_factor_engram {
            let h_q = backend::rmsnorm(&x_dec, &self.factor_q_norm, l, dl, 1e-6);
            let g_raw = backend::linear(&h_q, &self.d_dict, l, dl, eg_in);
            let z_tilde = backend::mul_silu_fwd(&eraw, &g_raw);
            let e_rec = backend::matmul_nn(&z_tilde, &self.d_dict, l, eg_in, dl);
            backend::vec_scale_add_fwd(&x_dec, &e_rec, &self.factor_scale, l, dl)
        } else {
            let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, l, eg_in, dl);
            backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, l, dl)
        };
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, l, dl, 1e-6);
        (
            backend::linear(&h_f, &self.lm_head, l, dl, 256),
            route1,
            route2_opt,
        )
    }

    // =========================================================================
    // 7. True 1-Byte Causal Streaming Decoder with `768d` Trunk Skipping!
    //    Only invokes the `768d` Trunk when `route1` fires at byte `t`,
    //    reusing cached `c1_bar_dl` on all intra-chunk bytes (~70% skipped!).
    // =========================================================================
    pub fn eval_streaming_with_trunk_skip(
        &self,
        tokens: &[usize],
        skip_trunk_on_non_fire: bool,
    ) -> (Vec<f32>, usize, usize) {
        let l = tokens.len();
        let dl = self.d_local;
        let dt = self.d_trunk;
        let eg_in = 4 * self.engram_hd;

        let mut all_logits = vec![0.0f32; l * 256];
        let mut cached_c1_bar_dl: Option<Buf> = None;
        let mut trunk_calls = 0usize;
        let mut prev_n_act = 0usize;

        for t in 0..l {
            let cur_len = t + 1;
            let sub_toks = &tokens[..cur_len];

            let x0 = backend::embed_lookup(&self.tok_emb, sub_toks, dl);
            let eg_idx4 = hash_byte_engram_flat(sub_toks, 1, cur_len, self.engram_n_slots);
            let eraw =
                backend::engram4_gather(&self.engram_tables, &eg_idx4, cur_len, self.engram_hd);
            let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, 1, cur_len);

            let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, cur_len, dl, 1e-6);
            let aux_logits = backend::linear(&h_aux, &self.w_aux, cur_len, dl, 256);
            let surp1_cpu = backend::byte_surprisal_causal(&aux_logits, sub_toks, 1, cur_len);
            let r1_proj4 = if self.mode.toll1().is_some() {
                Some(backend::linear(&h_aux, &self.w_route1, cur_len, dl, 4).to_vec())
            } else {
                None
            };
            let route1 = self.run_router1(sub_toks, &surp1_cpu, r1_proj4.as_deref(), 1, cur_len);
            let cur_n_act = route1.n_active[0];
            let did_fire = cur_n_act > prev_n_act;

            if !skip_trunk_on_non_fire || did_fire || cached_c1_bar_dl.is_none() {
                trunk_calls += 1;
                prev_n_act = cur_n_act;
                let m1_step = route1.m1_step;
                let c1_bnd = backend::gather_rows(&x_enc, &route1.sel_idx, dl);
                let mut c1_pool_sum = Buf::zeros((m1_step + 1) * dl);
                backend::scatter_add_rows(&x_enc, &route1.pool_dst, &mut c1_pool_sum, dl);
                let c1_pool_norm =
                    backend::rmsnorm(&c1_pool_sum, &self.pool_norm, m1_step, dl, 1e-6);
                let c1_byte = backend::vec_scale_add_fwd(
                    &c1_bnd,
                    &c1_pool_norm,
                    &self.pool_scale,
                    m1_step,
                    dl,
                );
                let c1_up = backend::linear(&c1_byte, &self.w_up, m1_step, dl, dt);

                let s0 = backend::gather_rows(&self.span_tables[0], &route1.span_h0, self.span_hd);
                let s1 = backend::gather_rows(&self.span_tables[1], &route1.span_h1, self.span_hd);
                let s_raw = backend::concat_halves(&s0, &s1, m1_step, self.span_hd);
                let s_proj =
                    backend::linear(&s_raw, &self.w_span_proj, m1_step, 2 * self.span_hd, dt);
                let c1_in = backend::ctx_gate_add_fwd(
                    &c1_up,
                    &c1_up,
                    &s_proj,
                    &self.span_gate,
                    m1_step,
                    dt,
                );

                let (c_after_0, _, v0) =
                    Self::fwd_trunk(&self.trunk_blocks[0], &c1_in, 1, m1_step, None);
                let c1_out = if !self.mode.is_two_stage() {
                    let mut cur = clone_buf(&c_after_0);
                    for l_idx in 1..self.trunk_blocks.len() {
                        let vf = if self.trunk_blocks[l_idx].mode != 1 {
                            Some(&v0)
                        } else {
                            None
                        };
                        let (nx, _, _) =
                            Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur, 1, m1_step, vf);
                        cur = nx;
                    }
                    cur
                } else {
                    let (nf, nb) = self.effective_hg_split();
                    let nt = self.trunk_blocks.len();
                    let core_end = nt.saturating_sub(nb);
                    let mut cur_f = clone_buf(&c_after_0);
                    for l_idx in 1..nf {
                        let vf = if self.trunk_blocks[l_idx].mode != 1 {
                            Some(&v0)
                        } else {
                            None
                        };
                        let (nx, _, _) =
                            Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur_f, 1, m1_step, vf);
                        cur_f = nx;
                    }
                    let c_after_front = cur_f;
                    let h_s2 = backend::rmsnorm(&c_after_front, &self.s2_norm, m1_step, dt, 1e-6);
                    let s2_logits = backend::linear(&h_s2, &self.w_aux2, m1_step, dt, 256);
                    let s1_span_tok: Vec<usize> =
                        route1.span_h0.iter().map(|&h| (h & 255) as usize).collect();
                    let surp2_cpu =
                        backend::byte_surprisal_causal(&s2_logits, &s1_span_tok, 1, m1_step);
                    let r2_proj4 = if self.mode.toll2().is_some() {
                        Some(backend::linear(&h_s2, &self.w_route2, m1_step, dt, 4).to_vec())
                    } else {
                        None
                    };
                    let route2 =
                        self.run_router2(&route1, &surp2_cpu, r2_proj4.as_deref(), 1, cur_len);
                    let m2_step = route2.m2_step;
                    let c2_bnd = backend::gather_rows(&c_after_front, &route2.sel_idx, dt);
                    let mut c2_pool_sum = Buf::zeros((m2_step + 1) * dt);
                    backend::scatter_add_rows(
                        &c_after_front,
                        &route2.pool_dst,
                        &mut c2_pool_sum,
                        dt,
                    );
                    let c2_pool_norm =
                        backend::rmsnorm(&c2_pool_sum, &self.pool_norm2, m2_step, dt, 1e-6);
                    let c2_in = backend::vec_scale_add_fwd(
                        &c2_bnd,
                        &c2_pool_norm,
                        &self.pool_scale2,
                        m2_step,
                        dt,
                    );
                    let v0_s2 = backend::gather_rows(&v0, &route2.sel_idx, dt);
                    let mut cur2 = clone_buf(&c2_in);
                    for l_idx in nf..core_end {
                        let vf = if self.trunk_blocks[l_idx].mode != 1 {
                            Some(&v0_s2)
                        } else {
                            None
                        };
                        let (nx, _, _) =
                            Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur2, 1, m2_step, vf);
                        cur2 = nx;
                    }
                    let p2_buf = Buf::from_slice(&route2.p_sel);
                    let c2_bar = backend::hnet_ema_fwd(&cur2, &p2_buf, &route2.seq_offs, 1, dt);
                    let mut c2_bar_pad = Buf::zeros((m2_step + 1) * dt);
                    c2_bar_pad.copy_range_from(0, &c2_bar, 0, m2_step * dt);
                    let c2_full = backend::gather_rows(&c2_bar_pad, &route2.s2_of_s1, dt);
                    let c1_merged0 = backend::vec_scale_add_fwd(
                        &c_after_front,
                        &c2_full,
                        &self.coarse_scale2,
                        m1_step,
                        dt,
                    );
                    let s2_pos = backend::embed_lookup(&self.s2_pos_emb, &route2.pos_in_s2, dt);
                    let mut cur_b = backend::axpy(&c1_merged0, &s2_pos, 1.0);
                    for l_idx in core_end..nt {
                        let vf = if self.trunk_blocks[l_idx].mode != 1 {
                            Some(&v0)
                        } else {
                            None
                        };
                        let (nx, _, _) =
                            Self::fwd_trunk(&self.trunk_blocks[l_idx], &cur_b, 1, m1_step, vf);
                        cur_b = nx;
                    }
                    cur_b
                };

                let p1_buf = Buf::from_slice(&route1.p_sel);
                let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, 1, dt);
                cached_c1_bar_dl = Some(backend::linear(
                    &c1_bar,
                    &self.w_down,
                    m1_step,
                    dt,
                    self.dechunk_slots * dl,
                ));
            }

            let c1_bar_dl_ref = cached_c1_bar_dl.as_ref().unwrap();
            let subslot_idx = self.subslot_indices(&route1);
            let c1_full = backend::gather_rows(c1_bar_dl_ref, &subslot_idx, dl);

            // Local Decoder stack needs at most `n_dec_layers * (dec_swa + 4) + 8` causal suffix window!
            let n_dec_layers = 1 + self.extra_dec_blocks.len();
            let win_keep = (n_dec_layers * (self.dec_block.swa_window + 4) + 8).max(16);
            let st_dec = cur_len.saturating_sub(win_keep);
            let sub_dec_len = cur_len - st_dec;

            let x_dec0 =
                backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, cur_len, dl);
            let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
            let x_dec_in_all = backend::axpy(&x_dec0, &pos_emb, 1.0);

            let mut x_dec_win = Buf::uninit(sub_dec_len * dl);
            x_dec_win.copy_range_from(0, &x_dec_in_all, st_dec * dl, sub_dec_len * dl);
            let mut eraw_win = Buf::uninit(sub_dec_len * eg_in);
            eraw_win.copy_range_from(0, &eraw, st_dec * eg_in, sub_dec_len * eg_in);

            let (mut x_dec_w, _) =
                Self::fwd_local(&self.dec_block, &eraw_win, &x_dec_win, 1, sub_dec_len);
            for eb in &self.extra_dec_blocks {
                let (nx, _) = Self::fwd_local(eb, &eraw_win, &x_dec_w, 1, sub_dec_len);
                x_dec_w = nx;
            }
            let mut x_last = Buf::uninit(dl);
            x_last.copy_range_from(0, &x_dec_w, (sub_dec_len - 1) * dl, dl);
            let mut er_last = Buf::uninit(eg_in);
            er_last.copy_range_from(0, &eraw_win, (sub_dec_len - 1) * eg_in, eg_in);

            let x_final = if self.use_factor_engram {
                let h_q = backend::rmsnorm(&x_last, &self.factor_q_norm, 1, dl, 1e-6);
                let g_raw = backend::linear(&h_q, &self.d_dict, 1, dl, eg_in);
                let z_tilde = backend::mul_silu_fwd(&er_last, &g_raw);
                let e_rec = backend::matmul_nn(&z_tilde, &self.d_dict, 1, eg_in, dl);
                backend::vec_scale_add_fwd(&x_last, &e_rec, &self.factor_scale, 1, dl)
            } else {
                let out_e_proj = backend::linear(&er_last, &self.out_engram_proj, 1, eg_in, dl);
                backend::ctx_gate_add_fwd(
                    &x_last,
                    &x_last,
                    &out_e_proj,
                    &self.out_engram_gate,
                    1,
                    dl,
                )
            };
            let h_f = backend::rmsnorm(&x_final, &self.norm_f, 1, dl, 1e-6);
            let lg_t = backend::linear(&h_f, &self.lm_head, 1, dl, 256).to_vec();
            all_logits[t * 256..(t + 1) * 256].copy_from_slice(&lg_t);
        }

        (all_logits, trunk_calls, l)
    }
}

impl IceNetTrainer {
    /// Autoregressive byte-by-byte generation with Trunk-skipping and optional 8-state `Utf8Dfa` logit masking.
    pub fn generate_streaming_bytes(
        &self,
        prompt: &[u8],
        gen_bytes: usize,
        temp: f32,
        enforce_utf8_mask: bool,
        skip_trunk: bool,
        rng: &mut Rng,
    ) -> (Vec<u8>, usize, usize) {
        let dl = self.d_local;
        let dt = self.d_trunk;
        let eg_in = 4 * self.engram_hd;

        let mut seq: Vec<usize> = prompt.iter().map(|&b| b as usize).collect();
        let mut dfa_state = 0u8;
        for &b in prompt {
            dfa_state = UTF8_DFA.step_stream(dfa_state, b);
        }

        let mut cached_c1_bar_dl: Option<Buf> = None;
        let mut prev_n_act = 0usize;
        let mut trunk_calls = 0usize;

        for step_idx in 0..gen_bytes {
            let cur_len = seq.len();
            let x0 = backend::embed_lookup(&self.tok_emb, &seq, dl);
            let eg_idx4 = hash_byte_engram_flat(&seq, 1, cur_len, self.engram_n_slots);
            let eraw =
                backend::engram4_gather(&self.engram_tables, &eg_idx4, cur_len, self.engram_hd);
            let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, 1, cur_len);

            let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, cur_len, dl, 1e-6);
            let aux_logits = backend::linear(&h_aux, &self.w_aux, cur_len, dl, 256);
            let surp1_cpu = backend::byte_surprisal_causal(&aux_logits, &seq, 1, cur_len);
            let r1_proj4 = if self.mode.toll1().is_some() {
                Some(backend::linear(&h_aux, &self.w_route1, cur_len, dl, 4).to_vec())
            } else {
                None
            };
            let route1 = self.run_router1(&seq, &surp1_cpu, r1_proj4.as_deref(), 1, cur_len);
            let cur_n_act = route1.n_active[0];
            let did_fire = cur_n_act > prev_n_act;

            if !skip_trunk || did_fire || cached_c1_bar_dl.is_none() {
                if step_idx > 0 {
                    trunk_calls += 1;
                }
                prev_n_act = cur_n_act;
                let m1_step = route1.m1_step;
                let c1_bnd = backend::gather_rows(&x_enc, &route1.sel_idx, dl);
                let mut c1_pool_sum = Buf::zeros((m1_step + 1) * dl);
                backend::scatter_add_rows(&x_enc, &route1.pool_dst, &mut c1_pool_sum, dl);
                let c1_pool_norm =
                    backend::rmsnorm(&c1_pool_sum, &self.pool_norm, m1_step, dl, 1e-6);
                let c1_byte = backend::vec_scale_add_fwd(
                    &c1_bnd,
                    &c1_pool_norm,
                    &self.pool_scale,
                    m1_step,
                    dl,
                );
                let c1_up = backend::linear(&c1_byte, &self.w_up, m1_step, dl, dt);

                let s0 = backend::gather_rows(&self.span_tables[0], &route1.span_h0, self.span_hd);
                let s1 = backend::gather_rows(&self.span_tables[1], &route1.span_h1, self.span_hd);
                let s_raw = backend::concat_halves(&s0, &s1, m1_step, self.span_hd);
                let s_proj =
                    backend::linear(&s_raw, &self.w_span_proj, m1_step, 2 * self.span_hd, dt);
                let c1_in = backend::ctx_gate_add_fwd(
                    &c1_up,
                    &c1_up,
                    &s_proj,
                    &self.span_gate,
                    m1_step,
                    dt,
                );

                let (c_after_0, _, v0) =
                    Self::fwd_trunk(&self.trunk_blocks[0], &c1_in, 1, m1_step, None);
                let mut c1_out = clone_buf(&c_after_0);
                for l_idx in 1..self.trunk_blocks.len() {
                    let vf = if self.trunk_blocks[l_idx].mode != 1 {
                        Some(&v0)
                    } else {
                        None
                    };
                    let (nx, _, _) =
                        Self::fwd_trunk(&self.trunk_blocks[l_idx], &c1_out, 1, m1_step, vf);
                    c1_out = nx;
                }

                let p1_buf = Buf::from_slice(&route1.p_sel);
                let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, 1, dt);
                cached_c1_bar_dl = Some(backend::linear(&c1_bar, &self.w_down, m1_step, dt, dl));
            }

            let c1_bar_dl_ref = cached_c1_bar_dl.as_ref().unwrap();
            let c1_full = backend::gather_rows(c1_bar_dl_ref, &route1.chunk_of_tok, dl);

            let win_keep = (self.dec_block.swa_window + 8).max(16);
            let st_dec = cur_len.saturating_sub(win_keep);
            let sub_dec_len = cur_len - st_dec;

            let x_dec0 =
                backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, cur_len, dl);
            let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
            let x_dec_in_all = backend::axpy(&x_dec0, &pos_emb, 1.0);

            let mut x_dec_win = Buf::uninit(sub_dec_len * dl);
            x_dec_win.copy_range_from(0, &x_dec_in_all, st_dec * dl, sub_dec_len * dl);
            let mut eraw_win = Buf::uninit(sub_dec_len * eg_in);
            eraw_win.copy_range_from(0, &eraw, st_dec * eg_in, sub_dec_len * eg_in);

            let (x_dec_w, _) =
                Self::fwd_local(&self.dec_block, &eraw_win, &x_dec_win, 1, sub_dec_len);
            let mut x_last = Buf::uninit(dl);
            x_last.copy_range_from(0, &x_dec_w, (sub_dec_len - 1) * dl, dl);
            let mut er_last = Buf::uninit(eg_in);
            er_last.copy_range_from(0, &eraw_win, (sub_dec_len - 1) * eg_in, eg_in);

            let x_final = if self.use_factor_engram {
                let h_q = backend::rmsnorm(&x_last, &self.factor_q_norm, 1, dl, 1e-6);
                let g_raw = backend::linear(&h_q, &self.d_dict, 1, dl, eg_in);
                let z_tilde = backend::mul_silu_fwd(&er_last, &g_raw);
                let e_rec = backend::matmul_nn(&z_tilde, &self.d_dict, 1, eg_in, dl);
                backend::vec_scale_add_fwd(&x_last, &e_rec, &self.factor_scale, 1, dl)
            } else {
                let out_e_proj = backend::linear(&er_last, &self.out_engram_proj, 1, eg_in, dl);
                backend::ctx_gate_add_fwd(
                    &x_last,
                    &x_last,
                    &out_e_proj,
                    &self.out_engram_gate,
                    1,
                    dl,
                )
            };
            let h_f = backend::rmsnorm(&x_final, &self.norm_f, 1, dl, 1e-6);
            let mut logits = backend::linear(&h_f, &self.lm_head, 1, dl, 256).to_vec();

            // If at final steps of generation while inside a multi-byte char, force completion cleanly
            let rem_steps = gen_bytes - 1 - step_idx;
            for b_cand in 0..256usize {
                if enforce_utf8_mask {
                    let ns = UTF8_DFA.next_state(dfa_state, b_cand as u8);
                    let need_rem = match ns {
                        0 => 0,
                        1 => 1,
                        2 | 4 | 5 => 2,
                        3 | 6 | 7 => 3,
                        _ => 99,
                    };
                    if ns < 0 || need_rem > rem_steps {
                        logits[b_cand] = f32::NEG_INFINITY;
                    }
                }
            }

            let inv_t = 1.0 / temp.max(1e-4);
            let mut mx = f32::NEG_INFINITY;
            for &v in &logits {
                if v > mx {
                    mx = v;
                }
            }
            let mut probs = [0.0f32; 256];
            let mut sum_p = 0.0f32;
            for i in 0..256 {
                if logits[i].is_finite() {
                    let p = ((logits[i] - mx) * inv_t).exp();
                    probs[i] = p;
                    sum_p += p;
                }
            }
            let r = rng.uniform_f32() * sum_p;
            let mut acc = 0.0f32;
            let mut chosen = 0u8;
            for i in 0..256 {
                acc += probs[i];
                if acc >= r && probs[i] > 0.0 {
                    chosen = i as u8;
                    break;
                }
            }
            if enforce_utf8_mask {
                let ns = UTF8_DFA.next_state(dfa_state, chosen);
                dfa_state = if ns >= 0 { ns as u8 } else { 0 };
            }
            seq.push(chosen as usize);
        }

        let gen_slice: Vec<u8> = seq[prompt.len()..].iter().map(|&x| x as u8).collect();
        (gen_slice, trunk_calls, gen_bytes.saturating_sub(1).max(1))
    }
}
