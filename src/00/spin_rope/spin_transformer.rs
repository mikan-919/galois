#[allow(unused_imports)]
use super::*;

impl SpinTransformer {
    pub(crate) fn new_iso(
        mode: PosMode,
        vocab: usize,
        out_classes: usize,
        dim: usize,
        n_heads: usize,
        n_layers: usize,
        base_ffn_d: usize,
        rope_base: f32,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let head_dim = dim / n_heads;
        let omega_dim = (head_dim / 4) * 8; // om_heads = 1 shared spacetime connection
        let ffn_d = if mode == PosMode::StandardRope {
            base_ffn_d
        } else {
            let conn_params = dim * 5 + dim + dim * omega_dim;
            let ffn_reduction = (conn_params + (3 * dim / 2)) / (3 * dim);
            base_ffn_d.saturating_sub(ffn_reduction).max(64)
        };

        let emb = Param::new(rng.normal_buf(vocab * dim, 0.04));
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(SpinLayer::new(
                mode, dim, n_heads, ffn_d, rope_base, n_layers, &mut rng,
            ));
        }
        let norm_f = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
        let head = Param::new(rng.normal_buf(dim * out_classes, (1.0 / dim as f32).sqrt()));
        Self {
            out_classes,
            dim,
            emb,
            layers,
            norm_f,
            head,
            step: 0,
            tau_data_cum: 0.0,
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        self.emb.len()
            + self.layers.iter().map(|l| l.param_count()).sum::<usize>()
            + self.norm_f.len()
            + self.head.len()
    }

    pub(crate) fn zero_grad(&mut self) {
        self.emb.zero_grad();
        for l in &mut self.layers {
            l.norm1.zero_grad();
            l.wqkv.zero_grad();
            l.q_norm.zero_grad();
            l.k_norm.zero_grad();
            l.wo.zero_grad();
            if let Some(ref mut cn) = l.conn {
                cn.zero_grad();
            }
            l.norm2.zero_grad();
            l.w_up.zero_grad();
            l.w_down.zero_grad();
        }
        self.norm_f.zero_grad();
        self.head.zero_grad();
    }

    pub(crate) fn forward_logits(&self, tokens: &[usize], batch: usize, seq_len: usize) -> Buf {
        let rows = batch * seq_len;
        let mut x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        for l in &self.layers {
            let (xn, _) = l.forward(x, batch, seq_len);
            x = xn;
        }
        let xf = backend::rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);
        backend::linear(&xf, &self.head.w, rows, self.dim, self.out_classes)
    }

    pub(crate) fn train_step(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        lr: f32,
        wd: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        self.zero_grad();

        let mut x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        let mut tapes = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let (xn, tp) = l.forward(x, batch, seq_len);
            x = xn;
            tapes.push(tp);
        }
        let xf = backend::rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);
        let logits = backend::linear(&xf, &self.head.w, rows, self.dim, self.out_classes);
        let (loss, dlogits) = backend::cross_entropy(&logits, targets, rows, self.out_classes);

        let dxf = backend::linear_backward(
            &dlogits,
            &xf,
            &self.head.w,
            &mut self.head.g,
            rows,
            self.dim,
            self.out_classes,
        );
        let mut dx = backend::rmsnorm_backward(
            &x,
            &self.norm_f.w,
            &dxf,
            &mut self.norm_f.g,
            rows,
            self.dim,
            1e-5,
        );
        for (l, tp) in self.layers.iter_mut().zip(tapes.into_iter()).rev() {
            dx = l.backward(dx, tp, batch, seq_len);
        }
        backend::embed_backward(&dx, tokens, &mut self.emb.g, self.dim);

        let mut grads: Vec<&Buf> = Vec::new();
        grads.push(&self.emb.g);
        for l in &self.layers {
            grads.push(&l.norm1.g);
            grads.push(&l.wqkv.g);
            grads.push(&l.q_norm.g);
            grads.push(&l.k_norm.g);
            grads.push(&l.wo.g);
            if let Some(ref cn) = l.conn {
                cn.collect_grads(&mut grads);
            }
            grads.push(&l.norm2.g);
            grads.push(&l.w_up.g);
            grads.push(&l.w_down.g);
        }
        grads.push(&self.norm_f.g);
        grads.push(&self.head.g);
        let gnorm = backend::global_grad_norm(&grads, 1.0);
        let gscale = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 };

        self.step += 1;
        let st = self.step;
        self.emb.step(lr, wd, st, gscale);
        for l in &mut self.layers {
            l.norm1.step(lr, 0.0, st, gscale);
            l.wqkv.step(lr, wd, st, gscale);
            l.q_norm.step(lr, 0.0, st, gscale);
            l.k_norm.step(lr, 0.0, st, gscale);
            l.wo.step(lr, wd, st, gscale);
            if let Some(ref mut cn) = l.conn {
                cn.step(lr, wd, st, gscale);
            }
            l.norm2.step(lr, 0.0, st, gscale);
            l.w_up.step(lr, wd, st, gscale);
            l.w_down.step(lr, wd, st, gscale);
        }
        self.norm_f.step(lr, 0.0, st, gscale);
        self.head.step(lr, wd, st, gscale);
        loss
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn train_step_spectral(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        lr: f32,
        wd: f32,
        use_rc_muon: bool,
        dtau: f32,
        read_telem: bool,
    ) -> (f32, (f32, f32, f32)) {
        let rows = batch * seq_len;
        self.zero_grad();

        let mut x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        let mut tapes = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let (xn, tp) = l.forward(x, batch, seq_len);
            x = xn;
            tapes.push(tp);
        }
        let xf = backend::rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);
        let logits = backend::linear(&xf, &self.head.w, rows, self.dim, self.out_classes);
        let (loss, dlogits) = backend::cross_entropy(&logits, targets, rows, self.out_classes);

        let dxf = backend::linear_backward(
            &dlogits,
            &xf,
            &self.head.w,
            &mut self.head.g,
            rows,
            self.dim,
            self.out_classes,
        );
        let mut dx = backend::rmsnorm_backward(
            &x,
            &self.norm_f.w,
            &dxf,
            &mut self.norm_f.g,
            rows,
            self.dim,
            1e-5,
        );
        for (l, tp) in self.layers.iter_mut().zip(tapes.into_iter()).rev() {
            dx = l.backward(dx, tp, batch, seq_len);
        }
        backend::embed_backward(&dx, tokens, &mut self.emb.g, self.dim);

        self.step += 1;
        let st = self.step;
        self.tau_data_cum += dtau as f64;
        let mut telem = (1.0f32, 0.0f32, 0.0f32);

        #[cfg(feature = "cuda")]
        {
            let mut g_ptrs: Vec<*const f32> = Vec::with_capacity(64);
            let mut g_lens: Vec<i32> = Vec::with_capacity(64);
            let mut push_g = |b: &Buf| {
                g_ptrs.push(b.as_ptr());
                g_lens.push(b.len() as i32);
            };
            push_g(&self.emb.g);
            for l in &self.layers {
                push_g(&l.norm1.g);
                push_g(&l.wqkv.g);
                push_g(&l.q_norm.g);
                push_g(&l.k_norm.g);
                push_g(&l.wo.g);
                if let Some(ref cn) = l.conn {
                    push_g(&cn.conv_w.g);
                    push_g(&cn.conv_scale.g);
                    push_g(&cn.w_omega.g);
                }
                push_g(&l.norm2.g);
                push_g(&l.w_up.g);
                push_g(&l.w_down.g);
            }
            push_g(&self.norm_f.g);
            push_g(&self.head.g);

            let norm_sq_dev = backend::multi_grad_norm2_ptrs(&g_ptrs, &g_lens, &[], &[]);

            let mut adam_descs: Vec<backend::CudaAdamWDesc> = Vec::with_capacity(48);
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.emb.w,
                &self.emb.g,
                &mut self.emb.m,
                &mut self.emb.v,
                lr * 2.0,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.norm_f.w,
                &self.norm_f.g,
                &mut self.norm_f.m,
                &mut self.norm_f.v,
                lr,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.head.w,
                &self.head.g,
                &mut self.head.m,
                &mut self.head.v,
                lr * 2.0,
                wd,
                0,
            ));

            let nl = self.layers.len();
            let ffn_d = self.layers[0].ffn_d;
            let (mut qkv_p, mut qkv_g, mut qkv_m, mut qkv_v) = (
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
            let (mut wup_p, mut wup_g, mut wup_m, mut wup_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wdn_p, mut wdn_g, mut wdn_m, mut wdn_v) = (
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
                    lr,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.q_norm.w,
                    &l.q_norm.g,
                    &mut l.q_norm.m,
                    &mut l.q_norm.v,
                    lr,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.k_norm.w,
                    &l.k_norm.g,
                    &mut l.k_norm.m,
                    &mut l.k_norm.v,
                    lr,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.norm2.w,
                    &l.norm2.g,
                    &mut l.norm2.m,
                    &mut l.norm2.v,
                    lr,
                    0.0,
                    0,
                ));
                if let Some(ref mut cn) = l.conn {
                    adam_descs.push(backend::CudaAdamWDesc::new(
                        &mut cn.conv_w.w,
                        &cn.conv_w.g,
                        &mut cn.conv_w.m,
                        &mut cn.conv_w.v,
                        lr * 2.0,
                        0.0,
                        0,
                    ));
                    adam_descs.push(backend::CudaAdamWDesc::new(
                        &mut cn.conv_scale.w,
                        &cn.conv_scale.g,
                        &mut cn.conv_scale.m,
                        &mut cn.conv_scale.v,
                        lr,
                        0.0,
                        0,
                    ));
                    adam_descs.push(backend::CudaAdamWDesc::new(
                        &mut cn.w_omega.w,
                        &cn.w_omega.g,
                        &mut cn.w_omega.m,
                        &mut cn.w_omega.v,
                        lr * 1.5,
                        0.01,
                        0,
                    ));
                }

                qkv_p.push(l.wqkv.w.as_mut_ptr());
                qkv_g.push(l.wqkv.g.as_ptr());
                qkv_m.push(l.wqkv.m.as_mut_ptr());
                qkv_v.push(l.wqkv.v.as_mut_ptr());
                wo_p.push(l.wo.w.as_mut_ptr());
                wo_g.push(l.wo.g.as_ptr());
                wo_m.push(l.wo.m.as_mut_ptr());
                wo_v.push(l.wo.v.as_mut_ptr());
                wup_p.push(l.w_up.w.as_mut_ptr());
                wup_g.push(l.w_up.g.as_ptr());
                wup_m.push(l.w_up.m.as_mut_ptr());
                wup_v.push(l.w_up.v.as_mut_ptr());
                wdn_p.push(l.w_down.w.as_mut_ptr());
                wdn_g.push(l.w_down.g.as_ptr());
                wdn_m.push(l.w_down.m.as_mut_ptr());
                wdn_v.push(l.w_down.v.as_mut_ptr());
            }

            let nm_lr = lr * 6.0;
            if use_rc_muon {
                let lr_dt = dtau.powf(0.68);
                for d in &mut adam_descs {
                    let wd_orig = d.wd;
                    d.lr *= lr_dt;
                    if wd_orig > 0.0 {
                        d.wd = wd_orig * (dtau / lr_dt);
                    }
                }
                let b1_adam = 0.90f32.powf(dtau).clamp(0.45, 0.95);
                let b2_adam = 0.95f32.powf(dtau).clamp(0.55, 0.995);
                let bc1_adam = (1.0 - 0.90f64.powf(self.tau_data_cum)).max(1e-6) as f32;
                let bc2_adam = (1.0 - 0.95f64.powf(self.tau_data_cum)).max(1e-6) as f32;
                backend::multi_adamw_clipped_bc(
                    &adam_descs,
                    norm_sq_dev,
                    b1_adam,
                    b2_adam,
                    1e-8,
                    bc1_adam,
                    bc2_adam,
                    1.0,
                    1.0,
                    0.0,
                    1.0,
                );
                backend::rc_muon_reset_telemetry();
                backend::rc_muon_step_batched_clipped_ex(
                    &qkv_p,
                    &qkv_g,
                    &qkv_m,
                    &qkv_v,
                    3 * self.dim,
                    self.dim,
                    nm_lr,
                    nm_lr,
                    wd,
                    dtau,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::rc_muon_step_batched_clipped_ex(
                    &wo_p,
                    &wo_g,
                    &wo_m,
                    &wo_v,
                    self.dim,
                    self.dim,
                    nm_lr,
                    nm_lr,
                    wd,
                    dtau,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::rc_muon_step_batched_clipped_ex(
                    &wup_p,
                    &wup_g,
                    &wup_m,
                    &wup_v,
                    2 * ffn_d,
                    self.dim,
                    nm_lr,
                    nm_lr,
                    wd,
                    dtau,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::rc_muon_step_batched_clipped_ex(
                    &wdn_p,
                    &wdn_g,
                    &wdn_m,
                    &wdn_v,
                    self.dim,
                    ffn_d,
                    nm_lr,
                    nm_lr,
                    wd,
                    dtau,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                if read_telem {
                    telem = backend::rc_muon_read_telemetry();
                }
            } else {
                backend::multi_adamw_clipped(
                    &adam_descs,
                    norm_sq_dev,
                    0.90,
                    0.95,
                    1e-8,
                    st,
                    1.0,
                    1.0,
                    0.0,
                    1.0,
                );
                backend::normuon_step_batched_clipped_ex(
                    &qkv_p,
                    &qkv_g,
                    &qkv_m,
                    &qkv_v,
                    3 * self.dim,
                    self.dim,
                    nm_lr,
                    wd,
                    st,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::normuon_step_batched_clipped_ex(
                    &wo_p,
                    &wo_g,
                    &wo_m,
                    &wo_v,
                    self.dim,
                    self.dim,
                    nm_lr,
                    wd,
                    st,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::normuon_step_batched_clipped_ex(
                    &wup_p,
                    &wup_g,
                    &wup_m,
                    &wup_v,
                    2 * ffn_d,
                    self.dim,
                    nm_lr,
                    wd,
                    st,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::normuon_step_batched_clipped_ex(
                    &wdn_p,
                    &wdn_g,
                    &wdn_m,
                    &wdn_v,
                    self.dim,
                    ffn_d,
                    nm_lr,
                    wd,
                    st,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
            }
            backend::invalidate_multi_w_cache();
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (st, use_rc_muon, read_telem);
            panic!("train_step_spectral requires cuda feature");
        }
        (loss, telem)
    }
}
