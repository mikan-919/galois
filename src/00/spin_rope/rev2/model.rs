#[allow(unused_imports)]
use super::*;

impl Rev2Model {
    pub(crate) fn import_w_omega(&mut self, weights: &[Vec<f32>]) {
        let mut idx = 0usize;
        for l in &mut self.layers {
            if let Some(ref mut c) = l.spin_conn {
                if idx < weights.len() {
                    c.w_omega.w = Buf::from_slice(&weights[idx]);
                    c.w_omega.m = Buf::zeros(c.w_omega.len());
                    c.w_omega.v = Buf::zeros(c.w_omega.len());
                }
                idx += 1;
            }
        }
    }

    pub(crate) fn zero_grad(&mut self) {
        self.emb.zero_grad();
        for l in &mut self.layers {
            l.zero_grad();
        }
        self.norm_f.zero_grad();
        self.head.zero_grad();
    }

    pub(crate) fn forward_logits_eval(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> Buf {
        let rows = batch * seq_len;
        let mut x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        for l in &self.layers {
            let (xn, _) = l.forward(x, batch, seq_len, false);
            x = xn;
        }
        let xf = backend::rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);
        backend::linear(&xf, &self.head.w, rows, self.dim, self.out_classes)
    }

    pub(crate) fn train_step_adamw(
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
            let (xn, tp) = l.forward(x, batch, seq_len, true);
            x = xn;
            tapes.push(tp.unwrap());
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

        let mut grads: Vec<&Buf> = Vec::with_capacity(64);
        grads.push(&self.emb.g);
        for l in &self.layers {
            grads.push(&l.norm1.g);
            grads.push(&l.wqkv.g);
            grads.push(&l.q_norm.g);
            grads.push(&l.k_norm.g);
            grads.push(&l.wo.g);
            if let Some(ref b) = l.bos_sink {
                grads.push(&b.q_bias.g);
                grads.push(&b.k0_bias.g);
            }
            if let Some(ref c) = l.spin_conn {
                grads.push(&c.conv_w.g);
                grads.push(&c.conv_scale.g);
                grads.push(&c.w_omega.g);
            }
            if let Some(ref c) = l.path_conn {
                grads.push(&c.conv_w.g);
                grads.push(&c.conv_scale.g);
                grads.push(&c.w_proj.g);
                grads.push(&c.beta_proj.g);
                grads.push(&c.beta_bias.g);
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
            if let Some(ref mut b) = l.bos_sink {
                b.step(lr, st, gscale);
            }
            if let Some(ref mut c) = l.spin_conn {
                c.step(lr, wd, st, gscale);
            }
            if let Some(ref mut c) = l.path_conn {
                c.step(lr, wd, st, gscale);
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
        spectral_conn: bool,
        dtau: f32,
    ) -> f32 {
        self.train_step_spectral_ex(
            tokens,
            targets,
            batch,
            seq_len,
            lr,
            wd,
            use_rc_muon,
            spectral_conn,
            dtau,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn train_step_spectral_ex(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        lr: f32,
        wd: f32,
        use_rc_muon: bool,
        spectral_conn: bool,
        dtau: f32,
        wo_adamw: bool,
    ) -> f32 {
        let rows = batch * seq_len;
        self.zero_grad();
        let mut x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        let mut tapes = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let (xn, tp) = l.forward(x, batch, seq_len, true);
            x = xn;
            tapes.push(tp.unwrap());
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
                if let Some(ref c) = l.spin_conn {
                    push_g(&c.conv_w.g);
                    push_g(&c.conv_scale.g);
                    push_g(&c.w_omega.g);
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
            let mut omega_dim = 0usize;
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
            let (mut wom_p, mut wom_g, mut wom_m, mut wom_v) = (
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
                if let Some(ref mut cn) = l.spin_conn {
                    omega_dim = cn.omega_dim;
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
                    if spectral_conn {
                        wom_p.push(cn.w_omega.w.as_mut_ptr());
                        wom_g.push(cn.w_omega.g.as_ptr());
                        wom_m.push(cn.w_omega.m.as_mut_ptr());
                        wom_v.push(cn.w_omega.v.as_mut_ptr());
                    } else {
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
                }
                qkv_p.push(l.wqkv.w.as_mut_ptr());
                qkv_g.push(l.wqkv.g.as_ptr());
                qkv_m.push(l.wqkv.m.as_mut_ptr());
                qkv_v.push(l.wqkv.v.as_mut_ptr());
                if wo_adamw {
                    adam_descs.push(backend::CudaAdamWDesc::new(
                        &mut l.wo.w,
                        &l.wo.g,
                        &mut l.wo.m,
                        &mut l.wo.v,
                        lr * 2.5,
                        wd,
                        0,
                    ));
                } else {
                    wo_p.push(l.wo.w.as_mut_ptr());
                    wo_g.push(l.wo.g.as_ptr());
                    wo_m.push(l.wo.m.as_mut_ptr());
                    wo_v.push(l.wo.v.as_mut_ptr());
                }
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
                if !wo_p.is_empty() {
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
                }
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
                if spectral_conn && !wom_p.is_empty() {
                    backend::rc_muon_step_batched_clipped_ex(
                        &wom_p,
                        &wom_g,
                        &wom_m,
                        &wom_v,
                        omega_dim,
                        self.dim,
                        nm_lr * 0.5,
                        nm_lr * 0.5,
                        0.01,
                        dtau,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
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
                if !wo_p.is_empty() {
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
                }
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
                if spectral_conn && !wom_p.is_empty() {
                    backend::normuon_step_batched_clipped_ex(
                        &wom_p,
                        &wom_g,
                        &wom_m,
                        &wom_v,
                        omega_dim,
                        self.dim,
                        nm_lr * 0.5,
                        0.01,
                        st,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                }
            }
            backend::invalidate_multi_w_cache();
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (st, use_rc_muon, spectral_conn);
            panic!("train_step_spectral requires cuda feature");
        }
        loss
    }
}

pub(crate) fn eval_rev2_bpb(
    model: &Rev2Model,
    corpus: &[u8],
    seq_len: usize,
    n_windows: usize,
) -> f32 {
    let batch = 2usize.min(n_windows);
    let rounds = (n_windows / batch).max(1);
    let stride = (corpus.len() - seq_len - 2) / (rounds * batch).max(1);
    let mut total_nats = 0.0f64;
    let mut total_toks = 0usize;
    for r in 0..rounds {
        let mut x = Vec::with_capacity(batch * seq_len);
        let mut y = Vec::with_capacity(batch * seq_len);
        for b in 0..batch {
            let start = (r * batch + b) * stride;
            for i in 0..seq_len {
                x.push(corpus[start + i] as usize);
                y.push(corpus[start + i + 1] as usize);
            }
        }
        let logits = model.forward_logits_eval(&x, batch, seq_len);
        let (loss, _) = backend::cross_entropy(&logits, &y, batch * seq_len, 256);
        total_nats += (loss as f64) * ((batch * seq_len) as f64);
        total_toks += batch * seq_len;
    }
    ((total_nats / total_toks as f64) / std::f64::consts::LN_2) as f32
}

pub(crate) fn mean_std(vals: &[f32]) -> (f32, f32) {
    let n = vals.len() as f32;
    let m = vals.iter().sum::<f32>() / n;
    if vals.len() <= 1 {
        return (m, 0.0);
    }
    let var = vals.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / (n - 1.0);
    (m, var.sqrt())
}
