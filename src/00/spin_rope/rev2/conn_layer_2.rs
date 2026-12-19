#[allow(unused_imports)]
use super::*;

pub(crate) struct Rev2Model {
    pub(crate) out_classes: usize,
    pub(crate) dim: usize,
    pub(crate) emb: Param,
    pub(crate) layers: Vec<Rev2Layer>,
    pub(crate) norm_f: Param,
    pub(crate) head: Param,
    pub(crate) step: usize,
    pub(crate) tau_data_cum: f64,
}

impl Rev2Model {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_iso(
        mode: Rev2Mode,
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
        let conn_params = if mode.is_spin_family() {
            let omega_dim = (head_dim / 4) * 8;
            dim * 5 + dim + dim * omega_dim
        } else if mode == Rev2Mode::PathHouseholder || mode == Rev2Mode::Path2Householder {
            let w_heads = if n_heads >= 2 && n_heads % 2 == 0 {
                2
            } else {
                1
            };
            let n_hh = if mode == Rev2Mode::Path2Householder {
                2
            } else {
                1
            };
            let n_factors = w_heads * n_hh;
            dim * 5 + dim + dim * (n_factors * head_dim) + dim * n_factors + n_factors
        } else {
            0
        };
        let ffn_d = if conn_params == 0 {
            base_ffn_d
        } else {
            let red = (conn_params + (3 * dim / 2)) / (3 * dim);
            let raw = base_ffn_d.saturating_sub(red).max(64);
            if dim >= 256 {
                // Align SwiGLU FFN width down to a multiple of 64 (e.g. 768->704 at 3.5M, 1024->960 at 10.8M)
                // to avoid cuBLAS unaligned-tile GEMM penalties (conservative: <= baseline param count).
                ((raw / 64).max(1)) * 64
            } else {
                raw
            }
        };

        let emb = Param::new(rng.normal_buf(vocab * dim, 0.04));
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(Rev2Layer::new(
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

    pub(crate) fn set_yarn_eval(&mut self, yarn: Option<(f32, usize)>) {
        for l in &mut self.layers {
            l.yarn_eval = yarn;
        }
    }

    pub(crate) fn set_vo_slow_freeze(&mut self, k_cut: Option<usize>) {
        for l in &mut self.layers {
            l.vo_slow_freeze_k = k_cut;
        }
    }

    pub(crate) fn set_vo_train_slow_freeze(&mut self, k_cut: Option<usize>) {
        for l in &mut self.layers {
            l.vo_train_freeze_k = k_cut;
        }
    }

    pub(crate) fn enable_bos_sink(&mut self, init_logit: f32) {
        for l in &mut self.layers {
            l.bos_sink = Some(BosSinkParam::new(l.n_heads, init_logit));
        }
    }

    /// Returns `(bos_q_bias_h0, bos_k0_bias_h0)` of layer 0 if enabled.
    pub(crate) fn layer0_bos_sink_vals(&self) -> Option<(f32, f32)> {
        self.layers.first().and_then(|l| {
            l.bos_sink.as_ref().map(|bs| {
                let q = bs.q_bias.w.to_vec();
                let k = bs.k0_bias.w.to_vec();
                (q[0], k[0])
            })
        })
    }

    /// Pure-FP32 central finite-difference gradcheck for `BosSinkParam` (`q_bias` & `k0_bias`)
    /// through `spin_qkv_fwd_mode` + `apply_bos_sink_fwd` + `online_sdpa` (FP32 path, T=8, hd=32) + `spin_o_pullback`.
    pub(crate) fn verify_bos_sink_fd_gradcheck(&mut self) -> f64 {
        let mut rng = Rng::new(20261218);
        let (b, t, h, hd) = (2usize, 8usize, 2usize, 32usize);
        let b4 = hd / 4;
        let mode = self.layers[0].mode;
        let qv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let kv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let vv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let omv = rng.normal_buf(b * t * b4 * 8, 0.6).to_vec();
        let dov = rng.normal_buf(b * t * h * hd, 0.7).to_vec();

        let mut bs = BosSinkParam::new(h, 3.5);
        // Set non-zero values on both heads so both h=0 and h=1 have O(1) gradients
        bs.q_bias.w = Buf::from_slice(&[1.65f32, -0.85f32]);
        bs.k0_bias.w = Buf::from_slice(&[1.40f32, 0.95f32]);
        bs.zero_grad();

        let loss_fn = |bs_ref: &BosSinkParam| -> f64 {
            let (mut qr, mut kr, vr, tp) = backend::spin_qkv_fwd_mode(
                &Buf::from_slice(&qv),
                &Buf::from_slice(&kv),
                &Buf::from_slice(&vv),
                &Buf::from_slice(&omv),
                None,
                None,
                b,
                t,
                h,
                1,
                hd,
                1000.0,
                mode.spin_clock_mode(),
                mode.na_scale(),
                mode.transport_v_mode(),
            );
            apply_bos_sink_fwd(&mut qr, &mut kr, bs_ref, b, t, h, hd);
            let (oa, _) = backend::online_sdpa_fwd_lse_batched(&qr, &kr, &vr, b, t, h, hd, None);
            let op = backend::spin_o_pullback_fwd(&oa, &tp, b, t, h, hd).to_vec();
            op.iter()
                .zip(dov.iter())
                .map(|(&a, &c)| (a as f64) * (c as f64))
                .sum()
        };

        let (mut qr, mut kr, vr, tp) = backend::spin_qkv_fwd_mode(
            &Buf::from_slice(&qv),
            &Buf::from_slice(&kv),
            &Buf::from_slice(&vv),
            &Buf::from_slice(&omv),
            None,
            None,
            b,
            t,
            h,
            1,
            hd,
            1000.0,
            mode.spin_clock_mode(),
            mode.na_scale(),
            mode.transport_v_mode(),
        );
        apply_bos_sink_fwd(&mut qr, &mut kr, &bs, b, t, h, hd);
        let (oa, lse) = backend::online_sdpa_fwd_lse_batched(&qr, &kr, &vr, b, t, h, hd, None);
        let do_attn = backend::spin_o_pullback_bwd_pre(&Buf::from_slice(&dov), &tp, b, t, h, hd);
        let (dqr, dkr, _dvr) = backend::online_sdpa_backward_batched(
            &qr, &kr, &vr, &oa, &do_attn, &lse, b, t, h, hd, None,
        );
        accum_bos_sink_bwd(&dqr, &dkr, &mut bs, b, t, h, hd);

        let gq = bs.q_bias.g.to_vec();
        let gk = bs.k0_bias.g.to_vec();
        let eps = 1e-3f32;
        let mut max_err = 0.0f64;
        let mut max_mag = 1e-8f64;
        let orig_q = bs.q_bias.w.to_vec();
        let orig_k = bs.k0_bias.w.to_vec();
        for hi in 0..h {
            let mut pq = orig_q.clone();
            let mut mq = orig_q.clone();
            pq[hi] += eps;
            mq[hi] -= eps;
            bs.q_bias.w = Buf::from_slice(&pq);
            let lp = loss_fn(&bs);
            bs.q_bias.w = Buf::from_slice(&mq);
            let lm = loss_fn(&bs);
            bs.q_bias.w = Buf::from_slice(&orig_q);
            let fd_q = (lp - lm) / (2.0 * eps as f64);
            max_err = max_err.max((fd_q - gq[hi] as f64).abs());
            max_mag = max_mag.max(fd_q.abs()).max((gq[hi] as f64).abs());

            let mut pk = orig_k.clone();
            let mut mk = orig_k.clone();
            pk[hi] += eps;
            mk[hi] -= eps;
            bs.k0_bias.w = Buf::from_slice(&pk);
            let lpk = loss_fn(&bs);
            bs.k0_bias.w = Buf::from_slice(&mk);
            let lmk = loss_fn(&bs);
            bs.k0_bias.w = Buf::from_slice(&orig_k);
            let fd_k = (lpk - lmk) / (2.0 * eps as f64);
            max_err = max_err.max((fd_k - gk[hi] as f64).abs());
            max_mag = max_mag.max(fd_k.abs()).max((gk[hi] as f64).abs());
        }
        max_err / max_mag
    }

    /// Synchronized CUDA operator-stage timing (in microseconds per layer, averaged over `iters` after `warmup`):
    /// Returns `[qkv_proj_fwd, conn_fwd, rotary_scan_fwd, sdpa_fwd, o_pull_fwd, wo_ffn_fwd,
    ///           wo_ffn_bwd, o_pull_bwd, sdpa_bwd, rotary_scan_bwd, conn_bwd, qkv_proj_bwd]`.
    pub(crate) fn profile_layer0_stages_us(
        &mut self,
        batch: usize,
        seq_len: usize,
        warmup: usize,
        iters: usize,
    ) -> [f64; 12] {
        let mut rng = Rng::new(777_777);
        let rows = batch * seq_len;
        let x_in = rng.normal_buf(rows * self.dim, 0.5);
        let dout = rng.normal_buf(rows * self.dim, 0.5);
        let mut acc = [0.0f64; 12];
        let l = &mut self.layers[0];

        for it in 0..(warmup + iters) {
            let rec = it >= warmup;
            l.zero_grad();
            backend::sync();
            let t0 = Instant::now();
            let h1 = backend::rmsnorm(&x_in, &l.norm1.w, rows, l.dim, 1e-5);
            let qkv = backend::linear(&h1, &l.wqkv.w, rows, l.dim, 3 * l.dim);
            let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, l.dim);
            let q_n = backend::rmsnorm(&q_raw, &l.q_norm.w, rows * l.n_heads, l.head_dim, 1e-5);
            let k_n = backend::rmsnorm(&k_raw, &l.k_norm.w, rows * l.n_heads, l.head_dim, 1e-5);
            backend::sync();
            if rec {
                acc[0] += t0.elapsed().as_secs_f64() * 1e6;
            }

            let t1 = Instant::now();
            let conn_out = if l.mode.is_spin_family() {
                let cn = l.spin_conn.as_ref().unwrap();
                let hc = backend::causal_conv5_prefill_batched(
                    &h1,
                    &cn.conv_w.w,
                    &cn.conv_scale.w,
                    None,
                    batch,
                    seq_len,
                    l.dim,
                );
                let om = backend::linear(&hc, &cn.w_omega.w, rows, l.dim, cn.omega_dim);
                Some((hc, om))
            } else {
                None
            };
            backend::sync();
            if rec {
                acc[1] += t1.elapsed().as_secs_f64() * 1e6;
            }

            let t2 = Instant::now();
            let (q_rot, k_rot, v_rot, spin_tp_opt) = match l.mode {
                Rev2Mode::StandardRope => {
                    let mut qr = clone_buf(&q_n);
                    let mut kr = clone_buf(&k_n);
                    let vr = clone_buf(&v_raw);
                    backend::rope_qk_inplace_batched(
                        &mut qr,
                        &mut kr,
                        batch,
                        seq_len,
                        l.n_heads,
                        l.head_dim,
                        0,
                        l.rope_base,
                    );
                    (qr, kr, vr, None)
                }
                Rev2Mode::VoRopeFixed => {
                    let mut qr = clone_buf(&q_n);
                    let mut kr = clone_buf(&k_n);
                    let mut vr = clone_buf(&v_raw);
                    let mut dummy = Buf::uninit(vr.len());
                    backend::rope_qk_inplace_batched(
                        &mut qr,
                        &mut kr,
                        batch,
                        seq_len,
                        l.n_heads,
                        l.head_dim,
                        0,
                        l.rope_base,
                    );
                    backend::rope_qk_inplace_batched(
                        &mut vr,
                        &mut dummy,
                        batch,
                        seq_len,
                        l.n_heads,
                        l.head_dim,
                        0,
                        l.rope_base,
                    );
                    (qr, kr, vr, None)
                }
                Rev2Mode::Alibi | Rev2Mode::NoPe => {
                    (clone_buf(&q_n), clone_buf(&k_n), clone_buf(&v_raw), None)
                }
                mode if mode.is_spin_family() => {
                    let cn = l.spin_conn.as_ref().unwrap();
                    let (_, om) = conn_out.as_ref().unwrap();
                    let (qr, kr, vr, stp) = backend::spin_qkv_fwd_mode(
                        &q_n,
                        &k_n,
                        &v_raw,
                        om,
                        None,
                        None,
                        batch,
                        seq_len,
                        l.n_heads,
                        cn.om_heads,
                        l.head_dim,
                        l.rope_base,
                        mode.spin_clock_mode(),
                        mode.na_scale(),
                        mode.transport_v_mode(),
                    );
                    (qr, kr, vr, Some(stp))
                }
                _ => unreachable!(),
            };
            backend::sync();
            if rec {
                acc[2] += t2.elapsed().as_secs_f64() * 1e6;
            }

            let t3 = Instant::now();
            let (o_attn, lse) = if l.mode == Rev2Mode::Alibi {
                backend::alibi_sdpa_fwd(
                    &q_rot, &k_rot, &v_rot, batch, seq_len, l.n_heads, l.head_dim,
                )
            } else {
                backend::online_sdpa_fwd_lse_batched(
                    &q_rot, &k_rot, &v_rot, batch, seq_len, l.n_heads, l.head_dim, None,
                )
            };
            backend::sync();
            if rec {
                acc[3] += t3.elapsed().as_secs_f64() * 1e6;
            }

            let t4 = Instant::now();
            let o_post = if l.mode == Rev2Mode::VoRopeFixed {
                let mut op = clone_buf(&o_attn);
                let mut dummy = Buf::uninit(op.len());
                backend::rope_qk_backward_inplace_batched(
                    &mut op,
                    &mut dummy,
                    batch,
                    seq_len,
                    l.n_heads,
                    l.head_dim,
                    0,
                    l.rope_base,
                );
                op
            } else if l.mode.transport_v() {
                backend::spin_o_pullback_fwd(
                    &o_attn,
                    spin_tp_opt.as_ref().unwrap(),
                    batch,
                    seq_len,
                    l.n_heads,
                    l.head_dim,
                )
            } else {
                clone_buf(&o_attn)
            };
            backend::sync();
            if rec {
                acc[4] += t4.elapsed().as_secs_f64() * 1e6;
            }

            let t5 = Instant::now();
            let proj = backend::linear(&o_post, &l.wo.w, rows, l.dim, l.dim);
            let x_mid = backend::axpy(&x_in, &proj, 1.0);
            let h2 = backend::rmsnorm(&x_mid, &l.norm2.w, rows, l.dim, 1e-5);
            let ffn_ab = backend::linear(&h2, &l.w_up.w, rows, l.dim, 2 * l.ffn_d);
            let ffn_act = backend::swiglu(&ffn_ab, rows, l.ffn_d);
            let ffn_out = backend::linear(&ffn_act, &l.w_down.w, rows, l.ffn_d, l.dim);
            let _x_out = backend::axpy(&x_mid, &ffn_out, 1.0);
            backend::sync();
            if rec {
                acc[5] += t5.elapsed().as_secs_f64() * 1e6;
            }

            // Backward stages
            let t6 = Instant::now();
            let dffn_act = backend::linear_backward(
                &dout,
                &ffn_act,
                &l.w_down.w,
                &mut l.w_down.g,
                rows,
                l.ffn_d,
                l.dim,
            );
            let dffn_ab = backend::swiglu_backward(&ffn_ab, &dffn_act, rows, l.ffn_d);
            let dh2 = backend::linear_backward(
                &dffn_ab,
                &h2,
                &l.w_up.w,
                &mut l.w_up.g,
                rows,
                l.dim,
                2 * l.ffn_d,
            );
            let dx_ffn = backend::rmsnorm_backward(
                &x_mid,
                &l.norm2.w,
                &dh2,
                &mut l.norm2.g,
                rows,
                l.dim,
                1e-5,
            );
            let dx_mid = backend::axpy(&dout, &dx_ffn, 1.0);
            let do_post = backend::linear_backward(
                &dx_mid,
                &o_post,
                &l.wo.w,
                &mut l.wo.g,
                rows,
                l.dim,
                l.dim,
            );
            backend::sync();
            if rec {
                acc[6] += t6.elapsed().as_secs_f64() * 1e6;
            }

            let t7 = Instant::now();
            let do_attn = if l.mode == Rev2Mode::VoRopeFixed {
                let mut da = clone_buf(&do_post);
                let mut dummy = Buf::uninit(da.len());
                backend::rope_qk_inplace_batched(
                    &mut da,
                    &mut dummy,
                    batch,
                    seq_len,
                    l.n_heads,
                    l.head_dim,
                    0,
                    l.rope_base,
                );
                da
            } else if l.mode.transport_v() {
                backend::spin_o_pullback_bwd_pre(
                    &do_post,
                    spin_tp_opt.as_ref().unwrap(),
                    batch,
                    seq_len,
                    l.n_heads,
                    l.head_dim,
                )
            } else {
                clone_buf(&do_post)
            };
            backend::sync();
            if rec {
                acc[7] += t7.elapsed().as_secs_f64() * 1e6;
            }

            let t8 = Instant::now();
            let (dqr, dkr, dvr) = if l.mode == Rev2Mode::Alibi {
                backend::alibi_sdpa_bwd(
                    &q_rot, &k_rot, &v_rot, &o_attn, &do_attn, &lse, batch, seq_len, l.n_heads,
                    l.head_dim,
                )
            } else {
                backend::online_sdpa_backward_batched(
                    &q_rot, &k_rot, &v_rot, &o_attn, &do_attn, &lse, batch, seq_len, l.n_heads,
                    l.head_dim, None,
                )
            };
            backend::sync();
            if rec {
                acc[8] += t8.elapsed().as_secs_f64() * 1e6;
            }

            let t9 = Instant::now();
            let (dq_n, dk_n, dv_raw, dom_opt) = match l.mode {
                Rev2Mode::StandardRope => {
                    let (mut dq, mut dk) = (dqr, dkr);
                    backend::rope_qk_backward_inplace_batched(
                        &mut dq,
                        &mut dk,
                        batch,
                        seq_len,
                        l.n_heads,
                        l.head_dim,
                        0,
                        l.rope_base,
                    );
                    (dq, dk, dvr, None)
                }
                Rev2Mode::VoRopeFixed => {
                    let (mut dq, mut dk, mut dv) = (dqr, dkr, dvr);
                    let mut dummy = Buf::uninit(dv.len());
                    backend::rope_qk_backward_inplace_batched(
                        &mut dq,
                        &mut dk,
                        batch,
                        seq_len,
                        l.n_heads,
                        l.head_dim,
                        0,
                        l.rope_base,
                    );
                    backend::rope_qk_backward_inplace_batched(
                        &mut dv,
                        &mut dummy,
                        batch,
                        seq_len,
                        l.n_heads,
                        l.head_dim,
                        0,
                        l.rope_base,
                    );
                    (dq, dk, dv, None)
                }
                Rev2Mode::Alibi | Rev2Mode::NoPe => (dqr, dkr, dvr, None),
                mode if mode.is_spin_family() => {
                    let cn = l.spin_conn.as_ref().unwrap();
                    let (_, om) = conn_out.as_ref().unwrap();
                    let (oa_opt, do_opt) = if mode.transport_v() {
                        (Some(&o_attn), Some(&do_post))
                    } else {
                        (None, None)
                    };
                    let (dqn, dkn, dvin, dom) = backend::spin_qkv_bwd_mode(
                        &q_n,
                        &k_n,
                        &v_raw,
                        oa_opt,
                        do_opt,
                        om,
                        None,
                        spin_tp_opt.as_ref().unwrap(),
                        &dqr,
                        &dkr,
                        &dvr,
                        batch,
                        seq_len,
                        l.n_heads,
                        cn.om_heads,
                        l.head_dim,
                        l.rope_base,
                        mode.spin_clock_mode(),
                        mode.na_scale(),
                        mode.transport_v_mode(),
                    );
                    (dqn, dkn, dvin, Some(dom))
                }
                _ => unreachable!(),
            };
            backend::sync();
            if rec {
                acc[9] += t9.elapsed().as_secs_f64() * 1e6;
            }

            let t10 = Instant::now();
            let dh1_extra = if let Some(dom) = dom_opt {
                let cn = l.spin_conn.as_mut().unwrap();
                let (hc, _) = conn_out.as_ref().unwrap();
                let dhc = backend::linear_backward(
                    &dom,
                    hc,
                    &cn.w_omega.w,
                    &mut cn.w_omega.g,
                    rows,
                    l.dim,
                    cn.omega_dim,
                );
                let dh1_sp = backend::causal_conv5_backward_batched(
                    &h1,
                    &cn.conv_w.w,
                    &cn.conv_scale.w,
                    &dhc,
                    &mut cn.conv_w.g,
                    &mut cn.conv_scale.g,
                    batch,
                    seq_len,
                    l.dim,
                );
                Some(dh1_sp)
            } else {
                None
            };
            backend::sync();
            if rec {
                acc[10] += t10.elapsed().as_secs_f64() * 1e6;
            }

            let t11 = Instant::now();
            let dq_raw = backend::rmsnorm_backward(
                &q_raw,
                &l.q_norm.w,
                &dq_n,
                &mut l.q_norm.g,
                rows * l.n_heads,
                l.head_dim,
                1e-5,
            );
            let dk_raw = backend::rmsnorm_backward(
                &k_raw,
                &l.k_norm.w,
                &dk_n,
                &mut l.k_norm.g,
                rows * l.n_heads,
                l.head_dim,
                1e-5,
            );
            let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, l.dim);
            let mut dh1 = backend::linear_backward(
                &dqkv,
                &h1,
                &l.wqkv.w,
                &mut l.wqkv.g,
                rows,
                l.dim,
                3 * l.dim,
            );
            if let Some(ex) = dh1_extra {
                dh1 = backend::axpy(&dh1, &ex, 1.0);
            }
            let _dx1 = backend::rmsnorm_backward(
                &x_in,
                &l.norm1.w,
                &dh1,
                &mut l.norm1.g,
                rows,
                l.dim,
                1e-5,
            );
            backend::sync();
            if rec {
                acc[11] += t11.elapsed().as_secs_f64() * 1e6;
            }
        }

        for v in &mut acc {
            *v /= iters.max(1) as f64;
        }
        acc
    }

    /// Computes layer-averaged spectral & per-rotary-plane energy diagnostics for W_V and W_O:
    /// Returns `(wv_frob, wv_spec, wv_stable_rank, wv_pr_rank, wo_frob, wo_spec, wo_stable_rank, wo_pr_rank,
    ///           wv_band_pct[3], wo_band_pct[3], wov_coupling_band_pct[3], per_plane_wov_share)`.
    /// Bands for `d_h = 64` (`32` planes): `[0..=10]` (Fast), `[11..=19]` (Mid), `[20..=31]` (Ultra-Slow sub-cycle).
    pub(crate) fn inspect_wv_wo_spectrum(
        &self,
    ) -> (
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        [f64; 3],
        [f64; 3],
        [f64; 3],
        Vec<f64>,
    ) {
        let nl = self.layers.len().max(1) as f64;
        let d = self.dim;
        let h_cnt = self.layers[0].n_heads;
        let hd = self.layers[0].head_dim;
        let n_planes = hd / 2;

        let spectral_stats = |mat: &[f32], rows: usize, cols: usize| -> (f64, f64, f64, f64) {
            let mut frob2 = 0.0f64;
            for &x in mat {
                let xf = x as f64;
                frob2 += xf * xf;
            }
            // Power iteration for top singular value ||W||_2
            let mut v = vec![0.0f64; cols];
            for j in 0..cols {
                v[j] = ((j * 131 + 17) % 997) as f64 / 997.0 - 0.5;
            }
            let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            for x in &mut v {
                *x /= vn;
            }
            let mut u = vec![0.0f64; rows];
            let mut sigma1 = 0.0f64;
            for _ in 0..80 {
                for i in 0..rows {
                    let row = &mat[i * cols..(i + 1) * cols];
                    let mut s = 0.0f64;
                    for j in 0..cols {
                        s += (row[j] as f64) * v[j];
                    }
                    u[i] = s;
                }
                let un = u.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-15);
                sigma1 = un;
                for x in &mut u {
                    *x /= un;
                }
                for j in 0..cols {
                    v[j] = 0.0;
                }
                for i in 0..rows {
                    let ui = u[i];
                    let row = &mat[i * cols..(i + 1) * cols];
                    for j in 0..cols {
                        v[j] += ui * (row[j] as f64);
                    }
                }
                let vn2 = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-15);
                for x in &mut v {
                    *x /= vn2;
                }
            }
            // Gram Frobenius ||W^T W||_F^2 = sum_{i, i'} (<w_i, w_{i'}>)^2 for Participation Ratio rank
            let mut gram_frob2 = 0.0f64;
            for i in 0..rows {
                let ri = &mat[i * cols..(i + 1) * cols];
                for ip in i..rows {
                    let rip = &mat[ip * cols..(ip + 1) * cols];
                    let mut dot = 0.0f64;
                    for j in 0..cols {
                        dot += (ri[j] as f64) * (rip[j] as f64);
                    }
                    let d2 = dot * dot;
                    gram_frob2 += if i == ip { d2 } else { 2.0 * d2 };
                }
            }
            let s_rank = frob2 / (sigma1 * sigma1).max(1e-18);
            let pr_rank = (frob2 * frob2) / gram_frob2.max(1e-18);
            (frob2.sqrt(), sigma1, s_rank, pr_rank)
        };

        let (mut wv_f, mut wv_s, mut wv_sr, mut wv_pr) = (0.0, 0.0, 0.0, 0.0);
        let (mut wo_f, mut wo_s, mut wo_sr, mut wo_pr) = (0.0, 0.0, 0.0, 0.0);
        let mut wv_plane = vec![0.0f64; n_planes];
        let mut wo_plane = vec![0.0f64; n_planes];
        let mut wov_plane = vec![0.0f64; n_planes];

        for l in &self.layers {
            let qkv_v = l.wqkv.w.to_vec();
            let wv = &qkv_v[2 * d * d..3 * d * d]; // [d, d] row-major
            let wo = l.wo.w.to_vec(); // [d, d] row-major

            let (vf, vs, vsr, vpr) = spectral_stats(wv, d, d);
            let (of, os, osr, opr) = spectral_stats(&wo, d, d);
            wv_f += vf;
            wv_s += vs;
            wv_sr += vsr;
            wv_pr += vpr;
            wo_f += of;
            wo_s += os;
            wo_sr += osr;
            wo_pr += opr;

            for p in 0..n_planes {
                let mut ev = 0.0f64;
                let mut eo = 0.0f64;
                let mut eov = 0.0f64;
                for h in 0..h_cnt {
                    let c0 = h * hd + 2 * p;
                    let c1 = c0 + 1;
                    // W_V rows c0, c1
                    let mut v00 = 0.0f64;
                    let mut v11 = 0.0f64;
                    let mut v01 = 0.0f64;
                    for j in 0..d {
                        let a = wv[c0 * d + j] as f64;
                        let b = wv[c1 * d + j] as f64;
                        v00 += a * a;
                        v11 += b * b;
                        v01 += a * b;
                    }
                    ev += v00 + v11;

                    // W_O cols c0, c1
                    let mut o00 = 0.0f64;
                    let mut o11 = 0.0f64;
                    let mut o01 = 0.0f64;
                    for i in 0..d {
                        let a = wo[i * d + c0] as f64;
                        let b = wo[i * d + c1] as f64;
                        o00 += a * a;
                        o11 += b * b;
                        o01 += a * b;
                    }
                    eo += o00 + o11;
                    // || W_O[:, {c0,c1}] * W_V[{c0,c1}, :] ||_F^2 = Tr((O^T O)(V V^T))!
                    let prod_frob2 = o00 * v00 + o11 * v11 + 2.0 * o01 * v01;
                    eov += prod_frob2.max(0.0).sqrt();
                }
                wv_plane[p] += ev;
                wo_plane[p] += eo;
                wov_plane[p] += eov;
            }
        }

        let sum_wv: f64 = wv_plane.iter().sum::<f64>().max(1e-18);
        let sum_wo: f64 = wo_plane.iter().sum::<f64>().max(1e-18);
        let sum_wov: f64 = wov_plane.iter().sum::<f64>().max(1e-18);

        let band_of = |p: usize| -> usize {
            let b1 = (n_planes * 11) / 32; // 11 for 32 planes -> 0..=10
            let b2 = (n_planes * 20) / 32; // 20 for 32 planes -> 11..=19, 20..=31
            if p < b1 {
                0
            } else if p < b2 {
                1
            } else {
                2
            }
        };
        let (mut bv, mut bo, mut bov) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3]);
        let mut wov_pct = vec![0.0f64; n_planes];
        for p in 0..n_planes {
            let b = band_of(p);
            bv[b] += 100.0 * wv_plane[p] / sum_wv;
            bo[b] += 100.0 * wo_plane[p] / sum_wo;
            bov[b] += 100.0 * wov_plane[p] / sum_wov;
            wov_pct[p] = 100.0 * wov_plane[p] / sum_wov;
        }
        (
            wv_f / nl,
            wv_s / nl,
            wv_sr / nl,
            wv_pr / nl,
            wo_f / nl,
            wo_s / nl,
            wo_sr / nl,
            wo_pr / nl,
            bv,
            bo,
            bov,
            wov_pct,
        )
    }

    pub(crate) fn set_lowfreq_qk_init(&mut self) {
        for l in &mut self.layers {
            let n_pairs = (l.head_dim / 2).max(2);
            let mut g = vec![0.0f32; l.head_dim];
            for p in 0..n_pairs {
                let w = (p as f32 / (n_pairs - 1) as f32).powi(2);
                g[2 * p] = w;
                g[2 * p + 1] = w;
            }
            l.q_norm.w = Buf::from_slice(&g);
            l.k_norm.w = Buf::from_slice(&g);
        }
    }

    /// Returns per-head `(mean_bos_attn_A_t0, mean_local5_attn, mean_normalized_entropy)` on layer 0
    /// evaluated across the second half of the sequence `i in (seq_len/2)..seq_len`.
    pub(crate) fn layer0_attn_telemetry(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> Vec<(f32, f32, f32)> {
        let x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        let l0 = &self.layers[0];
        let (_x1, tp_opt) = l0.forward(x, batch, seq_len, true);
        let tp = tp_opt.unwrap();
        let qv = tp.q_rot.to_vec();
        let kv = tp.k_rot.to_vec();
        let h_cnt = l0.n_heads;
        let hd = l0.head_dim;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let i_start = seq_len / 2;

        let mut out = Vec::with_capacity(h_cnt);
        for h in 0..h_cnt {
            let mut bos_sum = 0.0f64;
            let mut loc_sum = 0.0f64;
            let mut ent_sum = 0.0f64;
            let mut cnt = 0usize;
            for b in 0..batch {
                for i in i_start..seq_len {
                    let q_off = ((b * seq_len + i) * h_cnt + h) * hd;
                    let mut scores = Vec::with_capacity(i + 1);
                    let mut smax = f32::NEG_INFINITY;
                    for j in 0..=i {
                        let k_off = ((b * seq_len + j) * h_cnt + h) * hd;
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qv[q_off + d] * kv[k_off + d];
                        }
                        let s = dot * scale;
                        if s > smax {
                            smax = s;
                        }
                        scores.push(s);
                    }
                    let mut z = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - smax).exp();
                        z += *s as f64;
                    }
                    let inv_z = 1.0 / z.max(1e-30);
                    let p_bos = (scores[0] as f64) * inv_z;
                    let j_loc = i.saturating_sub(4);
                    let mut p_loc = 0.0f64;
                    let mut ent = 0.0f64;
                    for (j, &ew) in scores.iter().enumerate() {
                        let p = (ew as f64) * inv_z;
                        if j >= j_loc {
                            p_loc += p;
                        }
                        if p > 1e-15 {
                            ent -= p * p.ln();
                        }
                    }
                    let norm_ent = if i > 0 {
                        ent / ((i + 1) as f64).ln()
                    } else {
                        0.0
                    };
                    bos_sum += p_bos;
                    loc_sum += p_loc;
                    ent_sum += norm_ent;
                    cnt += 1;
                }
            }
            let denom = (cnt.max(1)) as f64;
            out.push((
                (bos_sum / denom) as f32,
                (loc_sum / denom) as f32,
                (ent_sum / denom) as f32,
            ));
        }
        out
    }

    pub(crate) fn avg_w_omega_frob(&self) -> f32 {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for l in &self.layers {
            if let Some(ref c) = l.spin_conn {
                sum += c.frob_norm();
                cnt += 1;
            }
        }
        if cnt == 0 {
            0.0
        } else {
            sum / (cnt as f32)
        }
    }

    pub(crate) fn avg_w_omega_grad_frob(&self) -> f32 {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for l in &self.layers {
            if let Some(ref c) = l.spin_conn {
                sum += c.grad_frob_norm();
                cnt += 1;
            }
        }
        if cnt == 0 {
            0.0
        } else {
            sum / (cnt as f32)
        }
    }

    /// Zeroes j and k rotation rows (3,4,6,7 mod 8) of every w_omega matrix so
    /// Spin-VO-RoPE becomes strictly commutative U(1)xU(1) while retaining signed tanh(omega_i).
    pub(crate) fn mask_w_omega_abelian_i(&mut self) {
        for l in &mut self.layers {
            if let Some(ref mut c) = l.spin_conn {
                let mut wv = c.w_omega.w.to_vec();
                let dim = l.dim;
                let n_blk = c.omega_dim / 8;
                for blk in 0..n_blk {
                    for &r in &[3usize, 4, 6, 7] {
                        let base = (blk * 8 + r) * dim;
                        for k in 0..dim {
                            wv[base + k] = 0.0;
                        }
                    }
                }
                c.w_omega.w = Buf::from_slice(&wv);
            }
        }
    }

    /// Returns per-layer w_omega gradient vectors for multi-batch averaged gradient norm checks.
    pub(crate) fn export_w_omega_grad(&self) -> Vec<Vec<f32>> {
        self.layers
            .iter()
            .filter_map(|l| l.spin_conn.as_ref().map(|c| c.w_omega.g.to_vec()))
            .collect()
    }

    pub(crate) fn perturb_w_omega(&mut self, std: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        for l in &mut self.layers {
            if let Some(ref mut c) = l.spin_conn {
                let mut wv = c.w_omega.w.to_vec();
                let dv = rng.normal_buf(wv.len(), std).to_vec();
                for (w, d) in wv.iter_mut().zip(dv.iter()) {
                    *w += *d;
                }
                c.w_omega.w = Buf::from_slice(&wv);
            }
        }
    }

    pub(crate) fn export_w_omega(&self) -> Vec<Vec<f32>> {
        self.layers
            .iter()
            .filter_map(|l| l.spin_conn.as_ref().map(|c| c.w_omega.w.to_vec()))
            .collect()
    }
}
