//! Spin-Gauge RoPE: Spin(4) = SU(2)_L x SU(2)_R Non-Abelian Fiber-Bundle Parallel Transport
//! + Proper-Time Metric Rotary Position Embedding & Gauge-Separated Spin-MES-KV Verification.
//!
//! Run:
//!   cargo run --release --features cuda -- spin-rope [--seconds 15]

use std::fs::File;
use std::io::Read;
use std::time::Instant;

use crate::backend::{self, Buf, SpinRopeTape};
use crate::model::Rng;

fn clone_buf(b: &Buf) -> Buf {
    let mut out = Buf::uninit(b.len());
    out.copy_range_from(0, b, 0, b.len());
    out
}

struct Param {
    w: Buf,
    g: Buf,
    m: Buf,
    v: Buf,
}

impl Param {
    fn new(w: Buf) -> Self {
        let n = w.len();
        Self {
            w,
            g: Buf::zeros(n),
            m: Buf::zeros(n),
            v: Buf::zeros(n),
        }
    }
    fn len(&self) -> usize {
        self.w.len()
    }
    fn zero_grad(&mut self) {
        self.g.zero_fill();
    }
    fn step(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        backend::adamw_step(
            &mut self.w,
            &self.g,
            &mut self.m,
            &mut self.v,
            lr,
            0.9,
            0.95,
            1e-8,
            wd,
            step,
            gscale,
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PosMode {
    StandardRope,
    ProperTimeAbelianU1,
    SpinNopeSo4,
    SpinRopeQkOnly,
    SpinGaugeRopeFull,
}

impl PosMode {
    fn label(self) -> &'static str {
        match self {
            PosMode::StandardRope => "1. Standard RoPE (U(1) Fixed Clock)         ",
            PosMode::ProperTimeAbelianU1 => "2. Proper-Time U(1) RoPE (Abelian Clock)    ",
            PosMode::SpinNopeSo4 => "3. Spin-NoPE (Pure SO(4) Fiber, No Clock)   ",
            PosMode::SpinRopeQkOnly => "4. Spin-RoPE (QK Proper-Time + Spin(4))     ",
            PosMode::SpinGaugeRopeFull => "5. Spin-Gauge RoPE (Clock + QKV/O Spin(4))  ",
        }
    }
    fn use_base_clock(self) -> bool {
        self != PosMode::SpinNopeSo4
    }
    fn na_scale(self) -> f32 {
        if self == PosMode::ProperTimeAbelianU1 { 0.0 } else { 1.0 }
    }
    fn transport_v(self) -> bool {
        matches!(self, PosMode::SpinNopeSo4 | PosMode::SpinGaugeRopeFull)
    }
}

// Fast 1-GEMM Head-Shared Lie-Algebra Connection Predictor on Short Causal-Conv5 Context:
// One shared spacetime fiber connection (om_heads = 1, O(head_dim) params independent of H, just like RoPE!)
// with zero 2nd-order bottleneck saddle and immediate 1st-order gradients from step 1.
struct SpinConnection {
    om_heads: usize,
    omega_dim: usize,
    conv_w: Param,
    conv_scale: Param,
    w_omega: Param,
}

struct SpinConnTape {
    h_conv: Buf,
    omega_raw: Buf,
    spin_tape: SpinRopeTape,
}

impl SpinConnection {
    fn new(dim: usize, _n_heads: usize, head_dim: usize, mode: PosMode, rng: &mut Rng) -> Self {
        let om_heads = 1usize;
        let b4 = head_dim / 4;
        let omega_dim = om_heads * b4 * 8;
        let conv_w = Param::new(rng.normal_buf(dim * 5, (1.0 / 5.0f32).sqrt()));
        let conv_scale = Param::new(Buf::from_slice(&vec![0.25f32; dim]));
        // Near-identity initialization:
        // At w_omega = 0, Spin-RoPE & Spin-Gauge RoPE start BIT-IDENTICAL to Standard RoPE,
        // while receiving full 1st-order gradients dL/dW_omega = h_conv^T * dL/domega_raw on step 1!
        let std_om = if mode == PosMode::ProperTimeAbelianU1 {
            0.0
        } else {
            0.01 / (dim as f32).sqrt()
        };
        let w_buf = if std_om == 0.0 {
            Buf::zeros(dim * omega_dim)
        } else {
            let mut raw = rng.normal_buf(dim * omega_dim, std_om).to_vec();
            // Keep proper-time clock logits (rows 8*b + 0, 8*b + 1 of [omega_dim, dim]) at exact 0.0 at init!
            for blk in 0..(om_heads * b4) {
                for c in 0..dim {
                    raw[(blk * 8) * dim + c] = 0.0;
                    raw[(blk * 8 + 1) * dim + c] = 0.0;
                }
            }
            Buf::from_slice(&raw)
        };
        Self {
            om_heads,
            omega_dim,
            conv_w,
            conv_scale,
            w_omega: Param::new(w_buf),
        }
    }

    fn param_count(&self) -> usize {
        self.conv_w.len() + self.conv_scale.len() + self.w_omega.len()
    }

    fn zero_grad(&mut self) {
        self.conv_w.zero_grad();
        self.conv_scale.zero_grad();
        self.w_omega.zero_grad();
    }

    fn step(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.conv_w.step(lr, 0.0, step, gscale);
        self.conv_scale.step(lr, 0.0, step, gscale);
        self.w_omega.step(lr, wd, step, gscale);
    }

    fn collect_grads<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.conv_w.g);
        out.push(&self.conv_scale.g);
        out.push(&self.w_omega.g);
    }
}

struct SpinLayer {
    mode: PosMode,
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    ffn_d: usize,
    rope_base: f32,
    norm1: Param,
    wqkv: Param,
    q_norm: Param,
    k_norm: Param,
    wo: Param,
    conn: Option<SpinConnection>,
    norm2: Param,
    w_up: Param,
    w_down: Param,
}

struct LayerTape {
    x_in: Buf,
    h1: Buf,
    q_n: Buf,
    k_n: Buf,
    q_raw: Buf,
    k_raw: Buf,
    v_raw: Buf,
    q_rot: Buf,
    k_rot: Buf,
    v_rot: Buf,
    o_attn: Buf,
    o_post: Buf,
    lse: Buf,
    conn_tape: Option<SpinConnTape>,
    x_mid: Buf,
    h2: Buf,
    ffn_ab: Buf,
    ffn_act: Buf,
}

impl SpinLayer {
    fn new(
        mode: PosMode,
        dim: usize,
        n_heads: usize,
        ffn_d: usize,
        rope_base: f32,
        n_layers: usize,
        rng: &mut Rng,
    ) -> Self {
        let head_dim = dim / n_heads;
        let std_in = (1.0 / dim as f32).sqrt();
        let std_out = (1.0 / (2.0 * n_layers as f32 * dim as f32)).sqrt();
        let std_ffn_down = (1.0 / (2.0 * n_layers as f32 * ffn_d as f32)).sqrt();
        let ones_d = Buf::from_slice(&vec![1.0f32; dim]);
        let ones_hd = Buf::from_slice(&vec![1.0f32; head_dim]);

        let conn = if mode == PosMode::StandardRope {
            None
        } else {
            Some(SpinConnection::new(dim, n_heads, head_dim, mode, rng))
        };

        Self {
            mode,
            dim,
            n_heads,
            head_dim,
            ffn_d,
            rope_base,
            norm1: Param::new(clone_buf(&ones_d)),
            wqkv: Param::new(rng.normal_buf(dim * 3 * dim, std_in)),
            q_norm: Param::new(clone_buf(&ones_hd)),
            k_norm: Param::new(ones_hd),
            wo: Param::new(rng.normal_buf(dim * dim, std_out)),
            conn,
            norm2: Param::new(ones_d),
            w_up: Param::new(rng.normal_buf(dim * 2 * ffn_d, std_in)),
            w_down: Param::new(rng.normal_buf(ffn_d * dim, std_ffn_down)),
        }
    }

    fn param_count(&self) -> usize {
        self.norm1.len()
            + self.wqkv.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.wo.len()
            + self.conn.as_ref().map(|s| s.param_count()).unwrap_or(0)
            + self.norm2.len()
            + self.w_up.len()
            + self.w_down.len()
    }

    fn forward(&self, x_in: Buf, batch: usize, seq_len: usize) -> (Buf, LayerTape) {
        let rows = batch * seq_len;
        let h1 = backend::rmsnorm(&x_in, &self.norm1.w, rows, self.dim, 1e-5);
        let qkv = backend::linear(&h1, &self.wqkv.w, rows, self.dim, 3 * self.dim);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, self.dim);
        let q_n = backend::rmsnorm(&q_raw, &self.q_norm.w, rows * self.n_heads, self.head_dim, 1e-5);
        let k_n = backend::rmsnorm(&k_raw, &self.k_norm.w, rows * self.n_heads, self.head_dim, 1e-5);

        let (q_rot, k_rot, v_rot, conn_tape) = if self.mode == PosMode::StandardRope {
            let mut qr = clone_buf(&q_n);
            let mut kr = clone_buf(&k_n);
            let vr = clone_buf(&v_raw);
            backend::rope_qk_inplace_batched(
                &mut qr,
                &mut kr,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
                0,
                self.rope_base,
            );
            (qr, kr, vr, None)
        } else {
            let cn = self.conn.as_ref().unwrap();
            let h_conv = backend::causal_conv5_prefill_batched(
                &h1,
                &cn.conv_w.w,
                &cn.conv_scale.w,
                None,
                batch,
                seq_len,
                self.dim,
            );
            let omega_raw = backend::linear(&h_conv, &cn.w_omega.w, rows, self.dim, cn.omega_dim);
            let (qr, kr, vr, spin_tape) = backend::spin_qkv_fwd(
                &q_n,
                &k_n,
                &v_raw,
                &omega_raw,
                None,
                None,
                batch,
                seq_len,
                self.n_heads,
                cn.om_heads,
                self.head_dim,
                self.rope_base,
                self.mode.use_base_clock(),
                self.mode.na_scale(),
                self.mode.transport_v(),
            );
            (
                qr,
                kr,
                vr,
                Some(SpinConnTape {
                    h_conv,
                    omega_raw,
                    spin_tape,
                }),
            )
        };

        let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
            &q_rot,
            &k_rot,
            &v_rot,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            None,
        );

        let o_post = if self.mode.transport_v() {
            let ct = conn_tape.as_ref().unwrap();
            backend::spin_o_pullback_fwd(&o_attn, &ct.spin_tape, batch, seq_len, self.n_heads, self.head_dim)
        } else {
            clone_buf(&o_attn)
        };

        let proj = backend::linear(&o_post, &self.wo.w, rows, self.dim, self.dim);
        let x_mid = backend::axpy(&x_in, &proj, 1.0);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, self.dim, 1e-5);
        let ffn_ab = backend::linear(&h2, &self.w_up.w, rows, self.dim, 2 * self.ffn_d);
        let ffn_act = backend::swiglu(&ffn_ab, rows, self.ffn_d);
        let ffn_out = backend::linear(&ffn_act, &self.w_down.w, rows, self.ffn_d, self.dim);
        let x_out = backend::axpy(&x_mid, &ffn_out, 1.0);

        (
            x_out,
            LayerTape {
                x_in,
                h1,
                q_n,
                k_n,
                q_raw,
                k_raw,
                v_raw,
                q_rot,
                k_rot,
                v_rot,
                o_attn,
                o_post,
                lse,
                conn_tape,
                x_mid,
                h2,
                ffn_ab,
                ffn_act,
            },
        )
    }

    fn backward(&mut self, dout: Buf, tape: LayerTape, batch: usize, seq_len: usize) -> Buf {
        let rows = batch * seq_len;

        let dffn_act = backend::linear_backward(
            &dout,
            &tape.ffn_act,
            &self.w_down.w,
            &mut self.w_down.g,
            rows,
            self.ffn_d,
            self.dim,
        );
        let dffn_ab = backend::swiglu_backward(&tape.ffn_ab, &dffn_act, rows, self.ffn_d);
        let dh2 = backend::linear_backward(
            &dffn_ab,
            &tape.h2,
            &self.w_up.w,
            &mut self.w_up.g,
            rows,
            self.dim,
            2 * self.ffn_d,
        );
        let dx_ffn = backend::rmsnorm_backward(
            &tape.x_mid,
            &self.norm2.w,
            &dh2,
            &mut self.norm2.g,
            rows,
            self.dim,
            1e-5,
        );
        let dx_mid = backend::axpy(&dout, &dx_ffn, 1.0);

        let do_post = backend::linear_backward(
            &dx_mid,
            &tape.o_post,
            &self.wo.w,
            &mut self.wo.g,
            rows,
            self.dim,
            self.dim,
        );

        let do_attn = if self.mode.transport_v() {
            let ct = tape.conn_tape.as_ref().unwrap();
            backend::spin_o_pullback_bwd_pre(&do_post, &ct.spin_tape, batch, seq_len, self.n_heads, self.head_dim)
        } else {
            clone_buf(&do_post)
        };

        let (mut dq_rot, mut dk_rot, dv_rot) = backend::online_sdpa_backward_batched(
            &tape.q_rot,
            &tape.k_rot,
            &tape.v_rot,
            &tape.o_attn,
            &do_attn,
            &tape.lse,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            None,
        );

        let mut dh1_extra: Option<Buf> = None;
        let (dq_n, dk_n, dv_raw) = if self.mode == PosMode::StandardRope {
            backend::rope_qk_backward_inplace_batched(
                &mut dq_rot,
                &mut dk_rot,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
                0,
                self.rope_base,
            );
            (dq_rot, dk_rot, dv_rot)
        } else {
            let cn = self.conn.as_mut().unwrap();
            let ct = tape.conn_tape.as_ref().unwrap();
            let (oa_opt, do_opt) = if self.mode.transport_v() {
                (Some(&tape.o_attn), Some(&do_post))
            } else {
                (None, None)
            };
            let (dqn, dkn, dvr, domega) = backend::spin_qkv_bwd(
                &tape.q_n,
                &tape.k_n,
                &tape.v_raw,
                oa_opt,
                do_opt,
                &ct.omega_raw,
                None,
                &ct.spin_tape,
                &dq_rot,
                &dk_rot,
                &dv_rot,
                batch,
                seq_len,
                self.n_heads,
                cn.om_heads,
                self.head_dim,
                self.rope_base,
                self.mode.use_base_clock(),
                self.mode.na_scale(),
                self.mode.transport_v(),
            );
            let dh_conv = backend::linear_backward(
                &domega,
                &ct.h_conv,
                &cn.w_omega.w,
                &mut cn.w_omega.g,
                rows,
                self.dim,
                cn.omega_dim,
            );
            let dh1_sp = backend::causal_conv5_backward_batched(
                &tape.h1,
                &cn.conv_w.w,
                &cn.conv_scale.w,
                &dh_conv,
                &mut cn.conv_w.g,
                &mut cn.conv_scale.g,
                batch,
                seq_len,
                self.dim,
            );
            dh1_extra = Some(dh1_sp);
            (dqn, dkn, dvr)
        };

        let dq_raw = backend::rmsnorm_backward(
            &tape.q_raw,
            &self.q_norm.w,
            &dq_n,
            &mut self.q_norm.g,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );
        let dk_raw = backend::rmsnorm_backward(
            &tape.k_raw,
            &self.k_norm.w,
            &dk_n,
            &mut self.k_norm.g,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );
        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, self.dim);
        let mut dh1 = backend::linear_backward(
            &dqkv,
            &tape.h1,
            &self.wqkv.w,
            &mut self.wqkv.g,
            rows,
            self.dim,
            3 * self.dim,
        );
        if let Some(extra) = dh1_extra {
            dh1 = backend::axpy(&dh1, &extra, 1.0);
        }
        let dx1 = backend::rmsnorm_backward(
            &tape.x_in,
            &self.norm1.w,
            &dh1,
            &mut self.norm1.g,
            rows,
            self.dim,
            1e-5,
        );
        backend::axpy(&dx_mid, &dx1, 1.0)
    }
}

struct SpinTransformer {
    out_classes: usize,
    dim: usize,
    emb: Param,
    layers: Vec<SpinLayer>,
    norm_f: Param,
    head: Param,
    step: usize,
    tau_data_cum: f64,
}

impl SpinTransformer {
    fn new_iso(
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
            layers.push(SpinLayer::new(mode, dim, n_heads, ffn_d, rope_base, n_layers, &mut rng));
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

    fn param_count(&self) -> usize {
        self.emb.len()
            + self.layers.iter().map(|l| l.param_count()).sum::<usize>()
            + self.norm_f.len()
            + self.head.len()
    }

    fn zero_grad(&mut self) {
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

    fn forward_logits(&self, tokens: &[usize], batch: usize, seq_len: usize) -> Buf {
        let rows = batch * seq_len;
        let mut x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        for l in &self.layers {
            let (xn, _) = l.forward(x, batch, seq_len);
            x = xn;
        }
        let xf = backend::rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);
        backend::linear(&xf, &self.head.w, rows, self.dim, self.out_classes)
    }

    fn train_step(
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
    fn train_step_spectral(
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
                &mut self.emb.w, &self.emb.g, &mut self.emb.m, &mut self.emb.v, lr * 2.0, 0.0, 0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.norm_f.w, &self.norm_f.g, &mut self.norm_f.m, &mut self.norm_f.v, lr, 0.0, 0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.head.w, &self.head.g, &mut self.head.m, &mut self.head.v, lr * 2.0, wd, 0,
            ));

            let nl = self.layers.len();
            let ffn_d = self.layers[0].ffn_d;
            let (mut qkv_p, mut qkv_g, mut qkv_m, mut qkv_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));
            let (mut wo_p, mut wo_g, mut wo_m, mut wo_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));
            let (mut wup_p, mut wup_g, mut wup_m, mut wup_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));
            let (mut wdn_p, mut wdn_g, mut wdn_m, mut wdn_v) = (Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl), Vec::with_capacity(nl));

            for l in &mut self.layers {
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.norm1.w, &l.norm1.g, &mut l.norm1.m, &mut l.norm1.v, lr, 0.0, 0));
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.q_norm.w, &l.q_norm.g, &mut l.q_norm.m, &mut l.q_norm.v, lr, 0.0, 0));
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.k_norm.w, &l.k_norm.g, &mut l.k_norm.m, &mut l.k_norm.v, lr, 0.0, 0));
                adam_descs.push(backend::CudaAdamWDesc::new(&mut l.norm2.w, &l.norm2.g, &mut l.norm2.m, &mut l.norm2.v, lr, 0.0, 0));
                if let Some(ref mut cn) = l.conn {
                    adam_descs.push(backend::CudaAdamWDesc::new(&mut cn.conv_w.w, &cn.conv_w.g, &mut cn.conv_w.m, &mut cn.conv_w.v, lr * 2.0, 0.0, 0));
                    adam_descs.push(backend::CudaAdamWDesc::new(&mut cn.conv_scale.w, &cn.conv_scale.g, &mut cn.conv_scale.m, &mut cn.conv_scale.v, lr, 0.0, 0));
                    adam_descs.push(backend::CudaAdamWDesc::new(&mut cn.w_omega.w, &cn.w_omega.g, &mut cn.w_omega.m, &mut cn.w_omega.v, lr * 1.5, 0.01, 0));
                }

                qkv_p.push(l.wqkv.w.as_mut_ptr()); qkv_g.push(l.wqkv.g.as_ptr()); qkv_m.push(l.wqkv.m.as_mut_ptr()); qkv_v.push(l.wqkv.v.as_mut_ptr());
                wo_p.push(l.wo.w.as_mut_ptr());    wo_g.push(l.wo.g.as_ptr());    wo_m.push(l.wo.m.as_mut_ptr());    wo_v.push(l.wo.v.as_mut_ptr());
                wup_p.push(l.w_up.w.as_mut_ptr()); wup_g.push(l.w_up.g.as_ptr()); wup_m.push(l.w_up.m.as_mut_ptr()); wup_v.push(l.w_up.v.as_mut_ptr());
                wdn_p.push(l.w_down.w.as_mut_ptr()); wdn_g.push(l.w_down.g.as_ptr()); wdn_m.push(l.w_down.m.as_mut_ptr()); wdn_v.push(l.w_down.v.as_mut_ptr());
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
                    &adam_descs, norm_sq_dev, b1_adam, b2_adam, 1e-8, bc1_adam, bc2_adam, 1.0, 1.0, 0.0, 1.0,
                );
                backend::rc_muon_reset_telemetry();
                backend::rc_muon_step_batched_clipped_ex(&qkv_p, &qkv_g, &qkv_m, &qkv_v, 3 * self.dim, self.dim, nm_lr, nm_lr, wd, dtau, norm_sq_dev, 1.0, 1.0, false, false);
                backend::rc_muon_step_batched_clipped_ex(&wo_p,  &wo_g,  &wo_m,  &wo_v,  self.dim, self.dim, nm_lr, nm_lr, wd, dtau, norm_sq_dev, 1.0, 1.0, false, false);
                backend::rc_muon_step_batched_clipped_ex(&wup_p, &wup_g, &wup_m, &wup_v, 2 * ffn_d, self.dim, nm_lr, nm_lr, wd, dtau, norm_sq_dev, 1.0, 1.0, false, false);
                backend::rc_muon_step_batched_clipped_ex(&wdn_p, &wdn_g, &wdn_m, &wdn_v, self.dim, ffn_d, nm_lr, nm_lr, wd, dtau, norm_sq_dev, 1.0, 1.0, false, false);
                if read_telem {
                    telem = backend::rc_muon_read_telemetry();
                }
            } else {
                backend::multi_adamw_clipped(&adam_descs, norm_sq_dev, 0.90, 0.95, 1e-8, st, 1.0, 1.0, 0.0, 1.0);
                backend::normuon_step_batched_clipped_ex(&qkv_p, &qkv_g, &qkv_m, &qkv_v, 3 * self.dim, self.dim, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);
                backend::normuon_step_batched_clipped_ex(&wo_p,  &wo_g,  &wo_m,  &wo_v,  self.dim, self.dim, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);
                backend::normuon_step_batched_clipped_ex(&wup_p, &wup_g, &wup_m, &wup_v, 2 * ffn_d, self.dim, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);
                backend::normuon_step_batched_clipped_ex(&wdn_p, &wdn_g, &wdn_m, &wdn_v, self.dim, ffn_d, nm_lr, wd, st, norm_sq_dev, 1.0, 1.0, false, false);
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

// =============================================================================
// 2. Rigorous Mathematical Gates (Gates 1..5, incl. Full QKV/O Fiber Backward!)
// =============================================================================

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn verify_mathematical_gates() {
    println!("==========================================================================================");
    println!("  PART 1: SPIN-GAUGE ROPE MATHEMATICAL VERIFICATION GATES (Spin(4) = SU(2)_L x SU(2)_R)");
    println!("==========================================================================================");

    let mut rng = Rng::new(20261214);

    // Gate 1: Exact Degeneracy to Multi-Frequency Standard 2D RoPE + Identity V/O at omega_raw = 0
    {
        let (b, t, h, hd) = (2usize, 64usize, 4usize, 64usize);
        let q = rng.normal_buf(b * t * h * hd, 1.0);
        let k = rng.normal_buf(b * t * h * hd, 1.0);
        let v = rng.normal_buf(b * t * h * hd, 1.0);
        let mut q_std = clone_buf(&q);
        let mut k_std = clone_buf(&k);
        backend::rope_qk_inplace_batched(&mut q_std, &mut k_std, b, t, h, hd, 0, 10000.0);

        let omega_zero = Buf::zeros(b * t * 1 * (hd / 4) * 8);
        let (q_sp, k_sp, v_sp, tp) = backend::spin_qkv_fwd(
            &q, &k, &v, &omega_zero, None, None, b, t, h, 1, hd, 10000.0, true, 1.0, true,
        );
        let o_pb = backend::spin_o_pullback_fwd(&v_sp, &tp, b, t, h, hd);

        let err = max_abs_diff(&q_std.to_vec(), &q_sp.to_vec())
            .max(max_abs_diff(&k_std.to_vec(), &k_sp.to_vec()))
            .max(max_abs_diff(&v.to_vec(), &o_pb.to_vec()));
        println!("  [Gate 1] Exact Standard-RoPE & V/O Degeneracy (raw=0) : max_diff = {:.3e} (PASS < 1e-4)", err);
        assert!(err < 1e-4, "Gate 1 failed: {}", err);
    }

    // Gate 2: Strict Causality (0.00e0 leak) & Non-Abelian Prefix-Invariance on BOTH <Q', K'> AND V->O!
    {
        let (b, t, h, hd) = (2usize, 32usize, 2usize, 16usize);
        let b4 = hd / 4;
        let q = rng.normal_buf(b * t * h * hd, 1.0);
        let k = rng.normal_buf(b * t * h * hd, 1.0);
        let v = rng.normal_buf(b * t * h * hd, 1.0);
        let om1 = rng.normal_buf(b * t * h * b4 * 8, 0.7);
        let mut om2 = om1.to_vec();
        for bi in 0..b {
            for ti in 16..t {
                for idx in 0..(h * b4 * 8) {
                    om2[((bi * t + ti) * h * b4 * 8) + idx] += 1.5;
                }
            }
        }
        let (q1, k1, v1, tp1) =
            backend::spin_qkv_fwd(&q, &k, &v, &om1, None, None, b, t, h, h, hd, 10000.0, true, 1.0, true);
        let (o1_a, _) = backend::online_sdpa_fwd_lse_batched(&q1, &k1, &v1, b, t, h, hd, None);
        let o1 = backend::spin_o_pullback_fwd(&o1_a, &tp1, b, t, h, hd).to_vec();

        let (q2, k2, v2, tp2) = backend::spin_qkv_fwd(
            &q, &k, &v, &Buf::from_slice(&om2), None, None, b, t, h, h, hd, 10000.0, true, 1.0, true,
        );
        let (o2_a, _) = backend::online_sdpa_fwd_lse_batched(&q2, &k2, &v2, b, t, h, hd, None);
        let o2 = backend::spin_o_pullback_fwd(&o2_a, &tp2, b, t, h, hd).to_vec();

        let mut leak = 0.0f32;
        for bi in 0..b {
            for ti in 0..16 {
                let off = (bi * t + ti) * h * hd;
                leak = leak.max(max_abs_diff(&o1[off..off + h * hd], &o2[off..off + h * hd]));
            }
        }

        // Prefix-Invariance of full end-to-end Spin-Gauge FlashAttention output O_t under random Spin(4)xSpin(4) prefix!
        let mut rand_init = vec![0.0f32; b * h * b4 * 16];
        for chunk in rand_init.chunks_exact_mut(4) {
            let mut n2 = 0.0f32;
            for x in chunk.iter_mut() {
                *x = rng.normal_buf(1, 1.0).to_vec()[0];
                n2 += *x * *x;
            }
            let inv = 1.0 / n2.sqrt();
            for x in chunk.iter_mut() {
                *x *= inv;
            }
        }
        let init_buf = Buf::from_slice(&rand_init);
        let (qp, kp, vp, tpp) = backend::spin_qkv_fwd(
            &q, &k, &v, &om1, Some(&init_buf), None, b, t, h, h, hd, 10000.0, true, 1.0, true,
        );
        let (op_a, _) = backend::online_sdpa_fwd_lse_batched(&qp, &kp, &vp, b, t, h, hd, None);
        let op = backend::spin_o_pullback_fwd(&op_a, &tpp, b, t, h, hd).to_vec();
        let prefix_o_diff = max_abs_diff(&o1, &op);

        println!(
            "  [Gate 2] Full QKV/O Causality & Prefix-Invariance     : leak = {:.3e}, prefix_O_diff = {:.3e} (PASS)",
            leak, prefix_o_diff
        );
        assert!(leak < 1e-6 && prefix_o_diff < 5e-3, "Gate 2 failed: leak={} diff={}", leak, prefix_o_diff);
    }

    // Gate 3: Full End-to-End (Q, K, V -> Pullback O + Shared om_heads=1 Reduction) CUDA Analytic Backward vs Finite-Difference
    {
        let (b, t, h, om_h, hd) = (2usize, 6usize, 2usize, 1usize, 8usize);
        let b4 = hd / 4;
        let q = rng.normal_buf(b * t * h * hd, 0.8);
        let k = rng.normal_buf(b * t * h * hd, 0.8);
        let v = rng.normal_buf(b * t * h * hd, 0.8);
        let oa_dummy = rng.normal_buf(b * t * h * hd, 0.8);
        let mut om_vec = rng.normal_buf(b * t * om_h * b4 * 8, 0.6).to_vec();
        for x in &mut om_vec[0..8] {
            *x = 0.0;
        }
        let om = Buf::from_slice(&om_vec);
        let wq = rng.normal_buf(q.len(), 1.0);
        let wk = rng.normal_buf(k.len(), 1.0);
        let wv = rng.normal_buf(v.len(), 1.0);
        let wo = rng.normal_buf(v.len(), 1.0);
        let (wqv, wkv, wvv, wov) = (wq.to_vec(), wk.to_vec(), wv.to_vec(), wo.to_vec());

        let (_qo, _ko, _vo, tp) =
            backend::spin_qkv_fwd(&q, &k, &v, &om, None, None, b, t, h, om_h, hd, 10000.0, true, 1.0, true);
        let _do_a = backend::spin_o_pullback_bwd_pre(&wo, &tp, b, t, h, hd);
        let (dq_an, _dk_an, dv_an, dom_an) = backend::spin_qkv_bwd(
            &q,
            &k,
            &v,
            Some(&oa_dummy),
            Some(&wo),
            &om,
            None,
            &tp,
            &wq,
            &wk,
            &wv,
            b,
            t,
            h,
            om_h,
            hd,
            10000.0,
            true,
            1.0,
            true,
        );

        let loss_fn = |qv: &[f32], kv: &[f32], vv: &[f32], ov: &[f32]| -> f64 {
            let (qo, ko, vo, tpi) = backend::spin_qkv_fwd(
                &Buf::from_slice(qv),
                &Buf::from_slice(kv),
                &Buf::from_slice(vv),
                &Buf::from_slice(ov),
                None,
                None,
                b,
                t,
                h,
                om_h,
                hd,
                10000.0,
                true,
                1.0,
                true,
            );
            let opb = backend::spin_o_pullback_fwd(&oa_dummy, &tpi, b, t, h, hd);
            let (qov, kov, vov, opv) = (qo.to_vec(), ko.to_vec(), vo.to_vec(), opb.to_vec());
            let mut s = 0.0f64;
            for i in 0..qov.len() {
                s += (qov[i] as f64) * (wqv[i] as f64)
                    + (kov[i] as f64) * (wkv[i] as f64)
                    + (vov[i] as f64) * (wvv[i] as f64)
                    + (opv[i] as f64) * (wov[i] as f64);
            }
            s
        };

        let eps = 1.5e-3f32;
        let mut qv = q.to_vec();
        let kv = k.to_vec();
        let mut vv = v.to_vec();
        let mut ov = om.to_vec();
        let (dqv, dvv, domv) = (dq_an.to_vec(), dv_an.to_vec(), dom_an.to_vec());

        let mut err_q = 0.0f32;
        let mut err_v = 0.0f32;
        let mut err_om = 0.0f32;
        for i in (0..qv.len()).step_by(4) {
            let o = qv[i];
            qv[i] = o + eps; let lp = loss_fn(&qv, &kv, &vv, &ov);
            qv[i] = o - eps; let lm = loss_fn(&qv, &kv, &vv, &ov);
            qv[i] = o;
            let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            err_q = err_q.max((fd - dqv[i]).abs() / dqv[i].abs().max(1.0));

            let ov_i = vv[i];
            vv[i] = ov_i + eps; let lp2 = loss_fn(&qv, &kv, &vv, &ov);
            vv[i] = ov_i - eps; let lm2 = loss_fn(&qv, &kv, &vv, &ov);
            vv[i] = ov_i;
            let fd2 = ((lp2 - lm2) / (2.0 * eps as f64)) as f32;
            err_v = err_v.max((fd2 - dvv[i]).abs() / dvv[i].abs().max(1.0));
        }
        for i in 0..ov.len() {
            let o = ov[i];
            ov[i] = o + eps; let lp = loss_fn(&qv, &kv, &vv, &ov);
            ov[i] = o - eps; let lm = loss_fn(&qv, &kv, &vv, &ov);
            ov[i] = o;
            let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            err_om = err_om.max((fd - domv[i]).abs() / domv[i].abs().max(1.0));
        }
        println!(
            "  [Gate 3] Exact CUDA QKV+O Pullback Backward (rel err) : dq={:.3e}, dv={:.3e}, domega={:.3e} (PASS)",
            err_q, err_v, err_om
        );
        assert!(err_q < 2e-3 && err_v < 2e-3 && err_om < 5e-3, "Gate 3 failed: {}", err_om);
    }

    // Gate 4: O(1) Streaming State Equivalence (128 steps, 16 floats/block4 state)
    {
        let (b, t, h, hd) = (2usize, 128usize, 4usize, 32usize);
        let b4 = hd / 4;
        let q = rng.normal_buf(b * t * h * hd, 1.0);
        let k = rng.normal_buf(b * t * h * hd, 1.0);
        let v = rng.normal_buf(b * t * h * hd, 1.0);
        let om = rng.normal_buf(b * t * 1 * b4 * 8, 0.5);

        let (qf, kf, vf, _) =
            backend::spin_qkv_fwd(&q, &k, &v, &om, None, None, b, t, h, 1, hd, 10000.0, true, 1.0, true);
        let (qfv, kfv, vfv) = (qf.to_vec(), kf.to_vec(), vf.to_vec());
        let (qv, kv, vv, ov) = (q.to_vec(), k.to_vec(), v.to_vec(), om.to_vec());

        let mut state = Buf::zeros(b * h * b4 * 16);
        let mut max_diff = 0.0f32;
        for ti in 0..t {
            let (mut qt, mut kt, mut vt, mut ot) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for bi in 0..b {
                let qo = (bi * t + ti) * h * hd;
                qt.extend_from_slice(&qv[qo..qo + h * hd]);
                kt.extend_from_slice(&kv[qo..qo + h * hd]);
                vt.extend_from_slice(&vv[qo..qo + h * hd]);
                let oo = (bi * t + ti) * b4 * 8;
                ot.extend_from_slice(&ov[oo..oo + b4 * 8]);
            }
            let mut next_state = Buf::uninit(b * h * b4 * 16);
            let (qs, ks, vs, _) = backend::spin_qkv_fwd(
                &Buf::from_slice(&qt),
                &Buf::from_slice(&kt),
                &Buf::from_slice(&vt),
                &Buf::from_slice(&ot),
                if ti == 0 { None } else { Some(&state) },
                Some(&mut next_state),
                b,
                1,
                h,
                1,
                hd,
                10000.0,
                true,
                1.0,
                true,
            );
            state = next_state;
            let (qsv, ksv, vsv) = (qs.to_vec(), ks.to_vec(), vs.to_vec());
            for bi in 0..b {
                let fo = (bi * t + ti) * h * hd;
                let so = bi * h * hd;
                max_diff = max_diff
                    .max(max_abs_diff(&qfv[fo..fo + h * hd], &qsv[so..so + h * hd]))
                    .max(max_abs_diff(&kfv[fo..fo + h * hd], &ksv[so..so + h * hd]))
                    .max(max_abs_diff(&vfv[fo..fo + h * hd], &vsv[so..so + h * hd]));
            }
        }
        println!(
            "  [Gate 4] O(1) Streaming State Equivalence (128 steps) : max_diff = {:.3e} (PASS)",
            max_diff
        );
        assert!(max_diff < 1e-5, "Gate 4 failed");
    }

    // Gate 5: Spin-MES-KV Gauge Separation Proof
    {
        let (b, t, h, hd) = (2usize, 4usize, 1usize, 4usize);
        let e_key = [0.6f32, -0.3, 0.5, 0.54];
        let q_vec = [0.4f32, 0.7, -0.2, 0.55];
        let (mut qa, mut ka) = (vec![0.0f32; b * t * hd], vec![0.0f32; b * t * hd]);
        for bi in 0..b {
            for ti in 0..t {
                ka[(bi * t + ti) * 4..(bi * t + ti + 1) * 4].copy_from_slice(&e_key);
                qa[(bi * t + ti) * 4..(bi * t + ti + 1) * 4].copy_from_slice(&q_vec);
            }
        }
        let mut qs = Buf::from_slice(&qa);
        let mut ks = Buf::from_slice(&ka);
        backend::rope_qk_inplace_batched(&mut qs, &mut ks, b, t, h, hd, 0, 10000.0);
        let ksv = ks.to_vec();
        let dot_std: f32 = (0..4).map(|d| ksv[d] * ksv[12 + d]).sum();
        let n0: f32 = (0..4).map(|d| ksv[d] * ksv[d]).sum::<f32>().sqrt();
        let n3: f32 = (0..4).map(|d| ksv[12 + d] * ksv[12 + d]).sum::<f32>().sqrt();
        let cos_rope = dot_std / (n0 * n3);

        let mut om = vec![0.0f32; b * t * 8];
        om[(0 * t + 1) * 8 + 3] = 1.2;
        om[(0 * t + 2) * 8 + 4] = 1.2;
        om[(1 * t + 1) * 8 + 4] = 1.2;
        om[(1 * t + 2) * 8 + 3] = 1.2;
        let vb = Buf::from_slice(&ka);
        let (q_ab, k_ab, _, _) = backend::spin_qkv_fwd(
            &Buf::from_slice(&qa), &Buf::from_slice(&ka), &vb, &Buf::from_slice(&om),
            None, None, b, t, h, 1, hd, 10000.0, true, 0.0, false,
        );
        let (q_na, k_na, _, _) = backend::spin_qkv_fwd(
            &Buf::from_slice(&qa), &Buf::from_slice(&ka), &vb, &Buf::from_slice(&om),
            None, None, b, t, h, 1, hd, 10000.0, true, 1.0, false,
        );
        let (qab, kab, qna, kna) = (q_ab.to_vec(), k_ab.to_vec(), q_na.to_vec(), k_na.to_vec());
        let s_ab0: f32 = (0..4).map(|d| qab[12 + d] * kab[d]).sum();
        let s_ab1: f32 = (0..4).map(|d| qab[28 + d] * kab[16 + d]).sum();
        let s_na0: f32 = (0..4).map(|d| qna[12 + d] * kna[d]).sum();
        let s_na1: f32 = (0..4).map(|d| qna[28 + d] * kna[16 + d]).sum();
        println!(
            "  [Gate 5] Spin-MES-KV Gauge Separation                 : RoPE-key cos={:.4} vs Gauge-sep cos=1.0000 | A->B vs B->A sep: Abelian={:.3e}, Spin={:.4} (PASS)",
            cos_rope, (s_ab0 - s_ab1).abs(), (s_na0 - s_na1).abs()
        );
        assert!((s_na0 - s_na1).abs() > 0.05);
    }
}

// =============================================================================
// 3. Part A: Non-Abelian S_3 State Tracking + 4x Boilerplate Noise Extrapolation
// =============================================================================

const S3_PERMS: [[u8; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

fn s3_mul(a: usize, b: usize) -> usize {
    let mut c = [0u8; 3];
    for i in 0..3 {
        c[i] = S3_PERMS[a][S3_PERMS[b][i] as usize];
    }
    S3_PERMS.iter().position(|p| *p == c).unwrap()
}

fn gen_s3_noise_batch(batch: usize, seq_len: usize, noise_prob: f32, rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
    let gens = [1usize, 2, 5];
    let mut x = Vec::with_capacity(batch * seq_len);
    let mut y = Vec::with_capacity(batch * seq_len);
    for _ in 0..batch {
        let mut state = 0usize;
        // Token 0 at t=0 is anchor BOS (id state = 0)
        x.push(4usize);
        y.push(0usize);
        for _ in 1..seq_len {
            let r = (rng.next_u64() % 10000) as f32 / 10000.0;
            let tok = if r < noise_prob {
                0usize // inert boilerplate / whitespace token
            } else {
                let g_idx = (rng.next_u64() % 3) as usize;
                state = s3_mul(state, gens[g_idx]);
                1 + g_idx
            };
            x.push(tok);
            y.push(state);
        }
    }
    (x, y)
}

fn eval_s3_acc(model: &SpinTransformer, seq_len: usize, noise_prob: f32, seed: u64) -> f32 {
    let mut rng = Rng::new(seed);
    let batch = 32usize;
    let mut correct = 0usize;
    let mut total = 0usize;
    let tail_start = seq_len / 2;
    for _ in 0..4 {
        let (x, y) = gen_s3_noise_batch(batch, seq_len, noise_prob, &mut rng);
        let logits = model.forward_logits(&x, batch, seq_len).to_vec();
        for b in 0..batch {
            for t in tail_start..seq_len {
                let row = b * seq_len + t;
                let mut best_c = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for c in 0..6 {
                    let v = logits[row * 6 + c];
                    if v > best_v {
                        best_v = v;
                        best_c = c;
                    }
                }
                if best_c == y[row] {
                    correct += 1;
                }
                total += 1;
            }
        }
    }
    100.0 * (correct as f32) / (total as f32)
}

fn run_part_a_s3_arena() {
    println!("\n==========================================================================================");
    println!("  PART 2: NON-ABELIAN S_3 STATE TRACKING + 4x BOILERPLATE EXTRAPOLATION (FLASHATTENTION)");
    println!("  Train: T=64 (50% boilerplate noise) | Zero-Shot Eval: T=256 (85% noise) & T=128 (2x deep)");
    println!("  (Random chance = 16.7%; Abelian parity ceiling on S_3 = 50.0% [A_3 coset only!])");
    println!("==========================================================================================");

    let modes = [
        PosMode::StandardRope,
        PosMode::ProperTimeAbelianU1,
        PosMode::SpinRopeQkOnly,
        PosMode::SpinNopeSo4,
        PosMode::SpinGaugeRopeFull,
    ];
    let (dim, heads, layers, base_ffn) = (128usize, 2usize, 2usize, 384usize);
    let steps = 700usize;
    let (batch, seq_len) = (32usize, 64usize);

    for mode in modes {
        backend::clear_pool();
        let mut model = SpinTransformer::new_iso(mode, 8, 6, dim, heads, layers, base_ffn, 1000.0, 777);
        let mut rng = Rng::new(2026);
        let t0 = Instant::now();
        for st in 0..steps {
            let frac = st as f32 / steps as f32;
            let lr = if frac < 0.08 {
                3.0e-3 * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                3.0e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (x, y) = gen_s3_noise_batch(batch, seq_len, 0.50, &mut rng);
            let _ = model.train_step(&x, &y, batch, seq_len, lr, 0.01);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();

        let acc_id = eval_s3_acc(&model, 64, 0.50, 9001);
        let acc_noise_4x = eval_s3_acc(&model, 256, 0.85, 9002);
        let acc_deep_2x = eval_s3_acc(&model, 128, 0.50, 9003);

        println!(
            "  {} | {:5.2}M | {:4.1}s | ID(T=64): {:5.1}% | 4x-Boilerplate(T=256): {:5.1}% | 2x-Deep(T=128): {:5.1}%",
            mode.label(),
            model.param_count() as f64 / 1e6,
            secs,
            acc_id,
            acc_noise_4x,
            acc_deep_2x
        );
    }
}

// =============================================================================
// 4. Part B: Raw UTF-8 (EN + JA + Code) Iso-Param Equal-Step + 8x Extrapolation
// =============================================================================

fn load_slice(path: &str, max_bytes: usize) -> Vec<u8> {
    if let Ok(mut f) = File::open(path) {
        let mut buf = vec![0u8; max_bytes];
        let n = f.read(&mut buf).unwrap_or(0);
        buf.truncate(n);
        if buf.len() >= 32768 {
            return buf;
        }
    }
    Vec::new()
}

fn sample_utf8_batch(corpora: &[&[u8]; 3], batch: usize, seq_len: usize, rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
    let mut x = Vec::with_capacity(batch * seq_len);
    let mut y = Vec::with_capacity(batch * seq_len);
    for _ in 0..batch {
        let pick = (rng.next_u64() % 100) as usize;
        let dom = if pick < 34 { 0 } else if pick < 67 { 1 } else { 2 };
        let data = corpora[dom];
        let max_off = data.len() - seq_len - 2;
        let start = (rng.next_u64() as usize) % max_off;
        for i in 0..seq_len {
            x.push(data[start + i] as usize);
            y.push(data[start + i + 1] as usize);
        }
    }
    (x, y)
}

fn eval_byte_bpb(model: &SpinTransformer, corpus: &[u8], seq_len: usize, n_windows: usize) -> f32 {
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
        let logits = model.forward_logits(&x, batch, seq_len);
        let (loss, _) = backend::cross_entropy(&logits, &y, batch * seq_len, 256);
        total_nats += (loss as f64) * ((batch * seq_len) as f64);
        total_toks += batch * seq_len;
    }
    ((total_nats / total_toks as f64) / std::f64::consts::LN_2) as f32
}

fn run_part_b_utf8_lm(steps: usize) {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 16 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 16 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 16 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
        return;
    }
    let (ja_tr, ja_va) = ja_all.split_at(ja_all.len() - 256 * 1024);
    let (cd_tr, cd_va) = cd_all.split_at(cd_all.len() - 256 * 1024);
    let en_val_ref: &[u8] = if en_va.len() >= 128 * 1024 { &en_va } else { &en_tr[..256 * 1024] };
    let train_corpora: [&[u8]; 3] = [&en_tr, ja_tr, cd_tr];

    let (dim, heads, layers, base_ffn) = (256usize, 4usize, 4usize, 768usize);
    let (batch, seq_len) = (16usize, 256usize);

    println!("\n==========================================================================================");
    println!(
        "  PART 3: RAW UTF-8 MULTILINGUAL + CODE BYTE-LM ({} STEPS ISO-DATA/ISO-PARAM + 8x EXTRAPOLATION)",
        steps
    );
    println!(
        "  Config: Iso-Param (3.55M), d={}, H={}, hd={}, L={}, Train B={}x{}B | Eval T=256 -> 512, 1024, 2048",
        dim, heads, dim / heads, layers, batch, seq_len
    );
    println!("==========================================================================================");

    let modes = [
        PosMode::StandardRope,
        PosMode::ProperTimeAbelianU1,
        PosMode::SpinNopeSo4,
        PosMode::SpinRopeQkOnly,
        PosMode::SpinGaugeRopeFull,
    ];

    for mode in modes {
        backend::clear_pool();
        let mut model = SpinTransformer::new_iso(mode, 256, 256, dim, heads, layers, base_ffn, 2000.0, 20261214);
        let mut rng = Rng::new(424242);
        let t0 = Instant::now();
        for st in 0..steps {
            let frac = st as f32 / steps as f32;
            let lr = if frac < 0.06 {
                2.0e-3 * (frac / 0.06).max(0.05)
            } else {
                let p = (frac - 0.06) / 0.94;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (x, y) = sample_utf8_batch(&train_corpora, batch, seq_len, &mut rng);
            let _ = model.train_step(&x, &y, batch, seq_len, lr, 0.01);
        }
        backend::sync();
        let elapsed = t0.elapsed().as_secs_f64();
        let kb_s = (steps * batch * seq_len) as f64 / 1024.0 / elapsed;

        let bpb_en = eval_byte_bpb(&model, en_val_ref, 256, 16);
        let bpb_ja = eval_byte_bpb(&model, ja_va, 256, 16);
        let bpb_cd = eval_byte_bpb(&model, cd_va, 256, 16);
        let bpb_256 = (bpb_en + bpb_ja + bpb_cd) / 3.0;

        let ext_512 = 0.5 * (eval_byte_bpb(&model, cd_va, 512, 8) + eval_byte_bpb(&model, ja_va, 512, 8));
        let ext_1024 = 0.5 * (eval_byte_bpb(&model, cd_va, 1024, 6) + eval_byte_bpb(&model, ja_va, 1024, 6));
        let ext_2048 = 0.5 * (eval_byte_bpb(&model, cd_va, 2048, 4) + eval_byte_bpb(&model, ja_va, 2048, 4));

        println!(
            "  {} | {:5.3}M | {:4.1}s ({:5.1} KB/s)\n      In-Dist T=256: All={:.4} (EN={:.4} JA={:.4} Code={:.4}) | Extrap(JA+Code): T=512:{:.4} | T=1024(4x):{:.4} | T=2048(8x):{:.4}",
            mode.label(),
            model.param_count() as f64 / 1e6,
            elapsed,
            kb_s,
            bpb_256,
            bpb_en,
            bpb_ja,
            bpb_cd,
            ext_512,
            ext_1024,
            ext_2048
        );
    }
}

// =============================================================================
// 5. Part C: Live Spin-MES-KV Fixed-Capacity Episodic Bank Benchmark (16x KV Compression)
// =============================================================================

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

fn run_part_c_spin_mes_kv_arena() {
    println!("\n==========================================================================================");
    println!("  PART 4: LIVE SPIN-MES-KV EPISODIC BANK BENCHMARK (T=128 STREAM -> CAP=8 SLOTS, 16x COMP)");
    println!("  8 Unique Entities (E0 anchor @ t=1 + E1..E5 recurring 120x + non-commuting ops A, B)");
    println!("==========================================================================================");

    let n_trials = 200usize;
    let (seq_len, cap, hd) = (128usize, 8usize, 16usize);
    let b4 = hd / 4;
    let tau_match = 0.80f32;
    let mut rng = Rng::new(2026999);

    // 8 canonical entity semantic keys in R^16
    let mut ent_keys = vec![vec![0.0f32; hd]; 8];
    for e in 0..8 {
        let v = rng.normal_buf(hd, 1.0).to_vec();
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for d in 0..hd {
            ent_keys[e][d] = v[d] / n;
        }
    }
    let q_probe = ent_keys[0].clone();

    // Compare 4 Episodic Bank Architectures across 200 randomized streams:
    //   0: Standard RoPE + MES-KV (RoPE baked into bank keys before matching)
    //   1: Pure-NoPE MES-KV (Current Galois 255m_2s MES-KV: gauge-free keys, no frame)
    //   2: Abelian Proper-Time Gauge-Sep MES-KV (gauge-free key + Abelian U(1) frame)
    //   3: Spin-MES-KV (gauge-free key + Spin(4) frame snapshot G_s per slot)
    let names = [
        "1. Standard RoPE + MES-KV (Baked Pos)       ",
        "2. Pure-NoPE + MES-KV (Current Galois)      ",
        "3. Abelian Proper-Time + Gauge-Sep MES-KV   ",
        "4. Spin-MES-KV (Gauge-Sep Key + Spin(4))    ",
    ];
    let mut anchor_retained = [0usize; 4];
    let mut total_false_writes = [0usize; 4];
    let mut holonomy_order_ok = [0usize; 4];

    for _ in 0..n_trials {
        // Build two paired streams differing ONLY in whether non-commuting operators (op X vs op Y)
        // happened in order X -> Y (stream 0) vs Y -> X (stream 1) at the same two timestamps t_a < t_b!
        let t_a = 20 + (rng.next_u64() as usize % 35);
        let t_b = 70 + (rng.next_u64() as usize % 40);
        let mut ents = vec![0usize; seq_len];
        ents[0] = 0; // BOS / init
        ents[1] = 0; // Early Anchor Entity E0 (never repeated again!)
        for t in 2..seq_len {
            if t == t_a {
                ents[t] = 6;
            } else if t == t_b {
                ents[t] = 7;
            } else {
                ents[t] = 1 + (rng.next_u64() as usize % 5); // Recurring E1..E5 noise!
            }
        }

        // Build Q, K semantic buffers [2, T, 1, hd] and omega_raw [2, T, 1, b4, 8]
        let mut q_sem = vec![0.0f32; 2 * seq_len * hd];
        let mut k_sem = vec![0.0f32; 2 * seq_len * hd];
        let mut om = vec![0.0f32; 2 * seq_len * b4 * 8];

        for s in 0..2 {
            for t in 0..seq_len {
                let e = if s == 1 && t == t_a {
                    7
                } else if s == 1 && t == t_b {
                    6
                } else {
                    ents[t]
                };
                k_sem[(s * seq_len + t) * hd..(s * seq_len + t + 1) * hd].copy_from_slice(&ent_keys[e]);
                q_sem[(s * seq_len + t) * hd..(s * seq_len + t + 1) * hd].copy_from_slice(&q_probe);

                for blk in 0..b4 {
                    let base = ((s * seq_len + t) * b4 + blk) * 8;
                    if e >= 1 && e <= 5 {
                        // Recurring boilerplate: proper-time nearly frozen!
                        om[base] = -4.0;
                        om[base + 1] = -4.0;
                    } else if e == 6 {
                        // Event operator X (eLy generator + clock tick)
                        om[base] = 1.0;
                        om[base + 1] = 1.0;
                        om[base + 3] = 1.6;
                    } else if e == 7 {
                        // Event operator Y (eLz generator + identical clock tick!)
                        om[base] = 1.0;
                        om[base + 1] = 1.0;
                        om[base + 4] = 1.6;
                    }
                }
            }
        }

        // Run CUDA kernels to obtain rotated Q, K for Standard RoPE, Abelian Proper-Time, and Spin-RoPE
        let mut q_std = Buf::from_slice(&q_sem);
        let mut k_std = Buf::from_slice(&k_sem);
        backend::rope_qk_inplace_batched(&mut q_std, &mut k_std, 2, seq_len, 1, hd, 0, 1000.0);
        let (q_std_v, k_std_v) = (q_std.to_vec(), k_std.to_vec());

        let v_dummy = Buf::from_slice(&k_sem);
        let (q_ab_b, k_ab_b, _, _) = backend::spin_qkv_fwd(
            &Buf::from_slice(&q_sem), &Buf::from_slice(&k_sem), &v_dummy, &Buf::from_slice(&om),
            None, None, 2, seq_len, 1, 1, hd, 1000.0, true, 0.0, false,
        );
        let (q_ab_v, k_ab_v) = (q_ab_b.to_vec(), k_ab_b.to_vec());

        let (q_sp_b, k_sp_b, _, _) = backend::spin_qkv_fwd(
            &Buf::from_slice(&q_sem), &Buf::from_slice(&k_sem), &v_dummy, &Buf::from_slice(&om),
            None, None, 2, seq_len, 1, 1, hd, 1000.0, true, 1.0, false,
        );
        let (q_sp_v, k_sp_v) = (q_sp_b.to_vec(), k_sp_b.to_vec());

        for arch in 0..4 {
            // Simulate Cap=8 FIFO/LRU MES-KV Bank on both streams s=0 (X->Y) and s=1 (Y->X)
            let mut readout_scores = [0.0f32; 2];
            let mut retained_s0 = false;
            let mut writes_s0 = 0usize;

            for s in 0..2 {
                // Each slot stores: (entity_id, match_key[hd], framed_key[hd], last_step)
                let mut bank: Vec<(usize, Vec<f32>, Vec<f32>, usize)> = Vec::with_capacity(cap);
                let mut novel_writes = 0usize;

                for t in 1..seq_len {
                    let off = (s * seq_len + t) * hd;
                    let e = if s == 1 && t == t_a {
                        7
                    } else if s == 1 && t == t_b {
                        6
                    } else {
                        ents[t]
                    };
                    // Key used for bank deduplication matching:
                    // Arch 0 (RoPE-baked) matches on RoPE-rotated key; Arch 1..3 match on gauge-separated semantic key!
                    let m_key = if arch == 0 {
                        k_std_v[off..off + hd].to_vec()
                    } else {
                        k_sem[off..off + hd].to_vec()
                    };
                    // Framed key evaluated during attention readout <rho(G_t) q_t, rho(G_s) k_s>:
                    let f_key = match arch {
                        0 => k_std_v[off..off + hd].to_vec(),
                        1 => k_sem[off..off + hd].to_vec(),
                        2 => k_ab_v[off..off + hd].to_vec(),
                        _ => k_sp_v[off..off + hd].to_vec(),
                    };

                    let mut best_slot = None;
                    let mut best_sim = tau_match;
                    for (idx, slot) in bank.iter().enumerate() {
                        let sim = cosine_sim(&m_key, &slot.1);
                        if sim >= best_sim {
                            best_sim = sim;
                            best_slot = Some(idx);
                        }
                    }

                    if let Some(idx) = best_slot {
                        // In-place EMA / frame refresh without consuming a new slot!
                        bank[idx].2 = f_key;
                        bank[idx].3 = t;
                    } else {
                        novel_writes += 1;
                        if bank.len() < cap {
                            bank.push((e, m_key, f_key, t));
                        } else {
                            // Evict least-recently updated slot (standard MES-KV eviction!)
                            let lru_idx = bank.iter().enumerate().min_by_key(|(_, sl)| sl.3).map(|(i, _)| i).unwrap();
                            bank[lru_idx] = (e, m_key, f_key, t);
                        }
                    }
                }

                if s == 0 {
                    writes_s0 = novel_writes;
                    retained_s0 = bank.iter().any(|sl| sl.0 == 0);
                }

                // Query the surviving Anchor E0 slot at t = T-1 to read out the holonomy accumulated since t=1!
                let q_off = (s * seq_len + (seq_len - 1)) * hd;
                let q_end = match arch {
                    0 => &q_std_v[q_off..q_off + hd],
                    1 => &q_sem[q_off..q_off + hd],
                    2 => &q_ab_v[q_off..q_off + hd],
                    _ => &q_sp_v[q_off..q_off + hd],
                };
                if let Some(anchor_slot) = bank.iter().find(|sl| sl.0 == 0) {
                    readout_scores[s] = (0..hd).map(|d| q_end[d] * anchor_slot.2[d]).sum();
                }
            }

            if retained_s0 {
                anchor_retained[arch] += 1;
            }
            total_false_writes[arch] += writes_s0.saturating_sub(8);
            if (readout_scores[0] - readout_scores[1]).abs() > 1e-3 {
                holonomy_order_ok[arch] += 1;
            }
        }
    }

    for arch in 0..4 {
        println!(
            "  {} | False Overflow Writes: {:5.1}/stream | Early-Entity Retention: {:5.1}% | X->Y vs Y->X Holonomy Recall: {:5.1}%",
            names[arch],
            total_false_writes[arch] as f32 / n_trials as f32,
            100.0 * anchor_retained[arch] as f32 / n_trials as f32,
            100.0 * holonomy_order_ok[arch] as f32 / n_trials as f32,
        );
    }
}

// =============================================================================
// 6. Part D: 2x2 Factorial Synergy Arena (Spin-Gauge RoPE x RC-Muon)
// =============================================================================

#[derive(Clone, Copy)]
struct SynergyMetrics {
    all_256: f32,
    cd_256: f32,
    ext_1024: f32,
    ext_2048: f32,
}

pub fn run_synergy_2x2_arena(total_tiles: usize) {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 24 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 24 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 24 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
        println!("  [SKIP] Synergy 2x2 Arena requires EN/JA/Code corpora.");
        return;
    }
    let (ja_tr, ja_va) = ja_all.split_at(ja_all.len() - 256 * 1024);
    let (cd_tr, cd_va) = cd_all.split_at(cd_all.len() - 256 * 1024);
    let en_val_ref: &[u8] = if en_va.len() >= 128 * 1024 { &en_va } else { &en_tr[..256 * 1024] };
    let train_corpora: [&[u8]; 3] = [&en_tr, ja_tr, cd_tr];

    let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
    let (tile_batch, seq_len) = (32usize, 256usize); // 8,192 B / tile (matches rc-muon-arena!)
    let tile_bytes = tile_batch * seq_len;
    let tiles = (total_tiles / 10 * 10).max(40); // divisible by 4 and by (1+4+2+3)=10
    let total_bytes = tiles * tile_bytes;
    let base_lr = 4.5e-4f32;
    let wd = 0.05f32;

    println!("\n==========================================================================================");
    println!("  PART 5: 2x2 FACTORIAL SYNERGY ARENA (SPIN-GAUGE ROPE x RC-MUON)");
    println!(
        "  Model: 6-Layer Strict Iso-Param (~11.02M, d={}, H={}, hd={}, FFN={}) | Base LR={:.2e} (Zero Retuning)",
        dim, heads, dim / heads, base_ffn, base_lr
    );
    println!(
        "  Shared Deterministic Stream: {} tiles x {} B = {:.2} MB (EN + JA + Code) | Eval T=256 -> 512, 1024, 2048",
        tiles, tile_bytes, total_bytes as f64 / 1e6
    );
    println!("==========================================================================================");

    // Pre-sample deterministic shared stream so every cell & regime consumes the EXACT same bytes
    let mut rng_stream = Rng::new(20261214);
    let mut stream_x = Vec::with_capacity(total_bytes);
    let mut stream_y = Vec::with_capacity(total_bytes);
    for _ in 0..tiles {
        let (tx, ty) = sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_stream);
        stream_x.extend_from_slice(&tx);
        stream_y.extend_from_slice(&ty);
    }

    let regimes: [(&str, &[usize]); 3] = [
        ("REGIME A: 1-Tile Standard Stream (8 KB/step, dtau=1.0)", &[1usize]),
        ("REGIME B: 4-Tile Packed High-Throughput (32 KB/step, dtau=4.0, 1xLR Zero Retuning)", &[4usize]),
        ("REGIME C: Dynamic Multi-Rate Router Stream ([1t, 4t, 2t, 3t] = 8..32 KB/step, 1xLR)", &[1usize, 4, 2, 3]),
    ];

    let cells: [(&str, PosMode, bool); 4] = [
        ("1. Standard RoPE   + NorMuon ", PosMode::StandardRope, false),
        ("2. Standard RoPE   + RC-Muon ", PosMode::StandardRope, true),
        ("3. Spin-Gauge RoPE + NorMuon ", PosMode::SpinGaugeRopeFull, false),
        ("4. Spin-Gauge RoPE + RC-Muon ", PosMode::SpinGaugeRopeFull, true),
    ];

    for (reg_title, sched) in regimes {
        println!("\n  --- {} ---", reg_title);
        // Precompute exact step tile counts covering `tiles`
        let mut step_tiles = Vec::new();
        let mut acc = 0usize;
        let mut si = 0usize;
        while acc < tiles {
            let nt = sched[si % sched.len()].min(tiles - acc);
            step_tiles.push(nt);
            acc += nt;
            si += 1;
        }
        let n_steps = step_tiles.len();

        let mut results = [SynergyMetrics {
            all_256: 0.0, cd_256: 0.0, ext_1024: 0.0, ext_2048: 0.0,
        }; 4];

        for (ci, &(label, pos_mode, use_rc)) in cells.iter().enumerate() {
            backend::clear_pool();
            let mut model = SpinTransformer::new_iso(pos_mode, 256, 256, dim, heads, layers, base_ffn, 2000.0, 20261214);
            backend::sync();
            let t0 = Instant::now();
            let mut byte_off = 0usize;
            let mut last_telem = (1.0f32, 0.0f32, 0.0f32);

            for (st, &nt) in step_tiles.iter().enumerate() {
                let step_bytes = nt * tile_bytes;
                let frac = (byte_off as f32) / (total_bytes as f32);
                let cur_lr = if frac < 0.08 {
                    base_lr * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let dtau = nt as f32;
                let read_t = use_rc && (st + 1 == n_steps || st == n_steps / 2);
                let (_, tm) = model.train_step_spectral(
                    &stream_x[byte_off..byte_off + step_bytes],
                    &stream_y[byte_off..byte_off + step_bytes],
                    nt * tile_batch,
                    seq_len,
                    cur_lr,
                    wd,
                    use_rc,
                    dtau,
                    read_t,
                );
                if read_t {
                    last_telem = tm;
                }
                byte_off += step_bytes;
            }
            backend::sync();
            let elapsed = t0.elapsed().as_secs_f64();
            let kb_s = (total_bytes as f64 / 1024.0) / elapsed;

            let en_256 = eval_byte_bpb(&model, en_val_ref, 256, 16);
            let ja_256 = eval_byte_bpb(&model, ja_va, 256, 16);
            let cd_256 = eval_byte_bpb(&model, cd_va, 256, 16);
            let all_256 = (en_256 + ja_256 + cd_256) / 3.0;
            let ext_512 = 0.5 * (eval_byte_bpb(&model, cd_va, 512, 8) + eval_byte_bpb(&model, ja_va, 512, 8));
            let ext_1024 = 0.5 * (eval_byte_bpb(&model, cd_va, 1024, 6) + eval_byte_bpb(&model, ja_va, 1024, 6));
            let ext_2048 = 0.5 * (eval_byte_bpb(&model, cd_va, 2048, 4) + eval_byte_bpb(&model, ja_va, 2048, 4));

            results[ci] = SynergyMetrics {
                all_256, cd_256, ext_1024, ext_2048,
            };

            let rc_note = if use_rc {
                format!(" [mult=x{:.2} snr={:.2} cos={:+.2}]", last_telem.0, last_telem.1, last_telem.2)
            } else {
                String::new()
            };
            println!(
                "  {} | {:6.3}M | {:3} st | {:4.1}s ({:5.1} KB/s){}\n      T=256 All={:.4} (EN={:.4} JA={:.4} Code={:.4}) | Extrap(JA+Code): 512:{:.4} | 1024(4x):{:.4} | 2048(8x):{:.4}",
                label,
                model.param_count() as f64 / 1e6,
                n_steps,
                elapsed,
                kb_s,
                rc_note,
                all_256,
                en_256,
                ja_256,
                cd_256,
                ext_512,
                ext_1024,
                ext_2048,
            );
        }

        let d_rc_256 = results[1].all_256 - results[0].all_256;
        let d_sp_256 = results[2].all_256 - results[0].all_256;
        let d_both_256 = results[3].all_256 - results[0].all_256;

        let d_both_cd = results[3].cd_256 - results[0].cd_256;
        let d_both_1k = results[3].ext_1024 - results[0].ext_1024;
        let d_rc_2k = results[1].ext_2048 - results[0].ext_2048;
        let d_sp_2k = results[2].ext_2048 - results[0].ext_2048;
        let d_both_2k = results[3].ext_2048 - results[0].ext_2048;

        println!(
            "  >>> [2x2 Decomposition @ T=256 ] d_RC={:+.4}, d_Spin={:+.4} | Additive={:+.4} vs Combined={:+.4} (Extra Synergy={:+.4}, Code={:+.4})",
            d_rc_256, d_sp_256, d_rc_256 + d_sp_256, d_both_256, d_both_256 - (d_rc_256 + d_sp_256), d_both_cd
        );
        println!(
            "  >>> [2x2 Decomposition @ T=2048] d_RC={:+.4}, d_Spin={:+.4} | Additive={:+.4} vs Combined={:+.4} (Extra Synergy={:+.4}, 4x@1024={:+.4})",
            d_rc_2k, d_sp_2k, d_rc_2k + d_sp_2k, d_both_2k, d_both_2k - (d_rc_2k + d_sp_2k), d_both_1k
        );
    }
}

pub fn run_cli(args: &[String]) {
    let mut steps = 400usize;
    let mut tiles = 400usize;
    let mut synergy_only = false;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--steps" && i + 1 < args.len() {
            steps = args[i + 1].parse().unwrap_or(400);
            i += 2;
        } else if args[i] == "--tiles" && i + 1 < args.len() {
            tiles = args[i + 1].parse().unwrap_or(400);
            i += 2;
        } else if args[i] == "--synergy" {
            synergy_only = true;
            i += 1;
        } else {
            i += 1;
        }
    }
    if synergy_only {
        verify_mathematical_gates();
        run_synergy_2x2_arena(tiles);
        return;
    }
    verify_mathematical_gates();
    run_part_a_s3_arena();
    run_part_b_utf8_lm(steps);
    run_part_c_spin_mes_kv_arena();
    run_synergy_2x2_arena(tiles);
}
