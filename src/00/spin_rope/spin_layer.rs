#[allow(unused_imports)]
use super::*;

pub(crate) fn clone_buf(b: &Buf) -> Buf {
    let mut out = Buf::uninit(b.len());
    out.copy_range_from(0, b, 0, b.len());
    out
}

pub(crate) struct Param {
    pub(crate) w: Buf,
    pub(crate) g: Buf,
    pub(crate) m: Buf,
    pub(crate) v: Buf,
}

impl Param {
    pub(crate) fn new(w: Buf) -> Self {
        let n = w.len();
        Self {
            w,
            g: Buf::zeros(n),
            m: Buf::zeros(n),
            v: Buf::zeros(n),
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.w.len()
    }
    pub(crate) fn zero_grad(&mut self) {
        self.g.zero_fill();
    }
    pub(crate) fn step(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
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
    pub(crate) fn label(self) -> &'static str {
        match self {
            PosMode::StandardRope => "1. Standard RoPE (U(1) Fixed Clock)         ",
            PosMode::ProperTimeAbelianU1 => "2. Proper-Time U(1) RoPE (Abelian Clock)    ",
            PosMode::SpinNopeSo4 => "3. Spin-NoPE (Pure SO(4) Fiber, No Clock)   ",
            PosMode::SpinRopeQkOnly => "4. Spin-RoPE (QK Proper-Time + Spin(4))     ",
            PosMode::SpinGaugeRopeFull => "5. Spin-Gauge RoPE (Clock + QKV/O Spin(4))  ",
        }
    }
    pub(crate) fn use_base_clock(self) -> bool {
        self != PosMode::SpinNopeSo4
    }
    pub(crate) fn na_scale(self) -> f32 {
        if self == PosMode::ProperTimeAbelianU1 {
            0.0
        } else {
            1.0
        }
    }
    pub(crate) fn transport_v(self) -> bool {
        matches!(self, PosMode::SpinNopeSo4 | PosMode::SpinGaugeRopeFull)
    }
}

// Fast 1-GEMM Head-Shared Lie-Algebra Connection Predictor on Short Causal-Conv5 Context:
// One shared spacetime fiber connection (om_heads = 1, O(head_dim) params independent of H, just like RoPE!)
// with zero 2nd-order bottleneck saddle and immediate 1st-order gradients from step 1.
pub(crate) struct SpinConnection {
    pub(crate) om_heads: usize,
    pub(crate) omega_dim: usize,
    pub(crate) conv_w: Param,
    pub(crate) conv_scale: Param,
    pub(crate) w_omega: Param,
}

pub(crate) struct SpinConnTape {
    pub(crate) h_conv: Buf,
    pub(crate) omega_raw: Buf,
    pub(crate) spin_tape: SpinRopeTape,
}

impl SpinConnection {
    pub(crate) fn new(
        dim: usize,
        _n_heads: usize,
        head_dim: usize,
        mode: PosMode,
        rng: &mut Rng,
    ) -> Self {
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

    pub(crate) fn param_count(&self) -> usize {
        self.conv_w.len() + self.conv_scale.len() + self.w_omega.len()
    }

    pub(crate) fn zero_grad(&mut self) {
        self.conv_w.zero_grad();
        self.conv_scale.zero_grad();
        self.w_omega.zero_grad();
    }

    pub(crate) fn step(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.conv_w.step(lr, 0.0, step, gscale);
        self.conv_scale.step(lr, 0.0, step, gscale);
        self.w_omega.step(lr, wd, step, gscale);
    }

    pub(crate) fn collect_grads<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.conv_w.g);
        out.push(&self.conv_scale.g);
        out.push(&self.w_omega.g);
    }
}

pub(crate) struct SpinLayer {
    pub(crate) mode: PosMode,
    pub(crate) dim: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) ffn_d: usize,
    pub(crate) rope_base: f32,
    pub(crate) norm1: Param,
    pub(crate) wqkv: Param,
    pub(crate) q_norm: Param,
    pub(crate) k_norm: Param,
    pub(crate) wo: Param,
    pub(crate) conn: Option<SpinConnection>,
    pub(crate) norm2: Param,
    pub(crate) w_up: Param,
    pub(crate) w_down: Param,
}

pub(crate) struct LayerTape {
    pub(crate) x_in: Buf,
    pub(crate) h1: Buf,
    pub(crate) q_n: Buf,
    pub(crate) k_n: Buf,
    pub(crate) q_raw: Buf,
    pub(crate) k_raw: Buf,
    pub(crate) v_raw: Buf,
    pub(crate) q_rot: Buf,
    pub(crate) k_rot: Buf,
    pub(crate) v_rot: Buf,
    pub(crate) o_attn: Buf,
    pub(crate) o_post: Buf,
    pub(crate) lse: Buf,
    pub(crate) conn_tape: Option<SpinConnTape>,
    pub(crate) x_mid: Buf,
    pub(crate) h2: Buf,
    pub(crate) ffn_ab: Buf,
    pub(crate) ffn_act: Buf,
}

impl SpinLayer {
    pub(crate) fn new(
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

    pub(crate) fn param_count(&self) -> usize {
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

    pub(crate) fn forward(&self, x_in: Buf, batch: usize, seq_len: usize) -> (Buf, LayerTape) {
        let rows = batch * seq_len;
        let h1 = backend::rmsnorm(&x_in, &self.norm1.w, rows, self.dim, 1e-5);
        let qkv = backend::linear(&h1, &self.wqkv.w, rows, self.dim, 3 * self.dim);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, self.dim);
        let q_n = backend::rmsnorm(
            &q_raw,
            &self.q_norm.w,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );
        let k_n = backend::rmsnorm(
            &k_raw,
            &self.k_norm.w,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );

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
            backend::spin_o_pullback_fwd(
                &o_attn,
                &ct.spin_tape,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
            )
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

    pub(crate) fn backward(
        &mut self,
        dout: Buf,
        tape: LayerTape,
        batch: usize,
        seq_len: usize,
    ) -> Buf {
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
            backend::spin_o_pullback_bwd_pre(
                &do_post,
                &ct.spin_tape,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
            )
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

pub(crate) struct SpinTransformer {
    pub(crate) out_classes: usize,
    pub(crate) dim: usize,
    pub(crate) emb: Param,
    pub(crate) layers: Vec<SpinLayer>,
    pub(crate) norm_f: Param,
    pub(crate) head: Param,
    pub(crate) step: usize,
    pub(crate) tau_data_cum: f64,
}
