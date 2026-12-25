#[allow(unused_imports)]
use super::*;

pub(crate) fn clone_buf(b: &Buf) -> Buf {
    let mut out = Buf::uninit(b.len());
    out.copy_range_from(0, b, 0, b.len());
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum OptKind {
    NorMuon,
    /// rc_mode:
    ///   0 = Original Full RC-Muon (0.74+0.16*c_snr + NS5 -0.05 align_gate)
    ///   1 = Ablation 1: Data-Clock Only (beta1=0.95^dtau, beta2, bc, Token-WD, Idle Freeze; mult=1.0)
    ///   2 = Ablation 2: Data-Clock + Classical Sqrt Rate (dtau^0.50, 0 new constants)
    ///   3 = Ablation 3: Data-Clock + Fixed Exponent (dtau^0.74, 1 constant, no SNR, no gate)
    ///   4 = Ablation 4: Data-Clock + SNR (dtau^(0.74+0.16*c_snr)), NO align_gate (exact dtau=1 degeneracy)
    ///   5 = Slim-0: Zero-Constant Analytic RC-Muon (dtau^(0.50+0.50*c_snr), w=1-0.95^tau_prev, no clamps/gates)
    ///   6 = Slim-1: 1-Constant Analytic RC-Muon (dtau^(0.75+0.25*c_snr), w=1-0.95^tau_prev, no clamps/gates)
    RcMuon(i32),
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
            v: Buf::zeros(n.max(4098)),
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.w.len()
    }
    pub(crate) fn zero_grad(&mut self) {
        self.g.zero_fill();
    }
}

pub(crate) fn load_slice(path: &str, max_bytes: usize) -> Vec<u8> {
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

pub(crate) fn sample_utf8_batch(
    corpora: &[&[u8]; 3],
    batch: usize,
    seq_len: usize,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<usize>) {
    let mut x = Vec::with_capacity(batch * seq_len);
    let mut y = Vec::with_capacity(batch * seq_len);
    for _ in 0..batch {
        let pick = (rng.next_u64() % 100) as usize;
        let dom = if pick < 34 {
            0
        } else if pick < 67 {
            1
        } else {
            2
        };
        let data = corpora[dom];
        let start = (rng.next_u64() as usize) % (data.len() - seq_len - 2);
        for i in 0..seq_len {
            x.push(data[start + i] as usize);
            y.push(data[start + i + 1] as usize);
        }
    }
    (x, y)
}

pub(crate) fn mean_std(vals: &[f32]) -> (f32, f32) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / n;
    if vals.len() < 2 {
        return (mean as f32, 0.0);
    }
    let var = vals
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    (mean as f32, var.sqrt() as f32)
}

// =============================================================================
// 1. Standard RoPE Dense Layer & Dense Transformer (Suites 1 & 2)
// =============================================================================

pub(crate) struct DenseLayer {
    pub(crate) dim: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) ffn_d: usize,
    pub(crate) norm1: Param,
    pub(crate) wqkv: Param,
    pub(crate) q_norm: Param,
    pub(crate) k_norm: Param,
    pub(crate) wo: Param,
    pub(crate) norm2: Param,
    pub(crate) w_up: Param,
    pub(crate) w_down: Param,
}

pub(crate) struct DenseTape {
    pub(crate) x_in: Buf,
    pub(crate) h1: Buf,
    pub(crate) qkv_packed: Option<Buf>,
    pub(crate) q_raw: Buf,
    pub(crate) k_raw: Buf,
    pub(crate) v_raw: Buf,
    pub(crate) q_rot: Buf,
    pub(crate) k_rot: Buf,
    pub(crate) o_attn: Buf,
    pub(crate) lse: Buf,
    pub(crate) x_mid: Buf,
    pub(crate) h2: Buf,
    pub(crate) ffn_ab: Buf,
    pub(crate) ffn_act: Buf,
}

impl DenseLayer {
    pub(crate) fn new(
        dim: usize,
        n_heads: usize,
        ffn_d: usize,
        n_layers: usize,
        rng: &mut Rng,
    ) -> Self {
        let head_dim = dim / n_heads;
        let std_in = (1.0 / dim as f32).sqrt();
        let std_out = (1.0 / (2.0 * n_layers as f32 * dim as f32)).sqrt();
        let std_ffn_down = (1.0 / (2.0 * n_layers as f32 * ffn_d as f32)).sqrt();
        let ones_d = Buf::from_slice(&vec![1.0f32; dim]);
        let ones_hd = Buf::from_slice(&vec![1.0f32; head_dim]);
        Self {
            dim,
            n_heads,
            head_dim,
            ffn_d,
            norm1: Param::new(clone_buf(&ones_d)),
            wqkv: Param::new(rng.normal_buf(3 * dim * dim, std_in)),
            q_norm: Param::new(clone_buf(&ones_hd)),
            k_norm: Param::new(ones_hd),
            wo: Param::new(rng.normal_buf(dim * dim, std_out)),
            norm2: Param::new(ones_d),
            w_up: Param::new(rng.normal_buf(2 * ffn_d * dim, std_in)),
            w_down: Param::new(rng.normal_buf(dim * ffn_d, std_ffn_down)),
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        self.norm1.len()
            + self.wqkv.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.wo.len()
            + self.norm2.len()
            + self.w_up.len()
            + self.w_down.len()
    }

    pub(crate) fn zero_grad(&mut self) {
        self.norm1.zero_grad();
        self.wqkv.zero_grad();
        self.q_norm.zero_grad();
        self.k_norm.zero_grad();
        self.wo.zero_grad();
        self.norm2.zero_grad();
        self.w_up.zero_grad();
        self.w_down.zero_grad();
    }

    pub(crate) fn forward(&self, x_in: Buf, batch: usize, seq_len: usize) -> (Buf, DenseTape) {
        let rows = batch * seq_len;
        #[cfg(feature = "cuda")]
        if is_rc_fast() && self.head_dim == 64 && self.dim <= 1024 && (self.dim & 127) == 0 {
            let (h1_bf16, x_mid_opt) =
                fast_rmsnorm_bf16_and_res_d384(&x_in, &self.norm1.w, rows, self.dim, 1e-5, true);
            let mut x_mid = x_mid_opt.unwrap();
            let (qkv_bf16, q_rot, k_rot, v_raw) = fast_qkv_bf16_fwd_d64(
                &h1_bf16,
                &self.wqkv.w,
                &self.q_norm.w,
                &self.k_norm.w,
                batch,
                seq_len,
                self.n_heads,
            );
            let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
                &q_rot,
                &k_rot,
                &v_raw,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
                None,
            );
            fast_wo_res_fwd_bf16(&o_attn, &self.wo.w, &mut x_mid, rows, self.dim);
            let (h2_bf16, x_out_opt) =
                fast_rmsnorm_bf16_and_res_d384(&x_mid, &self.norm2.w, rows, self.dim, 1e-5, true);
            let mut x_out = x_out_opt.unwrap();
            let ab_bf16 = fast_ffn_swiglu_res_fwd_bf16(
                &h2_bf16,
                &self.w_up.w,
                &self.w_down.w,
                &mut x_out,
                rows,
                self.dim,
                self.ffn_d,
                1.0,
            );
            return (
                x_out,
                DenseTape {
                    x_in,
                    h1: h1_bf16,
                    qkv_packed: Some(qkv_bf16),
                    q_raw: Buf::uninit(0),
                    k_raw: Buf::uninit(0),
                    v_raw,
                    q_rot,
                    k_rot,
                    o_attn,
                    lse,
                    x_mid,
                    h2: h2_bf16,
                    ffn_ab: ab_bf16,
                    ffn_act: Buf::uninit(0),
                },
            );
        }

        let h1 = backend::rmsnorm(&x_in, &self.norm1.w, rows, self.dim, 1e-5);
        let qkv = backend::linear(&h1, &self.wqkv.w, rows, self.dim, 3 * self.dim);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, self.dim);
        let mut q_rot = backend::rmsnorm(
            &q_raw,
            &self.q_norm.w,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );
        let mut k_rot = backend::rmsnorm(
            &k_raw,
            &self.k_norm.w,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );
        backend::rope_qk_inplace_batched(
            &mut q_rot,
            &mut k_rot,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            0,
            2000.0,
        );
        let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
            &q_rot,
            &k_rot,
            &v_raw,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            None,
        );
        let proj = backend::linear(&o_attn, &self.wo.w, rows, self.dim, self.dim);
        let x_mid = backend::axpy(&x_in, &proj, 1.0);
        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, self.dim, 1e-5);
        let ffn_ab = backend::linear(&h2, &self.w_up.w, rows, self.dim, 2 * self.ffn_d);
        let ffn_act = backend::swiglu(&ffn_ab, rows, self.ffn_d);
        let ffn_out = backend::linear(&ffn_act, &self.w_down.w, rows, self.ffn_d, self.dim);
        let x_out = backend::axpy(&x_mid, &ffn_out, 1.0);
        (
            x_out,
            DenseTape {
                x_in,
                h1,
                qkv_packed: None,
                q_raw,
                k_raw,
                v_raw,
                q_rot,
                k_rot,
                o_attn,
                lse,
                x_mid,
                h2,
                ffn_ab,
                ffn_act,
            },
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn forward_eval(&self, mut x_in: Buf, batch: usize, seq_len: usize) -> Buf {
        let rows = batch * seq_len;
        let (h1_bf16, _) =
            fast_rmsnorm_bf16_and_res_d384(&x_in, &self.norm1.w, rows, self.dim, 1e-5, false);
        let (qkv_bf16, q_rot, k_rot, v_raw) = fast_qkv_bf16_fwd_d64(
            &h1_bf16,
            &self.wqkv.w,
            &self.q_norm.w,
            &self.k_norm.w,
            batch,
            seq_len,
            self.n_heads,
        );
        drop(h1_bf16);
        drop(qkv_bf16);
        let (o_attn, _lse) = backend::online_sdpa_fwd_lse_batched(
            &q_rot,
            &k_rot,
            &v_raw,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            None,
        );
        drop(q_rot);
        drop(k_rot);
        drop(v_raw);
        fast_wo_res_fwd_bf16(&o_attn, &self.wo.w, &mut x_in, rows, self.dim);
        drop(o_attn);
        let (h2_bf16, _) =
            fast_rmsnorm_bf16_and_res_d384(&x_in, &self.norm2.w, rows, self.dim, 1e-5, false);
        let _ab = fast_ffn_swiglu_res_fwd_bf16(
            &h2_bf16,
            &self.w_up.w,
            &self.w_down.w,
            &mut x_in,
            rows,
            self.dim,
            self.ffn_d,
            1.0,
        );
        x_in
    }

    pub(crate) fn backward(
        &mut self,
        dout: Buf,
        tape: DenseTape,
        batch: usize,
        seq_len: usize,
    ) -> Buf {
        let rows = batch * seq_len;
        #[cfg(feature = "cuda")]
        if let Some(qkv_bf16) = tape.qkv_packed {
            let dh2 = fast_ffn_swiglu_bwd_bf16(
                &dout,
                &tape.h2,
                &tape.ffn_ab,
                &self.w_up.w,
                &self.w_down.w,
                &mut self.w_up.g,
                &mut self.w_down.g,
                rows,
                self.dim,
                self.ffn_d,
            );
            drop(tape.h2);
            drop(tape.ffn_ab);
            let mut dx_mid = backend::rmsnorm_backward(
                &tape.x_mid,
                &self.norm2.w,
                &dh2,
                &mut self.norm2.g,
                rows,
                self.dim,
                1e-5,
            );
            drop(dh2);
            drop(tape.x_mid);
            fast_axpy_inplace(&mut dx_mid, &dout, 1.0);
            drop(dout);

            let do_attn = backend::linear_backward(
                &dx_mid,
                &tape.o_attn,
                &self.wo.w,
                &mut self.wo.g,
                rows,
                self.dim,
                self.dim,
            );
            let (dq_rot, dk_rot, dv_raw) = backend::online_sdpa_backward_batched(
                &tape.q_rot,
                &tape.k_rot,
                &tape.v_raw,
                &tape.o_attn,
                &do_attn,
                &tape.lse,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
                None,
            );
            drop(do_attn);
            drop(tape.o_attn);
            drop(tape.q_rot);
            drop(tape.k_rot);
            drop(tape.v_raw);
            drop(tape.lse);

            let dh1 = fast_qkv_bf16_bwd_d64(
                &tape.h1,
                &qkv_bf16,
                &self.wqkv.w,
                &self.q_norm.w,
                &self.k_norm.w,
                &dq_rot,
                &dk_rot,
                &dv_raw,
                &mut self.wqkv.g,
                &mut self.q_norm.g,
                &mut self.k_norm.g,
                batch,
                seq_len,
                self.n_heads,
            );
            drop(dq_rot);
            drop(dk_rot);
            drop(dv_raw);
            drop(qkv_bf16);
            drop(tape.h1);

            let mut dx1 = backend::rmsnorm_backward(
                &tape.x_in,
                &self.norm1.w,
                &dh1,
                &mut self.norm1.g,
                rows,
                self.dim,
                1e-5,
            );
            drop(dh1);
            drop(tape.x_in);
            fast_axpy_inplace(&mut dx1, &dx_mid, 1.0);
            return dx1;
        }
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

        let do_attn = backend::linear_backward(
            &dx_mid,
            &tape.o_attn,
            &self.wo.w,
            &mut self.wo.g,
            rows,
            self.dim,
            self.dim,
        );
        let (mut dq_rot, mut dk_rot, dv_raw) = backend::online_sdpa_backward_batched(
            &tape.q_rot,
            &tape.k_rot,
            &tape.v_raw,
            &tape.o_attn,
            &do_attn,
            &tape.lse,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            None,
        );
        backend::rope_qk_backward_inplace_batched(
            &mut dq_rot,
            &mut dk_rot,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            0,
            2000.0,
        );
        let dq_raw = backend::rmsnorm_backward(
            &tape.q_raw,
            &self.q_norm.w,
            &dq_rot,
            &mut self.q_norm.g,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );
        let dk_raw = backend::rmsnorm_backward(
            &tape.k_raw,
            &self.k_norm.w,
            &dk_rot,
            &mut self.k_norm.g,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );
        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, self.dim);
        let dh1 = backend::linear_backward(
            &dqkv,
            &tape.h1,
            &self.wqkv.w,
            &mut self.wqkv.g,
            rows,
            self.dim,
            3 * self.dim,
        );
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

pub(crate) struct DenseTransformer {
    pub(crate) dim: usize,
    pub(crate) emb: Param,
    pub(crate) layers: Vec<DenseLayer>,
    pub(crate) norm_f: Param,
    pub(crate) head: Param,
    pub(crate) step: usize,
    pub(crate) tau_data_cum: f64,
}

pub(crate) static RC_STATIC_1D_KAPPA_BITS: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0x3f80_0000); // 1.0f32

pub(crate) fn set_rc_static_1d_kappa(kappa: f32) {
    RC_STATIC_1D_KAPPA_BITS.store(kappa.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub(crate) static RC_1D_EMB_LR_MULT_BITS: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0x4000_0000); // 2.0f32 default

pub(crate) fn set_rc_1d_emb_lr_mult(mult: f32) {
    RC_1D_EMB_LR_MULT_BITS.store(mult.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

#[cfg(feature = "cuda")]
pub(crate) fn apply_companion_adamw_rc(
    adam_descs: &mut [backend::CudaAdamWDesc],
    norm_sq_dev: backend::DeviceNormSqPtr,
    rc_mode: i32,
    dt_eff: f32,
    tau_cum: f64,
    st: usize,
) {
    if matches!(rc_mode, 15 | 16 | 17 | 19) {
        backend::multi_adamw_clipped(
            adam_descs,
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
        return;
    }
    if rc_mode == 23 {
        let k1d =
            f32::from_bits(RC_STATIC_1D_KAPPA_BITS.load(std::sync::atomic::Ordering::Relaxed))
                .clamp(1e-3, 64.0);
        if (k1d - 1.0).abs() > 1e-7 {
            let lr_dt = k1d.sqrt();
            for d in adam_descs.iter_mut() {
                d.lr *= lr_dt;
            }
        }
        backend::multi_adamw_clipped(
            adam_descs,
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
        return;
    }
    if matches!(rc_mode, 24..=27) {
        let k1d =
            f32::from_bits(RC_STATIC_1D_KAPPA_BITS.load(std::sync::atomic::Ordering::Relaxed))
                .clamp(1e-3, 64.0);
        if (k1d - 1.0).abs() < 1e-7 {
            backend::multi_adamw_clipped(
                adam_descs,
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
            return;
        }
        let lr_dt = k1d.sqrt();
        for d in adam_descs.iter_mut() {
            let wd_orig = d.wd;
            d.lr *= lr_dt;
            if wd_orig > 0.0 {
                match rc_mode {
                    24 => {
                        // Full per-token WD (k1d * wd), step beta
                        d.wd = wd_orig * (k1d / lr_dt);
                    }
                    25 | 27 => {
                        // Strict 1x step WD (unscaled per-step shrinkage = base_lr * wd_orig)
                        d.wd = wd_orig / lr_dt;
                    }
                    26 => {
                        // Coupled sqrt(k1d) WD (d.wd unchanged, matching rc=23's WD)
                    }
                    _ => unreachable!(),
                }
            }
        }
        if matches!(rc_mode, 24 | 27) {
            backend::multi_adamw_clipped(
                adam_descs,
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
        } else {
            let b1_a = 0.90f32.powf(k1d);
            let b2_a = 0.95f32.powf(k1d);
            let tau_1d = (k1d as f64) * (st.max(1) as f64);
            let bc1 = (1.0 - 0.90f64.powf(tau_1d)).max(1e-6) as f32;
            let bc2 = (1.0 - 0.95f64.powf(tau_1d)).max(1e-6) as f32;
            backend::multi_adamw_clipped_bc(
                adam_descs,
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
        }
        return;
    }
    if matches!(rc_mode, 20 | 22) {
        let k1d =
            f32::from_bits(RC_STATIC_1D_KAPPA_BITS.load(std::sync::atomic::Ordering::Relaxed))
                .clamp(1e-3, 64.0);
        if (k1d - 1.0).abs() < 1e-7 {
            backend::multi_adamw_clipped(
                adam_descs,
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
            return;
        }
        let lr_dt = k1d.sqrt();
        for d in adam_descs.iter_mut() {
            let wd_orig = d.wd;
            d.lr *= lr_dt;
            if wd_orig > 0.0 {
                d.wd = wd_orig * (k1d / lr_dt);
            }
        }
        let b1_a = 0.90f32.powf(k1d);
        let b2_a = 0.95f32.powf(k1d);
        let tau_1d = (k1d as f64) * (st.max(1) as f64);
        let bc1 = (1.0 - 0.90f64.powf(tau_1d)).max(1e-6) as f32;
        let bc2 = (1.0 - 0.95f64.powf(tau_1d)).max(1e-6) as f32;
        backend::multi_adamw_clipped_bc(
            adam_descs,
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
        return;
    }
    if rc_mode == 21 {
        let exact_step1 = dt_eff == 1.0 && (tau_cum - (st as f64)).abs() < 1e-9;
        if exact_step1 {
            backend::multi_adamw_clipped(
                adam_descs,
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
            return;
        }
        let k1d = ((tau_cum / (st.max(1) as f64)) as f32).clamp(1e-3, 64.0);
        let lr_dt = k1d.sqrt();
        for d in adam_descs.iter_mut() {
            let wd_orig = d.wd;
            d.lr *= lr_dt;
            if wd_orig > 0.0 {
                d.wd = wd_orig * (k1d / lr_dt);
            }
        }
        let b1_a = 0.90f32.powf(k1d);
        let b2_a = 0.95f32.powf(k1d);
        let bc1 = (1.0 - 0.90f64.powf(tau_cum)).max(1e-6) as f32;
        let bc2 = (1.0 - 0.95f64.powf(tau_cum)).max(1e-6) as f32;
        backend::multi_adamw_clipped_bc(
            adam_descs,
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
        return;
    }
    let lr_dt = match rc_mode {
        1 | 7 | 9 | 11 | 12 | 13 | 14 | 18 => 1.0f32,
        2 | 5 | 6 | 8 | 10 => dt_eff.sqrt(),
        _ => dt_eff.powf(0.68),
    };
    let wd_clocked = matches!(rc_mode, 0..=8 | 13 | 14);
    for d in adam_descs.iter_mut() {
        let wd_orig = d.wd;
        d.lr *= lr_dt;
        if wd_orig > 0.0 && wd_clocked {
            d.wd = wd_orig * (dt_eff / lr_dt);
        }
    }
    let b1_clocked = matches!(rc_mode, 0..=8 | 11);
    let b2_clocked = matches!(rc_mode, 0..=8 | 12 | 14);
    let b1_a = if !b1_clocked {
        0.90f32
    } else if rc_mode >= 5 {
        if dt_eff == 1.0 {
            0.90f32
        } else {
            0.90f32.powf(dt_eff)
        }
    } else {
        0.90f32.powf(dt_eff).clamp(0.45, 0.98)
    };
    let b2_a = if !b2_clocked {
        0.95f32
    } else if rc_mode >= 5 {
        if dt_eff == 1.0 {
            0.95f32
        } else {
            0.95f32.powf(dt_eff)
        }
    } else {
        0.95f32.powf(dt_eff).clamp(0.55, 0.995)
    };
    let sti = st.max(1) as i32;
    let exact_step1 = rc_mode >= 5 && dt_eff == 1.0 && (tau_cum - (st as f64)).abs() < 1e-9;
    let bc1 = if !b1_clocked || exact_step1 {
        (1.0 - 0.90f32.powi(sti)).max(1e-6)
    } else {
        (1.0 - 0.90f64.powf(tau_cum)).max(1e-6) as f32
    };
    let bc2 = if !b2_clocked || exact_step1 {
        (1.0 - 0.95f32.powi(sti)).max(1e-6)
    } else {
        (1.0 - 0.95f64.powf(tau_cum)).max(1e-6) as f32
    };
    let token_sum_1d = matches!(rc_mode, 9 | 10 | 14 | 18);
    let (gs, mgn) = if token_sum_1d {
        (dt_eff, dt_eff)
    } else {
        (1.0, 1.0)
    };
    backend::multi_adamw_clipped_bc(
        adam_descs,
        norm_sq_dev,
        b1_a,
        b2_a,
        1e-8,
        bc1,
        bc2,
        gs,
        mgn,
        0.0,
        1.0,
    );
}

impl DenseTransformer {
    pub(crate) fn new(
        dim: usize,
        n_heads: usize,
        n_layers: usize,
        ffn_d: usize,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let emb = Param::new(rng.normal_buf(256 * dim, 0.04));
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(DenseLayer::new(dim, n_heads, ffn_d, n_layers, &mut rng));
        }
        let norm_f = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
        let head = Param::new(rng.normal_buf(256 * dim, (1.0 / dim as f32).sqrt()));
        Self {
            dim,
            emb,
            layers,
            norm_f,
            head,
            step: 0,
            tau_data_cum: 0.0,
        }
    }

    pub(crate) fn clone_weights(&self) -> Self {
        let clone_p = |p: &Param| Param::new(clone_buf(&p.w));
        let layers = self
            .layers
            .iter()
            .map(|l| DenseLayer {
                dim: l.dim,
                n_heads: l.n_heads,
                head_dim: l.head_dim,
                ffn_d: l.ffn_d,
                norm1: clone_p(&l.norm1),
                wqkv: clone_p(&l.wqkv),
                q_norm: clone_p(&l.q_norm),
                k_norm: clone_p(&l.k_norm),
                wo: clone_p(&l.wo),
                norm2: clone_p(&l.norm2),
                w_up: clone_p(&l.w_up),
                w_down: clone_p(&l.w_down),
            })
            .collect();
        Self {
            dim: self.dim,
            emb: clone_p(&self.emb),
            layers,
            norm_f: clone_p(&self.norm_f),
            head: clone_p(&self.head),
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
        #[cfg(feature = "cuda")]
        if is_rc_fast() {
            let mut ptrs = Vec::with_capacity(64);
            let mut lens = Vec::with_capacity(64);
            self.for_each_param_mut(|p| {
                ptrs.push(p.g.as_mut_ptr());
                lens.push(p.g.len() as i32);
            });
            fast_multi_zero_params(&ptrs, &lens);
            return;
        }
        self.emb.zero_grad();
        for l in &mut self.layers {
            l.zero_grad();
        }
        self.norm_f.zero_grad();
        self.head.zero_grad();
    }

    pub(crate) fn for_each_param_mut(&mut self, mut f: impl FnMut(&mut Param)) {
        f(&mut self.emb);
        for l in &mut self.layers {
            f(&mut l.norm1);
            f(&mut l.wqkv);
            f(&mut l.q_norm);
            f(&mut l.k_norm);
            f(&mut l.wo);
            f(&mut l.norm2);
            f(&mut l.w_up);
            f(&mut l.w_down);
        }
        f(&mut self.norm_f);
        f(&mut self.head);
    }

    pub(crate) fn collect_2d_and_all_weights(&self) -> (Vec<f32>, Vec<f32>) {
        let mut w2d = Vec::new();
        let mut wall = Vec::with_capacity(self.param_count());
        wall.extend_from_slice(&self.emb.w.to_vec());
        for l in &self.layers {
            wall.extend_from_slice(&l.norm1.w.to_vec());
            let qkv = l.wqkv.w.to_vec();
            w2d.extend_from_slice(&qkv);
            wall.extend_from_slice(&qkv);
            wall.extend_from_slice(&l.q_norm.w.to_vec());
            wall.extend_from_slice(&l.k_norm.w.to_vec());
            let wo = l.wo.w.to_vec();
            w2d.extend_from_slice(&wo);
            wall.extend_from_slice(&wo);
            wall.extend_from_slice(&l.norm2.w.to_vec());
            let wu = l.w_up.w.to_vec();
            w2d.extend_from_slice(&wu);
            wall.extend_from_slice(&wu);
            let wd = l.w_down.w.to_vec();
            w2d.extend_from_slice(&wd);
            wall.extend_from_slice(&wd);
        }
        wall.extend_from_slice(&self.norm_f.w.to_vec());
        wall.extend_from_slice(&self.head.w.to_vec());
        (w2d, wall)
    }

    pub(crate) fn apply_optimizer(
        &mut self,
        lr: f32,
        wd: f32,
        opt: OptKind,
        dtau: f32,
        read_telem: bool,
    ) -> (f32, f32, f32) {
        self.step += 1;
        let st = self.step;
        let mut telem = (1.0f32, 0.0f32, 0.0f32);

        #[cfg(feature = "cuda")]
        {
            let mut g_ptrs = Vec::with_capacity(64);
            let mut g_lens = Vec::with_capacity(64);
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
                push_g(&l.norm2.g);
                push_g(&l.w_up.g);
                push_g(&l.w_down.g);
            }
            push_g(&self.norm_f.g);
            push_g(&self.head.g);
            let norm_sq_dev = backend::multi_grad_norm2_ptrs(&g_ptrs, &g_lens, &[], &[]);

            let emb_lr_mult =
                f32::from_bits(RC_1D_EMB_LR_MULT_BITS.load(std::sync::atomic::Ordering::Relaxed));
            let mut adam_descs = Vec::with_capacity(32);
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.emb.w,
                &self.emb.g,
                &mut self.emb.m,
                &mut self.emb.v,
                lr * emb_lr_mult,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.norm_f.w,
                &mut self.norm_f.g,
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
                lr * emb_lr_mult,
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
            match opt {
                OptKind::RcMuon(rc_mode) => {
                    let dt_eff = if rc_mode >= 5 {
                        dtau.clamp(1e-3, 64.0)
                    } else {
                        dtau.clamp(0.25, 16.0)
                    };
                    self.tau_data_cum += dt_eff as f64;
                    apply_companion_adamw_rc(
                        &mut adam_descs,
                        norm_sq_dev,
                        rc_mode,
                        dt_eff,
                        self.tau_data_cum,
                        st,
                    );

                    if read_telem {
                        backend::rc_muon_reset_telemetry();
                    }
                    let kern_mode = match rc_mode {
                        18 => 9,
                        17 => 7,
                        19 | 20 | 21 | 23..=27 => 8,
                        22 => 6,
                        _ => rc_mode,
                    };
                    let dtau_vec = vec![if rc_mode == 17 { 1.0 } else { dtau }; nl];
                    backend::rc_muon_step_multi_dtau_clipped_ex(
                        &qkv_p,
                        &qkv_g,
                        &qkv_m,
                        &qkv_v,
                        &dtau_vec,
                        3 * self.dim,
                        self.dim,
                        nm_lr,
                        nm_lr,
                        wd,
                        kern_mode,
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
                        self.dim,
                        self.dim,
                        nm_lr,
                        nm_lr,
                        wd,
                        kern_mode,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                    backend::rc_muon_step_multi_dtau_clipped_ex(
                        &wup_p,
                        &wup_g,
                        &wup_m,
                        &wup_v,
                        &dtau_vec,
                        2 * ffn_d,
                        self.dim,
                        nm_lr,
                        nm_lr,
                        wd,
                        kern_mode,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                    backend::rc_muon_step_multi_dtau_clipped_ex(
                        &wdn_p,
                        &wdn_g,
                        &wdn_m,
                        &wdn_v,
                        &dtau_vec,
                        self.dim,
                        ffn_d,
                        nm_lr,
                        nm_lr,
                        wd,
                        kern_mode,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                    if read_telem {
                        telem = backend::rc_muon_read_telemetry();
                    }
                }
                OptKind::NorMuon => {
                    self.tau_data_cum += 1.0;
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
            }
            if !is_rc_fast() {
                backend::invalidate_multi_w_cache();
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (st, lr, wd, opt, dtau, read_telem);
        }
        telem
    }

    pub(crate) fn train_step_full(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        lr: f32,
        wd: f32,
        opt: OptKind,
        dtau: f32,
        read_telem: bool,
    ) -> (f32, (f32, f32, f32)) {
        let rows = batch * seq_len;
        #[cfg(feature = "cuda")]
        if is_rc_fast() {
            self.zero_grad();
            let (d_tok, d_tgt) = fast_stage_usize_pair(tokens, targets);
            let mut x = fast_embed_fwd_dev(&self.emb.w, d_tok, rows, self.dim);
            let mut tapes = Vec::with_capacity(self.layers.len());
            for l in &self.layers {
                let (xn, tp) = l.forward(x, batch, seq_len);
                x = xn;
                tapes.push(tp);
            }
            let xf = fast_rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);
            let mut logits = backend::linear(&xf, &self.head.w, rows, self.dim, 256);
            fast_ce_v256_train_async(&mut logits, d_tgt, rows);
            let dxf = backend::linear_backward(
                &logits,
                &xf,
                &self.head.w,
                &mut self.head.g,
                rows,
                self.dim,
                256,
            );
            drop(logits);
            drop(xf);
            let mut dx = backend::rmsnorm_backward(
                &x,
                &self.norm_f.w,
                &dxf,
                &mut self.norm_f.g,
                rows,
                self.dim,
                1e-5,
            );
            drop(dxf);
            drop(x);
            for (l, tp) in self.layers.iter_mut().zip(tapes.into_iter()).rev() {
                dx = l.backward(dx, tp, batch, seq_len);
            }
            fast_embed_bwd_vocab256_dev(&dx, d_tok, &mut self.emb.g, rows, self.dim);
            drop(dx);
            let telem = self.apply_optimizer(lr, wd, opt, dtau, read_telem);
            return (0.0, telem);
        }

        self.zero_grad();
        let mut x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        let mut tapes = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let (xn, tp) = l.forward(x, batch, seq_len);
            x = xn;
            tapes.push(tp);
        }
        let xf = backend::rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);
        let logits = backend::linear(&xf, &self.head.w, rows, self.dim, 256);
        let (loss, dlogits) = backend::cross_entropy(&logits, targets, rows, 256);
        let dxf = backend::linear_backward(
            &dlogits,
            &xf,
            &self.head.w,
            &mut self.head.g,
            rows,
            self.dim,
            256,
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
        let telem = self.apply_optimizer(lr, wd, opt, dtau, read_telem);
        (loss, telem)
    }

    pub(crate) fn forward_backward_masked(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        active_rows: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> f32 {
        let rows = batch * seq_len;
        let m_act = active_rows.len();
        assert!(m_act > 0);

        #[cfg(feature = "cuda")]
        if is_rc_fast() {
            self.zero_grad();
            let (d_tok, d_act, d_tgt_act) = fast_stage_usize_masked(tokens, targets, active_rows);
            let mut x = fast_embed_fwd_dev(&self.emb.w, d_tok, rows, self.dim);
            let mut tapes = Vec::with_capacity(self.layers.len());
            for l in &self.layers {
                let (xn, tp) = l.forward(x, batch, seq_len);
                x = xn;
                tapes.push(tp);
            }
            let xf = fast_rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);
            let dxf = fast_masked_head_ce_fwd_bwd_bucketed(
                &xf,
                &self.head.w,
                &mut self.head.g,
                d_act,
                d_tgt_act,
                rows,
                m_act,
                self.dim,
            );
            drop(xf);
            let mut dx = backend::rmsnorm_backward(
                &x,
                &self.norm_f.w,
                &dxf,
                &mut self.norm_f.g,
                rows,
                self.dim,
                1e-5,
            );
            drop(dxf);
            drop(x);
            for (l, tp) in self.layers.iter_mut().zip(tapes.into_iter()).rev() {
                dx = l.backward(dx, tp, batch, seq_len);
            }
            fast_embed_bwd_vocab256_dev(&dx, d_tok, &mut self.emb.g, rows, self.dim);
            return 0.0;
        }

        self.zero_grad();

        let mut x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        let mut tapes = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let (xn, tp) = l.forward(x, batch, seq_len);
            x = xn;
            tapes.push(tp);
        }
        let xf = backend::rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);

        let mut tgt_act = Vec::with_capacity(m_act);
        for &r in active_rows {
            tgt_act.push(targets[r]);
        }
        let xf_act = backend::embed_lookup(&xf, active_rows, self.dim);
        let logits_act = backend::linear(&xf_act, &self.head.w, m_act, self.dim, 256);
        let (loss, dlogits_act) = backend::cross_entropy(&logits_act, &tgt_act, m_act, 256);
        let dxf_act = backend::linear_backward(
            &dlogits_act,
            &xf_act,
            &self.head.w,
            &mut self.head.g,
            m_act,
            self.dim,
            256,
        );

        let mut dxf = Buf::zeros(rows * self.dim);
        backend::embed_backward(&dxf_act, active_rows, &mut dxf, self.dim);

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
        loss
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn train_step_masked(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        active_rows: &[usize],
        batch: usize,
        seq_len: usize,
        lr: f32,
        wd: f32,
        opt: OptKind,
        dtau: f32,
        read_telem: bool,
    ) -> (f32, (f32, f32, f32)) {
        let loss = self.forward_backward_masked(tokens, targets, active_rows, batch, seq_len);
        let telem = self.apply_optimizer(lr, wd, opt, dtau, read_telem);
        (loss, telem)
    }

    pub(crate) fn eval_bpb(&self, corpus: &[u8], seq_len: usize, n_windows: usize) -> f32 {
        #[cfg(feature = "cuda")]
        if is_rc_fast()
            && self
                .layers
                .first()
                .map(|l| l.head_dim == 64 && l.dim <= 1024 && (l.dim & 127) == 0)
                .unwrap_or(false)
        {
            let legacy_batch = 32usize.min(n_windows);
            let legacy_rounds = (n_windows / legacy_batch).max(1);
            let total_wins = legacy_rounds * legacy_batch;
            let stride = (corpus.len() - seq_len - 2) / total_wins.max(1);
            let batch = 128usize.min(total_wins);
            let total_toks = total_wins * seq_len;
            let inv_tot = 1.0f32 / (total_toks.max(1) as f32);
            fast_loss_reset_dev();
            let mut x_u8 = Vec::with_capacity(batch * seq_len);
            let mut y_u8 = Vec::with_capacity(batch * seq_len);
            let mut w0 = 0usize;
            while w0 < total_wins {
                let cur_b = batch.min(total_wins - w0);
                x_u8.clear();
                y_u8.clear();
                for b in 0..cur_b {
                    let start = (w0 + b) * stride;
                    x_u8.extend_from_slice(&corpus[start..start + seq_len]);
                    y_u8.extend_from_slice(&corpus[start + 1..start + 1 + seq_len]);
                }
                let rows = cur_b * seq_len;
                let (d_tok, d_tgt) = fast_stage_u8_pair(&x_u8, &y_u8);
                let mut h = fast_embed_fwd_dev(&self.emb.w, d_tok, rows, self.dim);
                for l in &self.layers {
                    h = l.forward_eval(h, cur_b, seq_len);
                }
                let xf = fast_rmsnorm(&h, &self.norm_f.w, rows, self.dim, 1e-5);
                drop(h);
                let mut logits = backend::linear(&xf, &self.head.w, rows, self.dim, 256);
                drop(xf);
                fast_ce_v256_eval_add(&mut logits, d_tgt, rows, inv_tot);
                w0 += cur_b;
            }
            let mean_nats = fast_loss_read_dev() as f64;
            return (mean_nats / std::f64::consts::LN_2) as f32;
        }

        let batch = 32usize.min(n_windows);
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
            let rows = batch * seq_len;
            let mut h = backend::embed_lookup(&self.emb.w, &x, self.dim);
            for l in &self.layers {
                let (hn, _) = l.forward(h, batch, seq_len);
                h = hn;
            }
            let xf = backend::rmsnorm(&h, &self.norm_f.w, rows, self.dim, 1e-5);
            let logits = backend::linear(&xf, &self.head.w, rows, self.dim, 256);
            let (loss, _) = backend::cross_entropy(&logits, &y, rows, 256);
            total_nats += (loss as f64) * (rows as f64);
            total_toks += rows;
        }
        ((total_nats / total_toks as f64) / std::f64::consts::LN_2) as f32
    }

    pub(crate) fn eval_response_bpb(
        &self,
        corpus: &[u8],
        seq_len: usize,
        prompt_len: usize,
        n_windows: usize,
    ) -> f32 {
        #[cfg(feature = "cuda")]
        if is_rc_fast()
            && self
                .layers
                .first()
                .map(|l| l.head_dim == 64 && l.dim <= 1024 && (l.dim & 127) == 0)
                .unwrap_or(false)
        {
            let legacy_batch = 32usize.min(n_windows);
            let legacy_rounds = (n_windows / legacy_batch).max(1);
            let total_wins = legacy_rounds * legacy_batch;
            let stride = (corpus.len() - seq_len - 2) / total_wins.max(1);
            let resp_per_win = seq_len.saturating_sub(prompt_len);
            let total_act = total_wins * resp_per_win;
            if total_act == 0 {
                return f32::NAN;
            }
            let inv_tot_act = 1.0f32 / (total_act as f32);
            fast_loss_reset_dev();
            let batch = 128usize.min(total_wins);
            let mut x = Vec::with_capacity(batch * seq_len);
            let mut y = Vec::with_capacity(batch * seq_len);
            let mut act_rows = Vec::with_capacity(batch * resp_per_win);
            let mut w0 = 0usize;
            while w0 < total_wins {
                let cur_b = batch.min(total_wins - w0);
                x.clear();
                y.clear();
                act_rows.clear();
                for b in 0..cur_b {
                    let start = (w0 + b) * stride;
                    for i in 0..seq_len {
                        x.push(corpus[start + i] as usize);
                        y.push(corpus[start + i + 1] as usize);
                        if i >= prompt_len {
                            act_rows.push(b * seq_len + i);
                        }
                    }
                }
                let rows = cur_b * seq_len;
                let m_act = act_rows.len();
                let (d_tok, d_act, d_tgt_act) = fast_stage_usize_masked(&x, &y, &act_rows);
                let mut h = fast_embed_fwd_dev(&self.emb.w, d_tok, rows, self.dim);
                for l in &self.layers {
                    h = l.forward_eval(h, cur_b, seq_len);
                }
                let xf = fast_rmsnorm(&h, &self.norm_f.w, rows, self.dim, 1e-5);
                drop(h);
                let xf_act = fast_embed_fwd_dev(&xf, d_act, m_act, self.dim);
                drop(xf);
                let mut logits = backend::linear(&xf_act, &self.head.w, m_act, self.dim, 256);
                drop(xf_act);
                fast_ce_v256_eval_add(&mut logits, d_tgt_act, m_act, inv_tot_act);
                w0 += cur_b;
            }
            let mean_nats = fast_loss_read_dev() as f64;
            return (mean_nats / std::f64::consts::LN_2) as f32;
        }

        let batch = 32usize.min(n_windows);
        let rounds = (n_windows / batch).max(1);
        let stride = (corpus.len() - seq_len - 2) / (rounds * batch).max(1);
        let mut total_nats = 0.0f64;
        let mut total_act = 0usize;
        for r in 0..rounds {
            let mut x = Vec::with_capacity(batch * seq_len);
            let mut y = Vec::with_capacity(batch * seq_len);
            let mut act_rows = Vec::new();
            for b in 0..batch {
                let start = (r * batch + b) * stride;
                for i in 0..seq_len {
                    x.push(corpus[start + i] as usize);
                    y.push(corpus[start + i + 1] as usize);
                    if i >= prompt_len {
                        act_rows.push(b * seq_len + i);
                    }
                }
            }
            let rows = batch * seq_len;
            let mut h = backend::embed_lookup(&self.emb.w, &x, self.dim);
            for l in &self.layers {
                let (hn, _) = l.forward(h, batch, seq_len);
                h = hn;
            }
            let xf = backend::rmsnorm(&h, &self.norm_f.w, rows, self.dim, 1e-5);
            let m_act = act_rows.len();
            let mut tgt_act = Vec::with_capacity(m_act);
            for &ri in &act_rows {
                tgt_act.push(y[ri]);
            }
            let xf_act = backend::embed_lookup(&xf, &act_rows, self.dim);
            let logits = backend::linear(&xf_act, &self.head.w, m_act, self.dim, 256);
            let (loss, _) = backend::cross_entropy(&logits, &tgt_act, m_act, 256);
            total_nats += (loss as f64) * (m_act as f64);
            total_act += m_act;
        }
        ((total_nats / total_act as f64) / std::f64::consts::LN_2) as f32
    }

    pub(crate) fn eval_sft_windows_bpb(
        &self,
        val_wins: &[(Vec<usize>, Vec<usize>, Vec<usize>)],
        seq_len: usize,
    ) -> f32 {
        if val_wins.is_empty() {
            return f32::NAN;
        }
        #[cfg(feature = "cuda")]
        if is_rc_fast()
            && self
                .layers
                .first()
                .map(|l| l.head_dim == 64 && l.dim <= 1024 && (l.dim & 127) == 0)
                .unwrap_or(false)
        {
            let legacy_batch = 32usize.min(val_wins.len());
            let total_wins = (val_wins.len() / legacy_batch) * legacy_batch;
            let total_act: usize = val_wins[..total_wins]
                .iter()
                .map(|(_, _, wact)| wact.len())
                .sum();
            if total_act == 0 {
                return f32::NAN;
            }
            let inv_tot_act = 1.0f32 / (total_act as f32);
            fast_loss_reset_dev();
            let batch = 128usize.min(total_wins);
            let mut w0 = 0usize;
            while w0 < total_wins {
                let cur_b = batch.min(total_wins - w0);
                let mut x = Vec::with_capacity(cur_b * seq_len);
                let mut y = Vec::with_capacity(cur_b * seq_len);
                let mut act_rows = Vec::new();
                for b in 0..cur_b {
                    let (wx, wy, wact) = &val_wins[w0 + b];
                    x.extend_from_slice(wx);
                    y.extend_from_slice(wy);
                    for &pos in wact {
                        act_rows.push(b * seq_len + pos);
                    }
                }
                w0 += cur_b;
                if act_rows.is_empty() {
                    continue;
                }
                let rows = cur_b * seq_len;
                let m_act = act_rows.len();
                let (d_tok, d_act, d_tgt_act) = fast_stage_usize_masked(&x, &y, &act_rows);
                let mut h = fast_embed_fwd_dev(&self.emb.w, d_tok, rows, self.dim);
                for l in &self.layers {
                    h = l.forward_eval(h, cur_b, seq_len);
                }
                let xf = fast_rmsnorm(&h, &self.norm_f.w, rows, self.dim, 1e-5);
                drop(h);
                let xf_act = fast_embed_fwd_dev(&xf, d_act, m_act, self.dim);
                drop(xf);
                let mut logits = backend::linear(&xf_act, &self.head.w, m_act, self.dim, 256);
                drop(xf_act);
                fast_ce_v256_eval_add(&mut logits, d_tgt_act, m_act, inv_tot_act);
            }
            let mean_nats = fast_loss_read_dev() as f64;
            return (mean_nats / std::f64::consts::LN_2) as f32;
        }

        let batch = 32usize.min(val_wins.len());
        let rounds = val_wins.len() / batch;
        let mut total_nats = 0.0f64;
        let mut total_act = 0usize;
        for r in 0..rounds {
            let mut x = Vec::with_capacity(batch * seq_len);
            let mut y = Vec::with_capacity(batch * seq_len);
            let mut act_rows = Vec::new();
            for b in 0..batch {
                let (wx, wy, wact) = &val_wins[r * batch + b];
                x.extend_from_slice(wx);
                y.extend_from_slice(wy);
                for &pos in wact {
                    act_rows.push(b * seq_len + pos);
                }
            }
            if act_rows.is_empty() {
                continue;
            }
            let rows = batch * seq_len;
            let mut h = backend::embed_lookup(&self.emb.w, &x, self.dim);
            for l in &self.layers {
                let (hn, _) = l.forward(h, batch, seq_len);
                h = hn;
            }
            let xf = backend::rmsnorm(&h, &self.norm_f.w, rows, self.dim, 1e-5);
            let m_act = act_rows.len();
            let mut tgt_act = Vec::with_capacity(m_act);
            for &ri in &act_rows {
                tgt_act.push(y[ri]);
            }
            let xf_act = backend::embed_lookup(&xf, &act_rows, self.dim);
            let logits = backend::linear(&xf_act, &self.head.w, m_act, self.dim, 256);
            let (loss, _) = backend::cross_entropy(&logits, &tgt_act, m_act, 256);
            total_nats += (loss as f64) * (m_act as f64);
            total_act += m_act;
        }
        ((total_nats / total_act.max(1) as f64) / std::f64::consts::LN_2) as f32
    }
}
