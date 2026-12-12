//! Galois-Omega Core Building Blocks:
//!   - `OmegaParam`: GPU/CPU `Buf`-backed parameter with AdamW optimizer state & FNV-1a weight hash.
//!   - `SwiGLUFfn`: Pre-RMSNorm SwiGLU FFN on `crate::backend` CUDA GEMMs.
//!   - `HybridLaborAttn` (Idea 3 + Idea 4): `ShortConv-2 + Q-Split`, strictly causal `mu_h`
//!     key DC-sink centering, Pyramidal Funnel / Causal Attention, and Post-Hoc `GateSight`
//!     Cross-Memory KV Eviction + `FwRT` Content-Gated Slot Revision + `Centered Ruiz 4-bit` KV Codec.
//!   - `OmegaFastWeightCore` (Idea 1 + Idea 2 + Idea 3): Norm-Decoupled Semidirect Fourier Phase
//!     Householder Recurrence (`SFDA` + `Howe`), `Dual-Delta` Value-Side Reorganization (`Qian et al.`),
//!     `Stiefel-Projected` Asymmetric Tensor Tucker Memory (`Barmase`) with exact 1-step subspace
//!     unlearning, and `Bilateral Ruiz INT8` fast-weight state equilibration.

use std::f64::consts::PI;

use crate::backend::{self, Buf};
use crate::idea2_stiefel_tucker::{
    stiefel_newton_schulz_bwd, stiefel_newton_schulz_fwd, stiefel_orthogonality_error,
    StiefelNsTape,
};
use crate::idea3_hybrid_labor::{
    causal_mu_h_center_bwd, causal_mu_h_center_fwd, quantize_causal_centered_ruiz_kv_block,
    quantize_naive_row_int8, BilateralRuizPacket,
};
use crate::idea4_gatesight_mes::solve_gate_proportional_budgets;
use crate::model::Rng;

const EPS_RMS: f32 = 1e-5;
const EPS_L2_F64: f64 = 1e-6;

pub fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

// =============================================================================
// 1. GPU-Backed Parameter & FNV-1a Checksum Helper
// =============================================================================

pub struct OmegaParam {
    pub w: Buf,
    pub g: Buf,
    pub m: Buf,
    pub v: Buf,
}

impl OmegaParam {
    pub fn from_slice(init: &[f32]) -> Self {
        let n = init.len();
        Self {
            w: Buf::from_slice(init),
            g: Buf::zeros(n),
            m: Buf::zeros(n),
            v: Buf::zeros(n),
        }
    }

    pub fn normal(rng: &mut Rng, n: usize, std: f32) -> Self {
        Self {
            w: rng.normal_buf(n, std),
            g: Buf::zeros(n),
            m: Buf::zeros(n),
            v: Buf::zeros(n),
        }
    }

    pub fn ones(n: usize) -> Self {
        Self::from_slice(&vec![1.0f32; n])
    }

    pub fn zeros(n: usize) -> Self {
        Self {
            w: Buf::zeros(n),
            g: Buf::zeros(n),
            m: Buf::zeros(n),
            v: Buf::zeros(n),
        }
    }

    pub fn len(&self) -> usize {
        self.w.len()
    }

    pub fn zero_grad(&mut self) {
        self.g.zero_fill();
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        backend::adamw_step(
            &mut self.w,
            &self.g,
            &mut self.m,
            &mut self.v,
            lr,
            0.9,
            0.98,
            1e-8,
            wd,
            step,
            gscale,
        );
    }

    pub fn fnv1a_update(&self, mut hash: u64) -> u64 {
        for v in self.w.to_vec() {
            for b in v.to_bits().to_le_bytes() {
                hash ^= b as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }
}

// =============================================================================
// 2. Idea 3 Signal Pre-Conditioners: ShortConv-2 + Q-Split & Causal mu_h Center
// =============================================================================

/// Applies a 2-tap causal depthwise filter `[w0, w1]` exclusively to the first `dim / 2`
/// Query channels (`Q-Split`), keeping the remaining `dim / 2` channels at pure `lag-0`.
pub fn sc2_qsplit_fwd(q_raw: &Buf, w_sc2: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let half = dim / 2;
    let qr = q_raw.to_vec();
    let wv = w_sc2.to_vec();
    assert_eq!(wv.len(), 2 * half);
    let mut out = qr.clone();
    for b in 0..batch {
        for t in 0..seq_len {
            let row = (b * seq_len + t) * dim;
            for c in 0..half {
                let cur = qr[row + c];
                let prev = if t > 0 {
                    qr[(b * seq_len + t - 1) * dim + c]
                } else {
                    0.0
                };
                out[row + c] = wv[c] * cur + wv[half + c] * prev;
            }
        }
    }
    Buf::from_slice(&out)
}

pub fn sc2_qsplit_bwd(
    dq_out: &Buf,
    q_raw: &Buf,
    w_sc2: &Buf,
    dw_sc2: &mut Buf,
    batch: usize,
    seq_len: usize,
    dim: usize,
) -> Buf {
    let half = dim / 2;
    let dqo = dq_out.to_vec();
    let qr = q_raw.to_vec();
    let wv = w_sc2.to_vec();
    let mut dqr = vec![0.0f32; dqo.len()];
    let mut dw = vec![0.0f32; 2 * half];

    for b in 0..batch {
        for t in 0..seq_len {
            let row = (b * seq_len + t) * dim;
            for c in 0..half {
                let g = dqo[row + c];
                dw[c] += g * qr[row + c];
                dqr[row + c] += g * wv[c];
                if t > 0 {
                    let prow = (b * seq_len + t - 1) * dim;
                    dw[half + c] += g * qr[prow + c];
                    dqr[prow + c] += g * wv[half + c];
                }
            }
            for c in half..dim {
                dqr[row + c] += dqo[row + c];
            }
        }
    }
    let dw_buf = Buf::from_slice(&dw);
    *dw_sc2 = backend::axpy(dw_sc2, &dw_buf, 1.0);
    Buf::from_slice(&dqr)
}

pub fn causal_mu_h_batched_fwd(k_raw: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let kv = k_raw.to_vec();
    let mut out = Vec::with_capacity(kv.len());
    let chunk = seq_len * dim;
    for b in 0..batch {
        let cen = causal_mu_h_center_fwd(&kv[b * chunk..(b + 1) * chunk], seq_len, dim, None);
        out.extend_from_slice(&cen);
    }
    Buf::from_slice(&out)
}

pub fn causal_mu_h_batched_bwd(dk_cen: &Buf, batch: usize, seq_len: usize, dim: usize) -> Buf {
    let dkv = dk_cen.to_vec();
    let mut out = Vec::with_capacity(dkv.len());
    let chunk = seq_len * dim;
    for b in 0..batch {
        let dkx = causal_mu_h_center_bwd(&dkv[b * chunk..(b + 1) * chunk], seq_len, dim, None);
        out.extend_from_slice(&dkx);
    }
    Buf::from_slice(&out)
}

// =============================================================================
// 3. Pre-RMSNorm SwiGLU FFN Block
// =============================================================================

pub struct SwiGLUFfn {
    pub dim: usize,
    pub hidden: usize,
    pub norm: OmegaParam,
    pub w12: OmegaParam,
    pub w3: OmegaParam,
}

pub struct SwiGLUFfnTape {
    pub x_in: Buf,
    pub xn: Buf,
    pub ab: Buf,
    pub h_act: Buf,
}

impl SwiGLUFfn {
    pub fn new(dim: usize, hidden: usize, rng: &mut Rng) -> Self {
        let std_in = 1.0 / (dim as f32).sqrt();
        let std_out = 0.5 / (hidden as f32).sqrt();
        Self {
            dim,
            hidden,
            norm: OmegaParam::ones(dim),
            w12: OmegaParam::normal(rng, 2 * hidden * dim, std_in),
            w3: OmegaParam::normal(rng, dim * hidden, std_out),
        }
    }

    pub fn num_params(&self) -> usize {
        self.norm.len() + self.w12.len() + self.w3.len()
    }

    pub fn zero_grad(&mut self) {
        self.norm.zero_grad();
        self.w12.zero_grad();
        self.w3.zero_grad();
    }

    pub fn collect_grad_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.norm.g);
        out.push(&self.w12.g);
        out.push(&self.w3.g);
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.norm.step_opt(lr, 0.0, step, gscale);
        self.w12.step_opt(lr, wd, step, gscale);
        self.w3.step_opt(lr, wd, step, gscale);
    }

    pub fn fnv1a_update(&self, mut h: u64) -> u64 {
        h = self.norm.fnv1a_update(h);
        h = self.w12.fnv1a_update(h);
        self.w3.fnv1a_update(h)
    }

    pub fn forward(&self, x: &Buf, rows: usize) -> (Buf, SwiGLUFfnTape) {
        let xn = backend::rmsnorm(x, &self.norm.w, rows, self.dim, EPS_RMS);
        let ab = backend::linear(&xn, &self.w12.w, rows, self.dim, 2 * self.hidden);
        let h_act = backend::swiglu(&ab, rows, self.hidden);
        let y = backend::linear(&h_act, &self.w3.w, rows, self.hidden, self.dim);
        let out = backend::axpy(x, &y, 1.0);
        (
            out,
            SwiGLUFfnTape {
                x_in: clone_buf(x),
                xn,
                ab,
                h_act,
            },
        )
    }

    pub fn backward(&mut self, dout: &Buf, tape: &SwiGLUFfnTape, rows: usize) -> Buf {
        let dh = backend::linear_backward(
            dout,
            &tape.h_act,
            &self.w3.w,
            &mut self.w3.g,
            rows,
            self.hidden,
            self.dim,
        );
        let dab = backend::swiglu_backward(&tape.ab, &dh, rows, self.hidden);
        let dxn = backend::linear_backward(
            &dab,
            &tape.xn,
            &self.w12.w,
            &mut self.w12.g,
            rows,
            self.dim,
            2 * self.hidden,
        );
        let dx_branch = backend::rmsnorm_backward(
            &tape.x_in,
            &self.norm.w,
            &dxn,
            &mut self.norm.g,
            rows,
            self.dim,
            EPS_RMS,
        );
        backend::axpy(dout, &dx_branch, 1.0)
    }
}

// =============================================================================
// 4. Cross-Memory Telemetry & Post-Hoc Elastic Codecs (Ideas 3 & 4)
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StateCodec {
    Fp32,
    NaiveRowInt8,
    BilateralRuizInt8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PostHocKvPolicy {
    FullFp32,
    NaiveFifoRowInt8 { keep_ratio: f32 },
    GateSightFwRtRuiz4b { keep_ratio: f32, rev_cos_thresh: f32 },
}

#[derive(Clone, Debug, Default)]
pub struct ElasticMemoryTelemetry {
    pub state_fp32_bytes: usize,
    pub state_compressed_bytes: usize,
    pub kv_fp32_bytes: usize,
    pub kv_compressed_bytes: usize,
    pub state_weak_tail_rel_err: f32,
    pub row_int8_weak_tail_rel_err: f32,
    pub retained_kv_slots: usize,
    pub total_kv_slots: usize,
    pub fwrt_revisions: usize,
}

#[derive(Clone, Debug)]
pub struct RecurrentCrossSignals {
    pub batch: usize,
    pub seq_len: usize,
    pub n_heads: usize,
    pub write_beta: Vec<f32>,  // [B * L * H]
    pub decay_alpha: Vec<f32>, // [B * L * H]
    pub delta_err: Vec<f32>,   // [B * L * H]
    pub gate_sig: Vec<f32>,    // [B * L * H]
}

// =============================================================================
// 5. HybridLaborAttn (Idea 3 Pre-Conditioners + Idea 4 Post-Hoc GateSight/FwRT)
// =============================================================================

pub struct HybridLaborAttn {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub window_opt: Option<usize>,
    pub use_labor_div: bool,
    pub use_rope: bool,
    pub norm1: OmegaParam,
    pub w_qkv: OmegaParam,
    pub sc2_q_w: Option<OmegaParam>,
    pub w_gate: OmegaParam,
    pub w_out: OmegaParam,
    pub ffn: SwiGLUFfn,
}

pub struct HybridLaborAttnTape {
    pub x_in: Buf,
    pub xn: Buf,
    pub q0: Buf,
    pub q_eff: Buf,
    pub k_eff: Buf,
    pub v: Buf,
    pub sdpa_o: Buf,
    pub sdpa_lse: Buf,
    pub gate_logits: Buf,
    pub gated_o: Buf,
    pub ffn_tape: SwiGLUFfnTape,
}

impl HybridLaborAttn {
    pub fn new(
        dim: usize,
        n_heads: usize,
        ffn_hidden: usize,
        window_opt: Option<usize>,
        use_labor_div: bool,
        use_rope: bool,
        rng: &mut Rng,
    ) -> Self {
        assert_eq!(dim % n_heads, 0);
        assert_eq!(dim % 2, 0);
        let head_dim = dim / n_heads;
        assert_eq!(
            head_dim % 32,
            0,
            "CUDA online_sdpa warp shuffles require head_dim % 32 == 0"
        );
        let std_in = 1.0 / (dim as f32).sqrt();
        let std_out = 0.5 / (dim as f32).sqrt();
        let sc2_q_w = if use_labor_div {
            let half = dim / 2;
            let mut init = vec![0.0f32; 2 * half];
            for c in 0..half {
                init[c] = 0.95;
                init[half + c] = 0.15;
            }
            Some(OmegaParam::from_slice(&init))
        } else {
            None
        };
        Self {
            dim,
            n_heads,
            head_dim,
            window_opt,
            use_labor_div,
            use_rope,
            norm1: OmegaParam::ones(dim),
            w_qkv: OmegaParam::normal(rng, 3 * dim * dim, std_in),
            sc2_q_w,
            w_gate: OmegaParam::normal(rng, n_heads * dim, std_in * 0.5),
            w_out: OmegaParam::normal(rng, dim * dim, std_out),
            ffn: SwiGLUFfn::new(dim, ffn_hidden, rng),
        }
    }

    pub fn num_params(&self) -> usize {
        self.norm1.len()
            + self.w_qkv.len()
            + self.sc2_q_w.as_ref().map(|p| p.len()).unwrap_or(0)
            + self.w_gate.len()
            + self.w_out.len()
            + self.ffn.num_params()
    }

    pub fn zero_grad(&mut self) {
        self.norm1.zero_grad();
        self.w_qkv.zero_grad();
        if let Some(p) = &mut self.sc2_q_w {
            p.zero_grad();
        }
        self.w_gate.zero_grad();
        self.w_out.zero_grad();
        self.ffn.zero_grad();
    }

    pub fn collect_grad_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.norm1.g);
        out.push(&self.w_qkv.g);
        if let Some(p) = &self.sc2_q_w {
            out.push(&p.g);
        }
        out.push(&self.w_gate.g);
        out.push(&self.w_out.g);
        self.ffn.collect_grad_refs(out);
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.norm1.step_opt(lr, 0.0, step, gscale);
        self.w_qkv.step_opt(lr, wd, step, gscale);
        if let Some(p) = &mut self.sc2_q_w {
            p.step_opt(lr * 1.2, 0.0, step, gscale);
        }
        self.w_gate.step_opt(lr, wd, step, gscale);
        self.w_out.step_opt(lr, wd, step, gscale);
        self.ffn.step_opt(lr, wd, step, gscale);
    }

    pub fn fnv1a_update(&self, mut h: u64) -> u64 {
        h = self.norm1.fnv1a_update(h);
        h = self.w_qkv.fnv1a_update(h);
        if let Some(p) = &self.sc2_q_w {
            h = p.fnv1a_update(h);
        }
        h = self.w_gate.fnv1a_update(h);
        h = self.w_out.fnv1a_update(h);
        self.ffn.fnv1a_update(h)
    }

    pub fn forward(
        &self,
        x: &Buf,
        batch: usize,
        seq_len: usize,
        kv_policy: PostHocKvPolicy,
        rec_sig: Option<&RecurrentCrossSignals>,
        telem: Option<&mut ElasticMemoryTelemetry>,
    ) -> (Buf, HybridLaborAttnTape) {
        let rows = batch * seq_len;
        let xn = backend::rmsnorm(x, &self.norm1.w, rows, self.dim, EPS_RMS);
        let qkv = backend::linear(&xn, &self.w_qkv.w, rows, self.dim, 3 * self.dim);
        let (q0, k0, v) = backend::qkv_split(&qkv, rows, self.dim);

        let (mut q_eff, mut k_eff) = if self.use_labor_div {
            let q_s = sc2_qsplit_fwd(
                &q0,
                &self.sc2_q_w.as_ref().unwrap().w,
                batch,
                seq_len,
                self.dim,
            );
            let k_c = causal_mu_h_batched_fwd(&k0, batch, seq_len, self.dim);
            (q_s, k_c)
        } else {
            (clone_buf(&q0), clone_buf(&k0))
        };
        let k_content = clone_buf(&k_eff);

        if self.use_rope {
            backend::rope_qk_inplace_batched(
                &mut q_eff,
                &mut k_eff,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
                0,
                10000.0,
            );
        }

        let gate_logits = backend::linear(&xn, &self.w_gate.w, rows, self.dim, self.n_heads);

        let (sdpa_o, sdpa_lse) = match kv_policy {
            PostHocKvPolicy::FullFp32 => {
                if let Some(tm) = telem {
                    let slots = batch * seq_len * self.n_heads;
                    let bytes = slots * self.head_dim * 2 * 4;
                    tm.kv_fp32_bytes += bytes;
                    tm.kv_compressed_bytes += bytes;
                    tm.retained_kv_slots += slots;
                    tm.total_kv_slots += slots;
                }
                backend::online_sdpa_fwd_lse_batched(
                    &q_eff,
                    &k_eff,
                    &v,
                    batch,
                    seq_len,
                    self.n_heads,
                    self.head_dim,
                    self.window_opt,
                )
            }
            _ => {
                let o = self.forward_posthoc_evicted_kv(
                    &q_eff,
                    &k_eff,
                    &k_content,
                    &v,
                    &gate_logits,
                    batch,
                    seq_len,
                    kv_policy,
                    rec_sig,
                    telem,
                );
                (o, Buf::zeros(rows * self.n_heads))
            }
        };

        let gated_o = backend::head_gate_fwd(&sdpa_o, &gate_logits, rows, self.n_heads, self.head_dim);
        let proj = backend::linear(&gated_o, &self.w_out.w, rows, self.dim, self.dim);
        let h_mid = backend::axpy(x, &proj, 1.0);
        let (out, ffn_tape) = self.ffn.forward(&h_mid, rows);

        (
            out,
            HybridLaborAttnTape {
                x_in: clone_buf(x),
                xn,
                q0,
                q_eff,
                k_eff,
                v,
                sdpa_o,
                sdpa_lse,
                gate_logits,
                gated_o,
                ffn_tape,
            },
        )
    }

    pub fn backward(
        &mut self,
        dout: &Buf,
        tape: &HybridLaborAttnTape,
        batch: usize,
        seq_len: usize,
    ) -> Buf {
        let rows = batch * seq_len;
        let dh_mid = self.ffn.backward(dout, &tape.ffn_tape, rows);

        let dgated = backend::linear_backward(
            &dh_mid,
            &tape.gated_o,
            &self.w_out.w,
            &mut self.w_out.g,
            rows,
            self.dim,
            self.dim,
        );
        let (dsdpa_o, dgate_logits) = backend::head_gate_bwd(
            &tape.sdpa_o,
            &tape.gate_logits,
            &dgated,
            rows,
            self.n_heads,
            self.head_dim,
        );

        let dxn_from_gate = backend::linear_backward(
            &dgate_logits,
            &tape.xn,
            &self.w_gate.w,
            &mut self.w_gate.g,
            rows,
            self.dim,
            self.n_heads,
        );

        let (mut dq_eff, mut dk_eff, dv) = backend::online_sdpa_backward_batched(
            &tape.q_eff,
            &tape.k_eff,
            &tape.v,
            &tape.sdpa_o,
            &dsdpa_o,
            &tape.sdpa_lse,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            self.window_opt,
        );

        if self.use_rope {
            backend::rope_qk_backward_inplace_batched(
                &mut dq_eff,
                &mut dk_eff,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
                0,
                10000.0,
            );
        }

        let (dq0, dk0) = if self.use_labor_div {
            let sc2 = self.sc2_q_w.as_mut().unwrap();
            let dq_raw = sc2_qsplit_bwd(
                &dq_eff,
                &tape.q0,
                &sc2.w,
                &mut sc2.g,
                batch,
                seq_len,
                self.dim,
            );
            let dk_raw = causal_mu_h_batched_bwd(&dk_eff, batch, seq_len, self.dim);
            (dq_raw, dk_raw)
        } else {
            (dq_eff, dk_eff)
        };

        let dqkv = backend::qkv_merge(&dq0, &dk0, &dv, rows, self.dim);
        let dxn_from_qkv = backend::linear_backward(
            &dqkv,
            &tape.xn,
            &self.w_qkv.w,
            &mut self.w_qkv.g,
            rows,
            self.dim,
            3 * self.dim,
        );
        let dxn_tot = backend::axpy(&dxn_from_qkv, &dxn_from_gate, 1.0);
        let dx_attn = backend::rmsnorm_backward(
            &tape.x_in,
            &self.norm1.w,
            &dxn_tot,
            &mut self.norm1.g,
            rows,
            self.dim,
            EPS_RMS,
        );
        backend::axpy(&dh_mid, &dx_attn, 1.0)
    }

    /// Post-hoc training-free KV eviction & quantization (Idea 4 `GateSight` + `FwRT` + Idea 3 `Ruiz 4b`).
    #[allow(clippy::too_many_arguments)]
    fn forward_posthoc_evicted_kv(
        &self,
        q_buf: &Buf,
        k_buf: &Buf,
        k_content_buf: &Buf,
        v_buf: &Buf,
        gate_logits_buf: &Buf,
        batch: usize,
        seq_len: usize,
        policy: PostHocKvPolicy,
        rec_sig: Option<&RecurrentCrossSignals>,
        mut telem: Option<&mut ElasticMemoryTelemetry>,
    ) -> Buf {
        let qv = q_buf.to_vec();
        let kv = k_buf.to_vec();
        let k_cnt = k_content_buf.to_vec();
        let vv = v_buf.to_vec();
        let gl = gate_logits_buf.to_vec();
        let h_cnt = self.n_heads;
        let hd = self.head_dim;
        let dim = self.dim;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; batch * seq_len * dim];

        let mut total_fp32_bytes = 0usize;
        let mut total_comp_bytes = 0usize;
        let mut retained_final = 0usize;
        let mut total_final = 0usize;
        let mut fwrt_rev_count = 0usize;

        for b in 0..batch {
            for t in 0..seq_len {
                let prefix_len = match self.window_opt {
                    Some(w) => (t + 1).min(w),
                    None => t + 1,
                };
                let j_min = (t + 1) - prefix_len;

                // Gate-proportional per-head budget allocation at step t
                let keep_ratio = match policy {
                    PostHocKvPolicy::FullFp32 => 1.0,
                    PostHocKvPolicy::NaiveFifoRowInt8 { keep_ratio } => keep_ratio,
                    PostHocKvPolicy::GateSightFwRtRuiz4b { keep_ratio, .. } => keep_ratio,
                };

                let head_budgets: Vec<usize> = if prefix_len <= 3 {
                    vec![prefix_len; h_cnt]
                } else {
                    let n_prot = 2usize; // Sink j_min + current token t
                    let rem_cap = prefix_len - n_prot;
                    let target_rem = (((keep_ratio * (prefix_len as f32)).round() as usize)
                        .max(n_prot + 1)
                        .min(prefix_len)
                        - n_prot)
                        * h_cnt;
                    let k_min = 1.min(rem_cap);
                    let total_b = target_rem.clamp(h_cnt * k_min, h_cnt * rem_cap);
                    let gate_w: Vec<f32> = (0..h_cnt)
                        .map(|h| {
                            let z = gl[(b * seq_len + t) * h_cnt + h];
                            let sig = 1.0 / (1.0 + (-z).exp());
                            sig.max(0.05)
                        })
                        .collect();
                    match policy {
                        PostHocKvPolicy::GateSightFwRtRuiz4b { .. } => {
                            let (rem_alloc, _) = solve_gate_proportional_budgets(
                                &gate_w, prefix_len, n_prot, k_min, total_b,
                            );
                            rem_alloc.into_iter().map(|r| r + n_prot).collect()
                        }
                        _ => {
                            let each = (total_b / h_cnt).clamp(k_min, rem_cap) + n_prot;
                            vec![each; h_cnt]
                        }
                    }
                };

                for h in 0..h_cnt {
                    let budget = head_budgets[h].min(prefix_len);
                    let mut selected: Vec<usize> = Vec::with_capacity(budget);

                    if budget >= prefix_len {
                        selected.extend(j_min..=t);
                    } else {
                        match policy {
                            PostHocKvPolicy::NaiveFifoRowInt8 { .. } => {
                                // Pure FIFO keeps only the most recent `budget` tokens
                                let start = (t + 1) - budget;
                                selected.extend(start..=t);
                            }
                            PostHocKvPolicy::GateSightFwRtRuiz4b { .. } => {
                                // Position-free Cross-Memory GateSight utility from recurrent state signals
                                selected.push(j_min);
                                selected.push(t);
                                let need_mid = budget - 2;
                                if need_mid > 0 && t > j_min + 1 {
                                    // Compute cumulative survival Gamma_{j -> t} = prod_{s = j+1}^t alpha_s
                                    let mut surv = vec![1.0f32; t + 1];
                                    if let Some(rs) = rec_sig {
                                        let mut prod = 1.0f32;
                                        for s in (j_min + 1..=t).rev() {
                                            surv[s - 1] = prod;
                                            let a = rs.decay_alpha[(b * seq_len + s) * h_cnt + h];
                                            prod *= a;
                                        }
                                    }

                                    let mut scored: Vec<(usize, f32)> =
                                        Vec::with_capacity(t - j_min - 1);
                                    for j in (j_min + 1)..t {
                                        let kj_off = (b * seq_len + j) * dim + h * hd;
                                        let mut k_norm_sq = 0.0f32;
                                        for d in 0..hd {
                                            let val = k_cnt[kj_off + d];
                                            k_norm_sq += val * val;
                                        }
                                        let k_norm = (k_norm_sq + 1e-8).sqrt();

                                        // Position-free content-key novelty over recent 4-step causal window
                                        let mut max_cos_recent = 0.0f32;
                                        let lookback_start = j.saturating_sub(4).max(j_min);
                                        for prev_j in lookback_start..j {
                                            let kp_off = (b * seq_len + prev_j) * dim + h * hd;
                                            let mut dot_prev = 0.0f32;
                                            let mut kp_sq = 0.0f32;
                                            for d in 0..hd {
                                                dot_prev += k_cnt[kj_off + d] * k_cnt[kp_off + d];
                                                kp_sq += k_cnt[kp_off + d] * k_cnt[kp_off + d];
                                            }
                                            let c = (dot_prev / (k_norm * (kp_sq + 1e-8).sqrt()))
                                                .clamp(-1.0, 1.0);
                                            if c > max_cos_recent {
                                                max_cos_recent = c;
                                            }
                                        }
                                        let key_nov = 1.0 - max_cos_recent;

                                        let util = if let Some(rs) = rec_sig {
                                            let idx = (b * seq_len + j) * h_cnt + h;
                                            let beta = rs.write_beta[idx];
                                            let derr = rs.delta_err[idx];
                                            let g_rec = rs.gate_sig[idx];
                                            // High write surprise * overflow complementarity when recurrent trace decayed
                                            let write_imp = beta * (0.25 + derr) * (0.5 + g_rec);
                                            let overflow_need = 1.15 - 0.50 * surv[j];
                                            write_imp * overflow_need * (0.75 + 0.50 * key_nov)
                                        } else {
                                            k_norm * (0.75 + 0.50 * key_nov)
                                        };
                                        scored.push((j, util));
                                    }
                                    scored.sort_by(|a, b_item| {
                                        b_item
                                            .1
                                            .partial_cmp(&a.1)
                                            .unwrap_or(std::cmp::Ordering::Equal)
                                    });
                                    for &(j_sel, _) in scored.iter().take(need_mid) {
                                        selected.push(j_sel);
                                    }
                                    selected.sort_unstable();
                                }
                            }
                            PostHocKvPolicy::FullFp32 => unreachable!(),
                        }
                    }

                    let n_ret = selected.len();
                    let mut k_block = vec![0.0f32; n_ret * hd];
                    let mut kc_block = vec![0.0f32; n_ret * hd];
                    let mut v_block = vec![0.0f32; n_ret * hd];
                    for (slot_idx, &j) in selected.iter().enumerate() {
                        let off = (b * seq_len + j) * dim + h * hd;
                        k_block[slot_idx * hd..(slot_idx + 1) * hd]
                            .copy_from_slice(&kv[off..off + hd]);
                        kc_block[slot_idx * hd..(slot_idx + 1) * hd]
                            .copy_from_slice(&k_cnt[off..off + hd]);
                        v_block[slot_idx * hd..(slot_idx + 1) * hd]
                            .copy_from_slice(&vv[off..off + hd]);
                    }

                    // FwRT Content-Gated Slot Revision: merge evicted variable updates into matching retained slot
                    if let PostHocKvPolicy::GateSightFwRtRuiz4b { rev_cos_thresh, .. } = policy {
                        if n_ret < prefix_len {
                            let mut sel_ptr = 0usize;
                            for j in j_min..=t {
                                if sel_ptr < n_ret && selected[sel_ptr] == j {
                                    sel_ptr += 1;
                                    continue;
                                }
                                let beta_j = rec_sig
                                    .map(|rs| rs.write_beta[(b * seq_len + j) * h_cnt + h])
                                    .unwrap_or(0.5);
                                if beta_j < 0.30 {
                                    continue;
                                }
                                let kj_off = (b * seq_len + j) * dim + h * hd;
                                let vj_off = kj_off;
                                let mut kj_sq = 0.0f32;
                                for d in 0..hd {
                                    kj_sq += k_cnt[kj_off + d] * k_cnt[kj_off + d];
                                }
                                let kj_norm = (kj_sq + 1e-8).sqrt();

                                // Find highest-similarity earlier retained slot m with selected[m] < j
                                let mut best_m = None;
                                let mut best_cos = rev_cos_thresh;
                                for m in 0..sel_ptr {
                                    if selected[m] == t {
                                        continue;
                                    }
                                    let km = &kc_block[m * hd..(m + 1) * hd];
                                    let mut dot = 0.0f32;
                                    let mut km_sq = 0.0f32;
                                    for d in 0..hd {
                                        dot += k_cnt[kj_off + d] * km[d];
                                        km_sq += km[d] * km[d];
                                    }
                                    let cos = dot / (kj_norm * (km_sq + 1e-8).sqrt());
                                    if cos > best_cos {
                                        best_cos = cos;
                                        best_m = Some(m);
                                    }
                                }
                                if let Some(m) = best_m {
                                    let eta = (1.0 / (1.0 + (-3.0 * (beta_j - 0.35)).exp()))
                                        .clamp(0.15, 0.85);
                                    for d in 0..hd {
                                        v_block[m * hd + d] = (1.0 - eta) * v_block[m * hd + d]
                                            + eta * vv[vj_off + d];
                                    }
                                    if t + 1 == seq_len {
                                        fwrt_rev_count += 1;
                                    }
                                }
                            }
                        }
                    }

                    // Quantize retained KV block according to codec policy
                    let (k_q, v_q, comp_bytes) = match policy {
                        PostHocKvPolicy::NaiveFifoRowInt8 { .. } => {
                            let kq = quantize_naive_row_int8(&k_block, n_ret, hd);
                            let vq = quantize_naive_row_int8(&v_block, n_ret, hd);
                            // INT8 payload + 1 FP32 row scale per row for K and V
                            let bytes = 2 * (n_ret * hd + n_ret * 4);
                            (kq, vq, bytes)
                        }
                        PostHocKvPolicy::GateSightFwRtRuiz4b { .. } => {
                            let (kq, _) =
                                quantize_causal_centered_ruiz_kv_block(&k_block, n_ret, hd, 4);
                            let (vq, _) =
                                quantize_causal_centered_ruiz_kv_block(&v_block, n_ret, hd, 4);
                            // 4-bit payload (0.5 B/elem) + compact FP16 row/col Ruiz scales
                            let payload = (n_ret * hd + 1) / 2;
                            let scales = (n_ret + hd) * 2 + 4;
                            let bytes = 2 * (payload + scales);
                            (kq, vq, bytes)
                        }
                        PostHocKvPolicy::FullFp32 => unreachable!(),
                    };

                    if t + 1 == seq_len {
                        total_fp32_bytes += 2 * prefix_len * hd * 4;
                        total_comp_bytes += comp_bytes;
                        retained_final += n_ret;
                        total_final += prefix_len;
                    }

                    // Online softmax dot-product attention over retained quantized slots
                    let q_off = (b * seq_len + t) * dim + h * hd;
                    let mut m_max = -1e30f32;
                    let mut scores = vec![0.0f32; n_ret];
                    for s in 0..n_ret {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qv[q_off + d] * k_q[s * hd + d];
                        }
                        let sc = dot * scale;
                        scores[s] = sc;
                        if sc > m_max {
                            m_max = sc;
                        }
                    }
                    let mut denom = 0.0f32;
                    let mut acc = vec![0.0f32; hd];
                    for s in 0..n_ret {
                        let p = (scores[s] - m_max).exp();
                        denom += p;
                        for d in 0..hd {
                            acc[d] += p * v_q[s * hd + d];
                        }
                    }
                    let inv_d = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    for d in 0..hd {
                        out[q_off + d] = acc[d] * inv_d;
                    }
                }
            }
        }

        if let Some(tm) = &mut telem {
            tm.kv_fp32_bytes += total_fp32_bytes;
            tm.kv_compressed_bytes += total_comp_bytes;
            tm.retained_kv_slots += retained_final;
            tm.total_kv_slots += total_final;
            tm.fwrt_revisions += fwrt_rev_count;
        }

        Buf::from_slice(&out)
    }
}

// =============================================================================
// 6. OmegaFastWeightCore (Idea 1 SFDA/Howe + Idea 2 Dual-Delta & Stiefel-Tucker)
// =============================================================================

pub struct OmegaFastWeightCore {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub r_k: usize,
    pub use_labor_div: bool,
    pub use_sfda_norm_decouple: bool,
    pub use_dual_stiefel: bool,

    pub norm1: OmegaParam,
    pub w_qkvg: OmegaParam, // [4 * dim, dim]
    pub sc2_q_w: Option<OmegaParam>,
    pub w_ctrl: OmegaParam, // [n_heads * (3 + head_dim/2), dim]
    pub b_ctrl: OmegaParam, // [n_heads * (3 + head_dim/2)]
    pub stiefel_w1: Option<OmegaParam>, // [n_heads * head_dim * r_k]
    pub stiefel_w2: Option<OmegaParam>, // [n_heads * head_dim * r_k]
    pub branch_mix: Option<OmegaParam>, // [2 * n_heads]: (lambda_dual, lambda_tucker)
    pub w_out: OmegaParam,
    pub ffn: SwiGLUFfn,
}

struct StepHeadTape {
    q_hat: Vec<f64>,
    r_q: f64,
    k_hat: Vec<f64>,
    r_k_norm: f64,
    v_vec: Vec<f64>,
    v_hat: Vec<f64>,
    r_v_norm: f64,
    alpha: f64,
    sig_alpha: f64,
    beta: f64,
    sig_beta: f64,
    gamma: f64,
    sig_gamma: f64,
    theta: Vec<f64>,
    tanh_theta: Vec<f64>,
    s_prev: Vec<f64>,
    s_rot: Vec<f64>,
    s_cur: Vec<f64>,
    delta_a: Vec<f64>,
    b_prev: Vec<f64>,
    out_a: Vec<f64>,
    // Dual-Delta & Stiefel-Tucker step caches
    mv_prev: Vec<f64>,
    mv_decay: Vec<f64>,
    mv_cur: Vec<f64>,
    m_col: Vec<f64>,
    out_dual: Vec<f64>,
    ak: Vec<f64>,
    bk: Vec<f64>,
    phi_hat: Vec<f64>,
    r_phi: f64,
    aq: Vec<f64>,
    bq: Vec<f64>,
    psi: Vec<f64>,
    tk_prev: Vec<f64>,
    tk_decay: Vec<f64>,
    tk_cur: Vec<f64>,
    eps_tk: Vec<f64>,
    out_tucker: Vec<f64>,
}

pub struct OmegaFastWeightTape {
    pub x_in: Buf,
    pub xn: Buf,
    pub q0: Buf,
    pub k0: Buf,
    pub ctrl_stride: usize,
    pub u1_heads: Vec<Vec<f64>>,
    pub u2_heads: Vec<Vec<f64>>,
    pub ns_tapes1: Vec<StiefelNsTape>,
    pub ns_tapes2: Vec<StiefelNsTape>,
    steps: Vec<StepHeadTape>, // [B * L * H]
    pub rec_y: Buf,
    pub g_raw: Buf,
    pub gated_y: Buf,
    pub ffn_tape: SwiGLUFfnTape,
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn l2_norm_f64(v: &[f64]) -> (Vec<f64>, f64) {
    let sq: f64 = v.iter().map(|&x| x * x).sum();
    let r = (sq + EPS_L2_F64).sqrt();
    let inv = 1.0 / r;
    (v.iter().map(|&x| x * inv).collect(), r)
}

#[inline]
fn l2_norm_bwd_f64(y: &[f64], r: f64, dy: &[f64]) -> Vec<f64> {
    let dot: f64 = y.iter().zip(dy.iter()).map(|(&yi, &dyi)| yi * dyi).sum();
    let inv = 1.0 / r;
    y.iter()
        .zip(dy.iter())
        .map(|(&yi, &dyi)| (dyi - yi * dot) * inv)
        .collect()
}

/// Exact 1-step closed-form subspace unlearning on the Stiefel-Tucker core `T [r_k^2, d_h]`:
/// `T <- (I - phi_hat(k_forget) phi_hat(k_forget)^T) T`.
pub fn unlearn_tucker_subspace_1step(
    t_core: &mut [f64],
    u1: &[f64],
    u2: &[f64],
    d_h: usize,
    r_k: usize,
    k_forget: &[f64],
) {
    let (k_hat, _) = l2_norm_f64(k_forget);
    let mut ak = vec![0.0f64; r_k];
    let mut bk = vec![0.0f64; r_k];
    for row in 0..d_h {
        for col in 0..r_k {
            ak[col] += u1[row * r_k + col] * k_hat[row];
            bk[col] += u2[row * r_k + col] * k_hat[row];
        }
    }
    let m_dim = r_k * r_k;
    let mut phi = vec![0.0f64; m_dim];
    for i in 0..r_k {
        for j in 0..r_k {
            phi[i * r_k + j] = ak[i] * bk[j];
        }
    }
    let phi_sq: f64 = phi.iter().map(|&x| x * x).sum();
    let inv_phi = 1.0 / (phi_sq + 1e-30).sqrt();
    let phi_hat: Vec<f64> = phi.iter().map(|&x| x * inv_phi).collect();
    let mut proj = vec![0.0f64; d_h];
    for m in 0..m_dim {
        for j in 0..d_h {
            proj[j] += phi_hat[m] * t_core[m * d_h + j];
        }
    }
    for m in 0..m_dim {
        for j in 0..d_h {
            t_core[m * d_h + j] -= phi_hat[m] * proj[j];
        }
    }
}

/// Evaluates query readout `psi(q)^T T` on a Stiefel-Tucker core `T [r_k^2, d_h]`.
pub fn query_tucker_core(
    t_core: &[f64],
    u1: &[f64],
    u2: &[f64],
    d_h: usize,
    r_k: usize,
    q_raw: &[f64],
) -> Vec<f64> {
    let (q_hat, _) = l2_norm_f64(q_raw);
    let mut aq = vec![0.0f64; r_k];
    let mut bq = vec![0.0f64; r_k];
    for row in 0..d_h {
        for col in 0..r_k {
            aq[col] += u1[row * r_k + col] * q_hat[row];
            bq[col] += u2[row * r_k + col] * q_hat[row];
        }
    }
    let m_dim = r_k * r_k;
    let mut out = vec![0.0f64; d_h];
    for i in 0..r_k {
        for l in 0..r_k {
            let psi_m = aq[i] * bq[l];
            let m = i * r_k + l;
            for j in 0..d_h {
                out[j] += psi_m * t_core[m * d_h + j];
            }
        }
    }
    out
}

fn apply_state_codec_f64(
    mat: &mut [f64],
    rows: usize,
    cols: usize,
    codec: StateCodec,
    telem: &mut Option<&mut ElasticMemoryTelemetry>,
) {
    if codec == StateCodec::Fp32 {
        return;
    }
    let f32_src: Vec<f32> = mat.iter().map(|&v| v as f32).collect();
    let pkt = BilateralRuizPacket::encode(&f32_src, rows, cols, 4);
    let ruiz_dec = pkt.decode();
    let row_dec = quantize_naive_row_int8(&f32_src, rows, cols);

    // Measure weak-tail relative error (bottom 25% non-zero rows by l_infty norm)
    let mut row_maxes: Vec<(usize, f32)> = (0..rows)
        .map(|i| {
            let mx = f32_src[i * cols..(i + 1) * cols]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            (i, mx)
        })
        .filter(|&(_, mx)| mx > 1e-6)
        .collect();
    row_maxes.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let tail_n = (row_maxes.len() / 4).max(1);
    let mut ruiz_tail_err = 0.0f32;
    let mut row_tail_err = 0.0f32;
    for &(r_idx, r_mx) in row_maxes.iter().take(tail_n) {
        let mut e_ruiz = 0.0f32;
        let mut e_row = 0.0f32;
        for c in 0..cols {
            let orig = f32_src[r_idx * cols + c];
            e_ruiz = e_ruiz.max((orig - ruiz_dec[r_idx * cols + c]).abs());
            e_row = e_row.max((orig - row_dec[r_idx * cols + c]).abs());
        }
        ruiz_tail_err = ruiz_tail_err.max(e_ruiz / r_mx);
        row_tail_err = row_tail_err.max(e_row / r_mx);
    }

    let chosen = match codec {
        StateCodec::BilateralRuizInt8 => &ruiz_dec,
        StateCodec::NaiveRowInt8 => &row_dec,
        StateCodec::Fp32 => unreachable!(),
    };
    for idx in 0..mat.len() {
        mat[idx] = chosen[idx] as f64;
    }

    if let Some(tm) = telem.as_deref_mut() {
        tm.state_weak_tail_rel_err = tm.state_weak_tail_rel_err.max(ruiz_tail_err);
        tm.row_int8_weak_tail_rel_err = tm.row_int8_weak_tail_rel_err.max(row_tail_err);
    }
}

impl OmegaFastWeightCore {
    pub fn new(
        dim: usize,
        n_heads: usize,
        r_k: usize,
        ffn_hidden: usize,
        use_labor_div: bool,
        use_sfda_norm_decouple: bool,
        use_dual_stiefel: bool,
        rng: &mut Rng,
    ) -> Self {
        assert_eq!(dim % n_heads, 0);
        let head_dim = dim / n_heads;
        assert_eq!(head_dim % 2, 0, "SFDA planar rotation requires even head_dim");
        assert!(r_k <= head_dim);
        let std_in = 1.0 / (dim as f32).sqrt();
        let std_out = 0.5 / (dim as f32).sqrt();

        let sc2_q_w = if use_labor_div {
            let half = dim / 2;
            let mut init = vec![0.0f32; 2 * half];
            for c in 0..half {
                init[c] = 0.95;
                init[half + c] = 0.15;
            }
            Some(OmegaParam::from_slice(&init))
        } else {
            None
        };

        let ctrl_per_h = 3 + head_dim / 2;
        let mut b_ctrl_init = vec![0.0f32; n_heads * ctrl_per_h];
        for h in 0..n_heads {
            let base = h * ctrl_per_h;
            // Multi-timescale decay initialization across heads
            b_ctrl_init[base] = 0.8 + 0.6 * (h as f32);
            b_ctrl_init[base + 1] = 0.2; // beta write/erase
            b_ctrl_init[base + 2] = 0.0; // gamma dual reorg
        }

        // Near-identity SFDA phase warm-start: scale initial w_ctrl rows for theta (3..ctrl_per_h)
        // by 0.05 so step-0 recurrence starts near pure contraction without scrambling downstream attention!
        let mut w_ctrl_init = rng
            .normal_buf(n_heads * ctrl_per_h * dim, std_in * 0.5)
            .to_vec();
        for h in 0..n_heads {
            for c in 3..ctrl_per_h {
                let row = (h * ctrl_per_h + c) * dim;
                for d in 0..dim {
                    w_ctrl_init[row + d] *= 0.05;
                }
            }
        }
        let (stiefel_w1, stiefel_w2, branch_mix) = if use_dual_stiefel {
            // Initialize asymmetric Stiefel frames well-conditioned near distinct subspaces
            let mut w1 = rng.normal_buf(n_heads * head_dim * r_k, 0.35).to_vec();
            let mut w2 = rng.normal_buf(n_heads * head_dim * r_k, 0.35).to_vec();
            for h in 0..n_heads {
                for col in 0..r_k {
                    w1[(h * head_dim + col) * r_k + col] += 1.0;
                    let row2 = (col + r_k).min(head_dim - 1);
                    w2[(h * head_dim + row2) * r_k + col] += 1.0;
                }
            }
            let mix = vec![0.20f32; 2 * n_heads];
            (
                Some(OmegaParam::from_slice(&w1)),
                Some(OmegaParam::from_slice(&w2)),
                Some(OmegaParam::from_slice(&mix)),
            )
        } else {
            (None, None, None)
        };

        Self {
            dim,
            n_heads,
            head_dim,
            r_k,
            use_labor_div,
            use_sfda_norm_decouple,
            use_dual_stiefel,
            norm1: OmegaParam::ones(dim),
            w_qkvg: OmegaParam::normal(rng, 4 * dim * dim, std_in),
            sc2_q_w,
            w_ctrl: OmegaParam::from_slice(&w_ctrl_init),
            b_ctrl: OmegaParam::from_slice(&b_ctrl_init),
            stiefel_w1,
            stiefel_w2,
            branch_mix,
            w_out: OmegaParam::normal(rng, dim * dim, std_out),
            ffn: SwiGLUFfn::new(dim, ffn_hidden, rng),
        }
    }

    pub fn num_params(&self) -> usize {
        self.norm1.len()
            + self.w_qkvg.len()
            + self.sc2_q_w.as_ref().map(|p| p.len()).unwrap_or(0)
            + self.w_ctrl.len()
            + self.b_ctrl.len()
            + self.stiefel_w1.as_ref().map(|p| p.len()).unwrap_or(0)
            + self.stiefel_w2.as_ref().map(|p| p.len()).unwrap_or(0)
            + self.branch_mix.as_ref().map(|p| p.len()).unwrap_or(0)
            + self.w_out.len()
            + self.ffn.num_params()
    }

    pub fn zero_grad(&mut self) {
        self.norm1.zero_grad();
        self.w_qkvg.zero_grad();
        if let Some(p) = &mut self.sc2_q_w {
            p.zero_grad();
        }
        self.w_ctrl.zero_grad();
        self.b_ctrl.zero_grad();
        if let Some(p) = &mut self.stiefel_w1 {
            p.zero_grad();
        }
        if let Some(p) = &mut self.stiefel_w2 {
            p.zero_grad();
        }
        if let Some(p) = &mut self.branch_mix {
            p.zero_grad();
        }
        self.w_out.zero_grad();
        self.ffn.zero_grad();
    }

    pub fn collect_grad_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.norm1.g);
        out.push(&self.w_qkvg.g);
        if let Some(p) = &self.sc2_q_w {
            out.push(&p.g);
        }
        out.push(&self.w_ctrl.g);
        out.push(&self.b_ctrl.g);
        if let Some(p) = &self.stiefel_w1 {
            out.push(&p.g);
        }
        if let Some(p) = &self.stiefel_w2 {
            out.push(&p.g);
        }
        if let Some(p) = &self.branch_mix {
            out.push(&p.g);
        }
        out.push(&self.w_out.g);
        self.ffn.collect_grad_refs(out);
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.norm1.step_opt(lr, 0.0, step, gscale);
        self.w_qkvg.step_opt(lr, wd, step, gscale);
        if let Some(p) = &mut self.sc2_q_w {
            p.step_opt(lr * 1.2, 0.0, step, gscale);
        }
        self.w_ctrl.step_opt(lr, wd, step, gscale);
        self.b_ctrl.step_opt(lr, 0.0, step, gscale);
        if let Some(p) = &mut self.stiefel_w1 {
            p.step_opt(lr, 0.0, step, gscale);
        }
        if let Some(p) = &mut self.stiefel_w2 {
            p.step_opt(lr, 0.0, step, gscale);
        }
        if let Some(p) = &mut self.branch_mix {
            p.step_opt(lr, 0.0, step, gscale);
        }
        self.w_out.step_opt(lr, wd, step, gscale);
        self.ffn.step_opt(lr, wd, step, gscale);
    }

    pub fn fnv1a_update(&self, mut h: u64) -> u64 {
        h = self.norm1.fnv1a_update(h);
        h = self.w_qkvg.fnv1a_update(h);
        if let Some(p) = &self.sc2_q_w {
            h = p.fnv1a_update(h);
        }
        h = self.w_ctrl.fnv1a_update(h);
        h = self.b_ctrl.fnv1a_update(h);
        if let Some(p) = &self.stiefel_w1 {
            h = p.fnv1a_update(h);
        }
        if let Some(p) = &self.stiefel_w2 {
            h = p.fnv1a_update(h);
        }
        if let Some(p) = &self.branch_mix {
            h = p.fnv1a_update(h);
        }
        h = self.w_out.fnv1a_update(h);
        self.ffn.fnv1a_update(h)
    }

    /// Returns maximum Stiefel manifold orthogonality error `||U^T U - I_r||_F` across all heads.
    pub fn max_stiefel_ortho_error(&self) -> f64 {
        if !self.use_dual_stiefel {
            return 0.0;
        }
        let w1 = self.stiefel_w1.as_ref().unwrap().w.to_vec();
        let w2 = self.stiefel_w2.as_ref().unwrap().w.to_vec();
        let stride = self.head_dim * self.r_k;
        let mut mx = 0.0f64;
        for h in 0..self.n_heads {
            let s1: Vec<f64> = w1[h * stride..(h + 1) * stride]
                .iter()
                .map(|&v| v as f64)
                .collect();
            let s2: Vec<f64> = w2[h * stride..(h + 1) * stride]
                .iter()
                .map(|&v| v as f64)
                .collect();
            let (u1, _) = stiefel_newton_schulz_fwd(&s1, self.head_dim, self.r_k, 8);
            let (u2, _) = stiefel_newton_schulz_fwd(&s2, self.head_dim, self.r_k, 8);
            mx = mx.max(stiefel_orthogonality_error(&u1, self.head_dim, self.r_k));
            mx = mx.max(stiefel_orthogonality_error(&u2, self.head_dim, self.r_k));
        }
        mx
    }

    pub fn forward(
        &self,
        x: &Buf,
        batch: usize,
        seq_len: usize,
        state_codec: StateCodec,
        mut telem: Option<&mut ElasticMemoryTelemetry>,
    ) -> (Buf, RecurrentCrossSignals, OmegaFastWeightTape) {
        let rows = batch * seq_len;
        let dim = self.dim;
        let h_cnt = self.n_heads;
        let hd = self.head_dim;
        let half_hd = hd / 2;
        let r_k = self.r_k;
        let m_dim = r_k * r_k;
        let ctrl_per_h = 3 + half_hd;
        let ctrl_stride = h_cnt * ctrl_per_h;

        let xn = backend::rmsnorm(x, &self.norm1.w, rows, dim, EPS_RMS);
        let qkvg_buf = backend::linear(&xn, &self.w_qkvg.w, rows, dim, 4 * dim);
        let qkvg = qkvg_buf.to_vec();

        let mut q0_v = vec![0.0f32; rows * dim];
        let mut k0_v = vec![0.0f32; rows * dim];
        let mut v_v = vec![0.0f32; rows * dim];
        let mut g_v = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let src = r * 4 * dim;
            let dst = r * dim;
            q0_v[dst..dst + dim].copy_from_slice(&qkvg[src..src + dim]);
            k0_v[dst..dst + dim].copy_from_slice(&qkvg[src + dim..src + 2 * dim]);
            v_v[dst..dst + dim].copy_from_slice(&qkvg[src + 2 * dim..src + 3 * dim]);
            g_v[dst..dst + dim].copy_from_slice(&qkvg[src + 3 * dim..src + 4 * dim]);
        }
        let q0 = Buf::from_slice(&q0_v);
        let k0 = Buf::from_slice(&k0_v);
        let g_raw = Buf::from_slice(&g_v);

        let (q_eff_buf, k_eff_buf) = if self.use_labor_div {
            let qs = sc2_qsplit_fwd(
                &q0,
                &self.sc2_q_w.as_ref().unwrap().w,
                batch,
                seq_len,
                dim,
            );
            let kc = causal_mu_h_batched_fwd(&k0, batch, seq_len, dim);
            (qs, kc)
        } else {
            (clone_buf(&q0), clone_buf(&k0))
        };
        let q_eff = q_eff_buf.to_vec();
        let k_eff = k_eff_buf.to_vec();

        let ctrl_raw = backend::linear(&xn, &self.w_ctrl.w, rows, dim, ctrl_stride).to_vec();
        let b_ctrl = self.b_ctrl.w.to_vec();

        // Stiefel manifold Newton-Schulz projections (once per forward pass!)
        let mut u1_heads = Vec::new();
        let mut u2_heads = Vec::new();
        let mut ns_tapes1 = Vec::new();
        let mut ns_tapes2 = Vec::new();
        let mix_v = if self.use_dual_stiefel {
            let w1 = self.stiefel_w1.as_ref().unwrap().w.to_vec();
            let w2 = self.stiefel_w2.as_ref().unwrap().w.to_vec();
            let stride = hd * r_k;
            for h in 0..h_cnt {
                let s1: Vec<f64> = w1[h * stride..(h + 1) * stride]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                let s2: Vec<f64> = w2[h * stride..(h + 1) * stride]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                let (u1, tp1) = stiefel_newton_schulz_fwd(&s1, hd, r_k, 8);
                let (u2, tp2) = stiefel_newton_schulz_fwd(&s2, hd, r_k, 8);
                u1_heads.push(u1);
                u2_heads.push(u2);
                ns_tapes1.push(tp1);
                ns_tapes2.push(tp2);
            }
            self.branch_mix.as_ref().unwrap().w.to_vec()
        } else {
            vec![0.0f32; 2 * h_cnt]
        };

        let alpha_add = if self.use_sfda_norm_decouple {
            0.0f64
        } else {
            0.35f64 // Unregularized additive state pathway in baseline (Howe 2026)
        };

        let total_bh = batch * seq_len * h_cnt;
        let mut steps: Vec<Option<StepHeadTape>> = (0..total_bh).map(|_| None).collect();
        let mut rec_y = vec![0.0f32; rows * dim];

        let mut write_beta = vec![0.0f32; total_bh];
        let mut decay_alpha = vec![0.0f32; total_bh];
        let mut delta_err = vec![0.0f32; total_bh];
        let mut gate_sig = vec![0.0f32; total_bh];

        let codec_chunk = 16usize;

        for b in 0..batch {
            for h in 0..h_cnt {
                let mut s_state = vec![0.0f64; hd * hd];
                let mut b_drift = vec![0.0f64; hd];
                let mut mv_state = if self.use_dual_stiefel {
                    vec![0.0f64; hd * hd]
                } else {
                    Vec::new()
                };
                let mut tk_state = if self.use_dual_stiefel {
                    vec![0.0f64; m_dim * hd]
                } else {
                    Vec::new()
                };

                let lam_dual = mix_v[2 * h] as f64;
                let lam_tucker = mix_v[2 * h + 1] as f64;

                for t in 0..seq_len {
                    let row = b * seq_len + t;
                    let d_off = row * dim + h * hd;
                    let c_off = row * ctrl_stride + h * ctrl_per_h;
                    let bh_idx = row * h_cnt + h;

                    let q_slice: Vec<f64> = q_eff[d_off..d_off + hd]
                        .iter()
                        .map(|&x| x as f64)
                        .collect();
                    let k_slice: Vec<f64> = k_eff[d_off..d_off + hd]
                        .iter()
                        .map(|&x| x as f64)
                        .collect();
                    let v_vec: Vec<f64> = v_v[d_off..d_off + hd]
                        .iter()
                        .map(|&x| x as f64)
                        .collect();

                    let (q_hat, r_q) = l2_norm_f64(&q_slice);
                    let (k_hat, r_k_norm) = l2_norm_f64(&k_slice);

                    let z_alpha = (ctrl_raw[c_off] + b_ctrl[h * ctrl_per_h]) as f64;
                    let sig_alpha = sigmoid_f64(z_alpha);
                    let alpha = 0.50 + 0.495 * sig_alpha;

                    let z_beta = (ctrl_raw[c_off + 1] + b_ctrl[h * ctrl_per_h + 1]) as f64;
                    let sig_beta = sigmoid_f64(z_beta);
                    let beta = 1.65 * sig_beta;

                    let z_gamma = (ctrl_raw[c_off + 2] + b_ctrl[h * ctrl_per_h + 2]) as f64;
                    let sig_gamma = sigmoid_f64(z_gamma);
                    let gamma = 1.40 * sig_gamma;

                    let mut theta = vec![0.0f64; half_hd];
                    let mut tanh_theta = vec![0.0f64; half_hd];
                    if self.use_sfda_norm_decouple {
                        for p in 0..half_hd {
                            let z_th =
                                (ctrl_raw[c_off + 3 + p] + b_ctrl[h * ctrl_per_h + 3 + p]) as f64;
                            let th = z_th.tanh();
                            tanh_theta[p] = th;
                            theta[p] = PI * th;
                        }
                    }

                    // --- Branch A: SFDA Planar Phase-Decay + Householder-Delta ---
                    let s_prev = s_state.clone();
                    let mut s_rot = vec![0.0f64; hd * hd];
                    for p in 0..half_hd {
                        let (sn, cs) = theta[p].sin_cos();
                        let cp = alpha * cs;
                        let sp = alpha * sn;
                        let i0 = 2 * p;
                        let i1 = 2 * p + 1;
                        for j in 0..hd {
                            let s0 = s_prev[i0 * hd + j];
                            let s1 = s_prev[i1 * hd + j];
                            s_rot[i0 * hd + j] = cp * s0 - sp * s1;
                            s_rot[i1 * hd + j] = sp * s0 + cp * s1;
                        }
                    }

                    let mut pred_a = vec![0.0f64; hd];
                    for i in 0..hd {
                        let ki = k_hat[i];
                        for j in 0..hd {
                            pred_a[j] += ki * s_rot[i * hd + j];
                        }
                    }
                    let mut delta_a = vec![0.0f64; hd];
                    let mut derr_sq = 0.0f64;
                    for j in 0..hd {
                        let d = v_vec[j] - pred_a[j];
                        delta_a[j] = d;
                        derr_sq += d * d;
                    }

                    let mut s_cur = s_rot.clone();
                    for i in 0..hd {
                        let bk = beta * k_hat[i];
                        for j in 0..hd {
                            s_cur[i * hd + j] += bk * delta_a[j];
                        }
                    }

                    let b_prev = b_drift.clone();
                    if alpha_add > 0.0 {
                        for j in 0..hd {
                            b_drift[j] = alpha * b_prev[j] + alpha_add * v_vec[j];
                        }
                    }

                    let mut out_a = vec![0.0f64; hd];
                    for i in 0..hd {
                        let qi = q_hat[i];
                        for j in 0..hd {
                            out_a[j] += qi * s_cur[i * hd + j];
                        }
                    }
                    if alpha_add > 0.0 {
                        for j in 0..hd {
                            out_a[j] += b_drift[j];
                        }
                    }
                    s_state = s_cur.clone();

                    // --- Branch B: Dual-Delta Value Reorganization + Stiefel-Tucker ---
                    let (
                        v_hat,
                        r_v_norm,
                        mv_prev,
                        mv_decay,
                        mv_cur,
                        m_col,
                        out_dual,
                        ak,
                        bk_mode,
                        phi_hat,
                        r_phi,
                        aq,
                        bq_mode,
                        psi,
                        tk_prev,
                        tk_decay,
                        tk_cur,
                        eps_tk,
                        out_tucker,
                    ) = if self.use_dual_stiefel {
                        let (vh, rv) = l2_norm_f64(&v_vec);
                        let mvp = mv_state.clone();
                        let mvd: Vec<f64> = mvp.iter().map(|&x| alpha * x).collect();
                        let mut mc = vec![0.0f64; hd];
                        for i in 0..hd {
                            let mut acc = 0.0f64;
                            for j in 0..hd {
                                acc += mvd[i * hd + j] * vh[j];
                            }
                            mc[i] = acc;
                        }
                        let mut mvc = mvd.clone();
                        for i in 0..hd {
                            let gm = gamma * mc[i];
                            let gk = gamma * k_hat[i];
                            for j in 0..hd {
                                mvc[i * hd + j] += -gm * vh[j] + gk * v_vec[j];
                            }
                        }
                        let mut od = vec![0.0f64; hd];
                        for i in 0..hd {
                            let qi = q_hat[i];
                            for j in 0..hd {
                                od[j] += qi * mvc[i * hd + j];
                            }
                        }
                        mv_state = mvc.clone();

                        // Stiefel-projected asymmetric tensor outer-product address
                        let u1 = &u1_heads[h];
                        let u2 = &u2_heads[h];
                        let mut ak_v = vec![0.0f64; r_k];
                        let mut bk_v = vec![0.0f64; r_k];
                        let mut aq_v = vec![0.0f64; r_k];
                        let mut bq_v = vec![0.0f64; r_k];
                        for row_i in 0..hd {
                            let kh_i = k_hat[row_i];
                            let qh_i = q_hat[row_i];
                            for col_j in 0..r_k {
                                let u1_ij = u1[row_i * r_k + col_j];
                                let u2_ij = u2[row_i * r_k + col_j];
                                ak_v[col_j] += u1_ij * kh_i;
                                bk_v[col_j] += u2_ij * kh_i;
                                aq_v[col_j] += u1_ij * qh_i;
                                bq_v[col_j] += u2_ij * qh_i;
                            }
                        }
                        let mut phi_raw = vec![0.0f64; m_dim];
                        let mut psi_v = vec![0.0f64; m_dim];
                        for u in 0..r_k {
                            for w in 0..r_k {
                                phi_raw[u * r_k + w] = ak_v[u] * bk_v[w];
                                psi_v[u * r_k + w] = aq_v[u] * bq_v[w];
                            }
                        }
                        let (ph_hat, r_ph) = l2_norm_f64(&phi_raw);

                        let tkp = tk_state.clone();
                        let tkd: Vec<f64> = tkp.iter().map(|&x| alpha * x).collect();
                        let mut pred_tk = vec![0.0f64; hd];
                        for m in 0..m_dim {
                            let pm = ph_hat[m];
                            for j in 0..hd {
                                pred_tk[j] += pm * tkd[m * hd + j];
                            }
                        }
                        let mut etk = vec![0.0f64; hd];
                        for j in 0..hd {
                            etk[j] = v_vec[j] - pred_tk[j];
                        }
                        let mut tkc = tkd.clone();
                        for m in 0..m_dim {
                            let bp = beta * ph_hat[m];
                            for j in 0..hd {
                                tkc[m * hd + j] += bp * etk[j];
                            }
                        }
                        let mut otk = vec![0.0f64; hd];
                        for m in 0..m_dim {
                            let psm = psi_v[m];
                            for j in 0..hd {
                                otk[j] += psm * tkc[m * hd + j];
                            }
                        }
                        tk_state = tkc.clone();

                        (
                            vh, rv, mvp, mvd, mvc, mc, od, ak_v, bk_v, ph_hat, r_ph, aq_v, bq_v,
                            psi_v, tkp, tkd, tkc, etk, otk,
                        )
                    } else {
                        (
                            Vec::new(),
                            1.0,
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            1.0,
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                        )
                    };

                    // Online chunk-boundary Bilateral Ruiz INT8 / Row-INT8 state equilibration
                    if state_codec != StateCodec::Fp32
                        && (((t + 1) % codec_chunk == 0) || (t + 1 == seq_len))
                    {
                        apply_state_codec_f64(&mut s_state, hd, hd, state_codec, &mut telem);
                        if self.use_dual_stiefel {
                            apply_state_codec_f64(&mut mv_state, hd, hd, state_codec, &mut telem);
                            apply_state_codec_f64(&mut tk_state, m_dim, hd, state_codec, &mut telem);
                        }
                    }

                    let mut g_mean = 0.0f32;
                    for j in 0..hd {
                        let mut yj = out_a[j];
                        if self.use_dual_stiefel {
                            yj += lam_dual * out_dual[j] + lam_tucker * out_tucker[j];
                        }
                        rec_y[d_off + j] = yj as f32;
                        let gz = g_v[d_off + j];
                        g_mean += 1.0 / (1.0 + (-gz).exp());
                    }
                    g_mean /= hd as f32;

                    write_beta[bh_idx] = beta as f32;
                    decay_alpha[bh_idx] = alpha as f32;
                    delta_err[bh_idx] = derr_sq.sqrt() as f32;
                    gate_sig[bh_idx] = g_mean;

                    steps[bh_idx] = Some(StepHeadTape {
                        q_hat,
                        r_q,
                        k_hat,
                        r_k_norm,
                        v_vec,
                        v_hat,
                        r_v_norm,
                        alpha,
                        sig_alpha,
                        beta,
                        sig_beta,
                        gamma,
                        sig_gamma,
                        theta,
                        tanh_theta,
                        s_prev,
                        s_rot,
                        s_cur,
                        delta_a,
                        b_prev,
                        out_a,
                        mv_prev,
                        mv_decay,
                        mv_cur,
                        m_col,
                        out_dual,
                        ak,
                        bk: bk_mode,
                        phi_hat,
                        r_phi,
                        aq,
                        bq: bq_mode,
                        psi,
                        tk_prev,
                        tk_decay,
                        tk_cur,
                        eps_tk,
                        out_tucker,
                    });
                }

                // Record exact physical state memory footprint per sequence & head
                if let Some(tm) = telem.as_deref_mut() {
                    let n_mats = if self.use_dual_stiefel {
                        2 * (hd * hd) + (m_dim * hd)
                    } else {
                        hd * hd + hd
                    };
                    tm.state_fp32_bytes += n_mats * 4;
                    let comp_b = match state_codec {
                        StateCodec::Fp32 => n_mats * 4,
                        StateCodec::NaiveRowInt8 => {
                            let rows_tot = if self.use_dual_stiefel {
                                2 * hd + m_dim
                            } else {
                                hd + 1
                            };
                            n_mats + rows_tot * 4
                        }
                        StateCodec::BilateralRuizInt8 => {
                            // INT8 payload + FP16 (d_r, d_c) + FP32 s_max
                            let scales = if self.use_dual_stiefel {
                                2 * (2 * hd * 2 + 4) + (2 * (m_dim + hd) + 4)
                            } else {
                                2 * hd * 2 + 4
                            };
                            n_mats + scales
                        }
                    };
                    tm.state_compressed_bytes += comp_b;
                }
            }
        }

        // Elementwise sigmoid gate: gated_y = rec_y * sigma(g_raw)
        let mut gated_v = vec![0.0f32; rows * dim];
        for idx in 0..gated_v.len() {
            let sig = 1.0 / (1.0 + (-g_v[idx]).exp());
            gated_v[idx] = rec_y[idx] * sig;
        }
        let rec_y_buf = Buf::from_slice(&rec_y);
        let gated_y = Buf::from_slice(&gated_v);

        let proj = backend::linear(&gated_y, &self.w_out.w, rows, dim, dim);
        let h_mid = backend::axpy(x, &proj, 1.0);
        let (out, ffn_tape) = self.ffn.forward(&h_mid, rows);

        let sigs = RecurrentCrossSignals {
            batch,
            seq_len,
            n_heads: h_cnt,
            write_beta,
            decay_alpha,
            delta_err,
            gate_sig,
        };

        let unwrapped_steps: Vec<StepHeadTape> =
            steps.into_iter().map(|s| s.expect("step tape")).collect();

        let tape = OmegaFastWeightTape {
            x_in: clone_buf(x),
            xn,
            q0,
            k0,
            ctrl_stride,
            u1_heads,
            u2_heads,
            ns_tapes1,
            ns_tapes2,
            steps: unwrapped_steps,
            rec_y: rec_y_buf,
            g_raw,
            gated_y,
            ffn_tape,
        };
        (out, sigs, tape)
    }

    pub fn backward(
        &mut self,
        dout: &Buf,
        tape: &OmegaFastWeightTape,
        batch: usize,
        seq_len: usize,
    ) -> Buf {
        let rows = batch * seq_len;
        let dim = self.dim;
        let h_cnt = self.n_heads;
        let hd = self.head_dim;
        let half_hd = hd / 2;
        let r_k = self.r_k;
        let m_dim = r_k * r_k;
        let ctrl_per_h = 3 + half_hd;
        let ctrl_stride = tape.ctrl_stride;

        let dh_mid = self.ffn.backward(dout, &tape.ffn_tape, rows);
        let dgated = backend::linear_backward(
            &dh_mid,
            &tape.gated_y,
            &self.w_out.w,
            &mut self.w_out.g,
            rows,
            dim,
            dim,
        );

        let dgated_v = dgated.to_vec();
        let rec_yv = tape.rec_y.to_vec();
        let gv = tape.g_raw.to_vec();
        let mut drec_y = vec![0.0f32; rows * dim];
        let mut dg_raw = vec![0.0f32; rows * dim];
        for idx in 0..dgated_v.len() {
            let sig = 1.0 / (1.0 + (-gv[idx]).exp());
            let dy = dgated_v[idx];
            drec_y[idx] = dy * sig;
            dg_raw[idx] = dy * rec_yv[idx] * sig * (1.0 - sig);
        }

        let alpha_add = if self.use_sfda_norm_decouple {
            0.0f64
        } else {
            0.35f64
        };
        let mix_v = if self.use_dual_stiefel {
            self.branch_mix.as_ref().unwrap().w.to_vec()
        } else {
            vec![0.0f32; 2 * h_cnt]
        };

        let mut dq_eff = vec![0.0f32; rows * dim];
        let mut dk_eff = vec![0.0f32; rows * dim];
        let mut dv_raw = vec![0.0f32; rows * dim];
        let mut dctrl = vec![0.0f32; rows * ctrl_stride];
        let mut db_ctrl = vec![0.0f32; ctrl_stride];

        let mut du1_heads = vec![vec![0.0f64; hd * r_k]; h_cnt];
        let mut du2_heads = vec![vec![0.0f64; hd * r_k]; h_cnt];
        let mut dmix = vec![0.0f64; 2 * h_cnt];

        for b in 0..batch {
            for h in 0..h_cnt {
                let mut ds_next = vec![0.0f64; hd * hd];
                let mut db_next = vec![0.0f64; hd];
                let mut dmv_next = vec![0.0f64; hd * hd];
                let mut dtk_next = vec![0.0f64; m_dim * hd];

                let lam_dual = mix_v[2 * h] as f64;
                let lam_tucker = mix_v[2 * h + 1] as f64;

                for t in (0..seq_len).rev() {
                    let row = b * seq_len + t;
                    let d_off = row * dim + h * hd;
                    let c_off = row * ctrl_stride + h * ctrl_per_h;
                    let bh_idx = row * h_cnt + h;
                    let st = &tape.steps[bh_idx];

                    let do_tot: Vec<f64> = drec_y[d_off..d_off + hd]
                        .iter()
                        .map(|&v| v as f64)
                        .collect();

                    let mut dq_hat = vec![0.0f64; hd];
                    let mut dk_hat = vec![0.0f64; hd];
                    let mut dv_vec = vec![0.0f64; hd];
                    let mut dalpha = 0.0f64;
                    let mut dbeta = 0.0f64;
                    let mut dgamma = 0.0f64;
                    let mut dtheta = vec![0.0f64; half_hd];

                    // --- Backward Branch B (Dual-Delta + Stiefel-Tucker) ---
                    if self.use_dual_stiefel {
                        for j in 0..hd {
                            dmix[2 * h] += do_tot[j] * st.out_dual[j];
                            dmix[2 * h + 1] += do_tot[j] * st.out_tucker[j];
                        }
                        let do_dual: Vec<f64> = do_tot.iter().map(|&g| lam_dual * g).collect();
                        let do_tk: Vec<f64> = do_tot.iter().map(|&g| lam_tucker * g).collect();

                        // B2: Stiefel-Tucker tensor memory backward
                        let mut dpsi = vec![0.0f64; m_dim];
                        let mut dtk = dtk_next.clone();
                        for m in 0..m_dim {
                            let psm = st.psi[m];
                            let mut acc_psi = 0.0f64;
                            for j in 0..hd {
                                acc_psi += st.tk_cur[m * hd + j] * do_tk[j];
                                dtk[m * hd + j] += psm * do_tk[j];
                            }
                            dpsi[m] = acc_psi;
                        }

                        // T_t = tk_decay + beta * phi_hat * eps_tk^T
                        let mut u_tk = vec![0.0f64; hd];
                        for m in 0..m_dim {
                            let pm = st.phi_hat[m];
                            for j in 0..hd {
                                u_tk[j] += pm * dtk[m * hd + j];
                            }
                        }
                        for j in 0..hd {
                            dbeta += u_tk[j] * st.eps_tk[j];
                        }
                        let mut deps_tk = vec![0.0f64; hd];
                        let mut dpred_tk = vec![0.0f64; hd];
                        for j in 0..hd {
                            deps_tk[j] = st.beta * u_tk[j];
                            dv_vec[j] += deps_tk[j];
                            dpred_tk[j] = -deps_tk[j];
                        }
                        let mut dphi_hat = vec![0.0f64; m_dim];
                        let mut dtk_decay = dtk;
                        for m in 0..m_dim {
                            let pm = st.phi_hat[m];
                            let mut acc_ph = 0.0f64;
                            for j in 0..hd {
                                acc_ph += st.beta * dtk_decay[m * hd + j] * st.eps_tk[j]
                                    + st.tk_decay[m * hd + j] * dpred_tk[j];
                                dtk_decay[m * hd + j] += pm * dpred_tk[j];
                            }
                            dphi_hat[m] = acc_ph;
                        }
                        for idx in 0..(m_dim * hd) {
                            dalpha += dtk_decay[idx] * st.tk_prev[idx];
                            dtk_next[idx] = st.alpha * dtk_decay[idx];
                        }

                        let dphi_raw = l2_norm_bwd_f64(&st.phi_hat, st.r_phi, &dphi_hat);
                        let mut dak = vec![0.0f64; r_k];
                        let mut dbk = vec![0.0f64; r_k];
                        let mut daq = vec![0.0f64; r_k];
                        let mut dbq = vec![0.0f64; r_k];
                        for u in 0..r_k {
                            for w in 0..r_k {
                                let gp = dphi_raw[u * r_k + w];
                                dak[u] += gp * st.bk[w];
                                dbk[w] += gp * st.ak[u];
                                let gq = dpsi[u * r_k + w];
                                daq[u] += gq * st.bq[w];
                                dbq[w] += gq * st.aq[u];
                            }
                        }
                        let u1 = &tape.u1_heads[h];
                        let u2 = &tape.u2_heads[h];
                        let du1 = &mut du1_heads[h];
                        let du2 = &mut du2_heads[h];
                        for row_i in 0..hd {
                            let kh_i = st.k_hat[row_i];
                            let qh_i = st.q_hat[row_i];
                            for col_j in 0..r_k {
                                let idx = row_i * r_k + col_j;
                                du1[idx] += kh_i * dak[col_j] + qh_i * daq[col_j];
                                du2[idx] += kh_i * dbk[col_j] + qh_i * dbq[col_j];
                                dk_hat[row_i] += u1[idx] * dak[col_j] + u2[idx] * dbk[col_j];
                                dq_hat[row_i] += u1[idx] * daq[col_j] + u2[idx] * dbq[col_j];
                            }
                        }

                        // B1: Dual-Delta value reorganization backward
                        let mut dmv = dmv_next.clone();
                        for i in 0..hd {
                            let qi = st.q_hat[i];
                            let mut acc_q = 0.0f64;
                            for j in 0..hd {
                                acc_q += st.mv_cur[i * hd + j] * do_dual[j];
                                dmv[i * hd + j] += qi * do_dual[j];
                            }
                            dq_hat[i] += acc_q;
                        }
                        // mv_cur[i, j] = mv_decay[i, j] - gamma * m_col[i] * v_hat[j] + gamma * k_hat[i] * v_vec[j]
                        let mut w_dual = vec![0.0f64; hd];
                        let mut z_dual = vec![0.0f64; hd];
                        for i in 0..hd {
                            let mut acc_w = 0.0f64;
                            let ki = st.k_hat[i];
                            for j in 0..hd {
                                let gij = dmv[i * hd + j];
                                acc_w += gij * st.v_hat[j];
                                z_dual[j] += ki * gij;
                            }
                            w_dual[i] = acc_w;
                        }
                        for j in 0..hd {
                            dgamma += z_dual[j] * st.v_vec[j];
                            dv_vec[j] += st.gamma * z_dual[j];
                        }
                        for i in 0..hd {
                            dgamma -= w_dual[i] * st.m_col[i];
                            let mut acc_k = 0.0f64;
                            for j in 0..hd {
                                acc_k += dmv[i * hd + j] * st.v_vec[j];
                            }
                            dk_hat[i] += st.gamma * acc_k;
                        }
                        let dm_col: Vec<f64> = w_dual.iter().map(|&wi| -st.gamma * wi).collect();
                        let mut dv_hat = vec![0.0f64; hd];
                        let mut dmv_decay = dmv.clone();
                        for i in 0..hd {
                            let dmi = dm_col[i];
                            let g_mc = -st.gamma * st.m_col[i];
                            for j in 0..hd {
                                dv_hat[j] += g_mc * dmv[i * hd + j] + st.mv_decay[i * hd + j] * dmi;
                                dmv_decay[i * hd + j] += dmi * st.v_hat[j];
                            }
                        }
                        let dv_from_hat = l2_norm_bwd_f64(&st.v_hat, st.r_v_norm, &dv_hat);
                        for j in 0..hd {
                            dv_vec[j] += dv_from_hat[j];
                        }
                        for idx in 0..(hd * hd) {
                            dalpha += dmv_decay[idx] * st.mv_prev[idx];
                            dmv_next[idx] = st.alpha * dmv_decay[idx];
                        }
                    }

                    // --- Backward Branch A (SFDA Planar Phase-Decay + Householder-Delta) ---
                    let mut ds = ds_next.clone();
                    for i in 0..hd {
                        let qi = st.q_hat[i];
                        let mut acc_q = 0.0f64;
                        for j in 0..hd {
                            acc_q += st.s_cur[i * hd + j] * do_tot[j];
                            ds[i * hd + j] += qi * do_tot[j];
                        }
                        dq_hat[i] += acc_q;
                    }
                    if alpha_add > 0.0 {
                        let mut db_cur = vec![0.0f64; hd];
                        for j in 0..hd {
                            db_cur[j] = db_next[j] + do_tot[j];
                            dv_vec[j] += alpha_add * db_cur[j];
                            dalpha += st.b_prev[j] * db_cur[j];
                            db_next[j] = st.alpha * db_cur[j];
                        }
                    }

                    let mut u_a = vec![0.0f64; hd];
                    for i in 0..hd {
                        let ki = st.k_hat[i];
                        for j in 0..hd {
                            u_a[j] += ki * ds[i * hd + j];
                        }
                    }
                    for j in 0..hd {
                        dbeta += u_a[j] * st.delta_a[j];
                    }
                    let mut dp_a = vec![0.0f64; hd];
                    for j in 0..hd {
                        let dd = st.beta * u_a[j];
                        dv_vec[j] += dd;
                        dp_a[j] = -dd;
                    }
                    let mut ds_rot = ds.clone();
                    for i in 0..hd {
                        let ki = st.k_hat[i];
                        let mut acc_k = 0.0f64;
                        for j in 0..hd {
                            acc_k += st.beta * ds[i * hd + j] * st.delta_a[j]
                                + st.s_rot[i * hd + j] * dp_a[j];
                            ds_rot[i * hd + j] += ki * dp_a[j];
                        }
                        dk_hat[i] += acc_k;
                    }

                    for p in 0..half_hd {
                        let (sn, cs) = st.theta[p].sin_cos();
                        let cp = st.alpha * cs;
                        let sp = st.alpha * sn;
                        let i0 = 2 * p;
                        let i1 = 2 * p + 1;
                        let mut dcp = 0.0f64;
                        let mut dsp = 0.0f64;
                        for j in 0..hd {
                            let dr0 = ds_rot[i0 * hd + j];
                            let dr1 = ds_rot[i1 * hd + j];
                            let s0 = st.s_prev[i0 * hd + j];
                            let s1 = st.s_prev[i1 * hd + j];
                            dcp += dr0 * s0 + dr1 * s1;
                            dsp += -dr0 * s1 + dr1 * s0;
                            ds_next[i0 * hd + j] = cp * dr0 + sp * dr1;
                            ds_next[i1 * hd + j] = -sp * dr0 + cp * dr1;
                        }
                        dalpha += dcp * cs + dsp * sn;
                        if self.use_sfda_norm_decouple {
                            dtheta[p] += dcp * (-st.alpha * sn) + dsp * (st.alpha * cs);
                        }
                    }

                    // Control activation Jacobians
                    let dz_alpha =
                        (dalpha * 0.495 * st.sig_alpha * (1.0 - st.sig_alpha)) as f32;
                    let dz_beta = (dbeta * 1.65 * st.sig_beta * (1.0 - st.sig_beta)) as f32;
                    let dz_gamma =
                        (dgamma * 1.40 * st.sig_gamma * (1.0 - st.sig_gamma)) as f32;

                    dctrl[c_off] = dz_alpha;
                    dctrl[c_off + 1] = dz_beta;
                    dctrl[c_off + 2] = dz_gamma;
                    db_ctrl[h * ctrl_per_h] += dz_alpha;
                    db_ctrl[h * ctrl_per_h + 1] += dz_beta;
                    db_ctrl[h * ctrl_per_h + 2] += dz_gamma;

                    if self.use_sfda_norm_decouple {
                        for p in 0..half_hd {
                            let dz_th =
                                (dtheta[p] * PI * (1.0 - st.tanh_theta[p] * st.tanh_theta[p]))
                                    as f32;
                            dctrl[c_off + 3 + p] = dz_th;
                            db_ctrl[h * ctrl_per_h + 3 + p] += dz_th;
                        }
                    }

                    // L2 normalization backward for q and k
                    let dq_slice = l2_norm_bwd_f64(&st.q_hat, st.r_q, &dq_hat);
                    let dk_slice = l2_norm_bwd_f64(&st.k_hat, st.r_k_norm, &dk_hat);
                    for j in 0..hd {
                        dq_eff[d_off + j] = dq_slice[j] as f32;
                        dk_eff[d_off + j] = dk_slice[j] as f32;
                        dv_raw[d_off + j] = dv_vec[j] as f32;
                    }
                }
            }
        }

        // Accumulate Stiefel manifold Newton-Schulz gradients & branch mix gradients
        if self.use_dual_stiefel {
            let stride = hd * r_k;
            let mut dw1_all = vec![0.0f32; h_cnt * stride];
            let mut dw2_all = vec![0.0f32; h_cnt * stride];
            for h in 0..h_cnt {
                let dw1_h = stiefel_newton_schulz_bwd(&tape.ns_tapes1[h], &du1_heads[h]);
                let dw2_h = stiefel_newton_schulz_bwd(&tape.ns_tapes2[h], &du2_heads[h]);
                for idx in 0..stride {
                    dw1_all[h * stride + idx] = dw1_h[idx] as f32;
                    dw2_all[h * stride + idx] = dw2_h[idx] as f32;
                }
            }
            let sw1 = self.stiefel_w1.as_mut().unwrap();
            sw1.g = backend::axpy(&sw1.g, &Buf::from_slice(&dw1_all), 1.0);
            let sw2 = self.stiefel_w2.as_mut().unwrap();
            sw2.g = backend::axpy(&sw2.g, &Buf::from_slice(&dw2_all), 1.0);
            let bmix = self.branch_mix.as_mut().unwrap();
            let dmix_f32: Vec<f32> = dmix.into_iter().map(|v| v as f32).collect();
            bmix.g = backend::axpy(&bmix.g, &Buf::from_slice(&dmix_f32), 1.0);
        }

        self.b_ctrl.g = backend::axpy(&self.b_ctrl.g, &Buf::from_slice(&db_ctrl), 1.0);

        let dctrl_buf = Buf::from_slice(&dctrl);
        let dxn_from_ctrl = backend::linear_backward(
            &dctrl_buf,
            &tape.xn,
            &self.w_ctrl.w,
            &mut self.w_ctrl.g,
            rows,
            dim,
            ctrl_stride,
        );

        let dq_eff_buf = Buf::from_slice(&dq_eff);
        let dk_eff_buf = Buf::from_slice(&dk_eff);
        let (dq0, dk0) = if self.use_labor_div {
            let sc2 = self.sc2_q_w.as_mut().unwrap();
            let dq_r = sc2_qsplit_bwd(
                &dq_eff_buf,
                &tape.q0,
                &sc2.w,
                &mut sc2.g,
                batch,
                seq_len,
                dim,
            );
            let dk_r = causal_mu_h_batched_bwd(&dk_eff_buf, batch, seq_len, dim);
            (dq_r.to_vec(), dk_r.to_vec())
        } else {
            (dq_eff, dk_eff)
        };

        let mut dqkvg = vec![0.0f32; rows * 4 * dim];
        for r in 0..rows {
            let dst = r * 4 * dim;
            let src = r * dim;
            dqkvg[dst..dst + dim].copy_from_slice(&dq0[src..src + dim]);
            dqkvg[dst + dim..dst + 2 * dim].copy_from_slice(&dk0[src..src + dim]);
            dqkvg[dst + 2 * dim..dst + 3 * dim].copy_from_slice(&dv_raw[src..src + dim]);
            dqkvg[dst + 3 * dim..dst + 4 * dim].copy_from_slice(&dg_raw[src..src + dim]);
        }
        let dqkvg_buf = Buf::from_slice(&dqkvg);
        let dxn_from_qkvg = backend::linear_backward(
            &dqkvg_buf,
            &tape.xn,
            &self.w_qkvg.w,
            &mut self.w_qkvg.g,
            rows,
            dim,
            4 * dim,
        );
        let dxn_tot = backend::axpy(&dxn_from_qkvg, &dxn_from_ctrl, 1.0);
        let dx_rec = backend::rmsnorm_backward(
            &tape.x_in,
            &self.norm1.w,
            &dxn_tot,
            &mut self.norm1.g,
            rows,
            dim,
            EPS_RMS,
        );
        backend::axpy(&dh_mid, &dx_rec, 1.0)
    }
}
