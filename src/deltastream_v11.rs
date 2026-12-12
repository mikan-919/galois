//! DeltaStream v1.1 (Zenodo 25110505) — Full Architecture & Head-to-Head Galois Comparison Suite
//!
//! Reference:
//!   Altena (2026-12-12), "DeltaStream v1.1: A Three-Tier O(1)-State Sequence Architecture
//!   with Read–Think–Consolidate Iterative Depth", DOI: 10.5281/zenodo.25110505.
//!
//! Implemented Mechanisms:
//!   1. Tier 1 — DeltaFlow v1.1 (QAKS-GDN):
//!        Causal ShortConv (k=4) + SiLU, L2-normalized Q/K, QAKS interior-angle key rotation
//!        (~82.5 deg init per Theorem 10, or Dynamic SwiGLU), spectral-stable Gated DeltaNet
//!        with beta_t in (0, 2*alpha_t] (Theorem 1), strictly causal cross-layer StateFlow,
//!        per-head RMSNorm + SiLU Output Gate, and Sandwich RMSNorm.
//!   2. Tier 2 — SynapseCore (1-Step NS Elastic TTT):
//!        Chunkwise (C=16) strictly causal intra-chunk dual readout, Frobenius-normalized
//!        1-step Newton-Schulz NS_1(G_hat) = 1.5*G_hat - 0.5*G_hat*G_hat^T*G_hat (Theorem 3),
//!        and learnable Elastic Anchor W_0.
//!   3. Tier 3 — M_persist (Zero-Spill Competitive Persistent Slots):
//!        Zero-decay N_s=64 slots with chunk-level residual Top-K_w (K_w=4) extraction,
//!        occupancy-balanced competitive Top-1 STE hard writes, and O(1)-per-event
//!        reverse-time Undo-Log CUDA backward (0 B local-memory spill verified via ptxas -v).
//!   4. Y-Axis — DeltaStream-Hourglass (S=4, outer=2):
//!        Strictly causal block-4 pooling and shifted causal upsampling (Theorem 5, 0.00e0 leak).
//!   5. Z-Axis — Read–Think–Consolidate (RTC):
//!        Dual-tier immutable (S_coarse, M_persist) stationary Tied-Key W_q iterative readout
//!        with per-tier RMSNorm & scalar gates (g_S, g_M), DeltaLossController marginal-loss
//!        halting predictor, and chunk-boundary 3-signal confidence-gated Single-Commit
//!        consolidation (b_0 = -3.0, stop_grad diagnostics, 1-chunk TBPTT, Theorems 6–9).

use std::fs;
use std::time::Instant;

use crate::arch_arena::{gen_hard_mqar_batch, gen_s3_batch, iso_ffn_d, ArenaLM, LayerKind};
use crate::backend::{self, Buf, DeltaFlowV11Out, MPersistTape, DS11_SLOTS};
use crate::data::TokenShard;
use crate::model::Rng;

fn clone_buf(b: &Buf) -> Buf {
    let mut out = Buf::uninit(b.len());
    out.copy_range_from(0, b, 0, b.len());
    out
}

fn unit_l2_gamma(hd: usize) -> Buf {
    let g = 1.0f32 / (hd as f32).sqrt();
    Buf::from_slice(&vec![g; hd])
}

// =============================================================================
// Optimizer Parameter Wrapper
// =============================================================================

struct DsParam {
    w: Buf,
    g: Buf,
    m: Buf,
    v: Buf,
    wd_mult: f32,
    lr_mult: f32,
}

impl DsParam {
    fn new(w: Buf, wd_mult: f32, lr_mult: f32) -> Self {
        let n = w.len();
        Self {
            w,
            g: Buf::zeros(n),
            m: Buf::zeros(n),
            v: Buf::zeros(n),
            wd_mult,
            lr_mult,
        }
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
            lr * self.lr_mult,
            0.9,
            0.95,
            1e-8,
            wd * self.wd_mult,
            step,
            gscale,
        );
    }
}

// =============================================================================
// Three-Tier Layer Definitions & Tapes
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DsTier {
    /// Tier 1: QAKS-GDN (`qaks_mode`: 0=None, 1=Static ~82.5d interior init, 2=Dyn-SwiGLU)
    DeltaFlow { qaks_mode: u8, use_stateflow: bool },
    /// Tier 2: 1-Step Newton-Schulz Elastic TTT
    SynapseCore,
    /// Tier 3: Zero-Spill Competitive Persistent Slots (`N_s = 64, C = 16, K_w = 4`)
    MPersist { qaks_mode: u8 },
}

struct DsBlock {
    tier: DsTier,
    ffn_d: usize,
    norm1: DsParam,
    post_norm1: DsParam, // Sandwich RMSNorm post-mixer
    w_qkv: DsParam,
    conv4_w: Option<DsParam>,
    qaks_p: Option<DsParam>,
    w_a: Option<DsParam>,
    b_a: Option<DsParam>,
    w_b: Option<DsParam>, // beta (DeltaFlow) or eta (SynapseCore)
    b_b: Option<DsParam>,
    gamma_flow: Option<DsParam>,
    w0_ttt: Option<DsParam>,
    k0_slot: Option<DsParam>,
    v0_slot: Option<DsParam>,
    w_surp: Option<DsParam>,
    b_surp: Option<DsParam>,
    out_norm: DsParam,
    w_gate: DsParam,
    o_w: DsParam,
    norm2: DsParam,
    post_norm2: DsParam, // Sandwich RMSNorm post-FFN
    ffn_w1: DsParam,
    ffn_w2: DsParam,
}

enum DsTierTape {
    DeltaFlow {
        qkv_lin: Buf,
        qkv_conv: Buf,
        q_pre: Buf,
        k_pre: Buf,
        v_pre: Buf,
        q_normed: Buf,
        k_normed: Buf,
        k_eff: Option<Buf>,
        k_inv: Option<Buf>,
        gv: Option<Buf>,
        alpha: Buf,
        beta_sig: Buf,
        prev_s_ckpt: Option<Buf>,
        df_out: DeltaFlowV11Out,
        o_norm: Buf,
        g_out: Buf,
    },
    SynapseCore {
        qkv_lin: Buf,
        qkv_conv: Buf,
        q_pre: Buf,
        k_pre: Buf,
        v_pre: Buf,
        q_normed: Buf,
        k_normed: Buf,
        alpha: Buf,
        eta_sig: Buf,
        sc_out: Buf,
        w_ckpt: Buf,
        o_norm: Buf,
        g_out: Buf,
    },
    MPersist {
        q_pre: Buf,
        k_pre: Buf,
        v_pre: Buf,
        q_normed: Buf,
        k_normed: Buf,
        k_eff: Option<Buf>,
        k_inv: Option<Buf>,
        mp_out: Buf,
        mp_tape: MPersistTape,
        o_norm: Buf,
        g_out: Buf,
    },
}

struct DsBlockTape {
    rows: usize,
    batch: usize,
    seq_len: usize,
    x_in: Buf,
    h1: Buf,
    tier_tape: DsTierTape,
    o_gated: Buf,
    o_proj: Buf,
    x_mid: Buf,
    h2: Buf,
    f1: Buf,
    f_act: Buf,
    f2: Buf,
}

fn ds_tier_mixer_params(tier: DsTier, d: usize, h: usize) -> usize {
    let hd = d / h;
    let common = 2 * d + 3 * d * d + hd + 2 * d * d; // norm1+post_norm1 + w_qkv + out_norm + w_gate + o_w
    match tier {
        DsTier::DeltaFlow { qaks_mode, use_stateflow } => {
            let qp = match qaks_mode {
                1 => h,
                2 => 2 * d * h,
                _ => 0,
            };
            let sf = if use_stateflow { h } else { 0 };
            common + 12 * d + 2 * (d * h + h) + qp + sf
        }
        DsTier::SynapseCore => common + 12 * d + 2 * (d * h + h) + h * hd * hd,
        DsTier::MPersist { qaks_mode } => {
            let qp = if qaks_mode == 1 { h } else { 0 };
            common + qp + 2 * h * DS11_SLOTS * hd + 2 * h
        }
    }
}

pub fn ds_iso_ffn_d(tier: DsTier, d: usize, h: usize, target_ffn_mult: usize) -> usize {
    let hd = d / h;
    let base_total = (3 * d * d + 2 * hd + d * d) + 2 * d * (target_ffn_mult * d);
    let my_mix = ds_tier_mixer_params(tier, d, h);
    let rem = base_total.saturating_sub(my_mix);
    let raw = rem / (2 * d);
    ((raw + 15) / 16 * 16).max(d / 2).max(64)
}

fn init_conv4_identity(dim3: usize, rng: &mut Rng) -> Buf {
    let mut w = rng.normal_buf(4 * dim3, 0.02).to_vec();
    for d in 0..dim3 {
        w[d] = 1.0; // lag 0 = identity pass-through at init
    }
    Buf::from_slice(&w)
}

fn init_l2_slots(h: usize, hd: usize, rng: &mut Rng) -> Buf {
    let mut v = rng.normal_buf(h * DS11_SLOTS * hd, 0.5).to_vec();
    for sl in 0..(h * DS11_SLOTS) {
        let base = sl * hd;
        let mut n2 = 1e-8f32;
        for d in 0..hd {
            n2 += v[base + d] * v[base + d];
        }
        let inv = 1.0 / n2.sqrt();
        for d in 0..hd {
            v[base + d] *= inv;
        }
    }
    Buf::from_slice(&v)
}

impl DsBlock {
    fn new(tier: DsTier, dim: usize, n_heads: usize, n_layers: usize, ffn_d: usize, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        assert!(hd == 32 || hd == 64, "DeltaStream v1.1 requires head_dim in {{32, 64}}");
        let std_d = 1.0 / (dim as f32).sqrt();
        let std_out = std_d / (2.0 * n_layers as f32).sqrt();

        let norm1 = DsParam::new(Buf::from_slice(&vec![1.0; dim]), 0.0, 1.0);
        let post_norm1 = DsParam::new(Buf::from_slice(&vec![1.0; dim]), 0.0, 1.0);
        let w_qkv = DsParam::new(rng.normal_buf(dim * 3 * dim, std_d), 1.0, 1.0);

        let b_a_init: Vec<f32> = (0..n_heads)
            .map(|hi| 1.5 + 2.5 * (hi as f32) / (n_heads.max(2) - 1) as f32)
            .collect();

        let (conv4_w, qaks_p, w_a, b_a, w_b, b_b, gamma_flow, w0_ttt, k0_slot, v0_slot, w_surp, b_surp) = match tier {
            DsTier::DeltaFlow { qaks_mode, use_stateflow } => {
                let qp = match qaks_mode {
                    // +2.4 -> sigmoid(2.4)*90 = 82.5 deg (Theorem 10 interior rotation optimum!)
                    1 => Some(DsParam::new(Buf::from_slice(&vec![2.4f32; n_heads]), 0.0, 3.0)),
                    2 => {
                        let mut w_gv = vec![0.0f32; dim * 2 * n_heads];
                        let g_raw = rng.normal_buf(dim * n_heads, 0.05 * std_d).to_vec();
                        let v_raw = rng.normal_buf(dim * n_heads, 0.25 * std_d).to_vec();
                        for r in 0..dim {
                            for hi in 0..n_heads {
                                w_gv[r * (2 * n_heads) + hi * 2] = g_raw[r * n_heads + hi];
                                w_gv[r * (2 * n_heads) + hi * 2 + 1] = v_raw[r * n_heads + hi];
                            }
                        }
                        Some(DsParam::new(Buf::from_slice(&w_gv), 1.0, 1.0))
                    }
                    _ => None,
                };
                let gf = if use_stateflow {
                    Some(DsParam::new(Buf::from_slice(&vec![0.08f32; n_heads]), 0.0, 2.0))
                } else {
                    None
                };
                (
                    Some(DsParam::new(init_conv4_identity(3 * dim, rng), 0.0, 1.0)),
                    qp,
                    Some(DsParam::new(rng.normal_buf(dim * n_heads, 0.1 * std_d), 1.0, 1.0)),
                    Some(DsParam::new(Buf::from_slice(&b_a_init), 0.0, 1.0)),
                    Some(DsParam::new(rng.normal_buf(dim * n_heads, 0.1 * std_d), 1.0, 1.0)),
                    Some(DsParam::new(Buf::from_slice(&vec![0.0f32; n_heads]), 0.0, 1.0)),
                    gf,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            }
            DsTier::SynapseCore => {
                let mut w0_v = rng.normal_buf(n_heads * hd * hd, 0.04).to_vec();
                for hi in 0..n_heads {
                    for i in 0..hd {
                        w0_v[(hi * hd + i) * hd + i] += 0.20;
                    }
                }
                (
                    Some(DsParam::new(init_conv4_identity(3 * dim, rng), 0.0, 1.0)),
                    None,
                    Some(DsParam::new(rng.normal_buf(dim * n_heads, 0.1 * std_d), 1.0, 1.0)),
                    Some(DsParam::new(Buf::from_slice(&vec![1.5f32; n_heads]), 0.0, 1.0)),
                    Some(DsParam::new(rng.normal_buf(dim * n_heads, 0.1 * std_d), 1.0, 1.0)),
                    Some(DsParam::new(Buf::from_slice(&vec![-0.5f32; n_heads]), 0.0, 1.0)),
                    None,
                    Some(DsParam::new(Buf::from_slice(&w0_v), 1.0, 1.0)),
                    None,
                    None,
                    None,
                    None,
                )
            }
            DsTier::MPersist { qaks_mode } => {
                let qp = if qaks_mode == 1 {
                    Some(DsParam::new(Buf::from_slice(&vec![2.4f32; n_heads]), 0.0, 3.0))
                } else {
                    None
                };
                (
                    None,
                    qp,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(DsParam::new(init_l2_slots(n_heads, hd, rng), 0.0, 2.0)),
                    Some(DsParam::new(rng.normal_buf(n_heads * DS11_SLOTS * hd, 0.04), 0.0, 2.0)),
                    Some(DsParam::new(Buf::from_slice(&vec![1.0f32; n_heads]), 0.0, 2.0)),
                    Some(DsParam::new(Buf::from_slice(&vec![-0.5f32; n_heads]), 0.0, 2.0)),
                )
            }
        };

        let out_norm = DsParam::new(Buf::from_slice(&vec![1.0; hd]), 0.0, 1.0);
        let w_gate = DsParam::new(rng.normal_buf(dim * dim, std_d), 1.0, 1.0);
        let o_w = DsParam::new(rng.normal_buf(dim * dim, std_out), 1.0, 1.0);

        let norm2 = DsParam::new(Buf::from_slice(&vec![1.0; dim]), 0.0, 1.0);
        let post_norm2 = DsParam::new(Buf::from_slice(&vec![1.0; dim]), 0.0, 1.0);
        let ffn_w1 = DsParam::new(rng.normal_buf(dim * ffn_d, std_d), 1.0, 1.0);
        let ffn_w2 = DsParam::new(
            rng.normal_buf(ffn_d * dim, 1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt()),
            1.0,
            1.0,
        );

        Self {
            tier,
            ffn_d,
            norm1,
            post_norm1,
            w_qkv,
            conv4_w,
            qaks_p,
            w_a,
            b_a,
            w_b,
            b_b,
            gamma_flow,
            w0_ttt,
            k0_slot,
            v0_slot,
            w_surp,
            b_surp,
            out_norm,
            w_gate,
            o_w,
            norm2,
            post_norm2,
            ffn_w1,
            ffn_w2,
        }
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a DsParam>) {
        out.push(&self.norm1);
        out.push(&self.post_norm1);
        out.push(&self.w_qkv);
        if let Some(ref p) = self.conv4_w { out.push(p); }
        if let Some(ref p) = self.qaks_p { out.push(p); }
        if let Some(ref p) = self.w_a { out.push(p); }
        if let Some(ref p) = self.b_a { out.push(p); }
        if let Some(ref p) = self.w_b { out.push(p); }
        if let Some(ref p) = self.b_b { out.push(p); }
        if let Some(ref p) = self.gamma_flow { out.push(p); }
        if let Some(ref p) = self.w0_ttt { out.push(p); }
        if let Some(ref p) = self.k0_slot { out.push(p); }
        if let Some(ref p) = self.v0_slot { out.push(p); }
        if let Some(ref p) = self.w_surp { out.push(p); }
        if let Some(ref p) = self.b_surp { out.push(p); }
        out.push(&self.out_norm);
        out.push(&self.w_gate);
        out.push(&self.o_w);
        out.push(&self.norm2);
        out.push(&self.post_norm2);
        out.push(&self.ffn_w1);
        out.push(&self.ffn_w2);
    }

    fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut DsParam>) {
        out.push(&mut self.norm1);
        out.push(&mut self.post_norm1);
        out.push(&mut self.w_qkv);
        if let Some(ref mut p) = self.conv4_w { out.push(p); }
        if let Some(ref mut p) = self.qaks_p { out.push(p); }
        if let Some(ref mut p) = self.w_a { out.push(p); }
        if let Some(ref mut p) = self.b_a { out.push(p); }
        if let Some(ref mut p) = self.w_b { out.push(p); }
        if let Some(ref mut p) = self.b_b { out.push(p); }
        if let Some(ref mut p) = self.gamma_flow { out.push(p); }
        if let Some(ref mut p) = self.w0_ttt { out.push(p); }
        if let Some(ref mut p) = self.k0_slot { out.push(p); }
        if let Some(ref mut p) = self.v0_slot { out.push(p); }
        if let Some(ref mut p) = self.w_surp { out.push(p); }
        if let Some(ref mut p) = self.b_surp { out.push(p); }
        out.push(&mut self.out_norm);
        out.push(&mut self.w_gate);
        out.push(&mut self.o_w);
        out.push(&mut self.norm2);
        out.push(&mut self.post_norm2);
        out.push(&mut self.ffn_w1);
        out.push(&mut self.ffn_w2);
    }

    fn forward(
        &self,
        x_in: &Buf,
        prev_df_ckpt: Option<&Buf>,
        batch: usize,
        seq_len: usize,
        d: usize,
        h: usize,
        keep_tape: bool,
    ) -> (Buf, Option<Buf>, Option<DsBlockTape>) {
        let rows = batch * seq_len;
        let hd = d / h;
        let ug = unit_l2_gamma(hd);

        let h1 = backend::rmsnorm(x_in, &self.norm1.w, rows, d, 1e-6);

        let (o_gated, next_df_ckpt, tier_tape) = match self.tier {
            DsTier::DeltaFlow { qaks_mode, use_stateflow } => {
                let qkv_lin = backend::linear(&h1, &self.w_qkv.w, rows, d, 3 * d);
                let qkv_conv = backend::canon4_fwd_batched(
                    &qkv_lin,
                    &self.conv4_w.as_ref().unwrap().w,
                    batch,
                    seq_len,
                    3 * d,
                );
                let mut qkv_act = clone_buf(&qkv_conv);
                backend::silu_inplace(&mut qkv_act);
                let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv_act, rows, d);

                let q_normed = backend::rmsnorm(&q_pre, &ug, rows * h, hd, 1e-6);
                let k_normed = backend::rmsnorm(&k_pre, &ug, rows * h, hd, 1e-6);

                let (k_eff, k_inv, gv) = match qaks_mode {
                    1 => {
                        let th = &self.qaks_p.as_ref().unwrap().w;
                        let (ko, inv) = backend::ds11_qaks_shift_fwd(&k_normed, &q_normed, th, batch, seq_len, h, hd);
                        (Some(ko), Some(inv), None)
                    }
                    2 => {
                        let w_gv = &self.qaks_p.as_ref().unwrap().w;
                        let gv_buf = backend::linear(&h1, w_gv, rows, d, 2 * h);
                        let (ko, inv) = backend::ds11_qaks_swiglu_fwd(&k_normed, &q_normed, &gv_buf, batch, seq_len, h, hd);
                        (Some(ko), Some(inv), Some(gv_buf))
                    }
                    _ => (None, None, None),
                };

                let a_lin = backend::linear(&h1, &self.w_a.as_ref().unwrap().w, rows, d, h);
                let alpha = backend::sigmoid_bias(&a_lin, &self.b_a.as_ref().unwrap().w, rows, h);
                let b_lin = backend::linear(&h1, &self.w_b.as_ref().unwrap().w, rows, d, h);
                let beta_sig = backend::sigmoid_bias(&b_lin, &self.b_b.as_ref().unwrap().w, rows, h);

                let flow_prev = if use_stateflow { prev_df_ckpt } else { None };
                let flow_gamma = if use_stateflow {
                    self.gamma_flow.as_ref().map(|p| &p.w)
                } else {
                    None
                };

                let k_for_df = k_eff.as_ref().unwrap_or(&k_normed);
                let df_out = backend::ds11_deltaflow_fwd(
                    &q_normed, k_for_df, &v_pre, &alpha, &beta_sig,
                    flow_prev, flow_gamma, batch, seq_len, h, hd,
                );

                let o_norm = backend::rmsnorm(&df_out.out, &self.out_norm.w, rows * h, hd, 1e-6);
                let g_out = backend::linear(&h1, &self.w_gate.w, rows, d, d);
                let o_gated = backend::mul_silu_fwd(&o_norm, &g_out);

                let exported_ckpt = Some(clone_buf(&df_out.s_ckpt));
                let saved_prev = flow_prev.map(clone_buf);
                (
                    o_gated,
                    exported_ckpt,
                    DsTierTape::DeltaFlow {
                        qkv_lin,
                        qkv_conv,
                        q_pre,
                        k_pre,
                        v_pre,
                        q_normed,
                        k_normed,
                        k_eff,
                        k_inv,
                        gv,
                        alpha,
                        beta_sig,
                        prev_s_ckpt: saved_prev,
                        df_out,
                        o_norm,
                        g_out,
                    },
                )
            }
            DsTier::SynapseCore => {
                let qkv_lin = backend::linear(&h1, &self.w_qkv.w, rows, d, 3 * d);
                let qkv_conv = backend::canon4_fwd_batched(
                    &qkv_lin,
                    &self.conv4_w.as_ref().unwrap().w,
                    batch,
                    seq_len,
                    3 * d,
                );
                let mut qkv_act = clone_buf(&qkv_conv);
                backend::silu_inplace(&mut qkv_act);
                let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv_act, rows, d);

                let q_normed = backend::rmsnorm(&q_pre, &ug, rows * h, hd, 1e-6);
                let k_normed = backend::rmsnorm(&k_pre, &ug, rows * h, hd, 1e-6);

                let a_lin = backend::linear(&h1, &self.w_a.as_ref().unwrap().w, rows, d, h);
                let alpha = backend::sigmoid_bias(&a_lin, &self.b_a.as_ref().unwrap().w, rows, h);
                let e_lin = backend::linear(&h1, &self.w_b.as_ref().unwrap().w, rows, d, h);
                let eta_sig = backend::sigmoid_bias(&e_lin, &self.b_b.as_ref().unwrap().w, rows, h);

                let (sc_out, w_ckpt) = backend::ds11_synapse_ttt_fwd(
                    &q_normed,
                    &k_normed,
                    &v_pre,
                    &alpha,
                    &eta_sig,
                    &self.w0_ttt.as_ref().unwrap().w,
                    batch,
                    seq_len,
                    h,
                    hd,
                );

                let o_norm = backend::rmsnorm(&sc_out, &self.out_norm.w, rows * h, hd, 1e-6);
                let g_out = backend::linear(&h1, &self.w_gate.w, rows, d, d);
                let o_gated = backend::mul_silu_fwd(&o_norm, &g_out);

                // Preserve previous DeltaFlow checkpoint across interleaved non-DF layers
                let carry = prev_df_ckpt.map(clone_buf);
                (
                    o_gated,
                    carry,
                    DsTierTape::SynapseCore {
                        qkv_lin,
                        qkv_conv,
                        q_pre,
                        k_pre,
                        v_pre,
                        q_normed,
                        k_normed,
                        alpha,
                        eta_sig,
                        sc_out,
                        w_ckpt,
                        o_norm,
                        g_out,
                    },
                )
            }
            DsTier::MPersist { qaks_mode } => {
                let qkv = backend::linear(&h1, &self.w_qkv.w, rows, d, 3 * d);
                let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
                let q_normed = backend::rmsnorm(&q_pre, &ug, rows * h, hd, 1e-6);
                let k_normed = backend::rmsnorm(&k_pre, &ug, rows * h, hd, 1e-6);

                let (k_eff, k_inv) = if qaks_mode == 1 {
                    let th = &self.qaks_p.as_ref().unwrap().w;
                    let (ko, inv) = backend::ds11_qaks_shift_fwd(&k_normed, &q_normed, th, batch, seq_len, h, hd);
                    (Some(ko), Some(inv))
                } else {
                    (None, None)
                };

                let k_for_mp = k_eff.as_ref().unwrap_or(&k_normed);
                let (mp_out, mp_tape) = backend::ds11_mpersist_fwd(
                    &q_normed,
                    k_for_mp,
                    &v_pre,
                    &self.k0_slot.as_ref().unwrap().w,
                    &self.v0_slot.as_ref().unwrap().w,
                    &self.w_surp.as_ref().unwrap().w,
                    &self.b_surp.as_ref().unwrap().w,
                    None,
                    1.0,
                    batch,
                    seq_len,
                    h,
                    hd,
                );

                let o_norm = backend::rmsnorm(&mp_out, &self.out_norm.w, rows * h, hd, 1e-6);
                let g_out = backend::linear(&h1, &self.w_gate.w, rows, d, d);
                let o_gated = backend::mul_silu_fwd(&o_norm, &g_out);

                let carry = prev_df_ckpt.map(clone_buf);
                (
                    o_gated,
                    carry,
                    DsTierTape::MPersist {
                        q_pre,
                        k_pre,
                        v_pre,
                        q_normed,
                        k_normed,
                        k_eff,
                        k_inv,
                        mp_out,
                        mp_tape,
                        o_norm,
                        g_out,
                    },
                )
            }
        };

        // Sandwich RMSNorm on mixer output branch
        let o_proj = backend::linear(&o_gated, &self.o_w.w, rows, d, d);
        let o_sand = backend::rmsnorm(&o_proj, &self.post_norm1.w, rows, d, 1e-6);
        let x_mid = backend::axpy(x_in, &o_sand, 1.0);

        // Sandwich RMSNorm on FFN branch
        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, d, 1e-6);
        let f1 = backend::linear(&h2, &self.ffn_w1.w, rows, d, self.ffn_d);
        let f_act = backend::relu2(&f1);
        let f2 = backend::linear(&f_act, &self.ffn_w2.w, rows, self.ffn_d, d);
        let f_sand = backend::rmsnorm(&f2, &self.post_norm2.w, rows, d, 1e-6);
        let x_out = backend::axpy(&x_mid, &f_sand, 1.0);

        let tape = if keep_tape {
            Some(DsBlockTape {
                rows,
                batch,
                seq_len,
                x_in: clone_buf(x_in),
                h1,
                tier_tape,
                o_gated,
                o_proj,
                x_mid,
                h2,
                f1,
                f_act,
                f2,
            })
        } else {
            None
        };

        (x_out, next_df_ckpt, tape)
    }

    fn backward(
        &mut self,
        dx_out: &Buf,
        tp: &DsBlockTape,
        ds_ckpt_from_next: Option<&Buf>,
        d: usize,
        h: usize,
    ) -> (Buf, Option<Buf>) {
        let rows = tp.rows;
        let batch = tp.batch;
        let seq_len = tp.seq_len;
        let hd = d / h;
        let ug = unit_l2_gamma(hd);

        // Backward through Sandwich FFN
        let df2 = backend::rmsnorm_backward(&tp.f2, &self.post_norm2.w, dx_out, &mut self.post_norm2.g, rows, d, 1e-6);
        let df_act = backend::linear_backward(&df2, &tp.f_act, &self.ffn_w2.w, &mut self.ffn_w2.g, rows, self.ffn_d, d);
        let df1 = backend::relu2_backward(&tp.f1, &df_act);
        let dh2 = backend::linear_backward(&df1, &tp.h2, &self.ffn_w1.w, &mut self.ffn_w1.g, rows, d, self.ffn_d);
        let dx_mid_n = backend::rmsnorm_backward(&tp.x_mid, &self.norm2.w, &dh2, &mut self.norm2.g, rows, d, 1e-6);
        let dx_mid = backend::axpy(dx_out, &dx_mid_n, 1.0);

        // Backward through Sandwich Mixer projection
        let do_proj = backend::rmsnorm_backward(&tp.o_proj, &self.post_norm1.w, &dx_mid, &mut self.post_norm1.g, rows, d, 1e-6);
        let do_gated = backend::linear_backward(&do_proj, &tp.o_gated, &self.o_w.w, &mut self.o_w.g, rows, d, d);

        let (dh1, dprev_ckpt_out) = match (&self.tier, &tp.tier_tape) {
            (
                DsTier::DeltaFlow { qaks_mode, use_stateflow },
                DsTierTape::DeltaFlow {
                    qkv_lin,
                    qkv_conv,
                    q_pre,
                    k_pre,
                    v_pre,
                    q_normed,
                    k_normed,
                    k_eff,
                    k_inv,
                    gv,
                    alpha,
                    beta_sig,
                    prev_s_ckpt,
                    df_out,
                    o_norm,
                    g_out,
                },
            ) => {
                let (do_norm, dg_out) = backend::mul_silu_bwd(o_norm, g_out, &do_gated);
                let dh1_g = backend::linear_backward(&dg_out, &tp.h1, &self.w_gate.w, &mut self.w_gate.g, rows, d, d);
                let do_raw = backend::rmsnorm_backward(&df_out.out, &self.out_norm.w, &do_norm, &mut self.out_norm.g, rows * h, hd, 1e-6);

                let k_for_df = k_eff.as_ref().unwrap_or(k_normed);
                let (gf_w, gf_g) = if *use_stateflow && prev_s_ckpt.is_some() {
                    let p = self.gamma_flow.as_mut().unwrap();
                    (Some(&p.w), Some(&mut p.g))
                } else {
                    (None, None)
                };
                // Take temporary clone of gamma_flow.w to avoid simultaneous borrow
                let gf_w_clone = gf_w.map(clone_buf);
                let dgf_mut = if *use_stateflow && prev_s_ckpt.is_some() {
                    Some(&mut self.gamma_flow.as_mut().unwrap().g)
                } else {
                    let _ = gf_g;
                    None
                };

                let mut df_grads = backend::ds11_deltaflow_bwd(
                    q_normed,
                    k_for_df,
                    v_pre,
                    alpha,
                    beta_sig,
                    prev_s_ckpt.as_ref(),
                    gf_w_clone.as_ref(),
                    &df_out.s_ckpt,
                    &df_out.res_norm,
                    &do_raw,
                    None,
                    None,
                    ds_ckpt_from_next,
                    dgf_mut,
                    batch,
                    seq_len,
                    h,
                    hd,
                );

                let mut dh1_qaks = None;
                let dk_normed = match *qaks_mode {
                    1 => {
                        let th = self.qaks_p.as_mut().unwrap();
                        backend::ds11_qaks_shift_bwd_accum(
                            k_normed,
                            q_normed,
                            k_eff.as_ref().unwrap(),
                            k_inv.as_ref().unwrap(),
                            &th.w,
                            &df_grads.dk,
                            &mut df_grads.dq,
                            &mut th.g,
                            batch,
                            seq_len,
                            h,
                            hd,
                        )
                    }
                    2 => {
                        let w_gv = self.qaks_p.as_mut().unwrap();
                        let (dk, dgv) = backend::ds11_qaks_swiglu_bwd_accum(
                            k_normed,
                            q_normed,
                            k_eff.as_ref().unwrap(),
                            k_inv.as_ref().unwrap(),
                            gv.as_ref().unwrap(),
                            &df_grads.dk,
                            &mut df_grads.dq,
                            batch,
                            seq_len,
                            h,
                            hd,
                        );
                        dh1_qaks = Some(backend::linear_backward(&dgv, &tp.h1, &w_gv.w, &mut w_gv.g, rows, d, 2 * h));
                        dk
                    }
                    _ => df_grads.dk,
                };

                let da_log = backend::sigmoid_bias_bwd(
                    alpha,
                    &df_grads.dalpha_sig,
                    &mut self.b_a.as_mut().unwrap().g,
                    rows,
                    h,
                );
                let wa = self.w_a.as_mut().unwrap();
                let dh1_a = backend::linear_backward(&da_log, &tp.h1, &wa.w, &mut wa.g, rows, d, h);

                let db_log = backend::sigmoid_bias_bwd(
                    beta_sig,
                    &df_grads.dbeta_sig,
                    &mut self.b_b.as_mut().unwrap().g,
                    rows,
                    h,
                );
                let wb = self.w_b.as_mut().unwrap();
                let dh1_b = backend::linear_backward(&db_log, &tp.h1, &wb.w, &mut wb.g, rows, d, h);

                let mut dummy_g = Buf::zeros(hd);
                let dq_pre = backend::rmsnorm_backward(q_pre, &ug, &df_grads.dq, &mut dummy_g, rows * h, hd, 1e-6);
                let dk_pre = backend::rmsnorm_backward(k_pre, &ug, &dk_normed, &mut dummy_g, rows * h, hd, 1e-6);
                let dqkv_act = backend::qkv_merge(&dq_pre, &dk_pre, &df_grads.dv, rows, d);
                let dqkv_conv = backend::silu_backward(qkv_conv, &dqkv_act);
                let cw = self.conv4_w.as_mut().unwrap();
                let dqkv_lin = backend::canon4_bwd_batched(qkv_lin, &cw.w, &dqkv_conv, &mut cw.g, batch, seq_len, 3 * d);

                let mut dh1 = backend::linear_backward(&dqkv_lin, &tp.h1, &self.w_qkv.w, &mut self.w_qkv.g, rows, d, 3 * d);
                dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
                dh1 = backend::axpy(&dh1, &dh1_a, 1.0);
                dh1 = backend::axpy(&dh1, &dh1_b, 1.0);
                if let Some(ref dhq) = dh1_qaks {
                    dh1 = backend::axpy(&dh1, dhq, 1.0);
                }
                (dh1, df_grads.dprev_s_ckpt)
            }
            (
                DsTier::SynapseCore,
                DsTierTape::SynapseCore {
                    qkv_lin,
                    qkv_conv,
                    q_pre,
                    k_pre,
                    v_pre,
                    q_normed,
                    k_normed,
                    alpha,
                    eta_sig,
                    sc_out,
                    w_ckpt,
                    o_norm,
                    g_out,
                },
            ) => {
                let (do_norm, dg_out) = backend::mul_silu_bwd(o_norm, g_out, &do_gated);
                let dh1_g = backend::linear_backward(&dg_out, &tp.h1, &self.w_gate.w, &mut self.w_gate.g, rows, d, d);
                let do_raw = backend::rmsnorm_backward(sc_out, &self.out_norm.w, &do_norm, &mut self.out_norm.g, rows * h, hd, 1e-6);

                let w0_p = self.w0_ttt.as_mut().unwrap();
                let (dq_n, dk_n, dv_p, dal, det) = backend::ds11_synapse_ttt_bwd(
                    q_normed,
                    k_normed,
                    v_pre,
                    alpha,
                    eta_sig,
                    &w0_p.w,
                    w_ckpt,
                    &do_raw,
                    &mut w0_p.g,
                    batch,
                    seq_len,
                    h,
                    hd,
                );

                let da_log = backend::sigmoid_bias_bwd(alpha, &dal, &mut self.b_a.as_mut().unwrap().g, rows, h);
                let wa = self.w_a.as_mut().unwrap();
                let dh1_a = backend::linear_backward(&da_log, &tp.h1, &wa.w, &mut wa.g, rows, d, h);

                let de_log = backend::sigmoid_bias_bwd(eta_sig, &det, &mut self.b_b.as_mut().unwrap().g, rows, h);
                let wb = self.w_b.as_mut().unwrap();
                let dh1_e = backend::linear_backward(&de_log, &tp.h1, &wb.w, &mut wb.g, rows, d, h);

                let mut dummy_g = Buf::zeros(hd);
                let dq_pre = backend::rmsnorm_backward(q_pre, &ug, &dq_n, &mut dummy_g, rows * h, hd, 1e-6);
                let dk_pre = backend::rmsnorm_backward(k_pre, &ug, &dk_n, &mut dummy_g, rows * h, hd, 1e-6);
                let dqkv_act = backend::qkv_merge(&dq_pre, &dk_pre, &dv_p, rows, d);
                let dqkv_conv = backend::silu_backward(qkv_conv, &dqkv_act);
                let cw = self.conv4_w.as_mut().unwrap();
                let dqkv_lin = backend::canon4_bwd_batched(qkv_lin, &cw.w, &dqkv_conv, &mut cw.g, batch, seq_len, 3 * d);

                let mut dh1 = backend::linear_backward(&dqkv_lin, &tp.h1, &self.w_qkv.w, &mut self.w_qkv.g, rows, d, 3 * d);
                dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
                dh1 = backend::axpy(&dh1, &dh1_a, 1.0);
                dh1 = backend::axpy(&dh1, &dh1_e, 1.0);
                (dh1, ds_ckpt_from_next.map(clone_buf))
            }
            (
                DsTier::MPersist { qaks_mode },
                DsTierTape::MPersist {
                    q_pre,
                    k_pre,
                    v_pre,
                    q_normed,
                    k_normed,
                    k_eff,
                    k_inv,
                    mp_out,
                    mp_tape,
                    o_norm,
                    g_out,
                },
            ) => {
                let (do_norm, dg_out) = backend::mul_silu_bwd(o_norm, g_out, &do_gated);
                let dh1_g = backend::linear_backward(&dg_out, &tp.h1, &self.w_gate.w, &mut self.w_gate.g, rows, d, d);
                let do_raw = backend::rmsnorm_backward(mp_out, &self.out_norm.w, &do_norm, &mut self.out_norm.g, rows * h, hd, 1e-6);

                let k_for_mp = k_eff.as_ref().unwrap_or(k_normed);
                let ws_w = clone_buf(&self.w_surp.as_ref().unwrap().w);
                let bs_w = clone_buf(&self.b_surp.as_ref().unwrap().w);
                let (mut dq_n, dk_mp, dv_p) = backend::ds11_mpersist_bwd(
                    q_normed,
                    k_for_mp,
                    v_pre,
                    &ws_w,
                    &bs_w,
                    None,
                    mp_tape,
                    &do_raw,
                    None,
                    None,
                    &mut self.k0_slot.as_mut().unwrap().g,
                    &mut self.v0_slot.as_mut().unwrap().g,
                    &mut self.w_surp.as_mut().unwrap().g,
                    &mut self.b_surp.as_mut().unwrap().g,
                    1.0,
                    batch,
                    seq_len,
                    h,
                    hd,
                );

                let dk_n = if *qaks_mode == 1 {
                    let th = self.qaks_p.as_mut().unwrap();
                    backend::ds11_qaks_shift_bwd_accum(
                        k_normed,
                        q_normed,
                        k_eff.as_ref().unwrap(),
                        k_inv.as_ref().unwrap(),
                        &th.w,
                        &dk_mp,
                        &mut dq_n,
                        &mut th.g,
                        batch,
                        seq_len,
                        h,
                        hd,
                    )
                } else {
                    dk_mp
                };

                let mut dummy_g = Buf::zeros(hd);
                let dq_pre = backend::rmsnorm_backward(q_pre, &ug, &dq_n, &mut dummy_g, rows * h, hd, 1e-6);
                let dk_pre = backend::rmsnorm_backward(k_pre, &ug, &dk_n, &mut dummy_g, rows * h, hd, 1e-6);
                let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv_p, rows, d);
                let dh1_qkv = backend::linear_backward(&dqkv, &tp.h1, &self.w_qkv.w, &mut self.w_qkv.g, rows, d, 3 * d);
                let dh1 = backend::axpy(&dh1_qkv, &dh1_g, 1.0);
                (dh1, ds_ckpt_from_next.map(clone_buf))
            }
            _ => unreachable!(),
        };

        let dx_in_n = backend::rmsnorm_backward(&tp.x_in, &self.norm1.w, &dh1, &mut self.norm1.g, rows, d, 1e-6);
        let dx_in = backend::axpy(&dx_mid, &dx_in_n, 1.0);
        (dx_in, dprev_ckpt_out)
    }
}

// =============================================================================
// Y-Axis: Strictly Causal DeltaStream-Hourglass (S = 4, outer = 2, Theorem 5)
// =============================================================================

fn hourglass_downsample_s4_fwd(x: &Buf, batch: usize, seq_len: usize, d: usize) -> Buf {
    assert_eq!(seq_len % 4, 0);
    let tc = seq_len / 4;
    let src = x.to_vec();
    let mut dst = vec![0.0f32; batch * tc * d];
    for b in 0..batch {
        for m in 0..tc {
            let out_off = (b * tc + m) * d;
            for u in 0..4 {
                let in_off = (b * seq_len + (4 * m + u)) * d;
                for i in 0..d {
                    dst[out_off + i] += 0.25 * src[in_off + i];
                }
            }
        }
    }
    Buf::from_slice(&dst)
}

fn hourglass_downsample_s4_bwd(dc: &Buf, batch: usize, seq_len: usize, d: usize) -> Buf {
    let tc = seq_len / 4;
    let src = dc.to_vec();
    let mut dst = vec![0.0f32; batch * seq_len * d];
    for b in 0..batch {
        for m in 0..tc {
            let in_off = (b * tc + m) * d;
            for u in 0..4 {
                let out_off = (b * seq_len + (4 * m + u)) * d;
                for i in 0..d {
                    dst[out_off + i] = 0.25 * src[in_off + i];
                }
            }
        }
    }
    Buf::from_slice(&dst)
}

/// Lean Theorem 5 `causalUpsampleBlock(4, t)`:
///   `t >= 4 => Some(t / 4 - 1)`, `t < 4 => None (0)` -> strictly `j < (t / 4) * 4 <= t`.
fn hourglass_shifted_upsample_s4_fwd(c: &Buf, batch: usize, seq_len: usize, d: usize) -> Buf {
    let tc = seq_len / 4;
    let src = c.to_vec();
    let mut dst = vec![0.0f32; batch * seq_len * d];
    for b in 0..batch {
        for t in 4..seq_len {
            let m = t / 4 - 1;
            let in_off = (b * tc + m) * d;
            let out_off = (b * seq_len + t) * d;
            dst[out_off..out_off + d].copy_from_slice(&src[in_off..in_off + d]);
        }
    }
    Buf::from_slice(&dst)
}

fn hourglass_shifted_upsample_s4_bwd(dy: &Buf, batch: usize, seq_len: usize, d: usize) -> Buf {
    let tc = seq_len / 4;
    let src = dy.to_vec();
    let mut dst = vec![0.0f32; batch * tc * d];
    for b in 0..batch {
        for t in 4..seq_len {
            let m = t / 4 - 1;
            let in_off = (b * seq_len + t) * d;
            let out_off = (b * tc + m) * d;
            for i in 0..d {
                dst[out_off + i] += src[in_off + i];
            }
        }
    }
    Buf::from_slice(&dst)
}

// =============================================================================
// Z-Axis: Read–Think–Consolidate (RTC) Dual-Tier Immutable Tied-Key Z-Core
// =============================================================================

#[derive(Clone, Copy)]
pub struct RtcConfig {
    pub z_steps: usize,
    pub tied_wq: bool,
    pub immutable_mem: bool,
    pub dual_tier: bool,
    pub rtc_commit: bool,
    pub commit_chunk: usize,
    pub commit_bias_init: f32,
}

impl RtcConfig {
    pub fn v11_default(z_steps: usize) -> Self {
        Self {
            z_steps,
            tied_wq: true,
            immutable_mem: true,
            dual_tier: true,
            rtc_commit: false,
            commit_chunk: 16,
            commit_bias_init: -3.0, // Paper Sec 5.1 cold-start protection b_0 = -3.0
        }
    }
}

struct RtcZCore {
    cfg: RtcConfig,
    norm_mem: DsParam,
    w_q: DsParam,               // Shared Tied-Key projection W_q [d, d]
    w_k_untied: Option<DsParam>, // Only present when cfg.tied_wq == false (Table 9 ablation)
    w_v_mem: DsParam,           // Memory value projection [d, d]
    theta_mem: DsParam,         // QAKS interior key-shift angle [H]
    b_a_mem: DsParam,           // Memory retention bias [H]
    b_b_mem: DsParam,           // Memory write rate bias [H]

    // Dual-Tier persistent anchors + per-tier RMSNorm + learned scalar gates (g_S, g_M)
    k0_z: Option<DsParam>,
    v0_z: Option<DsParam>,
    ws_z: Option<DsParam>,
    bs_z: Option<DsParam>,
    norm_tier_s: DsParam,
    norm_tier_m: Option<DsParam>,
    gates_sm: DsParam, // [2]: g_S, g_M

    // Stationary Z-step working register update (no step embedding e_z!)
    norm_z: DsParam,
    w_uh: DsParam,
    w_ur: DsParam,
    b_u: DsParam,
    w_r: DsParam,

    // Outer post-projection + Sandwich RMSNorm
    w_post: DsParam,
    post_norm_z: DsParam,

    // DeltaLossController (marginal-loss halting predictor) & 3-signal Single-Commit gate
    w_halt: DsParam,     // [d, 1]
    b_halt: DsParam,     // [1]
    w_commit: DsParam,   // [4]: w1*(-dL_hat), w2*(-H_norm), w3*(||h^Z - h^0||_2), b0
    w_v_commit: DsParam, // [d, d]: projects halted h^(Z*) into Tier-B consolidated value space
}

struct RtcStepTape {
    h_in: Buf,
    hz: Buf,
    q_raw: Buf,
    q_hat: Buf,
    // Memory state used at this step (cloned only if mutable ablation; shared ref from ZCoreTape if immutable)
    mut_hz_mem: Option<Buf>,
    mut_k_raw: Option<Buf>,
    mut_k_norm: Option<Buf>,
    mut_k_eff: Option<Buf>,
    mut_k_inv: Option<Buf>,
    mut_v_mem: Option<Buf>,
    df_out: DeltaFlowV11Out,
    s_normed: Buf,
    m_raw: Option<Buf>,
    m_normed: Option<Buf>,
    r_comb: Buf,
    u_gate: Buf,
    r_proj: Buf,
}

#[allow(dead_code)]
struct RtcCommitEvent {
    chunk_idx: usize,
    end_row: usize,
    s1: f32,
    s2: f32,
    s3: f32,
    g_commit: f32,
    tag_k: Vec<f32>,  // [d] L2-normalized per head (stop_grad tag)
    h_z_sg: Vec<f32>, // [d] stop_grad halted working register h^(Z*) for 1-chunk TBPTT
    val_v: Vec<f32>,  // [d] W_v_commit * h_z_sg
}

#[allow(dead_code)]
struct RtcTape {
    batch: usize,
    seq_len: usize,
    chunk_z_schedule: Option<Vec<usize>>,
    h0: Buf,
    hz0: Buf,
    k_raw0: Buf,
    k_norm0: Buf,
    k_eff0: Buf,
    k_inv0: Buf,
    v_mem0: Buf,
    al_mem: Buf,
    be_mem: Buf,
    mp_base_out: Option<Buf>,
    mp_base_tape: Option<MPersistTape>,
    steps: Vec<RtcStepTape>,
    commits: Vec<RtcCommitEvent>,
    h_final: Buf,
    z_proj: Buf,
}

/// Pure causal read-only query against chunk-boundary committed RTC slots (`rtcReadableCommitBlock`):
/// Token `(b, t)` in chunk `c = t / commit_chunk` reads ONLY committed entries from chunks `b_c < c`
/// (`future_leak == 0.0000e0` per Lean Theorem 8!).
fn rtc_commit_readout_fwd(
    q_hat: &Buf,
    commits: &[RtcCommitEvent],
    batch: usize,
    seq_len: usize,
    h: usize,
    hd: usize,
    commit_chunk: usize,
) -> Buf {
    let d = h * hd;
    if commits.is_empty() {
        return Buf::zeros(batch * seq_len * d);
    }
    let qv = q_hat.to_vec();
    let mut out = vec![0.0f32; batch * seq_len * d];
    let scale = 8.0f32;
    let null_logit = 3.0f32;
    let n_cc = (seq_len + commit_chunk - 1) / commit_chunk;

    for b in 0..batch {
        for t in 0..seq_len {
            let cur_c = t / commit_chunk;
            if cur_c == 0 {
                continue;
            }
            let row = b * seq_len + t;
            for hi in 0..h {
                let q_off = row * d + hi * hd;
                // Collect commits for batch `b` with `chunk_idx < cur_c`
                let base_ev = b * n_cc;
                let avail = cur_c.min(n_cc);
                let mut scores = Vec::with_capacity(avail);
                let mut mx = f32::NEG_INFINITY;
                for cc in 0..avail {
                    let idx = base_ev + cc;
                    if idx < commits.len() && commits[idx].g_commit > 0.0 {
                        let tk = &commits[idx].tag_k[hi * hd..(hi + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qv[q_off + j] * tk[j];
                        }
                        let sc = dot * scale;
                        if sc > mx {
                            mx = sc;
                        }
                        scores.push((idx, sc));
                    }
                }
                if scores.is_empty() {
                    continue;
                }
                // Null anchor at cosine = 0.375 (logit 3.0) so unit-L2 tag matches sharpen cleanly while non-matches vanish
                let mx_all = mx.max(null_logit);
                let mut sum_e = (null_logit - mx_all).exp();
                for &(_, sc) in &scores {
                    sum_e += (sc - mx_all).exp();
                }
                for &(idx, sc) in &scores {
                    let w = (sc - mx_all).exp() / sum_e;
                    let gc = commits[idx].g_commit;
                    let vv = &commits[idx].val_v[hi * hd..(hi + 1) * hd];
                    for j in 0..hd {
                        out[q_off + j] += w * gc * vv[j];
                    }
                }
            }
        }
    }
    Buf::from_slice(&out)
}

fn rtc_commit_readout_bwd(
    q_hat: &Buf,
    commits: &[RtcCommitEvent],
    dout: &Buf,
    dw_commit: &mut [f32; 4],
    dval_commits: &mut [Vec<f32>],
    batch: usize,
    seq_len: usize,
    h: usize,
    hd: usize,
    commit_chunk: usize,
) -> Buf {
    let d = h * hd;
    if commits.is_empty() {
        return Buf::zeros(batch * seq_len * d);
    }
    let qv = q_hat.to_vec();
    let dov = dout.to_vec();
    let mut dq = vec![0.0f32; batch * seq_len * d];
    let scale = 8.0f32;
    let null_logit = 3.0f32;
    let n_cc = (seq_len + commit_chunk - 1) / commit_chunk;

    for b in 0..batch {
        for t in 0..seq_len {
            let cur_c = t / commit_chunk;
            if cur_c == 0 {
                continue;
            }
            let row = b * seq_len + t;
            for hi in 0..h {
                let q_off = row * d + hi * hd;
                let base_ev = b * n_cc;
                let avail = cur_c.min(n_cc);
                let mut scores = Vec::with_capacity(avail);
                let mut mx = null_logit;
                for cc in 0..avail {
                    let idx = base_ev + cc;
                    if idx < commits.len() && commits[idx].g_commit > 0.0 {
                        let tk = &commits[idx].tag_k[hi * hd..(hi + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qv[q_off + j] * tk[j];
                        }
                        let sc = dot * scale;
                        if sc > mx {
                            mx = sc;
                        }
                        scores.push((idx, sc));
                    }
                }
                if scores.is_empty() {
                    continue;
                }
                let mut sum_e = (null_logit - mx).exp();
                for &(_, sc) in &scores {
                    sum_e += (sc - mx).exp();
                }
                let mut weights = Vec::with_capacity(scores.len());
                let mut dw_list = Vec::with_capacity(scores.len());
                let mut dot_w_dw = 0.0f32;
                for &(idx, sc) in &scores {
                    let w = (sc - mx).exp() / sum_e;
                    let gc = commits[idx].g_commit;
                    let vv = &commits[idx].val_v[hi * hd..(hi + 1) * hd];
                    let mut d_w = 0.0f32;
                    let mut d_gc = 0.0f32;
                    for j in 0..hd {
                        let dy = dov[q_off + j];
                        d_w += dy * gc * vv[j];
                        d_gc += dy * w * vv[j];
                        dval_commits[idx][hi * hd + j] += dy * w * gc;
                    }
                    let dz_c = d_gc * gc * (1.0 - gc);
                    dw_commit[0] += dz_c * commits[idx].s1;
                    dw_commit[1] += dz_c * commits[idx].s2;
                    dw_commit[2] += dz_c * commits[idx].s3;
                    dw_commit[3] += dz_c;
                    dot_w_dw += w * d_w;
                    weights.push((idx, w));
                    dw_list.push(d_w);
                }
                for ((idx, w), d_w) in weights.into_iter().zip(dw_list.into_iter()) {
                    let dsc = w * (d_w - dot_w_dw) * scale;
                    let tk = &commits[idx].tag_k[hi * hd..(hi + 1) * hd];
                    for j in 0..hd {
                        dq[q_off + j] += dsc * tk[j];
                    }
                }
            }
        }
    }
    Buf::from_slice(&dq)
}

impl RtcZCore {
    fn new(cfg: RtcConfig, d: usize, h: usize, rng: &mut Rng) -> Self {
        let hd = d / h;
        let std_d = 1.0 / (d as f32).sqrt();
        let w_k_untied = if cfg.tied_wq {
            None
        } else {
            Some(DsParam::new(rng.normal_buf(d * d, std_d), 1.0, 1.0))
        };
        let (k0_z, v0_z, ws_z, bs_z, norm_tier_m) = if cfg.dual_tier {
            (
                Some(DsParam::new(init_l2_slots(h, hd, rng), 0.0, 2.0)),
                Some(DsParam::new(rng.normal_buf(h * DS11_SLOTS * hd, 0.04), 0.0, 2.0)),
                Some(DsParam::new(Buf::from_slice(&vec![1.0f32; h]), 0.0, 2.0)),
                Some(DsParam::new(Buf::from_slice(&vec![-0.3f32; h]), 0.0, 2.0)),
                Some(DsParam::new(Buf::from_slice(&vec![1.0f32; d]), 0.0, 1.0)),
            )
        } else {
            (None, None, None, None, None)
        };
        let gates_init = if cfg.dual_tier { vec![0.75f32, 0.45f32] } else { vec![1.0f32, 0.0f32] };
        Self {
            cfg,
            norm_mem: DsParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            w_q: DsParam::new(rng.normal_buf(d * d, std_d), 1.0, 1.0),
            w_k_untied,
            w_v_mem: DsParam::new(rng.normal_buf(d * d, std_d), 1.0, 1.0),
            // +2.8 -> ~84.8 deg QAKS shift so adjacent (u, f(u)) pairs bind cleanly into S_coarse
            theta_mem: DsParam::new(Buf::from_slice(&vec![2.8f32; h]), 0.0, 3.0),
            b_a_mem: DsParam::new(Buf::from_slice(&vec![4.2f32; h]), 0.0, 1.0), // alpha ~ 0.985
            b_b_mem: DsParam::new(Buf::from_slice(&vec![0.0f32; h]), 0.0, 1.0), // beta = 2*alpha*0.5 ~ 0.985
            k0_z,
            v0_z,
            ws_z,
            bs_z,
            norm_tier_s: DsParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            norm_tier_m,
            gates_sm: DsParam::new(Buf::from_slice(&gates_init), 0.0, 2.0),
            norm_z: DsParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            w_uh: DsParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            w_ur: DsParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            b_u: DsParam::new(Buf::from_slice(&vec![0.5f32; d]), 0.0, 1.0),
            w_r: DsParam::new(rng.normal_buf(d * d, std_d), 1.0, 1.0),
            w_post: DsParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            post_norm_z: DsParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            w_halt: DsParam::new(rng.normal_buf(d, 0.1 * std_d), 0.0, 2.0),
            b_halt: DsParam::new(Buf::from_slice(&[0.2f32]), 0.0, 2.0),
            w_commit: DsParam::new(
                Buf::from_slice(&[1.0f32, 1.0f32, 1.5f32, cfg.commit_bias_init]),
                0.0,
                3.0,
            ),
            w_v_commit: DsParam::new(rng.normal_buf(d * d, std_d), 1.0, 2.0),
        }
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a DsParam>) {
        out.push(&self.norm_mem);
        out.push(&self.w_q);
        if let Some(ref p) = self.w_k_untied { out.push(p); }
        out.push(&self.w_v_mem);
        out.push(&self.theta_mem);
        out.push(&self.b_a_mem);
        out.push(&self.b_b_mem);
        if let Some(ref p) = self.k0_z { out.push(p); }
        if let Some(ref p) = self.v0_z { out.push(p); }
        if let Some(ref p) = self.ws_z { out.push(p); }
        if let Some(ref p) = self.bs_z { out.push(p); }
        out.push(&self.norm_tier_s);
        if let Some(ref p) = self.norm_tier_m { out.push(p); }
        out.push(&self.gates_sm);
        out.push(&self.norm_z);
        out.push(&self.w_uh);
        out.push(&self.w_ur);
        out.push(&self.b_u);
        out.push(&self.w_r);
        out.push(&self.w_post);
        out.push(&self.post_norm_z);
        out.push(&self.w_halt);
        out.push(&self.b_halt);
        out.push(&self.w_commit);
        out.push(&self.w_v_commit);
    }

    fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut DsParam>) {
        out.push(&mut self.norm_mem);
        out.push(&mut self.w_q);
        if let Some(ref mut p) = self.w_k_untied { out.push(p); }
        out.push(&mut self.w_v_mem);
        out.push(&mut self.theta_mem);
        out.push(&mut self.b_a_mem);
        out.push(&mut self.b_b_mem);
        if let Some(ref mut p) = self.k0_z { out.push(p); }
        if let Some(ref mut p) = self.v0_z { out.push(p); }
        if let Some(ref mut p) = self.ws_z { out.push(p); }
        if let Some(ref mut p) = self.bs_z { out.push(p); }
        out.push(&mut self.norm_tier_s);
        if let Some(ref mut p) = self.norm_tier_m { out.push(p); }
        out.push(&mut self.gates_sm);
        out.push(&mut self.norm_z);
        out.push(&mut self.w_uh);
        out.push(&mut self.w_ur);
        out.push(&mut self.b_u);
        out.push(&mut self.w_r);
        out.push(&mut self.w_post);
        out.push(&mut self.post_norm_z);
        out.push(&mut self.w_halt);
        out.push(&mut self.b_halt);
        out.push(&mut self.w_commit);
        out.push(&mut self.w_v_commit);
    }

    fn predict_delta_loss(&self, h_z: &Buf, rows: usize, d: usize) -> Vec<f32> {
        let raw = backend::linear(h_z, &self.w_halt.w, rows, d, 1).to_vec();
        let b0 = self.b_halt.w.to_vec()[0];
        raw.into_iter()
            .map(|v| {
                let z = v + b0;
                if z > 20.0 { z } else { (1.0 + z.exp()).ln() }
            })
            .collect()
    }

    fn forward(
        &self,
        h0: &Buf,
        batch: usize,
        seq_len: usize,
        d: usize,
        h: usize,
        z_override: Option<usize>,
        chunk_z_schedule: Option<&[usize]>, // optional per-commit-chunk Z* schedule (e.g. [4, 1] for RTC memoization test!)
        keep_tape: bool,
    ) -> (Buf, Option<RtcTape>) {
        let z_steps = z_override.unwrap_or(self.cfg.z_steps);
        if z_steps == 0 {
            return (clone_buf(h0), None);
        }
        let rows = batch * seq_len;
        let hd = d / h;
        let ug = unit_l2_gamma(hd);

        // 1. Build immutable memory (S_coarse, M_persist) once from clean h0
        let hz0 = backend::rmsnorm(h0, &self.norm_mem.w, rows, d, 1e-6);
        let wk_ref = if self.cfg.tied_wq {
            &self.w_q.w
        } else {
            &self.w_k_untied.as_ref().unwrap().w
        };
        let k_raw0 = backend::linear(&hz0, wk_ref, rows, d, d);
        let k_norm0 = backend::rmsnorm(&k_raw0, &ug, rows * h, hd, 1e-6);
        let (k_eff0, k_inv0) = backend::ds11_qaks_shift_fwd(
            &k_norm0, &k_norm0, &self.theta_mem.w, batch, seq_len, h, hd,
        );
        let v_mem0 = backend::linear(&hz0, &self.w_v_mem.w, rows, d, d);

        let zeros_rh = Buf::zeros(rows * h);
        let al_mem = backend::sigmoid_bias(&zeros_rh, &self.b_a_mem.w, rows, h);
        let be_mem = backend::sigmoid_bias(&zeros_rh, &self.b_b_mem.w, rows, h);

        let (mp_base_out, mp_base_tape) = if self.cfg.dual_tier {
            let (mo, mt) = backend::ds11_mpersist_fwd(
                &k_norm0,
                &k_eff0,
                &v_mem0,
                &self.k0_z.as_ref().unwrap().w,
                &self.v0_z.as_ref().unwrap().w,
                &self.ws_z.as_ref().unwrap().w,
                &self.bs_z.as_ref().unwrap().w,
                None,
                1.0,
                batch,
                seq_len,
                h,
                hd,
            );
            (Some(mo), Some(mt))
        } else {
            (None, None)
        };

        let gsm = self.gates_sm.w.to_vec();
        let g_s = gsm[0];
        let g_m = if self.cfg.dual_tier { gsm[1] } else { 0.0 };

        // Precompute RTC commit events if rtc_commit is enabled and z_steps >= 2 (or chunk_z_schedule provided)
        // Two-pass causal chunk simulation when rtc_commit is enabled:
        //   Chunk c runs up to z_c, commits (tag_c, val_c) at end of chunk c if z_c >= 2,
        //   making it strictly readable to chunks c' > c (`rtcReadableCommitBlock`).
        let cc_len = self.cfg.commit_chunk.max(4);
        let n_cc = (seq_len + cc_len - 1) / cc_len;
        let mut commits: Vec<RtcCommitEvent> = Vec::new();

        if self.cfg.rtc_commit && self.cfg.dual_tier && n_cc >= 2 {
            // Initialize empty slots for (b, cc)
            let wc = self.w_commit.w.to_vec();
            let h0_vec = h0.to_vec();
            // Run causal chunk-by-chunk forward to populate strictly causal chunk-boundary commits
            // Note: because commit_readout for chunk `cc` only reads `chunk_idx < cc`, we can
            // populate `commits` chunk-by-chunk for `cc = 0 .. n_cc - 1`!
            for _ in 0..(batch * n_cc) {
                commits.push(RtcCommitEvent {
                    chunk_idx: 0,
                    end_row: 0,
                    s1: 0.0,
                    s2: 0.0,
                    s3: 0.0,
                    g_commit: 0.0,
                    tag_k: vec![0.0; d],
                    h_z_sg: vec![0.0; d],
                    val_v: vec![0.0; d],
                });
            }
            for cc in 0..(n_cc - 1) {
                let z_cc = chunk_z_schedule
                    .and_then(|sch| sch.get(cc).copied())
                    .unwrap_or(z_steps);
                if z_cc < 2 {
                    continue;
                }
                let mut h_cur = clone_buf(h0);
                let mut q1_vec = Vec::new();
                for z in 1..=z_cc {
                    let hz = backend::rmsnorm(&h_cur, &self.norm_z.w, rows, d, 1e-6);
                    let q_raw = backend::linear(&hz, &self.w_q.w, rows, d, d);
                    let q_hat = backend::rmsnorm(&q_raw, &ug, rows * h, hd, 1e-6);
                    if z == 1 {
                        q1_vec = q_hat.to_vec();
                    }
                    let df_z = backend::ds11_deltaflow_fwd(
                        &q_hat, &k_eff0, &v_mem0, &al_mem, &be_mem, None, None, batch, seq_len, h, hd,
                    );
                    let s_n = backend::rmsnorm(&df_z.out, &self.norm_tier_s.w, rows, d, 1e-6);
                    let c_ro = rtc_commit_readout_fwd(&q_hat, &commits, batch, seq_len, h, hd, cc_len);
                    let m_sum = backend::axpy(mp_base_out.as_ref().unwrap(), &c_ro, 1.0);
                    let m_n = backend::rmsnorm(&m_sum, &self.norm_tier_m.as_ref().unwrap().w, rows, d, 1e-6);
                    let mut r_c = Buf::zeros(rows * d);
                    r_c = backend::axpy(&r_c, &s_n, g_s);
                    r_c = backend::axpy(&r_c, &m_n, g_m);

                    let uh = backend::linear(&h_cur, &self.w_uh.w, rows, d, d);
                    let ur = backend::linear(&r_c, &self.w_ur.w, rows, d, d);
                    let u_pre = backend::axpy(&uh, &ur, 1.0);
                    let u_gate = backend::sigmoid_bias(&u_pre, &self.b_u.w, rows, d);
                    let r_proj = backend::linear(&r_c, &self.w_r.w, rows, d, d);
                    let h_next_c = gated_lerp_fwd(&h_cur, &r_proj, &u_gate);
                    h_cur = if let Some(sch) = chunk_z_schedule {
                        mask_halted_chunks(&h_cur, &h_next_c, sch, z, batch, seq_len, cc_len, d)
                    } else {
                        h_next_c
                    };
                }
                let dl_pred = self.predict_delta_loss(&h_cur, rows, d);
                let v_comm_all = backend::linear(&h_cur, &self.w_v_commit.w, rows, d, d).to_vec();
                let h_cur_vec = h_cur.to_vec();

                for b in 0..batch {
                    let t_end = ((cc + 1) * cc_len - 1).min(seq_len - 1);
                    let end_row = b * seq_len + t_end;
                    let s1 = -dl_pred[end_row];
                    // Normalized L2 energy dispersion proxy for predictive certainty
                    let mut disp2 = 0.0f32;
                    let mut energy2 = 1e-6f32;
                    for j in 0..d {
                        let hj = h_cur_vec[end_row * d + j];
                        let diff = hj - h0_vec[end_row * d + j];
                        disp2 += diff * diff;
                        energy2 += hj * hj;
                    }
                    let s2 = -(1.0 / (energy2 / d as f32).sqrt()).min(2.0);
                    let s3 = (disp2 / d as f32).sqrt();
                    let logit_c = wc[0] * s1 + wc[1] * s2 + wc[2] * s3 + wc[3];
                    let g_c = 1.0 / (1.0 + (-logit_c).exp());
                    let idx = b * n_cc + cc;
                    commits[idx] = RtcCommitEvent {
                        chunk_idx: cc,
                        end_row,
                        s1,
                        s2,
                        s3,
                        g_commit: g_c,
                        tag_k: q1_vec[end_row * d..(end_row + 1) * d].to_vec(),
                        h_z_sg: h_cur_vec[end_row * d..(end_row + 1) * d].to_vec(),
                        val_v: v_comm_all[end_row * d..(end_row + 1) * d].to_vec(),
                    };
                }
            }
        }

        // 2. Main Z-iteration loop (recording full analytical tape)
        let mut h_cur = clone_buf(h0);
        let mut steps = if keep_tape { Vec::with_capacity(z_steps) } else { Vec::new() };

        // Optional per-token halting mask if chunk_z_schedule specifies different Z per chunk
        for z in 1..=z_steps {
            let h_in = clone_buf(&h_cur);
            let hz = backend::rmsnorm(&h_in, &self.norm_z.w, rows, d, 1e-6);
            let q_raw = backend::linear(&hz, &self.w_q.w, rows, d, d);
            let q_hat = backend::rmsnorm(&q_raw, &ug, rows * h, hd, 1e-6);

            let (df_out, mut_hz_mem, mut_k_raw, mut_k_norm, mut_k_eff, mut_k_inv, mut_v_mem) =
                if self.cfg.immutable_mem || z == 1 {
                    let dfo = backend::ds11_deltaflow_fwd(
                        &q_hat, &k_eff0, &v_mem0, &al_mem, &be_mem, None, None, batch, seq_len, h, hd,
                    );
                    (dfo, None, None, None, None, None, None)
                } else {
                    // Table 9 ablation cell: Recomputed / Mutable S from current h_{z-1}
                    let hzm = backend::rmsnorm(&h_in, &self.norm_mem.w, rows, d, 1e-6);
                    let kr = backend::linear(&hzm, wk_ref, rows, d, d);
                    let kn = backend::rmsnorm(&kr, &ug, rows * h, hd, 1e-6);
                    let (ke, ki) = backend::ds11_qaks_shift_fwd(
                        &kn, &kn, &self.theta_mem.w, batch, seq_len, h, hd,
                    );
                    let vm = backend::linear(&hzm, &self.w_v_mem.w, rows, d, d);
                    let dfo = backend::ds11_deltaflow_fwd(
                        &q_hat, &ke, &vm, &al_mem, &be_mem, None, None, batch, seq_len, h, hd,
                    );
                    (dfo, Some(hzm), Some(kr), Some(kn), Some(ke), Some(ki), Some(vm))
                };

            let s_normed = backend::rmsnorm(&df_out.out, &self.norm_tier_s.w, rows, d, 1e-6);
            let (m_raw, m_normed, r_comb) = if self.cfg.dual_tier {
                let c_ro = rtc_commit_readout_fwd(&q_hat, &commits, batch, seq_len, h, hd, cc_len);
                let mr = backend::axpy(mp_base_out.as_ref().unwrap(), &c_ro, 1.0);
                let mn = backend::rmsnorm(&mr, &self.norm_tier_m.as_ref().unwrap().w, rows, d, 1e-6);
                let mut rc = Buf::zeros(rows * d);
                rc = backend::axpy(&rc, &s_normed, g_s);
                rc = backend::axpy(&rc, &mn, g_m);
                (Some(mr), Some(mn), rc)
            } else {
                let mut rc = Buf::zeros(rows * d);
                rc = backend::axpy(&rc, &s_normed, g_s);
                (None, None, rc)
            };

            let uh = backend::linear(&h_in, &self.w_uh.w, rows, d, d);
            let ur = backend::linear(&r_comb, &self.w_ur.w, rows, d, d);
            let u_pre = backend::axpy(&uh, &ur, 1.0);
            let u_gate = backend::sigmoid_bias(&u_pre, &self.b_u.w, rows, d);
            let r_proj = backend::linear(&r_comb, &self.w_r.w, rows, d, d);
            let mut h_next = gated_lerp_fwd(&h_in, &r_proj, &u_gate);

            if let Some(sch) = chunk_z_schedule {
                h_next = mask_halted_chunks(&h_in, &h_next, sch, z, batch, seq_len, cc_len, d);
            }

            if keep_tape {
                steps.push(RtcStepTape {
                    h_in,
                    hz,
                    q_raw,
                    q_hat,
                    mut_hz_mem,
                    mut_k_raw,
                    mut_k_norm,
                    mut_k_eff,
                    mut_k_inv,
                    mut_v_mem,
                    df_out,
                    s_normed,
                    m_raw,
                    m_normed,
                    r_comb,
                    u_gate,
                    r_proj,
                });
            }
            h_cur = h_next;
        }

        let z_proj = backend::linear(&h_cur, &self.w_post.w, rows, d, d);
        let z_sand = backend::rmsnorm(&z_proj, &self.post_norm_z.w, rows, d, 1e-6);
        let x_out = backend::axpy(h0, &z_sand, 1.0);

        let tape = if keep_tape {
            Some(RtcTape {
                batch,
                seq_len,
                chunk_z_schedule: chunk_z_schedule.map(|s| s.to_vec()),
                h0: clone_buf(h0),
                hz0,
                k_raw0,
                k_norm0,
                k_eff0,
                k_inv0,
                v_mem0,
                al_mem,
                be_mem,
                mp_base_out,
                mp_base_tape,
                steps,
                commits,
                h_final: h_cur,
                z_proj,
            })
        } else {
            None
        };

        (x_out, tape)
    }

    fn backward(&mut self, dx_out: &Buf, tp: &RtcTape, d: usize, h: usize) -> Buf {
        let batch = tp.batch;
        let seq_len = tp.seq_len;
        let rows = batch * seq_len;
        let hd = d / h;
        let ug = unit_l2_gamma(hd);
        let cc_len = self.cfg.commit_chunk.max(4);

        let dz_proj = backend::rmsnorm_backward(
            &tp.z_proj, &self.post_norm_z.w, dx_out, &mut self.post_norm_z.g, rows, d, 1e-6,
        );
        let mut dh = backend::linear_backward(&dz_proj, &tp.h_final, &self.w_post.w, &mut self.w_post.g, rows, d, d);

        let gsm = self.gates_sm.w.to_vec();
        let g_s = gsm[0];
        let g_m = if self.cfg.dual_tier { gsm[1] } else { 0.0 };
        let mut dg_s_acc = 0.0f32;
        let mut dg_m_acc = 0.0f32;

        let mut dk_eff0_acc = Buf::zeros(rows * d);
        let mut dv_mem0_acc = Buf::zeros(rows * d);
        let mut dal_mem_acc = Buf::zeros(rows * h);
        let mut dbe_mem_acc = Buf::zeros(rows * h);
        let mut dmp_base_acc = if self.cfg.dual_tier { Some(Buf::zeros(rows * d)) } else { None };

        let mut dw_commit_acc = [0.0f32; 4];
        let mut dval_commits: Vec<Vec<f32>> = tp.commits.iter().map(|_| vec![0.0f32; d]).collect();

        for (step_idx, st) in tp.steps.iter().enumerate().rev() {
            let z = step_idx + 1;
            let dh_halted_saved = if let Some(ref sch) = tp.chunk_z_schedule {
                let saved = dh.to_vec();
                let mut active = saved.clone();
                for b in 0..batch {
                    for t in 0..seq_len {
                        let cc = t / cc_len;
                        let z_lim = sch.get(cc).copied().unwrap_or(z);
                        if z > z_lim {
                            let off = (b * seq_len + t) * d;
                            for j in 0..d {
                                active[off + j] = 0.0;
                            }
                        }
                    }
                }
                dh = Buf::from_slice(&active);
                Some(saved)
            } else {
                None
            };

            let (dh_lerp, dr_proj, du_gate) = gated_lerp_bwd(&st.h_in, &st.r_proj, &st.u_gate, &dh);
            let dr_from_proj = backend::linear_backward(&dr_proj, &st.r_comb, &self.w_r.w, &mut self.w_r.g, rows, d, d);
            let du_pre = backend::sigmoid_bias_bwd(&st.u_gate, &du_gate, &mut self.b_u.g, rows, d);
            let dh_from_u = backend::linear_backward(&du_pre, &st.h_in, &self.w_uh.w, &mut self.w_uh.g, rows, d, d);
            let dr_from_u = backend::linear_backward(&du_pre, &st.r_comb, &self.w_ur.w, &mut self.w_ur.g, rows, d, d);
            let dr_comb = backend::axpy(&dr_from_proj, &dr_from_u, 1.0);

            dg_s_acc += inner_prod(&dr_comb, &st.s_normed);
            let mut ds_normed = Buf::zeros(rows * d);
            ds_normed = backend::axpy(&ds_normed, &dr_comb, g_s);
            let ddf_out = backend::rmsnorm_backward(
                &st.df_out.out, &self.norm_tier_s.w, &ds_normed, &mut self.norm_tier_s.g, rows, d, 1e-6,
            );

            let mut dq_hat_extra = Buf::zeros(rows * d);
            if self.cfg.dual_tier {
                let mn = st.m_normed.as_ref().unwrap();
                dg_m_acc += inner_prod(&dr_comb, mn);
                let mut dm_normed = Buf::zeros(rows * d);
                dm_normed = backend::axpy(&dm_normed, &dr_comb, g_m);
                let ntm = self.norm_tier_m.as_mut().unwrap();
                let dm_raw = backend::rmsnorm_backward(
                    st.m_raw.as_ref().unwrap(), &ntm.w, &dm_normed, &mut ntm.g, rows, d, 1e-6,
                );
                if let Some(ref mut dmp) = dmp_base_acc {
                    *dmp = backend::axpy(dmp, &dm_raw, 1.0);
                }
                if !tp.commits.is_empty() {
                    let dq_c = rtc_commit_readout_bwd(
                        &st.q_hat,
                        &tp.commits,
                        &dm_raw,
                        &mut dw_commit_acc,
                        &mut dval_commits,
                        batch,
                        seq_len,
                        h,
                        hd,
                        cc_len,
                    );
                    dq_hat_extra = backend::axpy(&dq_hat_extra, &dq_c, 1.0);
                }
            }

            let mut dh_mut_mem = None;
            let dq_hat = if self.cfg.immutable_mem || z == 1 {
                let grads = backend::ds11_deltaflow_bwd(
                    &st.q_hat, &tp.k_eff0, &tp.v_mem0, &tp.al_mem, &tp.be_mem,
                    None, None, &st.df_out.s_ckpt, &st.df_out.res_norm,
                    &ddf_out, None, None, None, None, batch, seq_len, h, hd,
                );
                dk_eff0_acc = backend::axpy(&dk_eff0_acc, &grads.dk, 1.0);
                dv_mem0_acc = backend::axpy(&dv_mem0_acc, &grads.dv, 1.0);
                dal_mem_acc = backend::axpy(&dal_mem_acc, &grads.dalpha_sig, 1.0);
                dbe_mem_acc = backend::axpy(&dbe_mem_acc, &grads.dbeta_sig, 1.0);
                backend::axpy(&grads.dq, &dq_hat_extra, 1.0)
            } else {
                let ke = st.mut_k_eff.as_ref().unwrap();
                let ki = st.mut_k_inv.as_ref().unwrap();
                let kn = st.mut_k_norm.as_ref().unwrap();
                let kr = st.mut_k_raw.as_ref().unwrap();
                let vm = st.mut_v_mem.as_ref().unwrap();
                let hzm = st.mut_hz_mem.as_ref().unwrap();
                let grads = backend::ds11_deltaflow_bwd(
                    &st.q_hat, ke, vm, &tp.al_mem, &tp.be_mem,
                    None, None, &st.df_out.s_ckpt, &st.df_out.res_norm,
                    &ddf_out, None, None, None, None, batch, seq_len, h, hd,
                );
                dal_mem_acc = backend::axpy(&dal_mem_acc, &grads.dalpha_sig, 1.0);
                dbe_mem_acc = backend::axpy(&dbe_mem_acc, &grads.dbeta_sig, 1.0);

                let mut dkn_q = Buf::zeros(rows * d);
                let dkn_k = backend::ds11_qaks_shift_bwd_accum(
                    kn, kn, ke, ki, &self.theta_mem.w, &grads.dk,
                    &mut dkn_q, &mut self.theta_mem.g, batch, seq_len, h, hd,
                );
                let dkn = backend::axpy(&dkn_k, &dkn_q, 1.0);
                let mut dummy_g = Buf::zeros(hd);
                let dkr = backend::rmsnorm_backward(kr, &ug, &dkn, &mut dummy_g, rows * h, hd, 1e-6);
                let dhzm_k = if self.cfg.tied_wq {
                    backend::linear_backward(&dkr, hzm, &self.w_q.w, &mut self.w_q.g, rows, d, d)
                } else {
                    let wk = self.w_k_untied.as_mut().unwrap();
                    backend::linear_backward(&dkr, hzm, &wk.w, &mut wk.g, rows, d, d)
                };
                let dhzm_v = backend::linear_backward(&grads.dv, hzm, &self.w_v_mem.w, &mut self.w_v_mem.g, rows, d, d);
                let dhzm = backend::axpy(&dhzm_k, &dhzm_v, 1.0);
                dh_mut_mem = Some(backend::rmsnorm_backward(
                    &st.h_in, &self.norm_mem.w, &dhzm, &mut self.norm_mem.g, rows, d, 1e-6,
                ));
                backend::axpy(&grads.dq, &dq_hat_extra, 1.0)
            };

            let mut dummy_g = Buf::zeros(hd);
            let dq_raw = backend::rmsnorm_backward(&st.q_raw, &ug, &dq_hat, &mut dummy_g, rows * h, hd, 1e-6);
            let dhz = backend::linear_backward(&dq_raw, &st.hz, &self.w_q.w, &mut self.w_q.g, rows, d, d);
            let dh_from_q = backend::rmsnorm_backward(&st.h_in, &self.norm_z.w, &dhz, &mut self.norm_z.g, rows, d, 1e-6);

            dh = backend::axpy(&dh_lerp, &dh_from_u, 1.0);
            dh = backend::axpy(&dh, &dh_from_q, 1.0);
            if let Some(ref dhm) = dh_mut_mem {
                dh = backend::axpy(&dh, dhm, 1.0);
            }

            if let (Some(ref sch), Some(saved)) = (&tp.chunk_z_schedule, dh_halted_saved) {
                let mut cur = dh.to_vec();
                for b in 0..batch {
                    for t in 0..seq_len {
                        let cc = t / cc_len;
                        let z_lim = sch.get(cc).copied().unwrap_or(z);
                        if z > z_lim {
                            let off = (b * seq_len + t) * d;
                            cur[off..off + d].copy_from_slice(&saved[off..off + d]);
                        }
                    }
                }
                dh = Buf::from_slice(&cur);
            }
        }

        // Accumulate scalar gate gradients (g_S, g_M) and 3-signal Single-Commit gate gradients
        {
            let mut g_cur = self.gates_sm.g.to_vec();
            g_cur[0] += dg_s_acc;
            if self.cfg.dual_tier {
                g_cur[1] += dg_m_acc;
            }
            self.gates_sm.g = Buf::from_slice(&g_cur);
        }
        if !tp.commits.is_empty() {
            let mut wc_g = self.w_commit.g.to_vec();
            for i in 0..4 {
                wc_g[i] += dw_commit_acc[i];
            }
            self.w_commit.g = Buf::from_slice(&wc_g);

            // 1-chunk TBPTT gradient into W_v_commit from committed values (stop_grad on halted h^(Z*))
            let mut dv_active = Vec::new();
            let mut hz_active = Vec::new();
            let mut n_active = 0usize;
            for (ev, dv_row) in tp.commits.iter().zip(dval_commits.iter()) {
                if ev.g_commit > 0.0 && dv_row.iter().any(|&v| v != 0.0) {
                    dv_active.extend_from_slice(dv_row);
                    hz_active.extend_from_slice(&ev.h_z_sg);
                    n_active += 1;
                }
            }
            if n_active > 0 {
                let _ = backend::linear_backward(
                    &Buf::from_slice(&dv_active),
                    &Buf::from_slice(&hz_active),
                    &self.w_v_commit.w,
                    &mut self.w_v_commit.g,
                    n_active,
                    d,
                    d,
                );
            }
        }

        // Backprop through Dual-Tier base M_persist and initial memory build from h0
        let mut dk_norm0_extra = Buf::zeros(rows * d);
        if self.cfg.dual_tier {
            let dmp_out = dmp_base_acc.unwrap();
            let ws_w = clone_buf(&self.ws_z.as_ref().unwrap().w);
            let bs_w = clone_buf(&self.bs_z.as_ref().unwrap().w);
            let (dq_mp, dk_mp, dv_mp) = backend::ds11_mpersist_bwd(
                &tp.k_norm0,
                &tp.k_eff0,
                &tp.v_mem0,
                &ws_w,
                &bs_w,
                None,
                tp.mp_base_tape.as_ref().unwrap(),
                &dmp_out,
                None,
                None,
                &mut self.k0_z.as_mut().unwrap().g,
                &mut self.v0_z.as_mut().unwrap().g,
                &mut self.ws_z.as_mut().unwrap().g,
                &mut self.bs_z.as_mut().unwrap().g,
                1.0,
                batch,
                seq_len,
                h,
                hd,
            );
            dk_norm0_extra = backend::axpy(&dk_norm0_extra, &dq_mp, 1.0);
            dk_eff0_acc = backend::axpy(&dk_eff0_acc, &dk_mp, 1.0);
            dv_mem0_acc = backend::axpy(&dv_mem0_acc, &dv_mp, 1.0);
        }

        let _ = backend::sigmoid_bias_bwd(&tp.al_mem, &dal_mem_acc, &mut self.b_a_mem.g, rows, h);
        let _ = backend::sigmoid_bias_bwd(&tp.be_mem, &dbe_mem_acc, &mut self.b_b_mem.g, rows, h);

        let mut dkn0_q = dk_norm0_extra;
        let dkn0_k = backend::ds11_qaks_shift_bwd_accum(
            &tp.k_norm0,
            &tp.k_norm0,
            &tp.k_eff0,
            &tp.k_inv0,
            &self.theta_mem.w,
            &dk_eff0_acc,
            &mut dkn0_q,
            &mut self.theta_mem.g,
            batch,
            seq_len,
            h,
            hd,
        );
        let dk_norm0 = backend::axpy(&dkn0_k, &dkn0_q, 1.0);
        let mut dummy_g = Buf::zeros(hd);
        let dk_raw0 = backend::rmsnorm_backward(&tp.k_raw0, &ug, &dk_norm0, &mut dummy_g, rows * h, hd, 1e-6);

        let dhz0_k = if self.cfg.tied_wq {
            backend::linear_backward(&dk_raw0, &tp.hz0, &self.w_q.w, &mut self.w_q.g, rows, d, d)
        } else {
            let wk = self.w_k_untied.as_mut().unwrap();
            backend::linear_backward(&dk_raw0, &tp.hz0, &wk.w, &mut wk.g, rows, d, d)
        };
        let dhz0_v = backend::linear_backward(&dv_mem0_acc, &tp.hz0, &self.w_v_mem.w, &mut self.w_v_mem.g, rows, d, d);
        let dhz0 = backend::axpy(&dhz0_k, &dhz0_v, 1.0);
        let dh0_mem = backend::rmsnorm_backward(&tp.h0, &self.norm_mem.w, &dhz0, &mut self.norm_mem.g, rows, d, 1e-6);

        let mut dh0 = backend::axpy(dx_out, &dh, 1.0);
        dh0 = backend::axpy(&dh0, &dh0_mem, 1.0);
        dh0
    }
}

fn gated_lerp_fwd(h_prev: &Buf, r_proj: &Buf, u_gate: &Buf) -> Buf {
    let hp = h_prev.to_vec();
    let rp = r_proj.to_vec();
    let ug = u_gate.to_vec();
    let out: Vec<f32> = hp
        .iter()
        .zip(rp.iter())
        .zip(ug.iter())
        .map(|((&h, &r), &u)| (1.0 - u) * h + u * r)
        .collect();
    Buf::from_slice(&out)
}

fn gated_lerp_bwd(h_prev: &Buf, r_proj: &Buf, u_gate: &Buf, dout: &Buf) -> (Buf, Buf, Buf) {
    let hp = h_prev.to_vec();
    let rp = r_proj.to_vec();
    let ug = u_gate.to_vec();
    let dy = dout.to_vec();
    let n = dy.len();
    let mut dh = Vec::with_capacity(n);
    let mut dr = Vec::with_capacity(n);
    let mut du = Vec::with_capacity(n);
    for i in 0..n {
        let d = dy[i];
        let u = ug[i];
        dh.push(d * (1.0 - u));
        dr.push(d * u);
        du.push(d * (rp[i] - hp[i]));
    }
    (Buf::from_slice(&dh), Buf::from_slice(&dr), Buf::from_slice(&du))
}

fn mask_halted_chunks(
    h_prev: &Buf,
    h_next: &Buf,
    sch: &[usize],
    z: usize,
    batch: usize,
    seq_len: usize,
    cc_len: usize,
    d: usize,
) -> Buf {
    let hp = h_prev.to_vec();
    let mut hn = h_next.to_vec();
    for b in 0..batch {
        for t in 0..seq_len {
            let cc = t / cc_len;
            let z_lim = sch.get(cc).copied().unwrap_or(z);
            if z > z_lim {
                let off = (b * seq_len + t) * d;
                hn[off..off + d].copy_from_slice(&hp[off..off + d]);
            }
        }
    }
    Buf::from_slice(&hn)
}

fn inner_prod(a: &Buf, b: &Buf) -> f32 {
    a.to_vec()
        .iter()
        .zip(b.to_vec().iter())
        .map(|(&x, &y)| x * y)
        .sum()
}

// =============================================================================
// Complete DeltaStream v1.1 Sequence Model (X x Y x Z + RTC)
// =============================================================================

#[allow(dead_code)]
pub struct DeltaStreamV11Model {
    pub in_vocab: usize,
    pub out_vocab: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub hourglass_s4: bool,
    emb: DsParam,
    blocks: Vec<DsBlock>,
    rtc: Option<RtcZCore>,
    norm_f: DsParam,
    head_w: DsParam,
}

pub struct DsModelTape {
    entry_tapes: Vec<DsBlockTape>,
    coarse_tapes: Vec<DsBlockTape>,
    exit_tapes: Vec<DsBlockTape>,
    x_skip_hg: Option<Buf>,
    rtc_tape: Option<RtcTape>,
    x_pre_nf: Buf,
    x_f: Buf,
}

impl DeltaStreamV11Model {
    pub fn new(
        in_vocab: usize,
        out_vocab: usize,
        dim: usize,
        n_heads: usize,
        tiers: &[(DsTier, usize)],
        hourglass_s4: bool,
        rtc_cfg: Option<RtcConfig>,
        seed: u64,
    ) -> Self {
        assert_eq!(dim % n_heads, 0);
        let head_dim = dim / n_heads;
        let mut rng = Rng::new(seed);
        let std_d = 1.0 / (dim as f32).sqrt();
        let n_layers = tiers.len();

        let emb = DsParam::new(rng.normal_buf(in_vocab * dim, 0.05), 1.0, 1.0);
        let mut blocks = Vec::with_capacity(n_layers);
        for &(tier, ffn_d) in tiers {
            blocks.push(DsBlock::new(tier, dim, n_heads, n_layers, ffn_d, &mut rng));
        }
        let rtc = rtc_cfg.map(|rc| RtcZCore::new(rc, dim, n_heads, &mut rng));
        let norm_f = DsParam::new(Buf::from_slice(&vec![1.0; dim]), 0.0, 1.0);
        let head_w = DsParam::new(rng.normal_buf(dim * out_vocab, std_d), 1.0, 1.0);

        Self {
            in_vocab,
            out_vocab,
            dim,
            n_heads,
            head_dim,
            hourglass_s4,
            emb,
            blocks,
            rtc,
            norm_f,
            head_w,
        }
    }

    pub fn param_count(&self) -> usize {
        let mut params = Vec::new();
        params.push(&self.emb);
        for b in &self.blocks {
            b.collect_params(&mut params);
        }
        if let Some(ref r) = self.rtc {
            r.collect_params(&mut params);
        }
        params.push(&self.norm_f);
        params.push(&self.head_w);
        params.into_iter().map(|p| p.w.len()).sum()
    }

    /// Exact O(1) inference state footprint in bytes (BF16 = 2 bytes/element), excluding KV cache (`kv_layers = 0`).
    pub fn o1_state_bytes_bf16(&self) -> usize {
        let h = self.n_heads;
        let hd = self.head_dim;
        let mut elems = 0usize;
        for b in &self.blocks {
            match b.tier {
                DsTier::DeltaFlow { .. } => {
                    elems += h * hd * hd + 3 * 3 * self.dim; // S [H, HD, HD] + ShortConv k=4 state (3 lags)
                }
                DsTier::SynapseCore => {
                    elems += h * hd * hd + 3 * 3 * self.dim; // W [H, HD, HD] + ShortConv k=4 state
                }
                DsTier::MPersist { .. } => {
                    elems += 2 * h * DS11_SLOTS * hd + h * DS11_SLOTS; // (K_s, V_s, occ_s), N_s = 64
                }
            }
        }
        if let Some(ref r) = self.rtc {
            elems += h * hd * hd; // S_coarse
            if r.cfg.dual_tier {
                elems += 2 * h * DS11_SLOTS * hd; // M_persist
            }
        }
        elems * 2 // BF16 bytes
    }

    pub fn zero_grad(&mut self) {
        let mut params = Vec::new();
        params.push(&mut self.emb);
        for b in &mut self.blocks {
            b.collect_params_mut(&mut params);
        }
        if let Some(ref mut r) = self.rtc {
            r.collect_params_mut(&mut params);
        }
        params.push(&mut self.norm_f);
        params.push(&mut self.head_w);
        for p in params {
            p.zero_grad();
        }
    }

    pub fn forward_eval(&self, tokens: &[usize], batch: usize, seq_len: usize) -> Buf {
        let (logits, _) = self.forward_mode(tokens, batch, seq_len, None, None, false);
        logits
    }

    pub fn forward_eval_z(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        z_override: Option<usize>,
        chunk_z_schedule: Option<&[usize]>,
    ) -> Buf {
        let (logits, _) = self.forward_mode(tokens, batch, seq_len, z_override, chunk_z_schedule, false);
        logits
    }

    pub fn forward_mode(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        z_override: Option<usize>,
        chunk_z_schedule: Option<&[usize]>,
        keep_tape: bool,
    ) -> (Buf, Option<DsModelTape>) {
        let rows = batch * seq_len;
        let d = self.dim;
        let h = self.n_heads;
        let mut x = backend::embed_lookup(&self.emb.w, tokens, d);

        let use_hg = self.hourglass_s4 && self.blocks.len() >= 5 && seq_len >= 8 && seq_len % 4 == 0;
        let mut entry_tapes = Vec::new();
        let mut coarse_tapes = Vec::new();
        let mut exit_tapes = Vec::new();
        let mut x_skip_hg = None;

        if use_hg {
            let outer = 2usize;
            let n_total = self.blocks.len();
            let mut df_ckpt: Option<Buf> = None;
            for blk in &self.blocks[..outer] {
                let (xn, ck, tp) = blk.forward(&x, df_ckpt.as_ref(), batch, seq_len, d, h, keep_tape);
                x = xn;
                df_ckpt = ck;
                if let Some(t) = tp { entry_tapes.push(t); }
            }
            let x_skip = clone_buf(&x);
            let mut xc = hourglass_downsample_s4_fwd(&x, batch, seq_len, d);
            let tc = seq_len / 4;
            let mut df_ckpt_c: Option<Buf> = None;
            for blk in &self.blocks[outer..n_total - outer] {
                let (xn, ck, tp) = blk.forward(&xc, df_ckpt_c.as_ref(), batch, tc, d, h, keep_tape);
                xc = xn;
                df_ckpt_c = ck;
                if let Some(t) = tp { coarse_tapes.push(t); }
            }
            let x_up = hourglass_shifted_upsample_s4_fwd(&xc, batch, seq_len, d);
            x = backend::axpy(&x_skip, &x_up, 1.0);
            if keep_tape { x_skip_hg = Some(x_skip); }

            let mut df_ckpt_exit: Option<Buf> = None;
            for blk in &self.blocks[n_total - outer..] {
                let (xn, ck, tp) = blk.forward(&x, df_ckpt_exit.as_ref(), batch, seq_len, d, h, keep_tape);
                x = xn;
                df_ckpt_exit = ck;
                if let Some(t) = tp { exit_tapes.push(t); }
            }
        } else {
            let mut df_ckpt: Option<Buf> = None;
            for blk in &self.blocks {
                let (xn, ck, tp) = blk.forward(&x, df_ckpt.as_ref(), batch, seq_len, d, h, keep_tape);
                x = xn;
                df_ckpt = ck;
                if let Some(t) = tp { entry_tapes.push(t); }
            }
        }

        let rtc_tape = if let Some(ref rtc) = self.rtc {
            let (xr, rt) = rtc.forward(&x, batch, seq_len, d, h, z_override, chunk_z_schedule, keep_tape);
            x = xr;
            rt
        } else {
            None
        };

        let x_f = backend::rmsnorm(&x, &self.norm_f.w, rows, d, 1e-6);
        let logits = backend::linear(&x_f, &self.head_w.w, rows, d, self.out_vocab);

        let tape = if keep_tape {
            Some(DsModelTape {
                entry_tapes,
                coarse_tapes,
                exit_tapes,
                x_skip_hg,
                rtc_tape,
                x_pre_nf: x,
                x_f,
            })
        } else {
            None
        };
        (logits, tape)
    }

    pub fn backward(&mut self, tokens: &[usize], batch: usize, seq_len: usize, dlogits: &Buf, tp: &DsModelTape) {
        let rows = batch * seq_len;
        let d = self.dim;
        let h = self.n_heads;

        let dx_f = backend::linear_backward(dlogits, &tp.x_f, &self.head_w.w, &mut self.head_w.g, rows, d, self.out_vocab);
        let mut dx = backend::rmsnorm_backward(&tp.x_pre_nf, &self.norm_f.w, &dx_f, &mut self.norm_f.g, rows, d, 1e-6);

        if let (Some(ref mut rtc), Some(ref rt)) = (&mut self.rtc, &tp.rtc_tape) {
            // Optional stop-grad training of DeltaLossController halting predictor
            if rt.steps.len() >= 1 {
                let dl_pred = rtc.predict_delta_loss(&rt.h_final, rows, d);
                let h0_v = rt.h0.to_vec();
                let hf_v = rt.h_final.to_vec();
                let mut d_wh = rtc.w_halt.g.to_vec();
                let mut d_bh = rtc.b_halt.g.to_vec();
                let inv_r = 0.05f32 / (rows.max(1) as f32);
                for r in 0..rows {
                    let mut disp = 0.0f32;
                    for j in 0..d {
                        let df = hf_v[r * d + j] - h0_v[r * d + j];
                        disp += df * df;
                    }
                    let target_dl = (disp / d as f32).sqrt();
                    let pred = dl_pred[r];
                    let sig = 1.0 - (-pred).exp();
                    let g = 2.0 * (pred - target_dl) * sig * inv_r;
                    d_bh[0] += g;
                    for j in 0..d {
                        d_wh[j] += g * hf_v[r * d + j];
                    }
                }
                rtc.w_halt.g = Buf::from_slice(&d_wh);
                rtc.b_halt.g = Buf::from_slice(&d_bh);
            }
            dx = rtc.backward(&dx, rt, d, h);
        }

        if tp.x_skip_hg.is_some() {
            let outer = 2usize;
            let n_total = self.blocks.len();
            let mut ds_next: Option<Buf> = None;
            for (idx, blk) in self.blocks[n_total - outer..].iter_mut().enumerate().rev() {
                let (dx_prev, dsc) = blk.backward(&dx, &tp.exit_tapes[idx], ds_next.as_ref(), d, h);
                dx = dx_prev;
                ds_next = dsc;
            }
            let dxc_up = hourglass_shifted_upsample_s4_bwd(&dx, batch, seq_len, d);
            let mut dxc = dxc_up;
            let mut ds_next_c: Option<Buf> = None;
            for (idx, blk) in self.blocks[outer..n_total - outer].iter_mut().enumerate().rev() {
                let (dx_prev, dsc) = blk.backward(&dxc, &tp.coarse_tapes[idx], ds_next_c.as_ref(), d, h);
                dxc = dx_prev;
                ds_next_c = dsc;
            }
            let dx_down = hourglass_downsample_s4_bwd(&dxc, batch, seq_len, d);
            dx = backend::axpy(&dx, &dx_down, 1.0);

            let mut ds_next_e: Option<Buf> = None;
            for (idx, blk) in self.blocks[..outer].iter_mut().enumerate().rev() {
                let (dx_prev, dsc) = blk.backward(&dx, &tp.entry_tapes[idx], ds_next_e.as_ref(), d, h);
                dx = dx_prev;
                ds_next_e = dsc;
            }
        } else {
            let mut ds_next: Option<Buf> = None;
            for (idx, blk) in self.blocks.iter_mut().enumerate().rev() {
                let (dx_prev, dsc) = blk.backward(&dx, &tp.entry_tapes[idx], ds_next.as_ref(), d, h);
                dx = dx_prev;
                ds_next = dsc;
            }
        }

        backend::embed_backward(&dx, tokens, &mut self.emb.g, d);
    }

    pub fn step(&mut self, lr: f32, wd: f32, step: usize) -> f32 {
        let mut grad_refs: Vec<&Buf> = Vec::new();
        grad_refs.push(&self.emb.g);
        let mut block_params = Vec::new();
        for b in &self.blocks {
            b.collect_params(&mut block_params);
        }
        if let Some(ref r) = self.rtc {
            r.collect_params(&mut block_params);
        }
        for p in &block_params {
            grad_refs.push(&p.g);
        }
        grad_refs.push(&self.norm_f.g);
        grad_refs.push(&self.head_w.g);

        let gnorm = backend::global_grad_norm(&grad_refs, 1.0);
        let gscale = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 };
        drop(block_params);

        let mut mut_params = Vec::new();
        mut_params.push(&mut self.emb);
        for b in &mut self.blocks {
            b.collect_params_mut(&mut mut_params);
        }
        if let Some(ref mut r) = self.rtc {
            r.collect_params_mut(&mut mut_params);
        }
        mut_params.push(&mut self.norm_f);
        mut_params.push(&mut self.head_w);

        for p in mut_params {
            p.step(lr, wd, step, gscale);
        }
        gnorm
    }

    pub fn train_step_masked(
        &mut self,
        tokens: &[usize],
        targets: &[Option<usize>],
        batch: usize,
        seq_len: usize,
        lr: f32,
        step: usize,
        z_override: Option<usize>,
        chunk_z_schedule: Option<&[usize]>,
    ) -> (f32, f32) {
        self.zero_grad();
        let (logits, tape_opt) = self.forward_mode(tokens, batch, seq_len, z_override, chunk_z_schedule, true);
        let lv = logits.to_vec();
        let v = self.out_vocab;
        let rows = batch * seq_len;
        let mut dlogits = vec![0.0f32; rows * v];
        let mut loss = 0.0f32;
        let mut correct = 0usize;
        let mut count = 0usize;
        for i in 0..rows {
            if let Some(tgt) = targets[i] {
                let row = &lv[i * v..(i + 1) * v];
                let mut mx = f32::NEG_INFINITY;
                let mut argm = 0usize;
                for (c, &val) in row.iter().enumerate() {
                    if val > mx {
                        mx = val;
                        argm = c;
                    }
                }
                if argm == tgt {
                    correct += 1;
                }
                let mut sum_e = 0.0f32;
                for &val in row {
                    sum_e += (val - mx).exp();
                }
                let log_z = mx + sum_e.ln();
                loss += log_z - row[tgt];
                count += 1;
                for c in 0..v {
                    let p = (row[c] - log_z).exp();
                    dlogits[i * v + c] = p - if c == tgt { 1.0 } else { 0.0 };
                }
            }
        }
        let inv = 1.0 / (count.max(1) as f32);
        for val in &mut dlogits {
            *val *= inv;
        }
        let dlogits_buf = Buf::from_slice(&dlogits);
        self.backward(tokens, batch, seq_len, &dlogits_buf, tape_opt.as_ref().unwrap());
        let _gnorm = self.step(lr, 0.01, step);
        (loss * inv, correct as f32 / count.max(1) as f32)
    }

    pub fn eval_masked_z(
        &self,
        tokens: &[usize],
        targets: &[Option<usize>],
        batch: usize,
        seq_len: usize,
        z_override: Option<usize>,
        chunk_z_schedule: Option<&[usize]>,
    ) -> f32 {
        let logits = self.forward_eval_z(tokens, batch, seq_len, z_override, chunk_z_schedule);
        let lv = logits.to_vec();
        let v = self.out_vocab;
        let mut correct = 0usize;
        let mut count = 0usize;
        for (i, tgt_opt) in targets.iter().enumerate() {
            if let Some(tgt) = *tgt_opt {
                let row = &lv[i * v..(i + 1) * v];
                let mut mx = f32::NEG_INFINITY;
                let mut argm = 0usize;
                for (c, &val) in row.iter().enumerate() {
                    if val > mx {
                        mx = val;
                        argm = c;
                    }
                }
                if argm == tgt {
                    correct += 1;
                }
                count += 1;
            }
        }
        correct as f32 / count.max(1) as f32
    }
}

// =============================================================================
// Standard Layer Schedules for DeltaStream v1.1
// =============================================================================

pub fn make_deltaflow_schedule(n_layers: usize, d: usize, h: usize, qaks_mode: u8) -> Vec<(DsTier, usize)> {
    (0..n_layers)
        .map(|l| {
            let tier = DsTier::DeltaFlow {
                qaks_mode,
                use_stateflow: l > 0,
            };
            (tier, ds_iso_ffn_d(tier, d, h, 4))
        })
        .collect()
}

/// DeltaStream v1.1 Three-Tier Schedule (~67-75% DeltaFlow + interleaved SynapseCore + MPersist)
pub fn make_ds11_3tier_schedule(n_layers: usize, d: usize, h: usize, qaks_mode: u8) -> Vec<(DsTier, usize)> {
    let sc_idx = (n_layers / 2).saturating_sub(1);
    let mp_idx = n_layers.saturating_sub(2).max(sc_idx + 1).min(n_layers - 1);
    let mut seen_df = false;
    (0..n_layers)
        .map(|l| {
            let tier = if n_layers >= 3 && l == sc_idx {
                DsTier::SynapseCore
            } else if n_layers >= 2 && l == mp_idx {
                DsTier::MPersist { qaks_mode: 1 }
            } else {
                let sf = seen_df;
                seen_df = true;
                DsTier::DeltaFlow {
                    qaks_mode,
                    use_stateflow: sf,
                }
            };
            (tier, ds_iso_ffn_d(tier, d, h, 4))
        })
        .collect()
}

// =============================================================================
// Suite 1: Structural & Theorem Verification (`galois ds11 verify`)
// =============================================================================

pub fn run_verify_suite() {
    println!("==========================================================================================================");
    println!("  DELTASTREAM v1.1 (ZENODO 25110505) STRUCTURAL & MATHEMATICAL VERIFICATION SUITE");
    println!("==========================================================================================================");
    backend::set_tf32(false);

    let (b, t, d, h) = (1usize, 48usize, 128usize, 4usize); // hd = 32
    let v = 64usize;
    let t_pert = 20usize;
    let x1: Vec<usize> = (0..t).map(|i| (i * 13 + 7) % v).collect();
    let mut x2 = x1.clone();
    for pos in t_pert..t {
        x2[pos] = (x2[pos] + 19) % v;
    }

    let check_causality = |name: &str, m: &DeltaStreamV11Model| {
        let y1 = m.forward_eval(&x1, b, t).to_vec();
        let y2 = m.forward_eval(&x2, b, t).to_vec();
        let leak = y1[..t_pert * v]
            .iter()
            .zip(y2[..t_pert * v].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  [Causality] {:<44} | future_leak (t < {}) = {:.4e}", name, t_pert, leak);
        assert!(leak < 1e-6, "{} causality leak: {:e}", name, leak);
    };

    // 1. 1-Tier DeltaFlow v1.1 + StateFlow
    let df_tiers = make_deltaflow_schedule(4, d, h, 1);
    let m_df = DeltaStreamV11Model::new(v, v, d, h, &df_tiers, false, None, 42);
    check_causality("DeltaFlow v1.1 (beta<=2a + Conv4 + StateFlow)", &m_df);

    // 2. Full 3-Tier (DeltaFlow + SynapseCore + M_persist)
    let t3_tiers = make_ds11_3tier_schedule(6, d, h, 1);
    let m_3t = DeltaStreamV11Model::new(v, v, d, h, &t3_tiers, false, None, 42);
    check_causality("DeltaStream v1.1 3-Tier (DF + SC + M_persist)", &m_3t);

    // 3. 3D Hourglass (S=4, outer=2) + 3-Tier (Theorem 5)
    let m_hg = DeltaStreamV11Model::new(v, v, d, h, &t3_tiers, true, None, 42);
    check_causality("DeltaStream v1.1 Hourglass (S=4, outer=2)", &m_hg);

    // 4. Full 3-Tier + Dual-Tier RTC Z-Core + Chunk-Boundary Single-Commit (Theorems 7-8)
    let mut rtc_cfg = RtcConfig::v11_default(3);
    rtc_cfg.rtc_commit = true;
    rtc_cfg.commit_chunk = 16; // t_pert = 20 is inside chunk 1 (16..31), reading only chunk 0 (0..15)
    rtc_cfg.commit_bias_init = 1.0; // force active Single-Commit gate during causality test!
    let m_rtc = DeltaStreamV11Model::new(v, v, d, h, &t3_tiers, false, Some(rtc_cfg), 42);
    check_causality("DeltaStream v1.1 3-Tier + RTC Single-Commit (Z=3)", &m_rtc);

    // 5. Theorem 10 QAKS First-Principles Interior Angle Optimality Check
    let (p_ind, p_non) = (0.70f64, 0.30f64);
    let j_loss = |deg: f64| -> f64 {
        let rad = deg.to_radians();
        let (s, c) = rad.sin_cos();
        p_ind * (1.0 - s).powi(2) + p_non * (1.0 - c).powi(2)
    };
    let j0 = j_loss(0.0);
    let j90 = j_loss(90.0);
    let mut best_deg = 0.0f64;
    let mut best_j = f64::INFINITY;
    for step in 1..900 {
        let deg = step as f64 * 0.1;
        let val = j_loss(deg);
        if val < best_j {
            best_j = val;
            best_deg = deg;
        }
    }
    // Verify algebraic separation identity (1+s)^2*(J(0,1) - J(c,s)) == c*(p_non*(1+s)^2*(2-c) - p_ind*c^3)
    let rad_test = 82.5f64.to_radians();
    let (s_t, c_t) = rad_test.sin_cos();
    let lhs = (1.0 + s_t).powi(2) * (j90 - j_loss(82.5));
    let rhs = c_t * (p_non * (1.0 + s_t).powi(2) * (2.0 - c_t) - p_ind * c_t.powi(3));
    let id_err = (lhs - rhs).abs();
    println!(
        "  [Theorem 10 QAKS] J(0deg)={:.4}, J(90deg)={:.4} -> J(theta*={:.1}deg)={:.4} | Separation Identity Err={:.3e}",
        j0, j90, best_deg, best_j, id_err
    );
    assert!(best_j < j0 && best_j < j90 && id_err < 1e-14);

    // 6. End-to-End Model Finite-Difference Parameter Gradcheck (3-Tier + RTC)
    let mut m_grad = DeltaStreamV11Model::new(
        16, 16, 64, 2, &make_ds11_3tier_schedule(3, 64, 2, 1), false,
        Some(RtcConfig::v11_default(2)), 123,
    );
    let g_toks = vec![1usize, 5, 3, 9, 2, 11, 4, 8];
    let g_tgts = vec![5usize, 3, 9, 2, 11, 4, 8, 1];
    m_grad.zero_grad();
    let (logits_g, tape_g) = m_grad.forward_mode(&g_toks, 1, 8, None, None, true);
    let (_loss_g, dlogits_g) = backend::cross_entropy(&logits_g, &g_tgts, 8, 16);
    m_grad.backward(&g_toks, 1, 8, &dlogits_g, tape_g.as_ref().unwrap());
    let ana_wq0 = m_grad.rtc.as_ref().unwrap().w_q.g.to_vec()[0];
    let eps = 1e-3f32;
    let mut wq_vec = m_grad.rtc.as_ref().unwrap().w_q.w.to_vec();
    let orig = wq_vec[0];
    wq_vec[0] = orig + eps;
    m_grad.rtc.as_mut().unwrap().w_q.w = Buf::from_slice(&wq_vec);
    let (lp_buf, _) = m_grad.forward_mode(&g_toks, 1, 8, None, None, false);
    let (lp, _) = backend::cross_entropy(&lp_buf, &g_tgts, 8, 16);
    wq_vec[0] = orig - eps;
    m_grad.rtc.as_mut().unwrap().w_q.w = Buf::from_slice(&wq_vec);
    let (lm_buf, _) = m_grad.forward_mode(&g_toks, 1, 8, None, None, false);
    let (lm, _) = backend::cross_entropy(&lm_buf, &g_tgts, 8, 16);
    let num_wq0 = (lp - lm) / (2.0 * eps);
    let e2e_err = (ana_wq0 - num_wq0).abs();
    println!(
        "  [E2E RTC Grad]   3-Tier + Dual-Tier RTC Z=2 W_q[0]: analytic={:+.6e}, numeric={:+.6e}, abs_err={:.3e}",
        ana_wq0, num_wq0, e2e_err
    );
    assert!(e2e_err < 2e-3, "E2E RTC gradcheck mismatch: ana={} num={}", ana_wq0, num_wq0);

    // 7. Halted-Chunk [2, 1] + 1-Chunk TBPTT Single-Commit Gradcheck (`w_v_commit[0]` & `w_commit[3]`)
    let mut rcfg_sc = RtcConfig::v11_default(2);
    rcfg_sc.rtc_commit = true;
    rcfg_sc.commit_chunk = 4;
    rcfg_sc.commit_bias_init = 1.0;
    let mut m_sc = DeltaStreamV11Model::new(
        16, 16, 64, 2, &make_ds11_3tier_schedule(3, 64, 2, 1), false, Some(rcfg_sc), 321,
    );
    let sc_toks = vec![1usize, 5, 3, 9, 2, 11, 4, 9]; // token 3 == token 7 == 9 so tag cosine matches!
    let sc_tgts = vec![5usize, 3, 9, 2, 11, 4, 9, 6];
    let sch21 = [2usize, 1usize];
    m_sc.zero_grad();
    let (logits_sc, tape_sc) = m_sc.forward_mode(&sc_toks, 1, 8, Some(2), Some(&sch21), true);
    let (_loss_sc, dlogits_sc) = backend::cross_entropy(&logits_sc, &sc_tgts, 8, 16);
    m_sc.backward(&sc_toks, 1, 8, &dlogits_sc, tape_sc.as_ref().unwrap());
    let ana_wvc0 = m_sc.rtc.as_ref().unwrap().w_v_commit.g.to_vec()[0];
    let ana_wc3 = m_sc.rtc.as_ref().unwrap().w_commit.g.to_vec()[3];

    let mut wvc_vec = m_sc.rtc.as_ref().unwrap().w_v_commit.w.to_vec();
    let orig_wvc0 = wvc_vec[0];
    wvc_vec[0] = orig_wvc0 + eps;
    m_sc.rtc.as_mut().unwrap().w_v_commit.w = Buf::from_slice(&wvc_vec);
    let (lp_sc, _) = backend::cross_entropy(&m_sc.forward_mode(&sc_toks, 1, 8, Some(2), Some(&sch21), false).0, &sc_tgts, 8, 16);
    wvc_vec[0] = orig_wvc0 - eps;
    m_sc.rtc.as_mut().unwrap().w_v_commit.w = Buf::from_slice(&wvc_vec);
    let (lm_sc, _) = backend::cross_entropy(&m_sc.forward_mode(&sc_toks, 1, 8, Some(2), Some(&sch21), false).0, &sc_tgts, 8, 16);
    wvc_vec[0] = orig_wvc0;
    m_sc.rtc.as_mut().unwrap().w_v_commit.w = Buf::from_slice(&wvc_vec);
    let num_wvc0 = (lp_sc - lm_sc) / (2.0 * eps);

    let mut wc_vec = m_sc.rtc.as_ref().unwrap().w_commit.w.to_vec();
    let orig_wc3 = wc_vec[3];
    wc_vec[3] = orig_wc3 + eps;
    m_sc.rtc.as_mut().unwrap().w_commit.w = Buf::from_slice(&wc_vec);
    let (lp_wc, _) = backend::cross_entropy(&m_sc.forward_mode(&sc_toks, 1, 8, Some(2), Some(&sch21), false).0, &sc_tgts, 8, 16);
    wc_vec[3] = orig_wc3 - eps;
    m_sc.rtc.as_mut().unwrap().w_commit.w = Buf::from_slice(&wc_vec);
    let (lm_wc, _) = backend::cross_entropy(&m_sc.forward_mode(&sc_toks, 1, 8, Some(2), Some(&sch21), false).0, &sc_tgts, 8, 16);
    let num_wc3 = (lp_wc - lm_wc) / (2.0 * eps);
    let err_wvc = (ana_wvc0 - num_wvc0).abs();
    let err_wc = (ana_wc3 - num_wc3).abs();
    println!(
        "  [1-Chunk TBPTT]  Halted [2,1] W_v_commit[0] err={:.3e} | g_commit bias err={:.3e}",
        err_wvc, err_wc
    );
    assert!(err_wvc < 2e-3 && err_wc < 2e-3, "Single-Commit gradcheck mismatch: wvc={} vs {}, wc={} vs {}", ana_wvc0, num_wvc0, ana_wc3, num_wc3);

    backend::set_tf32(true);
    println!("  => ALL DELTASTREAM v1.1 VERIFICATION CHECKS PASSED.\n");
}

// =============================================================================
// Suite 2: Iso-Param Language Modeling & 64x Length Extrapolation (`galois ds11 lm`)
// =============================================================================

#[derive(Clone)]
pub struct LmBenchRow {
    pub name: String,
    pub params_m: f64,
    pub state_kb_bf16: f64,
    pub steps: usize,
    pub bytes_per_s: f64,
    pub val_bpb: f32,
    pub delta_vs_base: f32,
    pub extrap_bpb: Vec<(usize, f32)>,
}

enum ContenderModel {
    Arena(ArenaLM),
    Ds11(DeltaStreamV11Model),
}

impl ContenderModel {
    fn param_count(&self) -> usize {
        match self {
            Self::Arena(m) => m.param_count(),
            Self::Ds11(m) => m.param_count(),
        }
    }
    fn forward_eval(&self, tokens: &[usize], batch: usize, seq_len: usize) -> Buf {
        match self {
            Self::Arena(m) => m.forward_logits_eval(tokens, batch, seq_len).0,
            Self::Ds11(m) => m.forward_eval(tokens, batch, seq_len),
        }
    }
    fn train_lm_step(&mut self, in_t: &[usize], tg_t: &[usize], batch: usize, seq_len: usize, lr: f32, step: usize) {
        match self {
            Self::Arena(m) => {
                m.zero_grad();
                let (logits, x_pre, x_f, tapes, _) = m.forward_logits(in_t, batch, seq_len);
                let (_loss, dlogits) = backend::cross_entropy(&logits, tg_t, batch * seq_len, 256);
                m.backward(in_t, batch, seq_len, &dlogits, &x_pre, &x_f, &tapes);
                m.step(lr, 0.01, step);
            }
            Self::Ds11(m) => {
                m.zero_grad();
                let (logits, tape_opt) = m.forward_mode(in_t, batch, seq_len, None, None, true);
                let (_loss, dlogits) = backend::cross_entropy(&logits, tg_t, batch * seq_len, 256);
                m.backward(in_t, batch, seq_len, &dlogits, tape_opt.as_ref().unwrap());
                m.step(lr, 0.01, step);
            }
        }
    }
    fn train_masked_step(
        &mut self,
        toks: &[usize],
        tgts: &[Option<usize>],
        batch: usize,
        seq_len: usize,
        lr: f32,
        step: usize,
    ) -> (f32, f32) {
        match self {
            Self::Arena(m) => {
                let (l, a, _) = m.train_step_masked(toks, tgts, batch, seq_len, lr, step);
                (l, a)
            }
            Self::Ds11(m) => m.train_step_masked(toks, tgts, batch, seq_len, lr, step, None, None),
        }
    }
    fn eval_masked(&self, toks: &[usize], tgts: &[Option<usize>], batch: usize, seq_len: usize) -> f32 {
        match self {
            Self::Arena(m) => m.eval_masked(toks, tgts, batch, seq_len).0,
            Self::Ds11(m) => m.eval_masked_z(toks, tgts, batch, seq_len, None, None),
        }
    }
}

pub fn run_lm_comparison(
    train_path: &str,
    val_path: &str,
    seconds: f64,
    fixed_steps: Option<usize>,
    dim: usize,
    n_heads: usize,
    n_layers: usize,
    seq_len: usize,
    batch: usize,
    lr_max: f32,
    eval_lens: &[usize],
    seed: u64,
) -> Vec<LmBenchRow> {
    let mut train_shard = TokenShard::open_u8(train_path).expect("Failed to open train.bin");
    let mut val_shard = TokenShard::open_u8(val_path).expect("Failed to open val.bin");

    let n_val_batches = (32768 / (batch * seq_len)).clamp(2, 8);
    let mut val_batches = Vec::with_capacity(n_val_batches);
    let mut vrng = Rng::new(77777);
    for _ in 0..n_val_batches {
        let mut in_t = Vec::with_capacity(batch * seq_len);
        let mut tg_t = Vec::with_capacity(batch * seq_len);
        for _ in 0..batch {
            let max_off = val_shard.num_tokens - (seq_len as u64 + 1);
            let off = vrng.next_u64() % max_off;
            let (seq, tgt) = val_shard.read_window(off, seq_len).unwrap();
            in_t.extend_from_slice(&seq);
            tg_t.extend_from_slice(&tgt);
        }
        val_batches.push((in_t, tg_t));
    }

    let swa256 = LayerKind::Swa { window: 256 };
    let dtpr_st = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 32 | 8 | 2, merge_tau: -20.0 };
    let dtpr_dyn = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
    let mes_tpr = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2, merge_tau: -20.0 };
    let mes_kv = LayerKind::MesKv { chunk: 64, cap: 64, tau: 0.70 };

    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
    let fd_swa = iso_ffn_d(swa256, dim, n_heads, 4);
    let fd_dtpr_st = iso_ffn_d(dtpr_st, dim, n_heads, 4);
    let fd_dtpr_dyn = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);
    let fd_mes = iso_ffn_d(mes_tpr, dim, n_heads, 4);
    let fd_mes_kv = iso_ffn_d(mes_kv, dim, n_heads, 4);

    let is_glb = |l: usize| l % 6 == 2 || (n_layers < 6 && l == n_layers / 2);
    let cfg_base: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (LayerKind::Baseline, true, fd_base)).collect();
    let cfg_galois_st: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if is_glb(l) { (dtpr_st, false, fd_dtpr_st) } else { (swa256, true, fd_swa) })
        .collect();
    let cfg_galois_dyn: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if is_glb(l) { (dtpr_dyn, false, fd_dtpr_dyn) } else { (swa256, true, fd_swa) })
        .collect();
    let cfg_mes_kv_full: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (mes_kv, true, fd_mes_kv)).collect();
    let cfg_mes_kv_hyb: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if is_glb(l) { (mes_kv, false, fd_mes_kv) } else { (swa256, true, fd_swa) })
        .collect();
    let cfg_mes_tpr: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (mes_tpr, false, fd_mes)).collect();
    let cfg_mes_tpr_hyb: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if is_glb(l) { (mes_tpr, false, fd_mes) } else { (swa256, true, fd_swa) })
        .collect();

    // Match RTC model's total parameter budget by trimming 1 layer or adjusting FFN width
    let rtc_z2 = RtcConfig::v11_default(2);
    let rtc_extra_params = 8 * dim * dim + 2 * n_heads * DS11_SLOTS * (dim / n_heads);
    let per_layer_trim = rtc_extra_params / n_layers.max(1);
    let ds_rtc_tiers: Vec<(DsTier, usize)> = make_ds11_3tier_schedule(n_layers, dim, n_heads, 1)
        .into_iter()
        .map(|(t, fd)| {
            let sub = per_layer_trim / (2 * dim);
            let fd_adj = ((fd.saturating_sub(sub) + 15) / 16 * 16).max(dim / 2).max(64);
            (t, fd_adj)
        })
        .collect();

    let state_kb_rope_32k = (n_layers * 2 * 32768 * dim * 2) as f64 / 1024.0;
    let n_global = cfg_galois_st.iter().filter(|&&(k, _, _)| !matches!(k, LayerKind::Swa { .. })).count();
    let n_swa = n_layers - n_global;
    let per_mes_kv_bytes = (2 * 64 * dim + 2 * 64 * dim) * 2 + 2 * n_heads * 64 * 4;
    let per_mes_tpr_bytes = ((dim / 16) * 4096 + (dim / 16) * 64 * 48) * 2;
    let state_kb_mes_kv_full = (n_layers * per_mes_kv_bytes) as f64 / 1024.0;
    let state_kb_mes_kv_hyb = (n_swa * 2 * 256 * dim * 2 + n_global * per_mes_kv_bytes) as f64 / 1024.0;
    let state_kb_mes_tpr = (n_layers * per_mes_tpr_bytes) as f64 / 1024.0;
    let state_kb_mes_tpr_hyb = (n_swa * 2 * 256 * dim * 2 + n_global * per_mes_tpr_bytes) as f64 / 1024.0;
    let state_kb_dtpr_hyb = ((n_swa * 2 * 256 * dim + n_global * (dim / 2 / 16) * 4096) * 2) as f64 / 1024.0;

    type Builder = Box<dyn Fn() -> (ContenderModel, f64)>;
    let builders: Vec<(&str, Builder)> = vec![
        (
            "Baseline (RoPE + FA2)",
            Box::new({
                let c = cfg_base.clone();
                move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)), state_kb_rope_32k)
            }),
        ),
        (
            "DeltaFlow v1.1 (1-Tier+SF)",
            Box::new(move || {
                let m = DeltaStreamV11Model::new(256, 256, dim, n_heads, &make_deltaflow_schedule(n_layers, dim, n_heads, 1), false, None, seed);
                let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                (ContenderModel::Ds11(m), skb)
            }),
        ),
        (
            "DeltaStream v1.1 (3-Tier)",
            Box::new(move || {
                let m = DeltaStreamV11Model::new(256, 256, dim, n_heads, &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1), false, None, seed);
                let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                (ContenderModel::Ds11(m), skb)
            }),
        ),
        (
            "DeltaStream v1.1 (3T+RTC Z2)",
            Box::new({
                let t = ds_rtc_tiers.clone();
                move || {
                    let m = DeltaStreamV11Model::new(256, 256, dim, n_heads, &t, false, Some(rtc_z2), seed);
                    let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                    (ContenderModel::Ds11(m), skb)
                }
            }),
        ),
        (
            "Galois MES-KV (Full, c=64)",
            Box::new({
                let c = cfg_mes_kv_full.clone();
                move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)), state_kb_mes_kv_full)
            }),
        ),
        (
            "Galois SWA256+MES-KV (5:1)",
            Box::new({
                let c = cfg_mes_kv_hyb.clone();
                move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)), state_kb_mes_kv_hyb)
            }),
        ),
        (
            "Galois MES-TPR (Full, c=64)",
            Box::new({
                let c = cfg_mes_tpr.clone();
                move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)), state_kb_mes_tpr)
            }),
        ),
        (
            "Galois SWA256+MES-TPR (5:1)",
            Box::new({
                let c = cfg_mes_tpr_hyb.clone();
                move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)), state_kb_mes_tpr_hyb)
            }),
        ),
        (
            "Galois SWA256+DTPR-H (Stat)",
            Box::new({
                let c = cfg_galois_st.clone();
                move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)), state_kb_dtpr_hyb)
            }),
        ),
        (
            "Galois SWA256+DTPR-H (Dyn)",
            Box::new({
                let c = cfg_galois_dyn.clone();
                move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)), state_kb_dtpr_hyb)
            }),
        ),
    ];

    println!("==================================================================================================================");
    if let Some(st) = fixed_steps {
        println!(
            "  GALOIS vs. DELTASTREAM v1.1 — ISO-PARAM EQUAL-STEP LM & EXTRAPOLATION ({} steps, d={}, H={}, L={}, T={}, B={})",
            st, dim, n_heads, n_layers, seq_len, batch
        );
    } else {
        println!(
            "  GALOIS vs. DELTASTREAM v1.1 — ISO-PARAM EQUAL WALL-CLOCK LM & EXTRAPOLATION ({:.0}s/model, d={}, H={}, L={}, T={}, B={})",
            seconds, dim, n_heads, n_layers, seq_len, batch
        );
    }
    println!("==================================================================================================================");
    println!(
        "{:<28} | {:>6} | {:>10} | {:>6} | {:>9} | {:>8} | {:>8}",
        "Architecture", "Params", "State@32K", "Steps", "Bytes/s", "Val BPB", "Delta"
    );
    println!("{}", "-".repeat(94));

    let mut rows_out = Vec::with_capacity(builders.len());
    let mut base_bpb = 0.0f32;

    for (idx, (label, build)) in builders.iter().enumerate() {
        backend::clear_pool();
        let (mut model, state_kb) = build();
        let params_m = model.param_count() as f64 / 1e6;
        let mut trng = Rng::new(12345 ^ seed);

        let mut train_secs = 0.0f64;
        let mut step = 0usize;
        while if let Some(max_st) = fixed_steps { step < max_st } else { train_secs < seconds } {
            let t0 = Instant::now();
            step += 1;
            let frac = if let Some(max_st) = fixed_steps {
                (step as f32 / max_st as f32).min(1.0)
            } else {
                (train_secs / seconds).min(1.0) as f32
            };
            let lr = if frac < 0.05 {
                lr_max * (frac / 0.05).max(0.05)
            } else {
                let p = (frac - 0.05) / 0.95;
                lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };

            let mut in_t = Vec::with_capacity(batch * seq_len);
            let mut tg_t = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let max_off = train_shard.num_tokens - (seq_len as u64 + 1);
                let off = trng.next_u64() % max_off;
                let (seq, tgt) = train_shard.read_window(off, seq_len).unwrap();
                in_t.extend_from_slice(&seq);
                tg_t.extend_from_slice(&tgt);
            }

            model.train_lm_step(&in_t, &tg_t, batch, seq_len, lr, step);
            backend::sync();
            train_secs += t0.elapsed().as_secs_f64();
        }

        let mut val_loss = 0.0f32;
        for (in_t, tg_t) in &val_batches {
            let logits = model.forward_eval(in_t, batch, seq_len);
            let (l, _) = backend::cross_entropy(&logits, tg_t, batch * seq_len, 256);
            val_loss += l;
        }
        let val_bpb = (val_loss / val_batches.len() as f32) / std::f32::consts::LN_2;
        if idx == 0 {
            base_bpb = val_bpb;
        }
        let delta = val_bpb - base_bpb;
        let bps = (step * batch * seq_len) as f64 / train_secs.max(1e-6);
        let state_str = if state_kb >= 1024.0 {
            format!("{:>7.2} MB", state_kb / 1024.0)
        } else {
            format!("{:>7.1} KB", state_kb)
        };
        println!(
            "{:<28} | {:>5.2}M | {:>10} | {:>6} | {:>9.0} | {:>8.4} | {:>+8.4}",
            label, params_m, state_str, step, bps, val_bpb, delta
        );

        let mut extrap_bpb = Vec::new();
        if !eval_lens.is_empty() {
            let mut parts = Vec::with_capacity(eval_lens.len());
            for &elen in eval_lens {
                backend::clear_pool();
                let n_win = ((val_shard.num_tokens as usize).saturating_sub(1) / elen).clamp(1, 4);
                let mut erng = Rng::new(88888 ^ (elen as u64));
                let mut sum = 0.0f32;
                for _ in 0..n_win {
                    let max_off = val_shard.num_tokens - (elen as u64 + 1);
                    let off = erng.next_u64() % max_off;
                    let (seq, tgt) = val_shard.read_window(off, elen).unwrap();
                    let logits = model.forward_eval(&seq, 1, elen);
                    let (loss, _) = backend::cross_entropy(&logits, &tgt, elen, 256);
                    sum += loss / std::f32::consts::LN_2;
                }
                backend::sync();
                let eb = sum / n_win as f32;
                extrap_bpb.push((elen, eb));
                parts.push(format!("L={}: {:.4}", elen, eb));
            }
            println!("    [Zero-Shot Extrap] {}", parts.join(" | "));
        }

        rows_out.push(LmBenchRow {
            name: label.to_string(),
            params_m,
            state_kb_bf16: state_kb,
            steps: step,
            bytes_per_s: bps,
            val_bpb,
            delta_vs_base: delta,
            extrap_bpb,
        });
        drop(model);
        backend::clear_pool();
    }
    println!();
    rows_out
}

// =============================================================================
// Suite 3: Associative Recall — Zoology 2-Token MQAR (Table 8) & Hard-MQAR
// =============================================================================

/// Zoology 2-token Induction MQAR (Arora et al., 2024; DeltaStream v1.1 Table 8):
/// Vocab: keys in `0..64`, values in `64..128`, distractors in `128..162` (total V = 162).
/// Sequence presents `n_kv` adjacent `(key_i, val_i)` pairs, distractors, and `n_q` query keys `key_q`
/// where target at the `key_q` position is `val_q - 64` (0..64, random chance = 1.5625%).
fn gen_zoology_2tok_mqar(
    rng: &mut Rng,
    batch: usize,
    seq_len: usize,
    n_kv: usize,
    n_q: usize,
) -> (Vec<usize>, Vec<Option<usize>>) {
    const N_KEYS: usize = 64;
    const N_VALS: usize = 64;
    assert!(seq_len >= 2 * n_kv + n_q + 2);
    let mut toks = vec![128usize; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            toks[base + t] = 128 + ((rng.next_u64() as usize) % 34);
        }
        let mut keys: Vec<usize> = (0..N_KEYS).collect();
        for i in 0..n_kv {
            let j = i + (rng.next_u64() as usize % (N_KEYS - i));
            keys.swap(i, j);
        }
        let mut vals = Vec::with_capacity(n_kv);
        for i in 0..n_kv {
            let v = (rng.next_u64() as usize) % N_VALS;
            vals.push(v);
            toks[base + 2 * i] = keys[i];
            toks[base + 2 * i + 1] = 64 + v;
        }
        let mut q_ord: Vec<usize> = (0..n_kv).collect();
        for i in 0..n_q {
            let j = i + (rng.next_u64() as usize % (n_kv - i));
            q_ord.swap(i, j);
        }
        // Scatter queries after KV prefix with >=1 spacing
        let q_region = seq_len - 2 * n_kv;
        for j in 0..n_q {
            let pos = 2 * n_kv + (j * q_region) / n_q.max(1);
            let idx = q_ord[j];
            toks[base + pos] = keys[idx];
            tgts[base + pos] = Some(vals[idx]);
        }
    }
    (toks, tgts)
}

pub fn run_mqar_comparison(steps_2tok: usize, steps_hard: usize, seed: u64) {
    let dim = 128usize;
    let n_heads = 4usize; // hd = 32
    let n_layers = 4usize;

    let swa32 = LayerKind::Swa { window: 32 };
    let swa64 = LayerKind::Swa { window: 64 };
    let dtpr_dyn = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
    let mes_tpr = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2, merge_tau: -20.0 };
    let mes_kv_32 = LayerKind::MesKv { chunk: 32, cap: 64, tau: 0.75 };

    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
    let fd_swa = iso_ffn_d(swa64, dim, n_heads, 4);
    let fd_dtpr = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);
    let fd_mes = iso_ffn_d(mes_tpr, dim, n_heads, 4);
    let fd_mkv32 = iso_ffn_d(mes_kv_32, dim, n_heads, 4);

    let cfg_base: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (LayerKind::Baseline, true, fd_base)).collect();
    let cfg_dtpr: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if l == 1 || l == 3 { (dtpr_dyn, false, fd_dtpr) } else { (swa64, true, fd_swa) })
        .collect();
    let cfg_mes: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (mes_tpr, false, fd_mes)).collect();
    let cfg_mkv_full: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (mes_kv_32, true, fd_mkv32)).collect();
    let cfg_mkv_hyb: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if l == 1 || l == 3 { (mes_kv_32, false, fd_mkv32) } else { (swa32, true, fd_swa) })
        .collect();

    // Part A: DeltaStream Table 8 — Fair Converged 2-Token Induction MQAR & Zero-Shot Capacity Scaling
    println!("==================================================================================================================");
    println!(
        "  MQAR PART A: ZOOLOGY 2-TOKEN INDUCTION MQAR & ZERO-SHOT KV SCALING (d={}, H={}, L={}, T=96, KV=16, {} steps)",
        dim, n_heads, n_layers, steps_2tok
    );
    println!("  Evaluates zero-shot KV capacity scaling at kv = 8 (T=96), kv = 16 (T=96), kv = 32 (T=160), kv = 48* (T=224, >hd=32)");
    println!("==================================================================================================================");
    println!(
        "{:<28} | {:>6} | {:>6} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Architecture", "Params", "Time", "KV=8", "KV=16(ID)", "KV=32(2x)", "KV=48*(3x)"
    );
    println!("{}", "-".repeat(92));

    // elastic_kind: 0 = none, 1 = MES-KV (c=64 -> 256), 2 = MES-TPR (c=64 -> 256)
    type MqarBuilderA = Box<dyn Fn() -> (ContenderModel, f32, u8)>;
    let builders_a: Vec<(&str, MqarBuilderA)> = vec![
        ("Baseline (RoPE + FA2)", Box::new({ let c = cfg_base.clone(); move || (ContenderModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)), 1.5e-3, 0) })),
        ("DeltaFlow v1.1 (QAKS-83d)", Box::new(move || (ContenderModel::Ds11(DeltaStreamV11Model::new(162, 64, dim, n_heads, &make_deltaflow_schedule(n_layers, dim, n_heads, 1), false, None, seed)), 2.5e-3, 0))),
        ("DeltaStream v1.1 (3-Tier)", Box::new(move || (ContenderModel::Ds11(DeltaStreamV11Model::new(162, 64, dim, n_heads, &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1), false, None, seed)), 2.5e-3, 0))),
        ("Galois MES-KV (RoPE, c=64)", Box::new({ let c = cfg_mkv_full.clone(); move || (ContenderModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)), 2.0e-3, 1) })),
        ("Galois SWA32+MES-KV (2:2)", Box::new({ let c = cfg_mkv_hyb.clone(); move || (ContenderModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)), 2.0e-3, 1) })),
        ("Galois MES-TPR (Dyn, c=64)", Box::new({ let c = cfg_mes.clone(); move || (ContenderModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)), 2.5e-3, 2) })),
        ("Galois SWA64+DTPR-H (Dyn)", Box::new({ let c = cfg_dtpr.clone(); move || (ContenderModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)), 2.5e-3, 0) })),
    ];

    for (label, build) in builders_a {
        backend::clear_pool();
        let (mut m, peak_lr, ekind) = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20262511 ^ seed);
        let warmup = (steps_2tok / 10).clamp(20, 100);
        let t0 = Instant::now();
        for step in 1..=steps_2tok {
            let (toks, tgts) = gen_zoology_2tok_mqar(&mut rng, 32, 96, 16, 16);
            let lr = if step <= warmup {
                peak_lr * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps_2tok - warmup).max(1) as f32;
                peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_masked_step(&toks, &tgts, 32, 96, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();

        let eval_kv = |mdl: &ContenderModel, nkv: usize, sl: usize| -> f32 {
            let mut erng = Rng::new(91000 + nkv as u64);
            let mut sum = 0.0f32;
            for _ in 0..4 {
                let (et, eg) = gen_zoology_2tok_mqar(&mut erng, 32, sl, nkv, nkv.min(16));
                sum += mdl.eval_masked(&et, &eg, 32, sl);
            }
            sum * 25.0
        };
        let a8 = eval_kv(&m, 8, 96);
        let a16 = eval_kv(&m, 16, 96);
        let a32 = eval_kv(&m, 32, 160);
        let a48 = eval_kv(&m, 48, 224);
        println!(
            "{:<28} | {:>5.2}M | {:>5.1}s | {:>8.2}% | {:>8.2}% | {:>8.2}% | {:>8.2}%",
            label, pm, secs, a8, a16, a32, a48
        );
        if ekind > 0 {
            if let ContenderModel::Arena(ref mut am) = m {
                if ekind == 1 {
                    am.set_mes_kv_knobs(256, 0.75);
                } else {
                    am.set_mes_tpr_knobs(-20.0, 256);
                }
            }
            let e8 = eval_kv(&m, 8, 96);
            let e16 = eval_kv(&m, 16, 96);
            let e32 = eval_kv(&m, 32, 160);
            let e48 = eval_kv(&m, 48, 224);
            println!(
                "{:<28} | {:>5.2}M | {:>5}  | {:>8.2}% | {:>8.2}% | {:>8.2}% | {:>8.2}%",
                "  -> Post-Hoc Elastic c=256", pm, "0.0s", e8, e16, e32, e48
            );
        }
        drop(m);
        backend::clear_pool();
    }

    // Part B: Galois Hard-MQAR (1-Token Atomic Writes, 256 Keys x 8 Values, ID 512/64 -> OOD 4K/192)
    println!("\n==================================================================================================================");
    println!(
        "  MQAR PART B: GALOIS HARD-MQAR ATOMIC LONG-RANGE RECALL (d={}, H={}, L=6, train L=512 KV=64, {} steps)",
        dim, n_heads, steps_hard
    );
    println!("  Tests Non-Induction atomic KV writes + OOD length/capacity extrapolation (Random = 12.50%)");
    println!("  Compares fixed N_s=64 slots (DeltaStream M_persist vs MES-KV/MES-TPR c=64) & Zero-Retrain Elastic c=64->256");
    println!("==================================================================================================================");
    println!(
        "{:<28} | {:>6} | {:>6} | {:>11} | {:>11} | {:>11}",
        "Architecture", "Params", "Time", "ID 512/64", "OOD 2K/128", "OOD 4K/192"
    );
    println!("{}", "-".repeat(86));

    let l6 = 6usize;
    let swa256 = LayerKind::Swa { window: 256 };
    let mes_kv_64 = LayerKind::MesKv { chunk: 64, cap: 64, tau: 0.85 };
    let fd_swa256 = iso_ffn_d(swa256, dim, n_heads, 4);
    let fd_mkv64 = iso_ffn_d(mes_kv_64, dim, n_heads, 4);
    let cfg_base6: Vec<(LayerKind, bool, usize)> = (0..l6).map(|_| (LayerKind::Baseline, true, fd_base)).collect();
    let cfg_mes6: Vec<(LayerKind, bool, usize)> = (0..l6).map(|_| (mes_tpr, false, fd_mes)).collect();
    let cfg_mkv6_nope: Vec<(LayerKind, bool, usize)> = (0..l6).map(|_| (mes_kv_64, false, fd_mkv64)).collect();
    let cfg_mkv6_hyb: Vec<(LayerKind, bool, usize)> = (0..l6)
        .map(|l| if l == 2 || l == 5 { (mes_kv_64, false, fd_mkv64) } else { (swa256, true, fd_swa256) })
        .collect();
    let cfg_dtpr6: Vec<(LayerKind, bool, usize)> = (0..l6)
        .map(|l| if l == 2 || l == 5 { (dtpr_dyn, false, fd_dtpr) } else { (swa256, true, fd_swa256) })
        .collect();

    type MqarBuilderB = Box<dyn Fn() -> (ContenderModel, u8)>;
    let builders_b: Vec<(&str, MqarBuilderB)> = vec![
        ("Baseline (RoPE + FA2)", Box::new({ let c = cfg_base6.clone(); move || (ContenderModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)), 0) })),
        ("DeltaFlow v1.1 (Dyn-SwiGLU)", Box::new(move || (ContenderModel::Ds11(DeltaStreamV11Model::new(2320, 8, dim, n_heads, &make_deltaflow_schedule(l6, dim, n_heads, 2), false, None, seed)), 0))),
        ("DeltaStream v1.1 (3-Tier)", Box::new(move || (ContenderModel::Ds11(DeltaStreamV11Model::new(2320, 8, dim, n_heads, &make_ds11_3tier_schedule(l6, dim, n_heads, 2), false, None, seed)), 0))),
        ("Galois SWA256+DTPR-H (4:2)", Box::new({ let c = cfg_dtpr6.clone(); move || (ContenderModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)), 0) })),
        ("Galois MES-KV (NoPE, c=64)", Box::new({ let c = cfg_mkv6_nope.clone(); move || (ContenderModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)), 1) })),
        ("Galois SWA256+MES-KV (4:2)", Box::new({ let c = cfg_mkv6_hyb.clone(); move || (ContenderModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)), 1) })),
        ("Galois MES-TPR (Dyn, c=64)", Box::new({ let c = cfg_mes6.clone(); move || (ContenderModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)), 2) })),
    ];

    for (label, build) in builders_b {
        backend::clear_pool();
        let (mut m, ekind) = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20261211 ^ seed);
        let warmup = (steps_hard / 20).clamp(20, 60);
        let t0 = Instant::now();
        for step in 1..=steps_hard {
            let (toks, tgts) = gen_hard_mqar_batch(&mut rng, 16, 512, 64, 32, true);
            let lr = if step <= warmup {
                2.0e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps_hard - warmup).max(1) as f32;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_masked_step(&toks, &tgts, 16, 512, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();

        let eval_hm = |mdl: &ContenderModel, elen: usize, nkv: usize, eb: usize, nb: usize, scatter: bool| -> f32 {
            backend::clear_pool();
            let mut erng = Rng::new(77700 + elen as u64 + nkv as u64);
            let mut acc_sum = 0.0f32;
            for _ in 0..nb {
                let (et, eg) = gen_hard_mqar_batch(&mut erng, eb, elen, nkv, 32, scatter);
                acc_sum += mdl.eval_masked(&et, &eg, eb, elen);
            }
            (acc_sum / nb as f32) * 100.0
        };
        let r512 = eval_hm(&m, 512, 64, 16, 2, true);
        let r2k = eval_hm(&m, 2048, 128, 4, 4, false);
        let r4k = eval_hm(&m, 4096, 192, 2, 4, false);
        println!(
            "{:<28} | {:>5.2}M | {:>5.1}s | {:>10.2}% | {:>10.2}% | {:>10.2}%",
            label, pm, secs, r512, r2k, r4k
        );

        // Zero-retraining Post-Hoc Elastic capacity expansion sweep on the exact same trained checkpoint!
        if ekind == 1 {
            if let ContenderModel::Arena(ref mut am) = m {
                am.set_mes_kv_knobs(256, 0.85);
            }
            let e512 = eval_hm(&m, 512, 64, 16, 2, true);
            let e2k = eval_hm(&m, 2048, 128, 4, 4, false);
            let e4k = eval_hm(&m, 4096, 192, 2, 4, false);
            println!(
                "{:<28} | {:>5.2}M | {:>5}  | {:>10.2}% | {:>10.2}% | {:>10.2}%",
                "  -> Post-Hoc Elastic c=256", pm, "0.0s", e512, e2k, e4k
            );
        } else if ekind == 2 {
            if let ContenderModel::Arena(ref mut am) = m {
                am.set_mes_tpr_knobs(-20.0, 256);
            }
            let e512 = eval_hm(&m, 512, 64, 16, 2, true);
            let e2k = eval_hm(&m, 2048, 128, 4, 4, false);
            let e4k = eval_hm(&m, 4096, 192, 2, 4, false);
            println!(
                "{:<28} | {:>5.2}M | {:>5}  | {:>10.2}% | {:>10.2}% | {:>10.2}%",
                "  -> Post-Hoc Elastic c=256", pm, "0.0s", e512, e2k, e4k
            );
            if let ContenderModel::Arena(ref mut am) = m {
                am.set_mes_tpr_knobs(-20.0, 0);
            }
            let a512 = eval_hm(&m, 512, 64, 16, 2, true);
            let a2k = eval_hm(&m, 2048, 128, 4, 4, false);
            let a4k = eval_hm(&m, 4096, 192, 2, 4, false);
            println!(
                "{:<28} | {:>5.2}M | {:>5}  | {:>10.2}% | {:>10.2}% | {:>10.2}%",
                "  -> Post-Hoc Adaptive O(L)", pm, "0.0s", a512, a2k, a4k
            );
        }
        drop(m);
        backend::clear_pool();
    }
    println!();
}

// =============================================================================
// Suite 4: Z-Axis Cycle Pointer Chasing & RTC Z*->Z=1 Memoization (`z-chase`)
// =============================================================================

/// Random N-cycle pointer chasing (DeltaStream v1.1 Table 9):
/// Entities `0..n_nodes`, delimiter `n_nodes`, pad `n_nodes + 1` (vocab = `n_nodes + 2`).
/// Sequence presents all `n_nodes` directed edges `(u, f(u), delim)` in random order,
/// followed by start query `x_0` at the final token (`seq_len = 3 * n_nodes + 1`).
/// Ground-truth target at the final token for hop count `z_hops` is `f^[z_hops](x_0)`
/// (single N-cycle so 0% identity shortcut for 1 <= z_hops < n_nodes, wrap-around at z_hops = n_nodes).
fn gen_cycle_pointer_batch(
    rng: &mut Rng,
    batch: usize,
    n_nodes: usize,
    z_hops: usize,
) -> (Vec<usize>, Vec<Option<usize>>, usize) {
    let delim = n_nodes;
    let seq_len = 3 * n_nodes + 1;
    let mut toks = vec![delim; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];

    for b in 0..batch {
        let base = b * seq_len;
        // Generate a single random N-cycle permutation
        let mut cycle: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            cycle.swap(i, j);
        }
        let mut next_of = vec![0usize; n_nodes];
        for i in 0..n_nodes {
            next_of[cycle[i]] = cycle[(i + 1) % n_nodes];
        }
        // Shuffle edge presentation order so positional index leaks nothing
        let mut edge_order: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            edge_order.swap(i, j);
        }
        for (slot, &u) in edge_order.iter().enumerate() {
            toks[base + 3 * slot] = u;
            toks[base + 3 * slot + 1] = next_of[u];
            toks[base + 3 * slot + 2] = delim;
        }
        let x0 = (rng.next_u64() as usize) % n_nodes;
        toks[base + 3 * n_nodes] = x0;
        let mut cur = x0;
        for _ in 0..z_hops {
            cur = next_of[cur];
        }
        tgts[base + 3 * n_nodes] = Some(cur);
    }
    (toks, tgts, seq_len)
}

/// Two-chunk RTC Chained Memoization Episode (`commit_chunk = 3 * n_nodes + 1`, total `T = 2 * commit_chunk`):
/// - Chunk 0 presents the N-cycle edges + query `x_0` at `t = commit_chunk - 1` (target = `f^[z_star](x_0)`),
///   executed with `Z* = z_star` hops and consolidated at the chunk boundary via Single-Commit.
/// - Chunk 1 presents distractors + the SAME start query `x_0` at `t = 2 * commit_chunk - 1`
///   (target = `f^[z_star](x_0)`), executed with ONLY **`Z = 1` hop**!
fn gen_rtc_two_chunk_memo_batch(
    rng: &mut Rng,
    batch: usize,
    n_nodes: usize,
    z_star: usize,
) -> (Vec<usize>, Vec<Option<usize>>, usize, usize) {
    let delim = n_nodes;
    let pad = n_nodes + 1;
    let cc_len = 3 * n_nodes + 1;
    let seq_len = 2 * cc_len;
    let mut toks = vec![pad; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];

    for b in 0..batch {
        let base = b * seq_len;
        let mut cycle: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            cycle.swap(i, j);
        }
        let mut next_of = vec![0usize; n_nodes];
        for i in 0..n_nodes {
            next_of[cycle[i]] = cycle[(i + 1) % n_nodes];
        }
        let mut edge_order: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            edge_order.swap(i, j);
        }
        for (slot, &u) in edge_order.iter().enumerate() {
            toks[base + 3 * slot] = u;
            toks[base + 3 * slot + 1] = next_of[u];
            toks[base + 3 * slot + 2] = delim;
        }
        let x0 = (rng.next_u64() as usize) % n_nodes;
        let mut ans = x0;
        for _ in 0..z_star {
            ans = next_of[ans];
        }
        // Chunk 0 end query (solved in Z* hops -> Single-Commit!)
        toks[base + cc_len - 1] = x0;
        tgts[base + cc_len - 1] = Some(ans);

        // Chunk 1 filler + repeated query x0 at end of Chunk 1 (must be solved in Z = 1 hop via RTC memoization!)
        for t in cc_len..(seq_len - 1) {
            toks[base + t] = if t % 2 == 0 { pad } else { delim };
        }
        toks[base + seq_len - 1] = x0;
        tgts[base + seq_len - 1] = Some(ans);
    }
    (toks, tgts, seq_len, cc_len)
}

pub fn run_z_chase_comparison(steps: usize, seed: u64) {
    let n_nodes = 8usize;
    let vocab = n_nodes + 2;
    let dim = 128usize;
    let n_heads = 4usize; // hd = 32

    println!("==================================================================================================================");
    println!(
        "  Z-AXIS PART A: 8-CYCLE MULTI-HOP POINTER CHASING EXTRAPOLATION (Train Z=1..4 -> Zero-Shot Z=5..8, {} steps)",
        steps
    );
    println!("  1,024 held-out 8-cycles, 0% identity shortcut on Z=1..7, full-cycle wrap at Z=8 (Chance = 12.50%)");
    println!("==================================================================================================================");
    println!(
        "{:<34} | {:>6} | {:>6} | {:>8} | {:>8} | {:>8} | {:>8}",
        "Architecture", "Params", "Time", "Z=4(ID)", "Z=5(OOD)", "Z=7(OOD)", "Z=8(Wrap)"
    );
    println!("{}", "-".repeat(94));

    // Fixed-depth baselines (4L RoPE+FA2 and 4L Galois DTPR-H trained directly on Z=1..4)
    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 2);
    let dtpr_st = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 32 | 8 | 2, merge_tau: -20.0 };
    let fd_dtpr = iso_ffn_d(dtpr_st, dim, n_heads, 2);
    let fixed_baselines: Vec<(&str, Vec<(LayerKind, bool, usize)>)> = vec![
        ("Fixed-4L RoPE + FA2", (0..4).map(|_| (LayerKind::Baseline, true, fd_base)).collect()),
        ("Fixed-4L Galois DTPR-H", (0..4).map(|_| (dtpr_st, false, fd_dtpr)).collect()),
    ];

    for (label, lcfg) in fixed_baselines {
        let mut m = ArenaLM::new(vocab, n_nodes, dim, n_heads, &lcfg, seed);
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(50505 ^ seed);
        let warmup = (steps / 10).clamp(20, 80);
        let t0 = Instant::now();
        for step in 1..=steps {
            let max_z = if step <= steps / 3 { 2 } else { 4 };
            let z_cur = 1 + (step % max_z);
            let (toks, tgts, sl) = gen_cycle_pointer_batch(&mut rng, 32, n_nodes, z_cur);
            let lr = if step <= warmup {
                2.0e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let eval_z = |zh: usize| -> f32 {
            let mut erng = Rng::new(88000 + zh as u64);
            let mut sum = 0.0f32;
            for _ in 0..8 {
                let (et, eg, sl) = gen_cycle_pointer_batch(&mut erng, 128, n_nodes, zh);
                sum += m.eval_masked(&et, &eg, 128, sl).0;
            }
            (sum / 8.0) * 100.0
        };
        println!(
            "{:<34} | {:>5.2}M | {:>5.1}s | {:>7.2}% | {:>7.2}% | {:>7.2}% | {:>7.2}%",
            label, pm, secs, eval_z(4), eval_z(5), eval_z(7), eval_z(8)
        );
        drop(m);
        backend::clear_pool();
    }

    // DeltaStream Table 9 2x2 Z-Core cells + v1.1 Dual-Tier RTC Z-Core (1-layer backbone + Z-Core)
    let backbone_1l = vec![(DsTier::DeltaFlow { qaks_mode: 1, use_stateflow: false }, 256usize)];
    let z_cells: Vec<(&str, RtcConfig)> = vec![
        (
            "DS Z-Core (Untied + Mutable S)",
            RtcConfig { z_steps: 4, tied_wq: false, immutable_mem: false, dual_tier: false, rtc_commit: false, commit_chunk: 32, commit_bias_init: -3.0 },
        ),
        (
            "DS Z-Core (Untied + Immutable S)",
            RtcConfig { z_steps: 4, tied_wq: false, immutable_mem: true, dual_tier: false, rtc_commit: false, commit_chunk: 32, commit_bias_init: -3.0 },
        ),
        (
            "DS Z-Core (Tied W_q + Immutable S)",
            RtcConfig { z_steps: 4, tied_wq: true, immutable_mem: true, dual_tier: false, rtc_commit: false, commit_chunk: 32, commit_bias_init: -3.0 },
        ),
        (
            "DS v1.1 Dual-Tier RTC Z-Core",
            RtcConfig { z_steps: 4, tied_wq: true, immutable_mem: true, dual_tier: true, rtc_commit: false, commit_chunk: 32, commit_bias_init: -3.0 },
        ),
    ];

    for (label, rcfg) in z_cells {
        let mut m = DeltaStreamV11Model::new(vocab, n_nodes, dim, n_heads, &backbone_1l, false, Some(rcfg), seed);
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(50505 ^ seed);
        let warmup = (steps / 10).clamp(20, 80);
        let t0 = Instant::now();
        for step in 1..=steps {
            let max_z = if step <= steps / 3 { 2 } else { 4 };
            let z_cur = 1 + (step % max_z);
            let (toks, tgts, sl) = gen_cycle_pointer_batch(&mut rng, 32, n_nodes, z_cur);
            let lr = if step <= warmup {
                2.5e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
                2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step, Some(z_cur), None);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let eval_z = |zh: usize| -> f32 {
            let mut erng = Rng::new(88000 + zh as u64);
            let mut sum = 0.0f32;
            for _ in 0..8 {
                let (et, eg, sl) = gen_cycle_pointer_batch(&mut erng, 128, n_nodes, zh);
                sum += m.eval_masked_z(&et, &eg, 128, sl, Some(zh), None);
            }
            (sum / 8.0) * 100.0
        };
        println!(
            "{:<34} | {:>5.2}M | {:>5.1}s | {:>7.2}% | {:>7.2}% | {:>7.2}% | {:>7.2}%",
            label, pm, secs, eval_z(4), eval_z(5), eval_z(7), eval_z(8)
        );
        drop(m);
        backend::clear_pool();
    }

    // Part B: v1.1 RTC Cross-Chunk Single-Commit Memoization Test (Chunk 0 Z*=4 -> Chunk 1 Z=1!)
    let cc_len = 3 * n_nodes + 1;
    let z_star = 4usize;
    let sch_memo = [z_star, 1usize]; // Chunk 0 thinks for Z*=4 hops; Chunk 1 thinks for ONLY Z=1 hop!
    println!("\n==================================================================================================================");
    println!(
        "  Z-AXIS PART B: v1.1 READ-THINK-CONSOLIDATE (RTC) CROSS-CHUNK Z*={} -> Z=1 MEMOIZATION TEST ({} steps)",
        z_star, steps
    );
    println!("  Chunk 0 solves 4-hop chain at Z*=4; Chunk 1 re-queries x_0 with ONLY Z=1 hop (Chance = 12.50%)");
    println!("==================================================================================================================");
    println!(
        "{:<38} | {:>6} | {:>16} | {:>20}",
        "Architecture", "Params", "Chunk 0 (Z*=4)", "Chunk 1 (Z=1 Memo!)"
    );
    println!("{}", "-".repeat(90));

    let rtc_cases: Vec<(&str, bool, f32)> = vec![
        ("Dual-Tier Z-Core (No Single-Commit)", false, -3.0),
        ("v1.1 RTC Z-Core (+ 3-Signal Commit)", true, -0.5),
    ];
    for (label, do_commit, b0_init) in rtc_cases {
        backend::clear_pool();
        let rcfg = RtcConfig {
            z_steps: z_star,
            tied_wq: true,
            immutable_mem: true,
            dual_tier: true,
            rtc_commit: do_commit,
            commit_chunk: cc_len,
            commit_bias_init: b0_init,
        };
        let mut m = DeltaStreamV11Model::new(vocab, n_nodes, dim, n_heads, &backbone_1l, false, Some(rcfg), seed);
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(60606 ^ seed);
        let warmup = (steps / 10).clamp(20, 60);
        let phase1_end = (steps * 55) / 100;
        for step in 1..=steps {
            let lr = if step <= warmup {
                2.5e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
                2.5e-3 * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            if step <= phase1_end {
                // Phase 1: Curriculum on single-chunk Z=1..4 so stationary W_q masters 4-hop reasoning on Chunk 0
                let max_z = if step <= phase1_end / 2 { 2 } else { 4 };
                let z_cur = 1 + (step % max_z);
                let (toks, tgts, sl) = gen_cycle_pointer_batch(&mut rng, 32, n_nodes, z_cur);
                m.train_step_masked(&toks, &tgts, 32, sl, lr, step, Some(z_cur), None);
            } else {
                // Phase 2: Two-chunk [Z*=4, Z=1] episode — Chunk 0 thinks Z*=4 & consolidates; Chunk 1 recalls in Z=1!
                let (toks, tgts, sl, _) = gen_rtc_two_chunk_memo_batch(&mut rng, 32, n_nodes, z_star);
                m.train_step_masked(&toks, &tgts, 32, sl, lr, step, Some(z_star), Some(&sch_memo));
            }
        }

        // Evaluate Chunk 0 (Z*=4) and Chunk 1 (Z=1) accuracy separately
        let mut erng = Rng::new(97531);
        let (et, _eg, sl, _) = gen_rtc_two_chunk_memo_batch(&mut erng, 256, n_nodes, z_star);
        let mut tgts_c0 = vec![None; 256 * sl];
        let mut tgts_c1 = vec![None; 256 * sl];
        for b in 0..256 {
            tgts_c0[b * sl + cc_len - 1] = _eg[b * sl + cc_len - 1];
            tgts_c1[b * sl + sl - 1] = _eg[b * sl + sl - 1];
        }
        let acc_c0 = m.eval_masked_z(&et, &tgts_c0, 256, sl, Some(z_star), Some(&sch_memo)) * 100.0;
        let acc_c1 = m.eval_masked_z(&et, &tgts_c1, 256, sl, Some(z_star), Some(&sch_memo)) * 100.0;
        println!(
            "{:<38} | {:>5.2}M | {:>15.2}% | {:>19.2}%",
            label, pm, acc_c0, acc_c1
        );
        drop(m);
        backend::clear_pool();
    }
    println!();
}

// =============================================================================
// Suite 5: Non-Abelian S_3 Group Composition (`galois ds11 s3`)
// =============================================================================

pub fn run_s3_comparison(steps: usize, seed: u64) {
    let dim = 128usize;
    let n_heads = 4usize; // hd = 32 across all models
    let n_layers = 3usize;

    let dtpr_st = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 32 | 8 | 2, merge_tau: -20.0 };
    let dtpr_dyn = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
    let fd_dtpr_st = iso_ffn_d(dtpr_st, dim, n_heads, 4);
    let fd_dtpr_dyn = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);

    let cfg_base: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (LayerKind::Baseline, true, fd_base)).collect();
    let cfg_dtpr_st: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (dtpr_st, false, fd_dtpr_st)).collect();
    let cfg_dtpr_dyn: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (dtpr_dyn, false, fd_dtpr_dyn)).collect();
    let plain_gdn_tiers: Vec<(DsTier, usize)> = (0..n_layers)
        .map(|_| {
            let t = DsTier::DeltaFlow { qaks_mode: 0, use_stateflow: false };
            (t, ds_iso_ffn_d(t, dim, n_heads, 4))
        })
        .collect();

    type S3Builder = Box<dyn Fn() -> ContenderModel>;
    let builders: Vec<(&str, S3Builder)> = vec![
        ("Baseline (RoPE + FA2)", Box::new({ let c = cfg_base.clone(); move || ContenderModel::Arena(ArenaLM::new(6, 6, dim, n_heads, &c, seed)) })),
        ("GDN 1-Tier (No-QAKS, No-SF)", Box::new({ let t = plain_gdn_tiers.clone(); move || ContenderModel::Ds11(DeltaStreamV11Model::new(6, 6, dim, n_heads, &t, false, None, seed)) })),
        ("DeltaFlow v1.1 (QAKS + SF)", Box::new(move || ContenderModel::Ds11(DeltaStreamV11Model::new(6, 6, dim, n_heads, &make_deltaflow_schedule(n_layers, dim, n_heads, 1), false, None, seed)))),
        ("DeltaStream v1.1 (3-Tier+SC)", Box::new(move || ContenderModel::Ds11(DeltaStreamV11Model::new(6, 6, dim, n_heads, &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1), false, None, seed)))),
        ("Galois DTPR-H (Static QAKS)", Box::new({ let c = cfg_dtpr_st.clone(); move || ContenderModel::Arena(ArenaLM::new(6, 6, dim, n_heads, &c, seed)) })),
        ("Galois DTPR-H (Dyn-SwiGLU)", Box::new({ let c = cfg_dtpr_dyn.clone(); move || ContenderModel::Arena(ArenaLM::new(6, 6, dim, n_heads, &c, seed)) })),
    ];

    println!("==================================================================================================================");
    println!(
        "  S_3 NON-ABELIAN GROUP STATE TRACKING ({} steps, d={}, L={}, train L=32 -> OOD L=128, 256 | Chance = 16.67%)",
        steps, dim, n_layers
    );
    println!("==================================================================================================================");
    println!(
        "{:<30} | {:>6} | {:>6} | {:>10} | {:>11} | {:>11}",
        "Architecture", "Params", "Time", "ID L=32", "OOD L=128", "OOD L=256"
    );
    println!("{}", "-".repeat(88));

    for (label, build) in builders {
        backend::clear_pool();
        let mut m = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20002 ^ seed);
        let t0 = Instant::now();
        for step in 1..=steps {
            let (toks, tgts, sl) = gen_s3_batch(&mut rng, 32, 32);
            let lr = 3.0e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / steps as f32).cos())).max(0.1);
            m.train_masked_step(&toks, &tgts, 32, sl, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();

        let mut erng = Rng::new(90002);
        let (t32, g32, _) = gen_s3_batch(&mut erng, 128, 32);
        let a32 = m.eval_masked(&t32, &g32, 128, 32) * 100.0;
        let (t128, g128, _) = gen_s3_batch(&mut erng, 128, 128);
        let a128 = m.eval_masked(&t128, &g128, 128, 128) * 100.0;
        let (t256, g256, _) = gen_s3_batch(&mut erng, 64, 256);
        let a256 = m.eval_masked(&t256, &g256, 64, 256) * 100.0;
        println!(
            "{:<30} | {:>5.2}M | {:>5.1}s | {:>9.2}% | {:>10.2}% | {:>10.2}%",
            label, pm, secs, a32, a128, a256
        );
        drop(m);
        backend::clear_pool();
    }
    println!();
}

// =============================================================================
// Suite 6: O(1) State Memory & Long-Context Prefill Latency (`galois ds11 profile`)
// =============================================================================

pub fn run_profile_comparison(dim: usize, n_heads: usize, n_layers: usize, lens: &[usize], iters: usize) {
    let swa256 = LayerKind::Swa { window: 256 };
    let dtpr_dyn = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
    let mes_tpr = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2, merge_tau: -20.0 };
    let mes_kv = LayerKind::MesKv { chunk: 64, cap: 64, tau: 0.70 };
    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
    let fd_swa = iso_ffn_d(swa256, dim, n_heads, 4);
    let fd_dtpr = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);
    let fd_mes = iso_ffn_d(mes_tpr, dim, n_heads, 4);
    let fd_mkv = iso_ffn_d(mes_kv, dim, n_heads, 4);

    let cfg_base: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (LayerKind::Baseline, true, fd_base)).collect();
    let cfg_dtpr: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if l % 6 == 2 { (dtpr_dyn, false, fd_dtpr) } else { (swa256, true, fd_swa) })
        .collect();
    let cfg_mes: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (mes_tpr, false, fd_mes)).collect();
    let cfg_mes_hyb: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if l % 6 == 2 { (mes_tpr, false, fd_mes) } else { (swa256, true, fd_swa) })
        .collect();
    let cfg_mkv_full: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (mes_kv, true, fd_mkv)).collect();
    let cfg_mkv_hyb: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if l % 6 == 2 { (mes_kv, false, fd_mkv) } else { (swa256, true, fd_swa) })
        .collect();

    let n_global = cfg_dtpr.iter().filter(|&&(k, _, _)| !matches!(k, LayerKind::Swa { .. })).count();
    let n_swa = n_layers - n_global;
    let per_mkv_bytes = (2 * 64 * dim + 2 * 64 * dim) * 2 + 2 * n_heads * 64 * 4;
    let per_mes_bytes = ((dim / 16) * 4096 + (dim / 16) * 64 * 48) * 2;
    let state_mb_mkv_full = (n_layers * per_mkv_bytes) as f64 / (1024.0 * 1024.0);
    let state_mb_mkv_hyb = (n_swa * 2 * 256 * dim * 2 + n_global * per_mkv_bytes) as f64 / (1024.0 * 1024.0);
    let state_mb_mes = (n_layers * per_mes_bytes) as f64 / (1024.0 * 1024.0);
    let state_mb_mes_hyb = (n_swa * 2 * 256 * dim * 2 + n_global * per_mes_bytes) as f64 / (1024.0 * 1024.0);
    let state_mb_dtpr = ((n_swa * 2 * 256 * dim + n_global * (dim / 2 / 16) * 4096) * 2) as f64 / (1024.0 * 1024.0);

    type ProfBuilder = Box<dyn Fn() -> (ContenderModel, Option<f64>)>;
    let builders: Vec<(&str, ProfBuilder)> = vec![
        ("Baseline (RoPE + FA2)", Box::new({ let c = cfg_base.clone(); move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)), None) })),
        ("DeltaFlow v1.1 (1-Tier+SF)", Box::new(move || {
            let m = DeltaStreamV11Model::new(256, 256, dim, n_heads, &make_deltaflow_schedule(n_layers, dim, n_heads, 1), false, None, 42);
            let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
            (ContenderModel::Ds11(m), Some(mb))
        })),
        ("DeltaStream v1.1 (3-Tier)", Box::new(move || {
            let m = DeltaStreamV11Model::new(256, 256, dim, n_heads, &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1), false, None, 42);
            let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
            (ContenderModel::Ds11(m), Some(mb))
        })),
        ("DeltaStream v1.1 (HG S=4 3T)", Box::new(move || {
            let m = DeltaStreamV11Model::new(256, 256, dim, n_heads, &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1), true, None, 42);
            let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
            (ContenderModel::Ds11(m), Some(mb))
        })),
        ("Galois MES-KV (Full, c=64)", Box::new({ let c = cfg_mkv_full.clone(); move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)), Some(state_mb_mkv_full)) })),
        ("Galois SWA256+MES-KV (5:1)", Box::new({ let c = cfg_mkv_hyb.clone(); move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)), Some(state_mb_mkv_hyb)) })),
        ("Galois MES-TPR (Full, c=64)", Box::new({ let c = cfg_mes.clone(); move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)), Some(state_mb_mes)) })),
        ("Galois SWA256+MES-TPR (5:1)", Box::new({ let c = cfg_mes_hyb.clone(); move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)), Some(state_mb_mes_hyb)) })),
        ("Galois SWA256+DTPR-H (5:1)", Box::new({ let c = cfg_dtpr.clone(); move || (ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)), Some(state_mb_dtpr)) })),
    ];

    println!("==================================================================================================================");
    println!(
        "  O(1) STATE FOOTPRINT & NO-GRAD PREFILL THROUGHPUT SCALING (d={}, H={}, L={}, B=1)",
        dim, n_heads, n_layers
    );
    println!("==================================================================================================================");
    let mut hdr = format!("{:<28} | {:>6} | {:>10} | {:>10}", "Architecture", "Params", "State@32K", "State@128K");
    for &l in lens {
        hdr.push_str(&format!(" | {:>9}", format!("T={}", l)));
    }
    hdr.push_str(" |   32K tok/s");
    println!("{}", hdr);
    println!("{}", "-".repeat(hdr.len()));

    let max_l = *lens.iter().max().unwrap_or(&32768);
    let toks_all: Vec<usize> = (0..max_l).map(|i| (i * 31 + 7) % 256).collect();

    for (label, build) in builders {
        backend::clear_pool();
        let (m, o1_mb_opt) = build();
        let pm = m.param_count() as f64 / 1e6;
        let (s32, s128) = if let Some(mb) = o1_mb_opt {
            (format!("{:.2} MB", mb), format!("{:.2} MB", mb))
        } else {
            let mb32 = (n_layers * 2 * 32768 * dim * 2) as f64 / (1024.0 * 1024.0);
            let mb128 = mb32 * 4.0;
            (format!("{:.1} MB", mb32), format!("{:.1} MB", mb128))
        };
        let mut line = format!("{:<28} | {:>5.1}M | {:>10} | {:>10}", label, pm, s32, s128);
        let mut last_tok_s = 0.0f64;
        for &l in lens {
            let slice = &toks_all[..l];
            let _ = m.forward_eval(slice, 1, l);
            backend::sync();
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = m.forward_eval(slice, 1, l);
                backend::sync();
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_ms = times[times.len() / 2];
            last_tok_s = (l as f64) / (med_ms / 1000.0);
            line.push_str(&format!(" | {:>7.1}ms", med_ms));
        }
        line.push_str(&format!(" | {:>11.0}", last_tok_s));
        println!("{}", line);
        drop(m);
        backend::clear_pool();
    }
    println!();
}

// =============================================================================
// CLI Dispatcher (`galois ds11 <SUBCOMMAND>`)
// =============================================================================

fn print_ds11_help() {
    println!(
        r#"Usage: galois ds11 <SUBCOMMAND> [OPTIONS]

Head-to-Head Comparison of Project Galois (DTPR-H / MES-TPR) vs. DeltaStream v1.1
(DOI: 10.5281/zenodo.25110505 — DeltaFlow + SynapseCore + Zero-Spill M_persist + RTC Z-Core).

Subcommands:
  verify      Run strict causality (`future_leak == 0.00e0`), Theorem 10 QAKS, & E2E RTC gradcheck
  lm          Iso-Param LM & 64x Zero-Shot Length Extrapolation (`T=512 -> 32K`)
  mqar        Zoology 2-Token Induction MQAR (Table 8 KV scaling) + Galois Hard-MQAR (512..4K)
  z-chase     8-Cycle Multi-Hop Pointer Chasing (Z=1..4 -> Z=5..8) + RTC Z*=4 -> Z=1 Memoization
  s3          Non-Abelian S_3 Group State Tracking (`ID L=32 -> OOD L=128, 256`)
  profile     O(1) BF16 State Memory Footprint & No-Grad Prefill Latency (`T=512..32K`)
  all         Run the complete verification + multi-axis benchmark suite

Options:
  --seconds <F>       Wall-clock training budget per LM model (default: 30)
  --steps <N>         Fixed training steps override (for `lm`, `mqar`, `z-chase`, `s3`)
  --dim <N>           LM / profile hidden dimension (default: 256 for lm, 512 for profile)
  --heads <N>         Number of heads (default: 4 for lm, 8 for profile; dim/heads in {{32, 64}})
  --layers <N>        Number of layers (default: 6 for lm, 16 for profile)
  --seq-len <N>       Training sequence length for LM (default: 512)
  --batch <N>         Batch size for LM (default: 8)
  --lr <F>            Peak learning rate for LM (default: 2e-3)
  --eval-lens <CSV>   Zero-shot evaluation lengths (default: 512,2048,8192,16384,32768)
  --seed <N>          Random seed (default: 42)
  --train <PATH>      UTF-8 byte train shard (default: /home/nixos/.hyph/data/train.bin)
  --val <PATH>        UTF-8 byte val shard (default: /home/nixos/.hyph/data/val.bin)
  --json <PATH>       Save LM summary JSON to file"#
    );
}

pub fn run_ds11_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    if sub == "help" || sub == "--help" || sub == "-h" {
        print_ds11_help();
        return;
    }

    let mut seconds = 30.0f64;
    let mut steps_opt: Option<usize> = None;
    let mut dim_opt: Option<usize> = None;
    let mut heads_opt: Option<usize> = None;
    let mut layers_opt: Option<usize> = None;
    let mut seq_len = 512usize;
    let mut batch_opt: Option<usize> = None;
    let mut lr = 2.0e-3f32;
    let mut seed = 42u64;
    let mut eval_lens = vec![512usize, 2048, 8192, 16384, 32768];
    let mut train_path = "/home/nixos/.hyph/data/train.bin".to_string();
    let mut val_path = "/home/nixos/.hyph/data/val.bin".to_string();
    let mut json_out: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => { seconds = args[i + 1].parse().unwrap(); i += 2; }
            "--steps" if i + 1 < args.len() => { steps_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--dim" if i + 1 < args.len() => { dim_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--heads" if i + 1 < args.len() => { heads_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--layers" if i + 1 < args.len() => { layers_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--seq-len" if i + 1 < args.len() => { seq_len = args[i + 1].parse().unwrap(); i += 2; }
            "--batch" if i + 1 < args.len() => { batch_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--lr" if i + 1 < args.len() => { lr = args[i + 1].parse().unwrap(); i += 2; }
            "--seed" if i + 1 < args.len() => { seed = args[i + 1].parse().unwrap(); i += 2; }
            "--eval-lens" if i + 1 < args.len() => {
                eval_lens = args[i + 1].split(',').filter_map(|s| s.trim().parse().ok()).collect();
                i += 2;
            }
            "--train" if i + 1 < args.len() => { train_path = args[i + 1].clone(); i += 2; }
            "--val" if i + 1 < args.len() => { val_path = args[i + 1].clone(); i += 2; }
            "--json" if i + 1 < args.len() => { json_out = Some(args[i + 1].clone()); i += 2; }
            _ => { i += 1; }
        }
    }

    match sub {
        "verify" => run_verify_suite(),
        "lm" => {
            let d = dim_opt.unwrap_or(256);
            let h = heads_opt.unwrap_or(4);
            let l = layers_opt.unwrap_or(6);
            let b = batch_opt.unwrap_or((4096 / seq_len).max(1));
            let rows = run_lm_comparison(&train_path, &val_path, seconds, steps_opt, d, h, l, seq_len, b, lr, &eval_lens, seed);
            if let Some(ref jp) = json_out {
                write_lm_json(jp, &rows, d, h, l, seq_len, b, seconds, steps_opt);
            }
        }
        "mqar" => {
            let s_2tok = steps_opt.map(|s| s.min(600)).unwrap_or(600);
            let s_hard = steps_opt.unwrap_or(1000);
            run_mqar_comparison(s_2tok, s_hard, seed);
        }
        "z-chase" => {
            let st = steps_opt.unwrap_or(700);
            run_z_chase_comparison(st, seed);
        }
        "s3" => {
            let st = steps_opt.unwrap_or(1500);
            run_s3_comparison(st, seed);
        }
        "profile" => {
            let d = dim_opt.unwrap_or(512);
            let h = heads_opt.unwrap_or(8);
            let l = layers_opt.unwrap_or(16);
            run_profile_comparison(d, h, l, &eval_lens, 3);
        }
        "all" => {
            run_verify_suite();
            let d = dim_opt.unwrap_or(256);
            let h = heads_opt.unwrap_or(4);
            let l = layers_opt.unwrap_or(6);
            let b = batch_opt.unwrap_or((4096 / seq_len).max(1));
            let rows = run_lm_comparison(&train_path, &val_path, seconds, steps_opt, d, h, l, seq_len, b, lr, &eval_lens, seed);
            if let Some(ref jp) = json_out {
                write_lm_json(jp, &rows, d, h, l, seq_len, b, seconds, steps_opt);
            }
            run_mqar_comparison(900, 700, seed);
            run_z_chase_comparison(650, seed);
            run_s3_comparison(1500, seed);
            run_profile_comparison(512, 8, 16, &[512, 2048, 8192, 16384, 32768], 3);
        }
        _ => print_ds11_help(),
    }
}

fn write_lm_json(
    path: &str,
    rows: &[LmBenchRow],
    dim: usize,
    n_heads: usize,
    n_layers: usize,
    seq_len: usize,
    batch: usize,
    seconds: f64,
    steps_opt: Option<usize>,
) {
    if let Some(parent) = std::path::Path::new(path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!("  \"zenodo_doi\": \"10.5281/zenodo.25110505\",\n"));
    s.push_str(&format!("  \"dim\": {}, \"n_heads\": {}, \"n_layers\": {}, \"seq_len\": {}, \"batch\": {},\n", dim, n_heads, n_layers, seq_len, batch));
    s.push_str(&format!("  \"seconds\": {:.2}, \"fixed_steps\": {},\n", seconds, steps_opt.map(|v| v.to_string()).unwrap_or_else(|| "null".to_string())));
    s.push_str("  \"models\": [\n");
    for (i, r) in rows.iter().enumerate() {
        let ex: Vec<String> = r.extrap_bpb.iter().map(|(l, v)| format!("\"{}\": {:.4}", l, v)).collect();
        s.push_str(&format!(
            "    {{\"name\": \"{}\", \"params_m\": {:.3}, \"state_kb_bf16\": {:.2}, \"steps\": {}, \"bytes_per_s\": {:.1}, \"val_bpb\": {:.4}, \"delta_vs_base\": {:.4}, \"extrap_bpb\": {{{}}}}}",
            r.name, r.params_m, r.state_kb_bf16, r.steps, r.bytes_per_s, r.val_bpb, r.delta_vs_base, ex.join(", ")
        ));
        if i + 1 < rows.len() {
            s.push(',');
        }
        s.push('\n');
    }
    s.push_str("  ]\n}\n");
    let _ = fs::write(path, s);
}
