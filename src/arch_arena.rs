//! 5-Architecture Arena: Unified Synthetic Capability & Iso-Param Wall-Clock LM Benchmark
//!
//! Contenders (all backed by verified custom CUDA C++ kernels):
//!   0. Baseline (RoPE + FA2)
//!   1. Hybrid GGA-50% (SO(8) 2-Householder Gauge-Transport Attention)
//!   2. DPB-FA (Dual-Polarity Bilinear FlashAttention, ReLU^2 +/- channels, zero exp)
//!   3. CREA (Causal Resolvent Equilibrium Attention, exact nilpotent fixed-point + IFT)
//!   4. ASQE (Adaptive Slot-Query Equilibrium, active-token masked SDPA + contractive halting)
//!   5. Tri-Delta TPR (3rd-Order Kronecker Delta-Rule TPR, hd=16, 16x256 register state)
//!   6. WS-DPS (Warp-Shift Differentiable Pushdown Scan, D=32 warp-shuffle stack)

use std::time::Instant;

use crate::backend::{self, Buf};
use crate::data::TokenShard;
use crate::model::Rng;

fn clone_buf(b: &Buf) -> Buf {
    let mut out = Buf::uninit(b.len());
    out.copy_range_from(0, b, 0, b.len());
    out
}

// =============================================================================
// Parameter & Optimizer Helper
// =============================================================================

struct Param {
    w: Buf,
    g: Buf,
    m: Buf,
    v: Buf,
}

impl Param {
    fn new(w: Buf) -> Self {
        let n = w.len();
        Self { w, g: Buf::zeros(n), m: Buf::zeros(n), v: Buf::zeros(n) }
    }
    fn zero_grad(&mut self) { self.g.zero_fill(); }
    fn step(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        backend::adamw_step(&mut self.w, &self.g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, step, gscale);
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum LayerKind {
    Baseline,
    Swa { window: usize },
    Gga,
    MesKv { chunk: usize, cap: usize, tau: f32 },
    DpbFa,
    Crea,
    Asqe { k_max: usize, tau: f32 },
    TriDeltaTpr { r2_act: u8, out_gate: bool, use_conv: bool, topk: u8, freeze: bool },
    MesTpr { topk: u8, tau: f32, cap: usize, attn_mode: u16, merge_tau: f32 },
    WsDps,
    Mla { kv_rank: usize },
    /// DeltaStream (2D Gated DeltaNet hd=64, WY-Chunked BF16 Tensor Core)
    /// qaks_mode: 0 = No-QAKS (Pure 2D GDN), 1 = Static QAKS (16.4d), 2 = Dyn-SwiGLU QAKS
    /// full_gdn: true adds Q/K/V Causal ShortConv (k=5) + SiLU, per-head RMSNorm + SiLU Output Gate, and beta in (0, 2)
    DeltaStream { qaks_mode: u8, full_gdn: bool },
}

const TPR_V1: LayerKind = LayerKind::TriDeltaTpr { r2_act: 0, out_gate: false, use_conv: false, topk: 0, freeze: false };
const TPR_DEFAULT: LayerKind = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 0, freeze: false };

struct ArenaBlock {
    kind: LayerKind,
    use_rope: bool,
    ffn_d: usize,
    norm1: Param,
    w_main: Param,
    q_norm: Option<Param>,
    k_norm: Option<Param>,
    extra1: Option<Param>,
    extra2: Option<Param>,
    extra3: Option<Param>,
    extra4: Option<Param>,
    extra5: Option<Param>,
    extra6: Option<Param>,
    extra7: Option<Param>,
    o_w: Param,
    norm2: Param,
    ffn_w1: Param,
    ffn_w2: Param,
}

struct AsqeStepTape {
    s_in: Buf,
    q_hat: Buf,
    q_inv: Buf,
    q_rope: Buf,
    r: Buf,
    lse: Buf,
    cand: Buf,
    alpha_raw: Buf,
    active_in: Buf,
}

enum MixerTape {
    Baseline {
        q_pre: Buf, k_pre: Buf, v_pre: Buf,
        q_attn: Buf, k_attn: Buf,
        o_attn: Buf, lse: Buf,
    },
    Gga {
        q_pre: Buf, k_pre: Buf, v_pre: Buf,
        q_normed: Buf, k_normed: Buf,
        u_raw: Buf, u_all: Buf,
        q_attn: Buf, k_attn: Buf, v_attn: Buf,
        o_attn: Buf, lse: Buf,
    },
    MesKv {
        q_pre: Buf, k_pre: Buf, v_pre: Buf,
        q_attn: Buf, k_attn: Buf,
        beta_logit: Buf, gloc: Buf, gglb: Buf,
        o_swa: Buf, lse_swa: Buf, o_lm: Buf, lse_lm: Buf,
        mes_tape: backend::MesKvTape,
    },
    DpbFa {
        q_pre: Buf, k_pre: Buf, v_pre: Buf,
        q_attn: Buf, k_attn: Buf,
        o_pos: Buf, o_neg: Buf, z_pos: Buf, z_neg: Buf,
    },
    Crea {
        q_pre: Buf, k_pre: Buf, v_pre: Buf,
        q_attn: Buf, k_attn: Buf,
        g_raw: Buf, z: Buf, h_tanh: Buf, a_mat: Buf,
    },
    Asqe {
        k_pre: Buf, v_pre: Buf,
        k_attn: Buf,
        steps: Vec<AsqeStepTape>,
    },
    TriDeltaTpr {
        h1_conv: Option<Buf>,
        r1: Buf, r1_inv: Buf, r2: Buf, r2_inv: Buf,
        q1: Buf, q1_inv: Buf, q2: Buf, q2_inv: Buf,
        f: Buf, gamma: Buf, beta: Buf, s_ckpt: Buf,
        y_pre: Option<Buf>,
        y_norm: Option<Buf>,
        og_logits: Option<Buf>,
    },
    MesTpr {
        r1: Buf, r1_inv: Buf, r2: Buf, r2_inv: Buf,
        r1_sh: Option<Buf>, r1_sh_inv: Option<Buf>,
        r2_sh: Option<Buf>, r2_sh_inv: Option<Buf>,
        gv1: Option<Buf>, gv2: Option<Buf>,
        q1: Buf, q1_inv: Buf, q2: Buf, q2_inv: Buf,
        f: Buf, gamma: Buf, beta: Buf, s_ckpt: Buf,
        surp: Option<Buf>,
        alpha_raw: Option<Buf>,
        bank_tape: Option<backend::KronBankV2Tape>,
    },
    WsDps {
        v: Buf, gates_raw: Buf, s_ckpt: Buf,
    },
    Mla {
        q_pre: Buf, c_raw: Buf, c_norm: Buf,
        k_pre: Buf, v_pre: Buf,
        q_attn: Buf, k_attn: Buf,
        o_attn: Buf, lse: Buf,
    },
    DeltaStream {
        qkv_lin: Option<Buf>,
        qkv_conv: Option<Buf>,
        q_pre: Buf, k_pre: Buf, v_pre: Buf,
        q_normed: Buf, k_normed: Buf,
        k_eff: Option<Buf>, k_inv: Option<Buf>, gv: Option<Buf>,
        alpha: Buf,
        beta_sig: Option<Buf>,
        beta: Buf, s_ckpt: Buf,
        o_del_raw: Buf,
        o_norm: Option<Buf>,
        g_out: Option<Buf>,
    },
}

pub(crate) struct ArenaTape {
    x_in: Buf,
    h1: Buf,
    mixer: MixerTape,
    o_post: Buf,
    x_mid: Buf,
    h2: Buf,
    f1: Buf,
    f_act: Buf,
}

pub(crate) struct ArenaLM {
    out_vocab: usize,
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    emb: Param,
    blocks: Vec<ArenaBlock>,
    norm_f: Param,
    head_w: Param,
}

fn layer_mixer_params(kind: LayerKind, d: usize, h: usize) -> usize {
    let hd = d / h;
    match kind {
        LayerKind::Baseline | LayerKind::Swa { .. } => 3 * d * d + 2 * hd + d * d,
        LayerKind::Gga => 3 * d * d + 2 * hd + 2 * d * d + d * d,
        LayerKind::MesKv { .. } => 3 * d * d + 2 * hd + 3 * d * h + d * d,
        LayerKind::DpbFa => 3 * d * d + 2 * hd + h * hd + d * d,
        LayerKind::Crea => 3 * d * d + 2 * hd + d * d + d * h + d * d,
        LayerKind::Asqe { .. } => 3 * d * d + 2 * hd + 2 * d * d + 2 * d * h + d * d,
        LayerKind::TriDeltaTpr { out_gate, use_conv, .. } => {
            let h_tpr = d / 16;
            5 * d * d + d * (2 * h_tpr) + d * d
                + if out_gate { 16 + d * h_tpr } else { 0 }
                + if use_conv { 6 * d } else { 0 }
        }
        LayerKind::MesTpr { attn_mode, .. } => {
            let d_tpr = if (attn_mode & 512) != 0 { d / 2 } else { d };
            let h_tpr = d_tpr / 16;
            let no_bank = (attn_mode & 256) != 0;
            5 * d * d_tpr + d * (2 * h_tpr) + if no_bank { 0 } else { d * h_tpr } + d_tpr * d
        }
        LayerKind::WsDps => d * d + d * (3 * h) + d * d,
        LayerKind::Mla { kv_rank } => 2 * d * d + 3 * d * kv_rank + kv_rank + 2 * hd,
        LayerKind::DeltaStream { qaks_mode, full_gdn } => {
            let h_ds = d / 64;
            let qaks_p = match qaks_mode {
                1 => h_ds,
                2 => 2 * d * h_ds,
                _ => 0,
            };
            let full_p = if full_gdn { 64 + 18 * d + d * d } else { d };
            3 * d * d + full_p + 2 * d * h_ds + 2 * h_ds + qaks_p + d * d
        }
    }
}

pub(crate) fn iso_ffn_d(kind: LayerKind, d: usize, h: usize, target_ffn_mult: usize) -> usize {
    let base_total = layer_mixer_params(LayerKind::Baseline, d, h) + 2 * d * (target_ffn_mult * d);
    let my_mix = layer_mixer_params(kind, d, h);
    let rem = base_total.saturating_sub(my_mix);
    let raw = rem / (2 * d);
    ((raw + 15) / 16 * 16).max(d)
}

impl ArenaLM {
    pub(crate) fn new(
        in_vocab: usize, out_vocab: usize, dim: usize, n_heads: usize,
        layers: &[(LayerKind, bool, usize)], seed: u64,
    ) -> Self {
        assert_eq!(dim % n_heads, 0);
        let head_dim = dim / n_heads;
        let n_layers = layers.len();
        let mut rng = Rng::new(seed);
        let std_d = 1.0 / (dim as f32).sqrt();
        let std_out = std_d / (2.0 * n_layers as f32).sqrt();

        let emb = Param::new(rng.normal_buf(in_vocab * dim, 0.05));
        let mut blocks = Vec::with_capacity(n_layers);

        for &(kind, use_rope, ffn_d) in layers {
            let norm1 = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
            let (w_main, q_norm, k_norm, extra1, extra2, extra3, extra4) = match kind {
                LayerKind::Baseline | LayerKind::Swa { .. } => (
                    Param::new(rng.normal_buf(dim * 3 * dim, std_d)),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    None, None, None, None,
                ),
                LayerKind::Gga => (
                    Param::new(rng.normal_buf(dim * 3 * dim, std_d)),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    Some(Param::new(rng.normal_buf(dim * 2 * dim, 0.05 * std_d))),
                    None, None, None,
                ),
                LayerKind::MesKv { .. } => (
                    Param::new(rng.normal_buf(dim * 3 * dim, std_d)),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    Some(Param::new(rng.normal_buf(dim * n_heads, 0.1 * std_d))),
                    Some(Param::new(rng.normal_buf(dim * n_heads, 0.1 * std_d))),
                    Some(Param::new(rng.normal_buf(dim * n_heads, 0.1 * std_d))),
                    None,
                ),
                LayerKind::DpbFa => (
                    Param::new(rng.normal_buf(dim * 3 * dim, std_d)),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    Some(Param::new(Buf::from_slice(&vec![0.1f32; dim]))),
                    None, None, None,
                ),
                LayerKind::Crea => (
                    Param::new(rng.normal_buf(dim * 3 * dim, std_d)),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    Some(Param::new(rng.normal_buf(dim * dim, 0.2 * std_d))),
                    Some(Param::new(rng.normal_buf(dim * n_heads, 0.1 * std_d))),
                    None, None,
                ),
                LayerKind::Asqe { .. } => (
                    Param::new(rng.normal_buf(dim * 3 * dim, std_d)),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                    Some(Param::new(rng.normal_buf(dim * dim, 0.5 * std_d))),
                    Some(Param::new(rng.normal_buf(dim * dim, 0.5 * std_d))),
                    Some(Param::new(rng.normal_buf(dim * n_heads, 0.1 * std_d))),
                    Some(Param::new(rng.normal_buf(dim * n_heads, 0.1 * std_d))),
                ),
                LayerKind::TriDeltaTpr { out_gate, use_conv, .. } => {
                    let h_tpr = dim / 16;
                    let y_norm = if out_gate { Some(Param::new(Buf::from_slice(&vec![1.0f32; 16]))) } else { None };
                    let w_og = if out_gate { Some(Param::new(rng.normal_buf(dim * h_tpr, 0.1 * std_d))) } else { None };
                    let conv_w = if use_conv { Some(Param::new(rng.normal_buf(dim * 5, 0.05))) } else { None };
                    let conv_s = if use_conv { Some(Param::new(Buf::from_slice(&vec![0.1f32; dim]))) } else { None };
                    (
                        Param::new(rng.normal_buf(dim * 5 * dim, std_d)),
                        y_norm, None,
                        Some(Param::new(rng.normal_buf(dim * 2 * h_tpr, 0.1 * std_d))),
                        w_og, conv_w, conv_s,
                    )
                }
                LayerKind::MesTpr { tau, merge_tau, attn_mode, .. } => {
                    let d_tpr = if (attn_mode & 512) != 0 { dim / 2 } else { dim };
                    let h_tpr = d_tpr / 16;
                    // QAKS flags in attn_mode:
                    //   bit 3 (8):  Static QAKS enabled (r1 shifted; r2 shifted unless bit 5 set)
                    //   bit 4 (16): Static Zero-near init (raw=-4.0 => ~1.62 deg) + 10x LR
                    //   bit 5 (32): Role1 (r1) only (Role2 stays pure orthogonal tag)
                    //   bit 6 (64): Dynamic token-dependent SwiGLU QAKS (theta_t = (pi/2)*tanh(SiLU(g)*(1+v)))
                    //   bit 7 (128): Hybrid QAKS-R1Only (static base b_h in k_norm + SwiGLU residual in q_norm)
                    let use_qaks = (attn_mode & 8) != 0;
                    let qaks_zero_init = (attn_mode & 16) != 0;
                    let qaks_r1_only = (attn_mode & 32) != 0;
                    let use_dyn_qaks = (attn_mode & 64) != 0;
                    let use_hybrid_qaks = (attn_mode & 128) != 0;
                    let init_raw = if qaks_zero_init { -4.0f32 } else { -1.5f32 };
                    let make_dyn_w = |rng: &mut Rng| -> Param {
                        // Shape [dim, 2 * h_tpr]: even cols = gate g (0.05*std_d -> theta~0 at init),
                        // odd cols = amp v (0.25*std_d -> 1+v~1.0 so dtheta/dg ~ 0.785 at init).
                        let mut w = rng.normal_buf(dim * 2 * h_tpr, 0.25 * std_d).to_vec();
                        for row in 0..dim {
                            for hi in 0..h_tpr {
                                w[row * (2 * h_tpr) + hi * 2] *= 0.2; // 0.05 * std_d
                            }
                        }
                        Param::new(Buf::from_slice(&w))
                    };
                    let qaks_th1 = if use_hybrid_qaks || use_dyn_qaks {
                        Some(make_dyn_w(&mut rng))
                    } else if use_qaks {
                        Some(Param::new(Buf::from_slice(&vec![init_raw; h_tpr])))
                    } else { None };
                    let qaks_th2 = if use_hybrid_qaks {
                        // Static base logit b_h for Role1: 0.0 -> 0.0 deg, 0.1843 -> 16.4 deg (tanh'(0.1843)=0.967)
                        let base_init = if qaks_zero_init { 0.0f32 } else { 0.1843f32 };
                        Some(Param::new(Buf::from_slice(&vec![base_init; h_tpr])))
                    } else if use_dyn_qaks && !qaks_r1_only {
                        Some(make_dyn_w(&mut rng))
                    } else if use_qaks && !qaks_r1_only {
                        Some(Param::new(Buf::from_slice(&vec![init_raw; h_tpr])))
                    } else { None };
                    let no_bank = (attn_mode & 256) != 0;
                    // Learnable per-head tau_surp & tau_merge:
                    //   tau <= -15.0: Diversified init (0.25..0.75) + 10x LR boost
                    //   tau <  -5.0:  Uniform init (0.50) + 1x LR
                    let tau_surp_p = if no_bank {
                        None
                    } else if tau <= -15.0 {
                        let init: Vec<f32> = (0..h_tpr).map(|hi| {
                            let u = if h_tpr > 1 { hi as f32 / (h_tpr - 1) as f32 } else { 0.5 };
                            let ts = 0.25 + 0.50 * u; // 0.25 .. 0.75
                            (ts.exp() - 1.0).max(1e-4).ln()
                        }).collect();
                        Some(Param::new(Buf::from_slice(&init)))
                    } else if tau < -5.0 {
                        Some(Param::new(Buf::from_slice(&vec![-0.433f32; h_tpr])))
                    } else { None };
                    let tau_merge_p = if no_bank {
                        None
                    } else if merge_tau <= -15.0 {
                        let init: Vec<f32> = (0..h_tpr).map(|hi| {
                            // Strided permutation so (tau_surp, tau_merge) spans all 4 archetypes
                            let perm = (hi * 3 + 1) % h_tpr.max(1);
                            let u = if h_tpr > 1 { perm as f32 / (h_tpr - 1) as f32 } else { 0.5 };
                            let tm = 0.45 + 0.45 * u; // 0.45 .. 0.90
                            (tm / (1.0 - tm)).ln()
                        }).collect();
                        Some(Param::new(Buf::from_slice(&init)))
                    } else if merge_tau < -5.0 {
                        Some(Param::new(Buf::from_slice(&vec![0.8473f32; h_tpr])))
                    } else { None };
                    let alpha_p = if no_bank {
                        None
                    } else {
                        Some(Param::new(rng.normal_buf(dim * h_tpr, 0.1 * std_d)))
                    };
                    (
                        Param::new(rng.normal_buf(dim * 5 * d_tpr, std_d)),
                        qaks_th1, qaks_th2,
                        Some(Param::new(rng.normal_buf(dim * 2 * h_tpr, 0.1 * std_d))),
                        alpha_p,
                        tau_surp_p, tau_merge_p,
                    )
                }
                LayerKind::WsDps => (
                    Param::new(rng.normal_buf(dim * dim, std_d)),
                    None, None,
                    Some(Param::new(rng.normal_buf(dim * 3 * n_heads, 0.1 * std_d))),
                    None, None, None,
                ),
                LayerKind::Mla { kv_rank } => {
                    let std_r = 1.0 / (kv_rank as f32).sqrt();
                    (
                        Param::new(rng.normal_buf(dim * dim, std_d)),
                        Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                        Some(Param::new(Buf::from_slice(&vec![1.0f32; head_dim]))),
                        Some(Param::new(rng.normal_buf(dim * kv_rank, std_d))),
                        Some(Param::new(Buf::from_slice(&vec![1.0f32; kv_rank]))),
                        Some(Param::new(rng.normal_buf(kv_rank * dim, std_r))),
                        Some(Param::new(rng.normal_buf(kv_rank * dim, std_r))),
                    )
                }
                LayerKind::DeltaStream { qaks_mode, full_gdn } => {
                    assert!(dim % 64 == 0, "DeltaStream requires dim % 64 == 0");
                    let h_ds = dim / 64;
                    let b_a_init: Vec<f32> = (0..h_ds)
                        .map(|hi| 1.0 + 3.0 * (hi as f32) / (h_ds.max(2) - 1) as f32)
                        .collect();
                    let k_aux = match qaks_mode {
                        1 => Some(Param::new(Buf::from_slice(&vec![-1.5f32; h_ds]))),
                        2 => {
                            let mut w_gv = vec![0.0f32; dim * 2 * h_ds];
                            let g_raw = rng.normal_buf(dim * h_ds, 0.05 * std_d).to_vec();
                            let v_raw = rng.normal_buf(dim * h_ds, 0.25 * std_d).to_vec();
                            for row in 0..dim {
                                for hi in 0..h_ds {
                                    w_gv[row * (2 * h_ds) + hi * 2] = g_raw[row * h_ds + hi];
                                    w_gv[row * (2 * h_ds) + hi * 2 + 1] = v_raw[row * h_ds + hi];
                                }
                            }
                            Some(Param::new(Buf::from_slice(&w_gv)))
                        }
                        _ => None,
                    };
                    let norm_del_len = if full_gdn { 64 } else { dim };
                    (
                        Param::new(rng.normal_buf(dim * 3 * dim, std_d)),
                        Some(Param::new(Buf::from_slice(&vec![1.0f32; norm_del_len]))), // norm_del (per-head 64 or full d)
                        k_aux,                                                          // QAKS param (None / theta_raw / w_gv)
                        Some(Param::new(rng.normal_buf(dim * h_ds, 0.1 * std_d))),      // w_a
                        Some(Param::new(Buf::from_slice(&b_a_init))),                   // b_a
                        Some(Param::new(rng.normal_buf(dim * h_ds, 0.1 * std_d))),      // w_b
                        Some(Param::new(Buf::from_slice(&vec![0.0f32; h_ds]))),         // b_b
                    )
                }
            };
            let (extra5, extra6, extra7) = match kind {
                LayerKind::DeltaStream { full_gdn: true, .. } => (
                    Some(Param::new(rng.normal_buf(3 * dim * 5, 0.05))),       // conv_w [3*d, 5]
                    Some(Param::new(Buf::from_slice(&vec![0.1f32; 3 * dim]))), // conv_scale [3*d]
                    Some(Param::new(rng.normal_buf(dim * dim, std_d))),        // w_g [d, d]
                ),
                _ => (None, None, None),
            };
            let o_in_dim = match kind {
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 512) != 0 => dim / 2,
                _ => dim,
            };
            let o_w = Param::new(rng.normal_buf(o_in_dim * dim, std_out));
            let norm2 = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
            let ffn_w1 = Param::new(rng.normal_buf(dim * ffn_d, std_d));
            let ffn_w2 = Param::new(rng.normal_buf(ffn_d * dim, 1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt()));
            blocks.push(ArenaBlock {
                kind, use_rope, ffn_d, norm1, w_main, q_norm, k_norm,
                extra1, extra2, extra3, extra4, extra5, extra6, extra7,
                o_w, norm2, ffn_w1, ffn_w2,
            });
        }
        let norm_f = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
        let head_w = Param::new(rng.normal_buf(dim * out_vocab, std_d));
        Self { out_vocab, dim, n_heads, head_dim, emb, blocks, norm_f, head_w }
    }

    pub(crate) fn param_count(&self) -> usize {
        let mut n = self.emb.w.len() + self.norm_f.w.len() + self.head_w.w.len();
        for b in &self.blocks {
            n += b.norm1.w.len() + b.w_main.w.len() + b.o_w.w.len()
                + b.norm2.w.len() + b.ffn_w1.w.len() + b.ffn_w2.w.len();
            if let Some(ref p) = b.q_norm { n += p.w.len(); }
            if let Some(ref p) = b.k_norm { n += p.w.len(); }
            if let Some(ref p) = b.extra1 { n += p.w.len(); }
            if let Some(ref p) = b.extra2 { n += p.w.len(); }
            if let Some(ref p) = b.extra3 { n += p.w.len(); }
            if let Some(ref p) = b.extra4 { n += p.w.len(); }
            if let Some(ref p) = b.extra5 { n += p.w.len(); }
            if let Some(ref p) = b.extra6 { n += p.w.len(); }
            if let Some(ref p) = b.extra7 { n += p.w.len(); }
        }
        n
    }

    pub(crate) fn zero_grad(&mut self) {
        self.emb.zero_grad();
        for b in &mut self.blocks {
            b.norm1.zero_grad();
            b.w_main.zero_grad();
            if let Some(ref mut p) = b.q_norm { p.zero_grad(); }
            if let Some(ref mut p) = b.k_norm { p.zero_grad(); }
            if let Some(ref mut p) = b.extra1 { p.zero_grad(); }
            if let Some(ref mut p) = b.extra2 { p.zero_grad(); }
            if let Some(ref mut p) = b.extra3 { p.zero_grad(); }
            if let Some(ref mut p) = b.extra4 { p.zero_grad(); }
            if let Some(ref mut p) = b.extra5 { p.zero_grad(); }
            if let Some(ref mut p) = b.extra6 { p.zero_grad(); }
            if let Some(ref mut p) = b.extra7 { p.zero_grad(); }
            b.o_w.zero_grad();
            b.norm2.zero_grad();
            b.ffn_w1.zero_grad();
            b.ffn_w2.zero_grad();
        }
        self.norm_f.zero_grad();
        self.head_w.zero_grad();
    }

    pub(crate) fn forward_logits(&self, tokens: &[usize], batch: usize, seq_len: usize) -> (Buf, Buf, Buf, Vec<ArenaTape>, f32) {
        self.forward_logits_mode(tokens, batch, seq_len, true)
    }

    pub(crate) fn forward_logits_eval(&self, tokens: &[usize], batch: usize, seq_len: usize) -> (Buf, f32) {
        let (logits, _, _, _, avg_d) = self.forward_logits_mode(tokens, batch, seq_len, false);
        (logits, avg_d)
    }

    fn forward_logits_mode(&self, tokens: &[usize], batch: usize, seq_len: usize, keep_tape: bool) -> (Buf, Buf, Buf, Vec<ArenaTape>, f32) {
        let rows = batch * seq_len;
        let d = self.dim;
        let h = self.n_heads;
        let hd = self.head_dim;
        let mut x = backend::embed_lookup(&self.emb.w, tokens, d);
        let mut tapes = if keep_tape { Vec::with_capacity(self.blocks.len()) } else { Vec::new() };
        let mut asqe_depth_sum = 0.0f32;
        let mut asqe_layers = 0usize;

        for blk in &self.blocks {
            let x_in = clone_buf(&x);
            let h1 = backend::rmsnorm(&x_in, &blk.norm1.w, rows, d, 1e-6);

            let (o_post, mixer) = match blk.kind {
                LayerKind::Baseline | LayerKind::Swa { .. } => {
                    let win = match blk.kind {
                        LayerKind::Swa { window } => Some(window),
                        _ => None,
                    };
                    let qkv = backend::linear(&h1, &blk.w_main.w, rows, d, 3 * d);
                    let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
                    let mut q_attn = backend::rmsnorm(&q_pre, &blk.q_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    let mut k_attn = backend::rmsnorm(&k_pre, &blk.k_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    if blk.use_rope {
                        backend::rope_qk_inplace_batched(&mut q_attn, &mut k_attn, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(&q_attn, &k_attn, &v_pre, batch, seq_len, h, hd, win);
                    let o_post = clone_buf(&o_attn);
                    (o_post, MixerTape::Baseline { q_pre, k_pre, v_pre, q_attn, k_attn, o_attn, lse })
                }
                LayerKind::Gga => {
                    let qkv = backend::linear(&h1, &blk.w_main.w, rows, d, 3 * d);
                    let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
                    let q_normed = backend::rmsnorm(&q_pre, &blk.q_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    let k_normed = backend::rmsnorm(&k_pre, &blk.k_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    let u_raw = backend::linear(&h1, &blk.extra1.as_ref().unwrap().w, rows, d, 2 * d);
                    let (q_attn, k_attn, v_attn, u_all) = backend::gga_fwd(&q_normed, &k_normed, &v_pre, &u_raw, batch, seq_len, d);
                    let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(&q_attn, &k_attn, &v_attn, batch, seq_len, h, hd, None);
                    let o_post = backend::gga_push_fwd(&u_raw, &u_all, &o_attn, batch, seq_len, d);
                    (o_post, MixerTape::Gga { q_pre, k_pre, v_pre, q_normed, k_normed, u_raw, u_all, q_attn, k_attn, v_attn, o_attn, lse })
                }
                LayerKind::MesKv { chunk, cap, tau } => {
                    let qkv = backend::linear(&h1, &blk.w_main.w, rows, d, 3 * d);
                    let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
                    let mut q_attn = backend::rmsnorm(&q_pre, &blk.q_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    let mut k_attn = backend::rmsnorm(&k_pre, &blk.k_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    if blk.use_rope {
                        backend::rope_qk_inplace_batched(&mut q_attn, &mut k_attn, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let beta_logit = backend::linear(&h1, &blk.extra1.as_ref().unwrap().w, rows, d, h);
                    let gloc = backend::linear(&h1, &blk.extra2.as_ref().unwrap().w, rows, d, h);
                    let gglb = backend::linear(&h1, &blk.extra3.as_ref().unwrap().w, rows, d, h);
                    let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_attn, &k_attn, &v_pre, batch, seq_len, h, hd, Some(chunk));
                    let (mes_tape, o_lm, lse_lm) = backend::mes_kv_fwd(&q_attn, &k_attn, &v_pre, &beta_logit, batch, seq_len, h, hd, chunk, cap, tau);
                    let o_post = backend::mes_lse_merge_fwd(&o_swa, &lse_swa, &o_lm, &lse_lm, &gloc, &gglb, batch, seq_len, h, hd);
                    (o_post, MixerTape::MesKv { q_pre, k_pre, v_pre, q_attn, k_attn, beta_logit, gloc, gglb, o_swa, lse_swa, o_lm, lse_lm, mes_tape })
                }
                LayerKind::DpbFa => {
                    let qkv = backend::linear(&h1, &blk.w_main.w, rows, d, 3 * d);
                    let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
                    let mut q_attn = backend::rmsnorm(&q_pre, &blk.q_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    let mut k_attn = backend::rmsnorm(&k_pre, &blk.k_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    if blk.use_rope {
                        backend::rope_qk_inplace_batched(&mut q_attn, &mut k_attn, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let (o_post, o_pos, o_neg, z_pos, z_neg) =
                        backend::dpb_fa_fwd(&q_attn, &k_attn, &v_pre, &blk.extra1.as_ref().unwrap().w, batch, seq_len, h, hd, 1e-4);
                    (o_post, MixerTape::DpbFa { q_pre, k_pre, v_pre, q_attn, k_attn, o_pos, o_neg, z_pos, z_neg })
                }
                LayerKind::Crea => {
                    let qkv = backend::linear(&h1, &blk.w_main.w, rows, d, 3 * d);
                    let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
                    let mut q_attn = backend::rmsnorm(&q_pre, &blk.q_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    let mut k_attn = backend::rmsnorm(&k_pre, &blk.k_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    if blk.use_rope {
                        backend::rope_qk_inplace_batched(&mut q_attn, &mut k_attn, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let b_inj = backend::linear(&h1, &blk.extra1.as_ref().unwrap().w, rows, d, d);
                    let g_raw = backend::linear(&h1, &blk.extra2.as_ref().unwrap().w, rows, d, h);
                    let (z, h_tanh, a_mat) = backend::crea_fwd(&q_attn, &k_attn, &v_pre, &b_inj, &g_raw, batch, seq_len, h, hd);
                    let o_post = clone_buf(&z);
                    (o_post, MixerTape::Crea { q_pre, k_pre, v_pre, q_attn, k_attn, g_raw, z, h_tanh, a_mat })
                }
                LayerKind::Asqe { k_max, tau } => {
                    let qkv = backend::linear(&h1, &blk.w_main.w, rows, d, 3 * d);
                    let (q0_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
                    let mut k_attn = backend::rmsnorm(&k_pre, &blk.k_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    if blk.use_rope {
                        let mut dummy = Buf::zeros(k_attn.len());
                        backend::rope_qk_inplace_batched(&mut dummy, &mut k_attn, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let wr_w = &blk.extra1.as_ref().unwrap().w;
                    let ws_w = &blk.extra2.as_ref().unwrap().w;
                    let wa_s = &blk.extra3.as_ref().unwrap().w;
                    let wa_r = &blk.extra4.as_ref().unwrap().w;

                    let mut s_cur = clone_buf(&q0_pre);
                    let mut active = Buf::from_slice(&vec![1.0f32; rows]);
                    let mut steps = Vec::with_capacity(k_max);
                    let mut active_sum = 0.0f32;

                    for _k in 0..k_max {
                        let (q_hat, q_inv) = backend::l2_norm_hd_fwd(&s_cur, rows * h, hd, 1e-6);
                        let mut q_rope = clone_buf(&q_hat);
                        if blk.use_rope {
                            let mut dummy = Buf::zeros(q_rope.len());
                            backend::rope_qk_inplace_batched(&mut q_rope, &mut dummy, batch, seq_len, h, hd, 0, 10000.0);
                        }
                        let (r, lse) = backend::masked_sdpa_fwd(&q_rope, &k_attn, &v_pre, &active, batch, seq_len, h, hd);
                        let wr_r = backend::linear(&r, wr_w, rows, d, d);
                        let ws_s = backend::linear(&s_cur, ws_w, rows, d, d);
                        let cand1 = backend::axpy(&wr_r, &ws_s, 1.0);
                        let cand = backend::axpy(&cand1, &q0_pre, 1.0);

                        let ar_s = backend::linear(&s_cur, wa_s, rows, d, h);
                        let ar_r = backend::linear(&r, wa_r, rows, d, h);
                        let alpha_raw = backend::axpy(&ar_s, &ar_r, 1.0);

                        let (s_next, active_next) = backend::asqe_update_fwd(&s_cur, &cand, &alpha_raw, &active, rows, h, hd, tau);
                        if tau > 0.0 {
                            let av = active.to_vec();
                            active_sum += av.iter().sum::<f32>() / (rows as f32);
                        } else {
                            active_sum += 1.0;
                        }
                        steps.push(AsqeStepTape {
                            s_in: s_cur, q_hat, q_inv, q_rope, r, lse, cand, alpha_raw, active_in: active,
                        });
                        s_cur = s_next;
                        active = active_next;
                    }
                    asqe_depth_sum += active_sum;
                    asqe_layers += 1;
                    (s_cur, MixerTape::Asqe { k_pre, v_pre, k_attn, steps })
                }
                LayerKind::TriDeltaTpr { r2_act, out_gate, use_conv, topk, freeze } => {
                    let h_tpr = d / 16;
                    let h1_conv = if use_conv {
                        let cw = &blk.extra3.as_ref().unwrap().w;
                        let cs = &blk.extra4.as_ref().unwrap().w;
                        Some(backend::causal_conv5_prefill_batched(&h1, cw, cs, None, batch, seq_len, d))
                    } else {
                        None
                    };
                    let h_src = h1_conv.as_ref().unwrap_or(&h1);
                    let proj = backend::linear(h_src, &blk.w_main.w, rows, d, 5 * d);
                    let gates_raw = backend::linear(h_src, &blk.extra1.as_ref().unwrap().w, rows, d, 2 * h_tpr);
                    let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta) =
                        backend::tpr_prep_fwd(&proj, &gates_raw, rows, h_tpr, r2_act, topk);
                    let (y, s_ckpt) = if freeze && topk > 0 && topk <= 4 {
                        backend::bi_sparse_freeze_tpr_fwd(&r1, &r2, &q1, &q2, &f, &gamma, &beta, batch, seq_len, h_tpr)
                    } else {
                        backend::tri_delta_tpr_fwd(&r1, &r2, &q1, &q2, &f, &gamma, &beta, batch, seq_len, h_tpr)
                    };
                    if out_gate {
                        let yn = backend::rmsnorm(&y, &blk.q_norm.as_ref().unwrap().w, rows * h_tpr, 16, 1e-6);
                        let og = backend::linear(&h1, &blk.extra2.as_ref().unwrap().w, rows, d, h_tpr);
                        let o_out = backend::head_gate_fwd(&yn, &og, rows, h_tpr, 16);
                        (o_out, MixerTape::TriDeltaTpr {
                            h1_conv, r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta, s_ckpt,
                            y_pre: Some(y), y_norm: Some(yn), og_logits: Some(og),
                        })
                    } else {
                        (y, MixerTape::TriDeltaTpr {
                            h1_conv, r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta, s_ckpt,
                            y_pre: None, y_norm: None, og_logits: None,
                        })
                    }
                }
                LayerKind::MesTpr { topk, tau, cap, attn_mode, merge_tau } => {
                    let d_tpr = if (attn_mode & 512) != 0 { d / 2 } else { d };
                    let h_tpr = d_tpr / 16;
                    let use_qaks = (attn_mode & 8) != 0;
                    let use_dyn_qaks = (attn_mode & 64) != 0;
                    let use_hybrid_qaks = (attn_mode & 128) != 0;
                    let no_bank = (attn_mode & 256) != 0;
                    let base_mode = (attn_mode & 7) as u8;
                    let proj = backend::linear(&h1, &blk.w_main.w, rows, d, 5 * d_tpr);
                    let gates_raw = backend::linear(&h1, &blk.extra1.as_ref().unwrap().w, rows, d, 2 * h_tpr);
                    let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta) =
                        backend::tpr_prep_fwd(&proj, &gates_raw, rows, h_tpr, 1, topk);
                    let (r1_sh, r1_sh_inv, r2_sh, r2_sh_inv, gv1, gv2) = if use_hybrid_qaks {
                        let g1 = backend::linear(&h1, &blk.q_norm.as_ref().unwrap().w, rows, d, 2 * h_tpr);
                        let b1 = &blk.k_norm.as_ref().unwrap().w;
                        let (k1s, k1i) = backend::qaks_swiglu_fwd(&r1, &q1, &g1, Some(b1), batch, seq_len, h_tpr);
                        (Some(k1s), Some(k1i), None, None, Some(g1), None)
                    } else if use_dyn_qaks {
                        let g1 = backend::linear(&h1, &blk.q_norm.as_ref().unwrap().w, rows, d, 2 * h_tpr);
                        let (k1s, k1i) = backend::qaks_swiglu_fwd(&r1, &q1, &g1, None, batch, seq_len, h_tpr);
                        let (k2s_opt, k2i_opt, g2_opt) = if let Some(w2) = blk.k_norm.as_ref() {
                            let g2 = backend::linear(&h1, &w2.w, rows, d, 2 * h_tpr);
                            let (k2s, k2i) = backend::qaks_swiglu_fwd(&r2, &q2, &g2, None, batch, seq_len, h_tpr);
                            (Some(k2s), Some(k2i), Some(g2))
                        } else {
                            (None, None, None)
                        };
                        (Some(k1s), Some(k1i), k2s_opt, k2i_opt, Some(g1), g2_opt)
                    } else if use_qaks {
                        let (k1s, k1i) = backend::qaks_shift_fwd(&r1, &q1, &blk.q_norm.as_ref().unwrap().w, batch, seq_len, h_tpr);
                        let (k2s_opt, k2i_opt) = if let Some(th2) = blk.k_norm.as_ref() {
                            let (k2s, k2i) = backend::qaks_shift_fwd(&r2, &q2, &th2.w, batch, seq_len, h_tpr);
                            (Some(k2s), Some(k2i))
                        } else {
                            (None, None)
                        };
                        (Some(k1s), Some(k1i), k2s_opt, k2i_opt, None, None)
                    } else {
                        (None, None, None, None, None, None)
                    };
                    let r1_eff = r1_sh.as_ref().unwrap_or(&r1);
                    let r2_eff = r2_sh.as_ref().unwrap_or(&r2);
                    let (y_out, s_ckpt, surp_opt, alpha_raw_opt, bank_tape_opt) = if no_bank {
                        let (y_base, s_ckpt) =
                            backend::tri_delta_tpr_fwd(r1_eff, r2_eff, &q1, &q2, &f, &gamma, &beta, batch, seq_len, h_tpr);
                        (y_base, s_ckpt, None, None, None)
                    } else {
                        let alpha_raw = backend::linear(&h1, &blk.extra2.as_ref().unwrap().w, rows, d, h_tpr);
                        let (y_base, s_ckpt, surp) =
                            backend::tri_delta_tpr_fwd_surp(r1_eff, r2_eff, &q1, &q2, &f, &gamma, &beta, batch, seq_len, h_tpr);
                        let ts_opt = blk.extra3.as_ref().map(|p| &p.w);
                        let tm_opt = blk.extra4.as_ref().map(|p| &p.w);
                        let (y_out, bank_tape) = backend::kron_overflow_v2_fwd(
                            r1_eff, r2_eff, &q1, &q2, &f, &y_base, &alpha_raw, &surp,
                            ts_opt, tm_opt,
                            tau, merge_tau, -2.0, cap, base_mode, batch, seq_len, h_tpr,
                        );
                        (y_out, s_ckpt, Some(surp), Some(alpha_raw), Some(bank_tape))
                    };
                    (y_out, MixerTape::MesTpr {
                        r1, r1_inv, r2, r2_inv, r1_sh, r1_sh_inv, r2_sh, r2_sh_inv, gv1, gv2,
                        q1, q1_inv, q2, q2_inv,
                        f, gamma, beta, s_ckpt, surp: surp_opt, alpha_raw: alpha_raw_opt, bank_tape: bank_tape_opt,
                    })
                }
                LayerKind::WsDps => {
                    let v = backend::linear(&h1, &blk.w_main.w, rows, d, d);
                    let gates_raw = backend::linear(&h1, &blk.extra1.as_ref().unwrap().w, rows, d, 3 * h);
                    let (y, s_ckpt) = backend::ws_dps_fwd(&v, &gates_raw, batch, seq_len, h, hd);
                    (y, MixerTape::WsDps { v, gates_raw, s_ckpt })
                }
                LayerKind::Mla { kv_rank } => {
                    let q_pre = backend::linear(&h1, &blk.w_main.w, rows, d, d);
                    let c_raw = backend::linear(&h1, &blk.extra1.as_ref().unwrap().w, rows, d, kv_rank);
                    let c_norm = backend::rmsnorm(&c_raw, &blk.extra2.as_ref().unwrap().w, rows, kv_rank, 1e-6);
                    let k_pre = backend::linear(&c_norm, &blk.extra3.as_ref().unwrap().w, rows, kv_rank, d);
                    let v_pre = backend::linear(&c_norm, &blk.extra4.as_ref().unwrap().w, rows, kv_rank, d);
                    let mut q_attn = backend::rmsnorm(&q_pre, &blk.q_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    let mut k_attn = backend::rmsnorm(&k_pre, &blk.k_norm.as_ref().unwrap().w, rows * h, hd, 1e-6);
                    if blk.use_rope {
                        backend::rope_qk_inplace_batched(&mut q_attn, &mut k_attn, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(&q_attn, &k_attn, &v_pre, batch, seq_len, h, hd, None);
                    let o_post = clone_buf(&o_attn);
                    (o_post, MixerTape::Mla { q_pre, c_raw, c_norm, k_pre, v_pre, q_attn, k_attn, o_attn, lse })
                }
                LayerKind::DeltaStream { qaks_mode, full_gdn } => {
                    let h_ds = d / 64;
                    let qkv = backend::linear(&h1, &blk.w_main.w, rows, d, 3 * d);
                    let (qkv_lin, qkv_conv, q_pre, k_pre, v_pre) = if full_gdn {
                        let cw = &blk.extra5.as_ref().unwrap().w;
                        let cs = &blk.extra6.as_ref().unwrap().w;
                        let qc = backend::causal_conv5_prefill_batched(&qkv, cw, cs, None, batch, seq_len, 3 * d);
                        let mut qa = clone_buf(&qc);
                        backend::silu_inplace(&mut qa);
                        let (qp, kp, vp) = backend::qkv_split(&qa, rows, d);
                        (Some(qkv), Some(qc), qp, kp, vp)
                    } else {
                        let (qp, kp, vp) = backend::qkv_split(&qkv, rows, d);
                        (None, None, qp, kp, vp)
                    };
                    let unit_gamma = Buf::from_slice(&vec![0.125f32; 64]);
                    let q_normed = backend::rmsnorm(&q_pre, &unit_gamma, rows * h_ds, 64, 1e-6);
                    let k_normed = backend::rmsnorm(&k_pre, &unit_gamma, rows * h_ds, 64, 1e-6);
                    let (k_eff, k_inv, gv) = match qaks_mode {
                        1 => {
                            let theta_raw = &blk.k_norm.as_ref().unwrap().w;
                            let (ko, inv) = backend::qaks_shift_hd64_fwd(&k_normed, &q_normed, theta_raw, batch, seq_len, h_ds);
                            (Some(ko), Some(inv), None)
                        }
                        2 => {
                            let w_gv = &blk.k_norm.as_ref().unwrap().w;
                            let gv_buf = backend::linear(&h1, w_gv, rows, d, 2 * h_ds);
                            let (ko, inv) = backend::qaks_swiglu_hd64_fwd(&k_normed, &q_normed, &gv_buf, batch, seq_len, h_ds);
                            (Some(ko), Some(inv), Some(gv_buf))
                        }
                        _ => (None, None, None),
                    };
                    let a_lin = backend::linear(&h1, &blk.extra1.as_ref().unwrap().w, rows, d, h_ds);
                    let alpha = backend::sigmoid_bias(&a_lin, &blk.extra2.as_ref().unwrap().w, rows, h_ds);
                    let b_lin = backend::linear(&h1, &blk.extra3.as_ref().unwrap().w, rows, d, h_ds);
                    let beta_raw = backend::sigmoid_bias(&b_lin, &blk.extra4.as_ref().unwrap().w, rows, h_ds);
                    let (beta_sig, beta) = if full_gdn {
                        let b2 = backend::axpy(&beta_raw, &beta_raw, 1.0); // 2 * sigmoid in (0, 2)
                        (Some(beta_raw), b2)
                    } else {
                        (None, beta_raw)
                    };
                    let k_for_delta = k_eff.as_ref().unwrap_or(&k_normed);
                    let (o_del_raw, s_ckpt) = backend::delta_fwp_fwd(&q_normed, k_for_delta, &v_pre, &alpha, &beta, batch, seq_len, h_ds);
                    let (o_post, o_norm, g_out) = if full_gdn {
                        let on = backend::rmsnorm(&o_del_raw, &blk.q_norm.as_ref().unwrap().w, rows * h_ds, 64, 1e-6);
                        let go = backend::linear(&h1, &blk.extra7.as_ref().unwrap().w, rows, d, d);
                        let op = backend::mul_silu_fwd(&on, &go);
                        (op, Some(on), Some(go))
                    } else {
                        let op = backend::rmsnorm(&o_del_raw, &blk.q_norm.as_ref().unwrap().w, rows, d, 1e-6);
                        (op, None, None)
                    };
                    (o_post, MixerTape::DeltaStream {
                        qkv_lin, qkv_conv, q_pre, k_pre, v_pre, q_normed, k_normed, k_eff, k_inv, gv,
                        alpha, beta_sig, beta, s_ckpt, o_del_raw, o_norm, g_out,
                    })
                }
            };

            let o_in_dim = match blk.kind {
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 512) != 0 => d / 2,
                _ => d,
            };
            let o_proj = backend::linear(&o_post, &blk.o_w.w, rows, o_in_dim, d);
            let x_mid = backend::axpy(&x_in, &o_proj, 1.0);

            let h2 = backend::rmsnorm(&x_mid, &blk.norm2.w, rows, d, 1e-6);
            let f1 = backend::linear(&h2, &blk.ffn_w1.w, rows, d, blk.ffn_d);
            let f_act = backend::relu2(&f1);
            let f2 = backend::linear(&f_act, &blk.ffn_w2.w, rows, blk.ffn_d, d);
            let x_out = backend::axpy(&x_mid, &f2, 1.0);

            if keep_tape {
                tapes.push(ArenaTape { x_in, h1, mixer, o_post, x_mid, h2, f1, f_act });
            }
            x = x_out;
        }

        let x_f = backend::rmsnorm(&x, &self.norm_f.w, rows, d, 1e-6);
        let logits = backend::linear(&x_f, &self.head_w.w, rows, d, self.out_vocab);
        let avg_depth = if asqe_layers > 0 { asqe_depth_sum / asqe_layers as f32 } else { 1.0 };
        (logits, x, x_f, tapes, avg_depth)
    }

    pub(crate) fn backward(&mut self, tokens: &[usize], batch: usize, seq_len: usize, dlogits: &Buf, x_pre_nf: &Buf, x_f: &Buf, tapes: &[ArenaTape]) {
        let rows = batch * seq_len;
        let d = self.dim;
        let h = self.n_heads;
        let hd = self.head_dim;

        let dx_f = backend::linear_backward(dlogits, x_f, &self.head_w.w, &mut self.head_w.g, rows, d, self.out_vocab);
        let mut dx = backend::rmsnorm_backward(x_pre_nf, &self.norm_f.w, &dx_f, &mut self.norm_f.g, rows, d, 1e-6);

        for l in (0..self.blocks.len()).rev() {
            let blk = &mut self.blocks[l];
            let tp = &tapes[l];

            let df_act = backend::linear_backward(&dx, &tp.f_act, &blk.ffn_w2.w, &mut blk.ffn_w2.g, rows, blk.ffn_d, d);
            let df1 = backend::relu2_backward(&tp.f1, &df_act);
            let dh2 = backend::linear_backward(&df1, &tp.h2, &blk.ffn_w1.w, &mut blk.ffn_w1.g, rows, d, blk.ffn_d);
            let dx_mid_norm = backend::rmsnorm_backward(&tp.x_mid, &blk.norm2.w, &dh2, &mut blk.norm2.g, rows, d, 1e-6);
            let dx_mid = backend::axpy(&dx, &dx_mid_norm, 1.0);

            let o_in_dim = match blk.kind {
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 512) != 0 => d / 2,
                _ => d,
            };
            let do_post = backend::linear_backward(&dx_mid, &tp.o_post, &blk.o_w.w, &mut blk.o_w.g, rows, o_in_dim, d);

            let dh1 = match (&blk.kind, &tp.mixer) {
                (LayerKind::Baseline | LayerKind::Swa { .. }, MixerTape::Baseline { q_pre, k_pre, v_pre, q_attn, k_attn, o_attn, lse }) => {
                    let win = match blk.kind {
                        LayerKind::Swa { window } => Some(window),
                        _ => None,
                    };
                    let (mut dq, mut dk, dv) = backend::online_sdpa_backward_batched(q_attn, k_attn, v_pre, o_attn, &do_post, lse, batch, seq_len, h, hd, win);
                    if blk.use_rope {
                        backend::rope_qk_backward_inplace_batched(&mut dq, &mut dk, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let qn = blk.q_norm.as_mut().unwrap();
                    let kn = blk.k_norm.as_mut().unwrap();
                    let dq_pre = backend::rmsnorm_backward(q_pre, &qn.w, &dq, &mut qn.g, rows * h, hd, 1e-6);
                    let dk_pre = backend::rmsnorm_backward(k_pre, &kn.w, &dk, &mut kn.g, rows * h, hd, 1e-6);
                    let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv, rows, d);
                    backend::linear_backward(&dqkv, &tp.h1, &blk.w_main.w, &mut blk.w_main.g, rows, d, 3 * d)
                }
                (LayerKind::Gga, MixerTape::Gga { q_pre, k_pre, v_pre, q_normed, k_normed, u_raw, u_all, q_attn, k_attn, v_attn, o_attn, lse }) => {
                    let do_tilde = backend::gga_push_bwd(u_raw, u_all, &do_post, batch, seq_len, d);
                    let (dq_t, dk_t, dv_t) = backend::online_sdpa_backward_batched(q_attn, k_attn, v_attn, o_attn, &do_tilde, lse, batch, seq_len, h, hd, None);
                    let (dq, dk, dv, du_raw) = backend::gga_bwd(q_normed, k_normed, v_pre, o_attn, u_raw, u_all, &do_post, &dq_t, &dk_t, &dv_t, batch, seq_len, d);
                    let qn = blk.q_norm.as_mut().unwrap();
                    let kn = blk.k_norm.as_mut().unwrap();
                    let dq_pre = backend::rmsnorm_backward(q_pre, &qn.w, &dq, &mut qn.g, rows * h, hd, 1e-6);
                    let dk_pre = backend::rmsnorm_backward(k_pre, &kn.w, &dk, &mut kn.g, rows * h, hd, 1e-6);
                    let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv, rows, d);
                    let dh1 = backend::linear_backward(&dqkv, &tp.h1, &blk.w_main.w, &mut blk.w_main.g, rows, d, 3 * d);
                    let uw = blk.extra1.as_mut().unwrap();
                    let dh1_u = backend::linear_backward(&du_raw, &tp.h1, &uw.w, &mut uw.g, rows, d, 2 * d);
                    backend::axpy(&dh1, &dh1_u, 1.0)
                }
                (LayerKind::MesKv { chunk, .. }, MixerTape::MesKv { q_pre, k_pre, v_pre, q_attn, k_attn, beta_logit, gloc, gglb, o_swa, lse_swa, o_lm, lse_lm, mes_tape }) => {
                    let (o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                        o_swa, lse_swa, o_lm, lse_lm, gloc, gglb, &do_post, batch, seq_len, h, hd,
                    );
                    let (dq_swa, mut dk, mut dv) = backend::online_sdpa_backward_batched(
                        q_attn, k_attn, v_pre, &o_union, &do_swa, lse_swa, batch, seq_len, h, hd, Some(*chunk),
                    );
                    let (dq_mes, dbl) = backend::mes_kv_bwd(
                        q_attn, k_attn, v_pre, beta_logit, mes_tape,
                        &o_union, &do_lm, lse_lm, &mut dk, &mut dv, batch, seq_len, h, hd,
                    );
                    let mut dq = backend::axpy(&dq_swa, &dq_mes, 1.0);
                    if blk.use_rope {
                        backend::rope_qk_backward_inplace_batched(&mut dq, &mut dk, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let qn = blk.q_norm.as_mut().unwrap();
                    let kn = blk.k_norm.as_mut().unwrap();
                    let dq_pre = backend::rmsnorm_backward(q_pre, &qn.w, &dq, &mut qn.g, rows * h, hd, 1e-6);
                    let dk_pre = backend::rmsnorm_backward(k_pre, &kn.w, &dk, &mut kn.g, rows * h, hd, 1e-6);
                    let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv, rows, d);
                    let mut dh1 = backend::linear_backward(&dqkv, &tp.h1, &blk.w_main.w, &mut blk.w_main.g, rows, d, 3 * d);
                    let bw = blk.extra1.as_mut().unwrap();
                    let dh1_b = backend::linear_backward(&dbl, &tp.h1, &bw.w, &mut bw.g, rows, d, h);
                    let glw = blk.extra2.as_mut().unwrap();
                    let dh1_gl = backend::linear_backward(&dgloc, &tp.h1, &glw.w, &mut glw.g, rows, d, h);
                    let ggw = blk.extra3.as_mut().unwrap();
                    let dh1_gg = backend::linear_backward(&dgglb, &tp.h1, &ggw.w, &mut ggw.g, rows, d, h);
                    dh1 = backend::axpy(&dh1, &dh1_b, 1.0);
                    dh1 = backend::axpy(&dh1, &dh1_gl, 1.0);
                    backend::axpy(&dh1, &dh1_gg, 1.0)
                }
                (LayerKind::DpbFa, MixerTape::DpbFa { q_pre, k_pre, v_pre, q_attn, k_attn, o_pos, o_neg, z_pos, z_neg }) => {
                    let gam = blk.extra1.as_mut().unwrap();
                    let (mut dq, mut dk, dv) = backend::dpb_fa_bwd(
                        q_attn, k_attn, v_pre, &gam.w, o_pos, o_neg, z_pos, z_neg, &do_post, &mut gam.g, batch, seq_len, h, hd,
                    );
                    if blk.use_rope {
                        backend::rope_qk_backward_inplace_batched(&mut dq, &mut dk, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let qn = blk.q_norm.as_mut().unwrap();
                    let kn = blk.k_norm.as_mut().unwrap();
                    let dq_pre = backend::rmsnorm_backward(q_pre, &qn.w, &dq, &mut qn.g, rows * h, hd, 1e-6);
                    let dk_pre = backend::rmsnorm_backward(k_pre, &kn.w, &dk, &mut kn.g, rows * h, hd, 1e-6);
                    let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv, rows, d);
                    backend::linear_backward(&dqkv, &tp.h1, &blk.w_main.w, &mut blk.w_main.g, rows, d, 3 * d)
                }
                (LayerKind::Crea, MixerTape::Crea { q_pre, k_pre, v_pre, q_attn, k_attn, g_raw, z, h_tanh, a_mat }) => {
                    let (mut dq, mut dk, dv, db_inj, d_g_raw) =
                        backend::crea_bwd(q_attn, k_attn, v_pre, a_mat, z, h_tanh, g_raw, &do_post, batch, seq_len, h, hd);
                    if blk.use_rope {
                        backend::rope_qk_backward_inplace_batched(&mut dq, &mut dk, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let qn = blk.q_norm.as_mut().unwrap();
                    let kn = blk.k_norm.as_mut().unwrap();
                    let dq_pre = backend::rmsnorm_backward(q_pre, &qn.w, &dq, &mut qn.g, rows * h, hd, 1e-6);
                    let dk_pre = backend::rmsnorm_backward(k_pre, &kn.w, &dk, &mut kn.g, rows * h, hd, 1e-6);
                    let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv, rows, d);
                    let dh1 = backend::linear_backward(&dqkv, &tp.h1, &blk.w_main.w, &mut blk.w_main.g, rows, d, 3 * d);
                    let bw = blk.extra1.as_mut().unwrap();
                    let dh1_b = backend::linear_backward(&db_inj, &tp.h1, &bw.w, &mut bw.g, rows, d, d);
                    let gw = blk.extra2.as_mut().unwrap();
                    let dh1_g = backend::linear_backward(&d_g_raw, &tp.h1, &gw.w, &mut gw.g, rows, d, h);
                    let dh1 = backend::axpy(&dh1, &dh1_b, 1.0);
                    backend::axpy(&dh1, &dh1_g, 1.0)
                }
                (LayerKind::Asqe { .. }, MixerTape::Asqe { k_pre, v_pre, k_attn, steps }) => {
                    let mut ds_cur = do_post;
                    let mut dq0 = Buf::zeros(rows * d);
                    let mut dk_attn = Buf::zeros(rows * d);
                    let mut dv = Buf::zeros(rows * d);
                    let wr_w = blk.extra1.as_mut().unwrap();
                    let ws_w = blk.extra2.as_mut().unwrap();
                    let wa_s = blk.extra3.as_mut().unwrap();
                    let wa_r = blk.extra4.as_mut().unwrap();

                    for st in steps.iter().rev() {
                        let (mut ds_in, dcand, dalpha_raw) =
                            backend::asqe_update_bwd(&st.s_in, &st.cand, &st.alpha_raw, &st.active_in, &ds_cur, rows, h, hd);
                        dq0 = backend::axpy(&dq0, &dcand, 1.0);
                        let dr1 = backend::linear_backward(&dcand, &st.r, &wr_w.w, &mut wr_w.g, rows, d, d);
                        let ds_ws = backend::linear_backward(&dcand, &st.s_in, &ws_w.w, &mut ws_w.g, rows, d, d);
                        ds_in = backend::axpy(&ds_in, &ds_ws, 1.0);
                        let ds_wa = backend::linear_backward(&dalpha_raw, &st.s_in, &wa_s.w, &mut wa_s.g, rows, d, h);
                        let dr_wa = backend::linear_backward(&dalpha_raw, &st.r, &wa_r.w, &mut wa_r.g, rows, d, h);
                        ds_in = backend::axpy(&ds_in, &ds_wa, 1.0);
                        let dr = backend::axpy(&dr1, &dr_wa, 1.0);

                        let mut dq_rope = backend::masked_sdpa_bwd_accum_kv(
                            &st.q_rope, k_attn, v_pre, &st.r, &st.lse, &dr, &st.active_in,
                            &mut dk_attn, &mut dv, batch, seq_len, h, hd,
                        );
                        if blk.use_rope {
                            let mut dummy = Buf::zeros(dq_rope.len());
                            backend::rope_qk_backward_inplace_batched(&mut dq_rope, &mut dummy, batch, seq_len, h, hd, 0, 10000.0);
                        }
                        let ds_q = backend::l2_norm_hd_bwd(&st.q_hat, &st.q_inv, &dq_rope, rows * h, hd);
                        ds_cur = backend::axpy(&ds_in, &ds_q, 1.0);
                    }
                    dq0 = backend::axpy(&dq0, &ds_cur, 1.0);
                    if blk.use_rope {
                        let mut dummy = Buf::zeros(dk_attn.len());
                        backend::rope_qk_backward_inplace_batched(&mut dummy, &mut dk_attn, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let kn = blk.k_norm.as_mut().unwrap();
                    let dk_pre = backend::rmsnorm_backward(k_pre, &kn.w, &dk_attn, &mut kn.g, rows * h, hd, 1e-6);
                    let dqkv = backend::qkv_merge(&dq0, &dk_pre, &dv, rows, d);
                    backend::linear_backward(&dqkv, &tp.h1, &blk.w_main.w, &mut blk.w_main.g, rows, d, 3 * d)
                }
                (LayerKind::TriDeltaTpr { r2_act, out_gate, use_conv, topk, freeze }, MixerTape::TriDeltaTpr {
                    h1_conv, r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta, s_ckpt,
                    y_pre, y_norm, og_logits,
                }) => {
                    let h_tpr = d / 16;
                    let (dy_opt, dh1_og_opt) = if *out_gate {
                        let (dy_norm, dog) = backend::head_gate_bwd(
                            y_norm.as_ref().unwrap(), og_logits.as_ref().unwrap(), &do_post, rows, h_tpr, 16,
                        );
                        let qn = blk.q_norm.as_mut().unwrap();
                        let dy = backend::rmsnorm_backward(y_pre.as_ref().unwrap(), &qn.w, &dy_norm, &mut qn.g, rows * h_tpr, 16, 1e-6);
                        let ogw = blk.extra2.as_mut().unwrap();
                        let dh1_og = backend::linear_backward(&dog, &tp.h1, &ogw.w, &mut ogw.g, rows, d, h_tpr);
                        (Some(dy), Some(dh1_og))
                    } else {
                        (None, None)
                    };
                    let dy_ref = dy_opt.as_ref().unwrap_or(&do_post);
                    let (dr1_n, dr2_n, dq1_n, dq2_n, df, dgam, dbet) = if *freeze && *topk > 0 && *topk <= 4 {
                        backend::bi_sparse_freeze_tpr_bwd(r1, r2, q1, q2, f, gamma, beta, s_ckpt, dy_ref, batch, seq_len, h_tpr)
                    } else {
                        backend::tri_delta_tpr_bwd(r1, r2, q1, q2, f, gamma, beta, s_ckpt, dy_ref, batch, seq_len, h_tpr)
                    };
                    let (dproj, dgates) = backend::tpr_prep_bwd(
                        r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, gamma, beta,
                        &dr1_n, &dr2_n, &dq1_n, &dq2_n, &df, &dgam, &dbet, rows, h_tpr, *r2_act, *topk,
                    );
                    let h_src = h1_conv.as_ref().unwrap_or(&tp.h1);
                    let dh_proj = backend::linear_backward(&dproj, h_src, &blk.w_main.w, &mut blk.w_main.g, rows, d, 5 * d);
                    let gw = blk.extra1.as_mut().unwrap();
                    let dh_g = backend::linear_backward(&dgates, h_src, &gw.w, &mut gw.g, rows, d, 2 * h_tpr);
                    let dh_src = backend::axpy(&dh_proj, &dh_g, 1.0);
                    let mut dh1 = if *use_conv {
                        let cw = blk.extra3.as_mut().unwrap();
                        let cs = blk.extra4.as_mut().unwrap();
                        backend::causal_conv5_backward_batched(&tp.h1, &cw.w, &cs.w, &dh_src, &mut cw.g, &mut cs.g, batch, seq_len, d)
                    } else {
                        dh_src
                    };
                    if let Some(dh1_og) = dh1_og_opt {
                        dh1 = backend::axpy(&dh1, &dh1_og, 1.0);
                    }
                    dh1
                }
                (LayerKind::MesTpr { topk, tau, attn_mode, merge_tau, .. }, MixerTape::MesTpr {
                    r1, r1_inv, r2, r2_inv, r1_sh, r1_sh_inv, r2_sh, r2_sh_inv, gv1, gv2,
                    q1, q1_inv, q2, q2_inv,
                    f, gamma, beta, s_ckpt, surp, alpha_raw, bank_tape,
                }) => {
                    let d_tpr = if (*attn_mode & 512) != 0 { d / 2 } else { d };
                    let h_tpr = d_tpr / 16;
                    let base_mode = (*attn_mode & 7) as u8;
                    let use_dyn_qaks = (*attn_mode & 64) != 0;
                    let use_hybrid_qaks = (*attn_mode & 128) != 0;
                    let r1_eff = r1_sh.as_ref().unwrap_or(r1);
                    let r2_eff = r2_sh.as_ref().unwrap_or(r2);
                    let (mut dr1_eff, mut dr2_eff, mut dq1_n, mut dq2_n, mut df, dgam, dbet) =
                        backend::tri_delta_tpr_bwd(r1_eff, r2_eff, q1, q2, f, gamma, beta, s_ckpt, &do_post, batch, seq_len, h_tpr);
                    let dalpha_raw_opt = if let (Some(bt), Some(sp), Some(ar)) = (bank_tape.as_ref(), surp.as_ref(), alpha_raw.as_ref()) {
                        let (ts_w, dts_g) = match blk.extra3.as_mut() {
                            Some(p) => (Some(&p.w), Some(&mut p.g)),
                            None => (None, None),
                        };
                        let (tm_w, dtm_g) = match blk.extra4.as_mut() {
                            Some(p) => (Some(&p.w), Some(&mut p.g)),
                            None => (None, None),
                        };
                        Some(backend::kron_overflow_v2_bwd_accum(
                            bt, r1_eff, r2_eff, f, sp, ts_w, tm_w, q1, q2, ar, &do_post,
                            &mut dr1_eff, &mut dr2_eff, &mut dq1_n, &mut dq2_n, &mut df, dts_g, dtm_g,
                            *tau, *merge_tau, -2.0, base_mode, batch, seq_len, h_tpr,
                        ))
                    } else {
                        None
                    };
                    let (dr1_n, dgv1_opt) = if let (Some(r1s), Some(r1si)) = (r1_sh.as_ref(), r1_sh_inv.as_ref()) {
                        if use_hybrid_qaks {
                            let b1 = blk.k_norm.as_mut().unwrap();
                            let (dk, dgv) = backend::qaks_swiglu_bwd_accum(
                                r1, q1, r1s, r1si, gv1.as_ref().unwrap(), Some(&b1.w),
                                &dr1_eff, &mut dq1_n, Some(&mut b1.g), batch, seq_len, h_tpr,
                            );
                            (dk, Some(dgv))
                        } else if use_dyn_qaks {
                            let (dk, dgv) = backend::qaks_swiglu_bwd_accum(
                                r1, q1, r1s, r1si, gv1.as_ref().unwrap(), None,
                                &dr1_eff, &mut dq1_n, None, batch, seq_len, h_tpr,
                            );
                            (dk, Some(dgv))
                        } else {
                            let th1 = blk.q_norm.as_mut().unwrap();
                            let dk = backend::qaks_shift_bwd_accum(
                                r1, q1, r1s, r1si, &th1.w, &dr1_eff, &mut dq1_n, &mut th1.g, batch, seq_len, h_tpr,
                            );
                            (dk, None)
                        }
                    } else {
                        (dr1_eff, None)
                    };
                    let (dr2_n, dgv2_opt) = if let (Some(r2s), Some(r2si)) = (r2_sh.as_ref(), r2_sh_inv.as_ref()) {
                        if use_dyn_qaks {
                            let (dk, dgv) = backend::qaks_swiglu_bwd_accum(
                                r2, q2, r2s, r2si, gv2.as_ref().unwrap(), None,
                                &dr2_eff, &mut dq2_n, None, batch, seq_len, h_tpr,
                            );
                            (dk, Some(dgv))
                        } else {
                            let th2 = blk.k_norm.as_mut().unwrap();
                            let dk = backend::qaks_shift_bwd_accum(
                                r2, q2, r2s, r2si, &th2.w, &dr2_eff, &mut dq2_n, &mut th2.g, batch, seq_len, h_tpr,
                            );
                            (dk, None)
                        }
                    } else {
                        (dr2_eff, None)
                    };
                    let (dproj, dgates) = backend::tpr_prep_bwd(
                        r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, gamma, beta,
                        &dr1_n, &dr2_n, &dq1_n, &dq2_n, &df, &dgam, &dbet, rows, h_tpr, 1, *topk,
                    );
                    let dh_proj = backend::linear_backward(&dproj, &tp.h1, &blk.w_main.w, &mut blk.w_main.g, rows, d, 5 * d_tpr);
                    let gw = blk.extra1.as_mut().unwrap();
                    let dh_g = backend::linear_backward(&dgates, &tp.h1, &gw.w, &mut gw.g, rows, d, 2 * h_tpr);
                    let mut dh_total = backend::axpy(&dh_proj, &dh_g, 1.0);
                    if let Some(ref dalpha_raw) = dalpha_raw_opt {
                        let aw = blk.extra2.as_mut().unwrap();
                        let dh_a = backend::linear_backward(dalpha_raw, &tp.h1, &aw.w, &mut aw.g, rows, d, h_tpr);
                        dh_total = backend::axpy(&dh_total, &dh_a, 1.0);
                    }
                    if let Some(ref dgv1) = dgv1_opt {
                        let w1 = blk.q_norm.as_mut().unwrap();
                        let dh_q1 = backend::linear_backward(dgv1, &tp.h1, &w1.w, &mut w1.g, rows, d, 2 * h_tpr);
                        dh_total = backend::axpy(&dh_total, &dh_q1, 1.0);
                    }
                    if let Some(ref dgv2) = dgv2_opt {
                        let w2 = blk.k_norm.as_mut().unwrap();
                        let dh_q2 = backend::linear_backward(dgv2, &tp.h1, &w2.w, &mut w2.g, rows, d, 2 * h_tpr);
                        dh_total = backend::axpy(&dh_total, &dh_q2, 1.0);
                    }
                    dh_total
                }
                (LayerKind::WsDps, MixerTape::WsDps { v, gates_raw, s_ckpt }) => {
                    let (dv, dgates) = backend::ws_dps_bwd(v, gates_raw, s_ckpt, &do_post, batch, seq_len, h, hd);
                    let dh1 = backend::linear_backward(&dv, &tp.h1, &blk.w_main.w, &mut blk.w_main.g, rows, d, d);
                    let gw = blk.extra1.as_mut().unwrap();
                    let dh1_g = backend::linear_backward(&dgates, &tp.h1, &gw.w, &mut gw.g, rows, d, 3 * h);
                    backend::axpy(&dh1, &dh1_g, 1.0)
                }
                (LayerKind::Mla { kv_rank }, MixerTape::Mla { q_pre, c_raw, c_norm, k_pre, v_pre, q_attn, k_attn, o_attn, lse }) => {
                    let (mut dq, mut dk, dv) = backend::online_sdpa_backward_batched(q_attn, k_attn, v_pre, o_attn, &do_post, lse, batch, seq_len, h, hd, None);
                    if blk.use_rope {
                        backend::rope_qk_backward_inplace_batched(&mut dq, &mut dk, batch, seq_len, h, hd, 0, 10000.0);
                    }
                    let qn = blk.q_norm.as_mut().unwrap();
                    let kn = blk.k_norm.as_mut().unwrap();
                    let dq_pre = backend::rmsnorm_backward(q_pre, &qn.w, &dq, &mut qn.g, rows * h, hd, 1e-6);
                    let dk_pre = backend::rmsnorm_backward(k_pre, &kn.w, &dk, &mut kn.g, rows * h, hd, 1e-6);
                    let w_uk = blk.extra3.as_mut().unwrap();
                    let dc_norm_k = backend::linear_backward(&dk_pre, c_norm, &w_uk.w, &mut w_uk.g, rows, *kv_rank, d);
                    let w_uv = blk.extra4.as_mut().unwrap();
                    let dc_norm_v = backend::linear_backward(&dv, c_norm, &w_uv.w, &mut w_uv.g, rows, *kv_rank, d);
                    let dc_norm = backend::axpy(&dc_norm_k, &dc_norm_v, 1.0);
                    let cn = blk.extra2.as_mut().unwrap();
                    let dc_raw = backend::rmsnorm_backward(c_raw, &cn.w, &dc_norm, &mut cn.g, rows, *kv_rank, 1e-6);
                    let w_dkv = blk.extra1.as_mut().unwrap();
                    let dh1_c = backend::linear_backward(&dc_raw, &tp.h1, &w_dkv.w, &mut w_dkv.g, rows, d, *kv_rank);
                    let dh1_q = backend::linear_backward(&dq_pre, &tp.h1, &blk.w_main.w, &mut blk.w_main.g, rows, d, d);
                    backend::axpy(&dh1_q, &dh1_c, 1.0)
                }
                (LayerKind::DeltaStream { qaks_mode, full_gdn }, MixerTape::DeltaStream {
                    qkv_lin, qkv_conv, q_pre, k_pre, v_pre, q_normed, k_normed, k_eff, k_inv, gv,
                    alpha, beta_sig, beta, s_ckpt, o_del_raw, o_norm, g_out,
                }) => {
                    let h_ds = d / 64;
                    let (do_del_raw, dh1_g) = if *full_gdn {
                        let (do_norm, dg_out) = backend::mul_silu_bwd(
                            o_norm.as_ref().unwrap(), g_out.as_ref().unwrap(), &do_post,
                        );
                        let wg = blk.extra7.as_mut().unwrap();
                        let dh1_g_buf = backend::linear_backward(&dg_out, &tp.h1, &wg.w, &mut wg.g, rows, d, d);
                        let nd = blk.q_norm.as_mut().unwrap();
                        let do_raw = backend::rmsnorm_backward(o_del_raw, &nd.w, &do_norm, &mut nd.g, rows * h_ds, 64, 1e-6);
                        (do_raw, Some(dh1_g_buf))
                    } else {
                        let nd = blk.q_norm.as_mut().unwrap();
                        let do_raw = backend::rmsnorm_backward(o_del_raw, &nd.w, &do_post, &mut nd.g, rows, d, 1e-6);
                        (do_raw, None)
                    };
                    let k_for_delta = k_eff.as_ref().unwrap_or(k_normed);
                    let (mut dq_normed, dk_eff, dv_pre, dalpha, dbeta) = backend::delta_fwp_bwd(
                        q_normed, k_for_delta, v_pre, alpha, beta, &do_del_raw, s_ckpt, batch, seq_len, h_ds,
                    );
                    let mut dh1_extra = None;
                    let dk_normed = match *qaks_mode {
                        1 => {
                            let th = blk.k_norm.as_mut().unwrap();
                            backend::qaks_shift_hd64_bwd_accum(
                                k_normed, q_normed, k_eff.as_ref().unwrap(), k_inv.as_ref().unwrap(),
                                &th.w, &dk_eff, &mut dq_normed, &mut th.g, batch, seq_len, h_ds,
                            )
                        }
                        2 => {
                            let w_gv = blk.k_norm.as_mut().unwrap();
                            let (dk, dgv) = backend::qaks_swiglu_hd64_bwd_accum(
                                k_normed, q_normed, k_eff.as_ref().unwrap(), k_inv.as_ref().unwrap(),
                                gv.as_ref().unwrap(), &dk_eff, &mut dq_normed, batch, seq_len, h_ds,
                            );
                            dh1_extra = Some(backend::linear_backward(&dgv, &tp.h1, &w_gv.w, &mut w_gv.g, rows, d, 2 * h_ds));
                            dk
                        }
                        _ => dk_eff,
                    };
                    let da_log = backend::sigmoid_bias_bwd(alpha, &dalpha, &mut blk.extra2.as_mut().unwrap().g, rows, h_ds);
                    let wa = blk.extra1.as_mut().unwrap();
                    let dh1_a = backend::linear_backward(&da_log, &tp.h1, &wa.w, &mut wa.g, rows, d, h_ds);
                    let db_log = if *full_gdn {
                        let dbeta_sig = backend::axpy(&dbeta, &dbeta, 1.0); // d(2*sig)/dsig = 2
                        backend::sigmoid_bias_bwd(beta_sig.as_ref().unwrap(), &dbeta_sig, &mut blk.extra4.as_mut().unwrap().g, rows, h_ds)
                    } else {
                        backend::sigmoid_bias_bwd(beta, &dbeta, &mut blk.extra4.as_mut().unwrap().g, rows, h_ds)
                    };
                    let wb = blk.extra3.as_mut().unwrap();
                    let dh1_b = backend::linear_backward(&db_log, &tp.h1, &wb.w, &mut wb.g, rows, d, h_ds);
                    let unit_gamma = Buf::from_slice(&vec![0.125f32; 64]);
                    let mut dummy_g = Buf::zeros(64);
                    let dq_pre = backend::rmsnorm_backward(q_pre, &unit_gamma, &dq_normed, &mut dummy_g, rows * h_ds, 64, 1e-6);
                    let dk_pre = backend::rmsnorm_backward(k_pre, &unit_gamma, &dk_normed, &mut dummy_g, rows * h_ds, 64, 1e-6);
                    let dqkv_act = backend::qkv_merge(&dq_pre, &dk_pre, &dv_pre, rows, d);
                    let dqkv = if *full_gdn {
                        let dqkv_conv = backend::silu_backward(qkv_conv.as_ref().unwrap(), &dqkv_act);
                        let cw = blk.extra5.as_mut().unwrap();
                        let cs = blk.extra6.as_mut().unwrap();
                        backend::causal_conv5_backward_batched(
                            qkv_lin.as_ref().unwrap(), &cw.w, &cs.w, &dqkv_conv, &mut cw.g, &mut cs.g,
                            batch, seq_len, 3 * d,
                        )
                    } else {
                        dqkv_act
                    };
                    let mut dh1 = backend::linear_backward(&dqkv, &tp.h1, &blk.w_main.w, &mut blk.w_main.g, rows, d, 3 * d);
                    dh1 = backend::axpy(&dh1, &dh1_a, 1.0);
                    dh1 = backend::axpy(&dh1, &dh1_b, 1.0);
                    if let Some(ref dh1_gv) = dh1_extra {
                        dh1 = backend::axpy(&dh1, dh1_gv, 1.0);
                    }
                    if let Some(ref dh1_go) = dh1_g {
                        dh1 = backend::axpy(&dh1, dh1_go, 1.0);
                    }
                    dh1
                }
                _ => unreachable!(),
            };

            let dx_in_norm = backend::rmsnorm_backward(&tp.x_in, &blk.norm1.w, &dh1, &mut blk.norm1.g, rows, d, 1e-6);
            dx = backend::axpy(&dx_mid, &dx_in_norm, 1.0);
        }

        backend::embed_backward(&dx, tokens, &mut self.emb.g, d);
    }

    pub(crate) fn step(&mut self, lr: f32, wd: f32, step: usize) -> f32 {
        let mut grad_refs: Vec<&Buf> = Vec::new();
        grad_refs.push(&self.emb.g);
        for b in &self.blocks {
            grad_refs.push(&b.norm1.g);
            grad_refs.push(&b.w_main.g);
            if let Some(ref p) = b.q_norm { grad_refs.push(&p.g); }
            if let Some(ref p) = b.k_norm { grad_refs.push(&p.g); }
            if let Some(ref p) = b.extra1 { grad_refs.push(&p.g); }
            if let Some(ref p) = b.extra2 { grad_refs.push(&p.g); }
            if let Some(ref p) = b.extra3 { grad_refs.push(&p.g); }
            if let Some(ref p) = b.extra4 { grad_refs.push(&p.g); }
            if let Some(ref p) = b.extra5 { grad_refs.push(&p.g); }
            if let Some(ref p) = b.extra6 { grad_refs.push(&p.g); }
            if let Some(ref p) = b.extra7 { grad_refs.push(&p.g); }
            grad_refs.push(&b.o_w.g);
            grad_refs.push(&b.norm2.g);
            grad_refs.push(&b.ffn_w1.g);
            grad_refs.push(&b.ffn_w2.g);
        }
        grad_refs.push(&self.norm_f.g);
        grad_refs.push(&self.head_w.g);
        let gnorm = backend::global_grad_norm(&grad_refs, 1.0);
        let gscale = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 };

        self.emb.step(lr, wd, step, gscale);
        for b in &mut self.blocks {
            b.norm1.step(lr, 0.0, step, gscale);
            b.w_main.step(lr, wd, step, gscale);
            let (q_lr, q_wd, k_lr, k_wd) = match b.kind {
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 128) != 0 => (lr, wd, lr * 5.0, 0.0),
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 64) != 0 => (lr, wd, lr, wd),
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 16) != 0 => (lr * 10.0, 0.0, lr * 10.0, 0.0),
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 8) != 0 => (lr * 5.0, 0.0, lr * 5.0, 0.0),
                LayerKind::DeltaStream { qaks_mode: 1, .. } => (lr, 0.0, lr * 5.0, 0.0),
                LayerKind::DeltaStream { qaks_mode: 2, .. } => (lr, 0.0, lr, wd),
                _ => (lr, 0.0, lr, 0.0),
            };
            if let Some(ref mut p) = b.q_norm { p.step(q_lr, q_wd, step, gscale); }
            if let Some(ref mut p) = b.k_norm { p.step(k_lr, k_wd, step, gscale); }
            if let Some(ref mut p) = b.extra1 { p.step(lr, wd, step, gscale); }
            let e2_wd = if matches!(b.kind, LayerKind::DeltaStream { .. }) { 0.0 } else { wd };
            if let Some(ref mut p) = b.extra2 { p.step(lr, e2_wd, step, gscale); }
            let (e3_lr, e3_wd, e4_lr, e4_wd) = match b.kind {
                LayerKind::MesTpr { tau, merge_tau, .. } => (
                    if tau <= -15.0 { lr * 10.0 } else { lr },
                    0.0,
                    if merge_tau <= -15.0 { lr * 10.0 } else { lr },
                    0.0,
                ),
                LayerKind::DeltaStream { .. } => (lr, wd, lr, 0.0),
                _ => (lr, wd, lr, wd),
            };
            if let Some(ref mut p) = b.extra3 { p.step(e3_lr, e3_wd, step, gscale); }
            if let Some(ref mut p) = b.extra4 { p.step(e4_lr, e4_wd, step, gscale); }
            if let Some(ref mut p) = b.extra5 { p.step(lr, wd, step, gscale); }
            if let Some(ref mut p) = b.extra6 { p.step(lr, 0.0, step, gscale); }
            if let Some(ref mut p) = b.extra7 { p.step(lr, wd, step, gscale); }
            b.o_w.step(lr, wd, step, gscale);
            b.norm2.step(lr, 0.0, step, gscale);
            b.ffn_w1.step(lr, wd, step, gscale);
            b.ffn_w2.step(lr, wd, step, gscale);
        }
        self.norm_f.step(lr, 0.0, step, gscale);
        self.head_w.step(lr, wd, step, gscale);
        gnorm
    }

    pub(crate) fn train_step_masked(&mut self, tokens: &[usize], targets: &[Option<usize>], batch: usize, seq_len: usize, lr: f32, step: usize) -> (f32, f32, f32) {
        self.zero_grad();
        let (logits, x_pre, x_f, tapes, avg_depth) = self.forward_logits(tokens, batch, seq_len);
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
                    if val > mx { mx = val; argm = c; }
                }
                if argm == tgt { correct += 1; }
                let mut sum_e = 0.0f32;
                for &val in row { sum_e += (val - mx).exp(); }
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
        for val in &mut dlogits { *val *= inv; }
        let dlogits_buf = Buf::from_slice(&dlogits);
        self.backward(tokens, batch, seq_len, &dlogits_buf, &x_pre, &x_f, &tapes);
        let _gnorm = self.step(lr, 0.01, step);
        (loss * inv, correct as f32 / count.max(1) as f32, avg_depth)
    }

    pub(crate) fn eval_masked(&self, tokens: &[usize], targets: &[Option<usize>], batch: usize, seq_len: usize) -> (f32, f32) {
        let (acc, depth, _) = self.eval_masked_with_bank(tokens, targets, batch, seq_len);
        (acc, depth)
    }

    pub(crate) fn set_mes_tpr_knobs(&mut self, tau: f32, cap: usize) {
        for blk in &mut self.blocks {
            if let LayerKind::MesTpr { tau: ref mut t, cap: ref mut c, attn_mode, .. } = blk.kind {
                if (attn_mode & 256) == 0 {
                    *t = tau;
                    *c = cap;
                }
            }
        }
    }

    pub(crate) fn set_mes_kv_knobs(&mut self, cap: usize, tau: f32) {
        for blk in &mut self.blocks {
            if let LayerKind::MesKv { cap: ref mut c, tau: ref mut t, .. } = blk.kind {
                *c = cap;
                *t = tau;
            }
        }
    }

    fn print_learned_taus(&self, label: &str) {
        let mut any = false;
        let mut ts_all = Vec::new();
        let mut tm_all = Vec::new();
        let mut layer_strs = Vec::new();
        for (l, blk) in self.blocks.iter().enumerate() {
            if let LayerKind::MesTpr { .. } = blk.kind {
                let ts_v: Vec<f32> = blk.extra3.as_ref().map(|p| {
                    p.w.to_vec().into_iter().map(|r| if r > 20.0 { r } else { r.exp().ln_1p() }).collect()
                }).unwrap_or_default();
                let tm_v: Vec<f32> = blk.extra4.as_ref().map(|p| {
                    p.w.to_vec().into_iter().map(|r| 1.0 / (1.0 + (-r).exp())).collect()
                }).unwrap_or_default();
                if !ts_v.is_empty() || !tm_v.is_empty() {
                    any = true;
                    let ts_mean = if ts_v.is_empty() { 0.0 } else { ts_v.iter().sum::<f32>() / ts_v.len() as f32 };
                    let tm_mean = if tm_v.is_empty() { 0.0 } else { tm_v.iter().sum::<f32>() / tm_v.len() as f32 };
                    ts_all.extend_from_slice(&ts_v);
                    tm_all.extend_from_slice(&tm_v);
                    layer_strs.push(format!("L{}:{:.2}/{:.2}", l, ts_mean, tm_mean));
                }
            }
        }
        if any {
            let ts_min = ts_all.iter().cloned().fold(f32::INFINITY, f32::min);
            let ts_max = ts_all.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let ts_avg = ts_all.iter().sum::<f32>() / ts_all.len().max(1) as f32;
            let tm_min = tm_all.iter().cloned().fold(f32::INFINITY, f32::min);
            let tm_max = tm_all.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let tm_avg = tm_all.iter().sum::<f32>() / tm_all.len().max(1) as f32;
            println!("  [Learned Taus: {}] tau_surp={:.3} [{:.3}..{:.3}] | tau_merge={:.3} [{:.3}..{:.3}] | per-layer(s/m): {}",
                label, ts_avg, ts_min, ts_max, tm_avg, tm_min, tm_max, layer_strs.join(" "));
            // Show head specialization archetypes across all heads:
            //   Exact-Mem (ts<0.45, tm>0.72), Compress (tm<0.58), Strict-Needle (ts>0.60, tm>0.72), Balanced (other)
            let (mut n_exact, mut n_comp, mut n_strict, mut n_bal) = (0usize, 0usize, 0usize, 0usize);
            for (&ts, &tm) in ts_all.iter().zip(tm_all.iter()) {
                if ts < 0.45 && tm > 0.72 { n_exact += 1; }
                else if tm < 0.58 { n_comp += 1; }
                else if ts > 0.60 && tm > 0.72 { n_strict += 1; }
                else { n_bal += 1; }
            }
            println!("    -> Head Archetypes ({} heads): Exact-Mem={}, Aggressive-Compress={}, Strict-Needle={}, Balanced={}",
                ts_all.len(), n_exact, n_comp, n_strict, n_bal);
            // Print learned QAKS rotation angles (degrees) if QAKS is enabled on MesTpr layers
            let mut th1_all = Vec::new();
            let mut th2_all = Vec::new();
            let mut qaks_layers = Vec::new();
            for (l, blk) in self.blocks.iter().enumerate() {
                if let LayerKind::MesTpr { attn_mode, .. } = blk.kind {
                    if (attn_mode & 8) != 0 && (attn_mode & 64) == 0 {
                        let t1: Vec<f32> = blk.q_norm.as_ref().map(|p| {
                            p.w.to_vec().into_iter().map(|r| 90.0 / (1.0 + (-r).exp())).collect()
                        }).unwrap_or_default();
                        let t2: Vec<f32> = blk.k_norm.as_ref().map(|p| {
                            p.w.to_vec().into_iter().map(|r| 90.0 / (1.0 + (-r).exp())).collect()
                        }).unwrap_or_default();
                        if !t1.is_empty() {
                            let m1 = t1.iter().sum::<f32>() / t1.len() as f32;
                            th1_all.extend_from_slice(&t1);
                            if !t2.is_empty() {
                                let m2 = t2.iter().sum::<f32>() / t2.len() as f32;
                                th2_all.extend_from_slice(&t2);
                                qaks_layers.push(format!("L{}:{:.1}/{:.1}", l, m1, m2));
                            } else {
                                qaks_layers.push(format!("L{}:{:.1}/--", l, m1));
                            }
                        }
                    }
                }
            }
            if !th1_all.is_empty() {
                let t1_min = th1_all.iter().cloned().fold(f32::INFINITY, f32::min);
                let t1_max = th1_all.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let t1_avg = th1_all.iter().sum::<f32>() / th1_all.len() as f32;
                if !th2_all.is_empty() {
                    let t2_min = th2_all.iter().cloned().fold(f32::INFINITY, f32::min);
                    let t2_max = th2_all.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let t2_avg = th2_all.iter().sum::<f32>() / th2_all.len() as f32;
                    println!("    -> Learned QAKS Angles (deg): theta1={:.1} [{:.1}..{:.1}] | theta2={:.1} [{:.1}..{:.1}] | per-layer: {}",
                        t1_avg, t1_min, t1_max, t2_avg, t2_min, t2_max, qaks_layers.join(" "));
                } else {
                    println!("    -> Learned QAKS Angles (deg, R1-only): theta1={:.1} [{:.1}..{:.1}] | per-layer: {}",
                        t1_avg, t1_min, t1_max, qaks_layers.join(" "));
                }
            }
        }
    }

    fn print_dyn_qaks_stats(&self, tokens: &[usize], batch: usize, seq_len: usize) {
        let has_dyn = self.blocks.iter().any(|b| matches!(b.kind, LayerKind::MesTpr { attn_mode, .. } if (attn_mode & (64 | 128)) != 0));
        if !has_dyn { return; }
        let (_, _, _, tapes, _) = self.forward_logits(tokens, batch, seq_len);
        let compute_angles = |gv: &Buf, base_opt: Option<&[f32]>| -> Vec<f32> {
            let v = gv.to_vec();
            let n = v.len() / 2;
            let h_len = base_opt.map_or(1, |b| b.len().max(1));
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let g = v[i * 2];
                let amp = v[i * 2 + 1];
                let sig = 1.0f32 / (1.0f32 + (-g).exp());
                let b_val = base_opt.map_or(0.0f32, |b| b[i % h_len]);
                let z = b_val + (g * sig) * (1.0f32 + amp);
                out.push(90.0f32 * z.tanh());
            }
            out
        };
        let mut all1 = Vec::new();
        let mut all2 = Vec::new();
        let mut base_all = Vec::new();
        let mut layer_strs = Vec::new();
        for (l, (blk, tp)) in self.blocks.iter().zip(tapes.iter()).enumerate() {
            let is_hybrid = matches!(blk.kind, LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 128) != 0);
            if let MixerTape::MesTpr { gv1, gv2, .. } = &tp.mixer {
                if let Some(g1) = gv1 {
                    let base_v = if is_hybrid { blk.k_norm.as_ref().map(|p| p.w.to_vec()) } else { None };
                    if let Some(ref bv) = base_v {
                        for &b in bv { base_all.push(90.0f32 * b.tanh()); }
                    }
                    let a1 = compute_angles(g1, base_v.as_deref());
                    let m1 = a1.iter().map(|x| x.abs()).sum::<f32>() / a1.len().max(1) as f32;
                    all1.extend_from_slice(&a1);
                    if let Some(g2) = gv2 {
                        let a2 = compute_angles(g2, None);
                        let m2 = a2.iter().map(|x| x.abs()).sum::<f32>() / a2.len().max(1) as f32;
                        all2.extend_from_slice(&a2);
                        layer_strs.push(format!("L{}:{:.1}/{:.1}", l, m1, m2));
                    } else if let Some(ref bv) = base_v {
                        let bm = bv.iter().map(|b| 90.0f32 * b.tanh()).sum::<f32>() / bv.len().max(1) as f32;
                        layer_strs.push(format!("L{}:{:.1}(b={:+.1})", l, m1, bm));
                    } else {
                        layer_strs.push(format!("L{}:{:.1}/--", l, m1));
                    }
                }
            }
        }
        if !all1.is_empty() {
            let summarize = |a: &[f32]| -> (f32, f32, f32, f32, f32) {
                let n = a.len().max(1) as f32;
                let signed_mean = a.iter().sum::<f32>() / n;
                let mut abs_v: Vec<f32> = a.iter().map(|x| x.abs()).collect();
                let abs_mean = abs_v.iter().sum::<f32>() / n;
                let pct_zero = 100.0 * abs_v.iter().filter(|&&x| x < 2.0).count() as f32 / n;
                let pct_open = 100.0 * abs_v.iter().filter(|&&x| x > 10.0).count() as f32 / n;
                abs_v.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
                let p90 = abs_v[((abs_v.len() * 9) / 10).min(abs_v.len() - 1)];
                (abs_mean, signed_mean, p90, pct_zero, pct_open)
            };
            let (m1, s1, p90_1, z1, o1) = summarize(&all1);
            if !all2.is_empty() {
                let (m2, s2, p90_2, z2, o2) = summarize(&all2);
                println!("    -> Dyn-SwiGLU QAKS (deg): |th1|={:.1} (signed={:+.1}, p90={:.1}, <2d={:.0}%, >10d={:.0}%) | |th2|={:.1} (signed={:+.1}, p90={:.1}, <2d={:.0}%, >10d={:.0}%) | per-layer(|th|): {}",
                    m1, s1, p90_1, z1, o1, m2, s2, p90_2, z2, o2, layer_strs.join(" "));
            } else if !base_all.is_empty() {
                let b_avg = base_all.iter().sum::<f32>() / base_all.len() as f32;
                let b_min = base_all.iter().cloned().fold(f32::INFINITY, f32::min);
                let b_max = base_all.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                println!("    -> Hybrid QAKS-R1 (deg): base={:+.1} [{:+.1}..{:+.1}] | |th1|={:.1} (signed={:+.1}, p90={:.1}, <2d={:.0}%, >10d={:.0}%) | per-layer: {}",
                    b_avg, b_min, b_max, m1, s1, p90_1, z1, o1, layer_strs.join(" "));
            } else {
                println!("    -> Dyn-SwiGLU QAKS (deg, R1-only): |th1|={:.1} (signed={:+.1}, p90={:.1}, <2d={:.0}%, >10d={:.0}%) | per-layer(|th|): {}",
                    m1, s1, p90_1, z1, o1, layer_strs.join(" "));
            }
        }
    }

    /// Evaluates masked accuracy and returns (acc, avg_depth, avg_effective_bank_fraction_of_L).
    pub(crate) fn eval_masked_with_bank(&self, tokens: &[usize], targets: &[Option<usize>], batch: usize, seq_len: usize) -> (f32, f32, f32) {
        let (logits, _, _, tapes, avg_depth) = self.forward_logits(tokens, batch, seq_len);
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
                    if val > mx { mx = val; argm = c; }
                }
                if argm == tgt { correct += 1; }
                count += 1;
            }
        }
        let mut bank_frac_sum = 0.0f64;
        let mut bank_layers = 0usize;
        for (blk, tp) in self.blocks.iter().zip(tapes.iter()) {
            if let (LayerKind::MesTpr { cap, .. }, MixerTape::MesTpr { bank_tape: Some(bank_tape), .. }) = (blk.kind, &tp.mixer) {
                let raw = bank_tape.bank_len.to_vec();
                let mut eff_sum = 0.0f64;
                for &bits_f in &raw {
                    let bl = bits_f.to_bits() as i32;
                    let eff = if cap > 0 { bl.min(cap as i32) } else { bl } as f64;
                    eff_sum += eff;
                }
                bank_frac_sum += (eff_sum / raw.len().max(1) as f64) / (seq_len as f64);
                bank_layers += 1;
            }
        }
        let avg_bank_frac = if bank_layers > 0 { (bank_frac_sum / bank_layers as f64) as f32 } else { 0.0 };
        (correct as f32 / count.max(1) as f32, avg_depth, avg_bank_frac)
    }
}

// =============================================================================
// PART 1: Targeted Synthetic Capability Benchmarks (1-Layer Separation Tests)
// =============================================================================

/// Task 1 (DPB-FA): 1-Layer Relational XOR
/// Single-token (Key in 0..8, Val in 0..2) -> vocab 0..16, query (Key_A, Key_B) -> vocab 16..80
fn gen_relational_xor_batch(rng: &mut Rng, batch: usize, n_pairs: usize) -> (Vec<usize>, Vec<Option<usize>>, usize) {
    let seq_len = n_pairs + 1;
    let mut toks = Vec::with_capacity(batch * seq_len);
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let mut keys: Vec<usize> = (0..8).collect();
        for i in 0..n_pairs {
            let j = i + (rng.next_u64() as usize % (8 - i));
            keys.swap(i, j);
        }
        let mut vals = Vec::with_capacity(n_pairs);
        for i in 0..n_pairs {
            let v = (rng.next_u64() as usize) & 1;
            vals.push(v);
            toks.push(keys[i] * 2 + v);
        }
        let ia = (rng.next_u64() as usize) % n_pairs;
        let mut ib = (rng.next_u64() as usize) % (n_pairs - 1);
        if ib >= ia { ib += 1; }
        toks.push(16 + keys[ia] * 8 + keys[ib]);
        tgts[b * seq_len + seq_len - 1] = Some(vals[ia] ^ vals[ib]);
    }
    (toks, tgts, seq_len)
}

/// Task 2 & 3 (CREA & ASQE): 1-Layer Multi-Hop Pointer Chasing with 2 Interleaved Chains (no positional cheat!)
/// Nodes 0..12, Terminal Values 12..16 (4 classes). Edge token = u * 16 + dst (0..192), Query token = 192 + start_node (192..204).
fn gen_pointer_chasing_batch(rng: &mut Rng, batch: usize, hops: usize, reverse: bool) -> (Vec<usize>, Vec<Option<usize>>, usize) {
    let seq_len = hops * 2 + 1;
    let mut toks = Vec::with_capacity(batch * seq_len);
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let mut nodes: Vec<usize> = (0..12).collect();
        for i in 0..(2 * hops).min(12) {
            let j = i + (rng.next_u64() as usize % (12 - i));
            nodes.swap(i, j);
        }
        let val0 = (rng.next_u64() as usize) % 4;
        let val1 = (rng.next_u64() as usize) % 4;
        let mut c0 = Vec::with_capacity(hops);
        let mut c1 = Vec::with_capacity(hops);
        for h in 0..hops {
            let d0 = if h + 1 == hops { 12 + val0 } else { nodes[h + 1] };
            let d1 = if h + 1 == hops { 12 + val1 } else { nodes[hops + h + 1] };
            c0.push(nodes[h] * 16 + d0);
            c1.push(nodes[hops + h] * 16 + d1);
        }
        if reverse {
            c0.reverse();
            c1.reverse();
        }
        // Randomly interleave c0 and c1 while preserving each chain's internal order
        let (mut i0, mut i1) = (0usize, 0usize);
        while i0 < hops || i1 < hops {
            let take0 = if i0 == hops {
                false
            } else if i1 == hops {
                true
            } else {
                (rng.next_u64() & 1) == 0
            };
            if take0 { toks.push(c0[i0]); i0 += 1; } else { toks.push(c1[i1]); i1 += 1; }
        }
        let pick = (rng.next_u64() as usize) & 1;
        if pick == 0 {
            toks.push(192 + nodes[0]);
            tgts[b * seq_len + seq_len - 1] = Some(val0);
        } else {
            toks.push(192 + nodes[hops]);
            tgts[b * seq_len + seq_len - 1] = Some(val1);
        }
    }
    (toks, tgts, seq_len)
}

/// Task 4 (Tri-Delta TPR): 2D Mutable Relational State Tracking ((E in 0..4, A in 0..4) -> V in 0..4)
/// Single-token write = (E*4 + A)*4 + V (0..64), query = 64 + E*4 + A (64..80)
fn gen_2d_mutable_state_batch(rng: &mut Rng, batch: usize, n_writes: usize) -> (Vec<usize>, Vec<Option<usize>>, usize) {
    let seq_len = n_writes + 1;
    let mut toks = Vec::with_capacity(batch * seq_len);
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let mut table = [[None::<usize>; 4]; 4];
        let mut written: Vec<(usize, usize)> = Vec::new();
        for w in 0..n_writes {
            let (e, a) = if w >= 4 && (rng.next_u64() & 1) == 0 {
                written[(rng.next_u64() as usize) % written.len()]
            } else {
                let e = (rng.next_u64() as usize) % 4;
                let a = (rng.next_u64() as usize) % 4;
                if table[e][a].is_none() { written.push((e, a)); }
                (e, a)
            };
            let v = (rng.next_u64() as usize) % 4;
            table[e][a] = Some(v);
            toks.push((e * 4 + a) * 4 + v);
        }
        let (qe, qa) = written[(rng.next_u64() as usize) % written.len()];
        toks.push(64 + qe * 4 + qa);
        tgts[b * seq_len + seq_len - 1] = table[qe][qa];
    }
    (toks, tgts, seq_len)
}

fn gen_dyck4_batch(rng: &mut Rng, batch: usize, seq_len: usize, min_peak: usize, max_depth: usize) -> (Vec<usize>, Vec<Option<usize>>, usize) {
    let mut toks = Vec::with_capacity(batch * seq_len);
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let mut stack: Vec<usize> = Vec::new();
        let mut seq = Vec::with_capacity(seq_len);
        let mut peak_reached = false;
        for t in 0..seq_len {
            let rem = seq_len - t;
            let must_close = stack.len() >= rem || stack.len() >= max_depth;
            let must_open = stack.is_empty() || (!peak_reached && stack.len() < min_peak && rem > min_peak);
            let do_open = if must_close {
                false
            } else if must_open {
                true
            } else {
                (rng.next_u64() & 1) == 0
            };
            if do_open {
                let br = (rng.next_u64() as usize) % 4;
                stack.push(br);
                if stack.len() >= min_peak { peak_reached = true; }
                seq.push(br);
            } else {
                let br = stack.pop().unwrap();
                if t > 0 {
                    tgts[b * seq_len + t - 1] = Some(br);
                }
                seq.push(4 + br);
            }
        }
        toks.extend_from_slice(&seq);
    }
    (toks, tgts, seq_len)
}

fn run_synth_suite() {
    println!("==========================================================================================");
    println!("  PART 1: TARGETED SYNTHETIC CAPABILITY SHOWDOWN (1-Layer Head-to-Head vs RoPE+FA2)");
    println!("==========================================================================================");

    println!("\n[Task 1] 1-Layer Relational XOR (6 KV pairs -> predict Val_A XOR Val_B, L=1, d=64, H=2)");
    for &(label, kind) in &[("Baseline (RoPE+FA2)", LayerKind::Baseline), ("DPB-FA (Zero-exp)", LayerKind::DpbFa)] {
        let mut m = ArenaLM::new(80, 2, 64, 2, &[(kind, false, 128)], 42);
        let mut rng = Rng::new(1001);
        for step in 1..=800 {
            let (toks, tgts, sl) = gen_relational_xor_batch(&mut rng, 32, 6);
            let lr = 4e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 800.0).cos())).max(0.1);
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        let mut erng = Rng::new(9001);
        let (et, eg, sl) = gen_relational_xor_batch(&mut erng, 256, 6);
        let (acc, _) = m.eval_masked(&et, &eg, 256, sl);
        println!("  {:<26} | Eval Acc = {:6.2}% (random=50.0%)", label, acc * 100.0);
    }

    println!("\n[Task 2] 1-Layer Causal-Order 4-Hop Pointer Chasing (2 interleaved chains, train H=4, OOD H=6, L=1, d=64)");
    for &(label, kind) in &[("Baseline (RoPE+FA2)", LayerKind::Baseline), ("CREA (Nilpotent IFT)", LayerKind::Crea)] {
        let mut m = ArenaLM::new(204, 4, 64, 2, &[(kind, false, 128)], 42);
        let mut rng = Rng::new(2002);
        for step in 1..=900 {
            let (toks, tgts, sl) = gen_pointer_chasing_batch(&mut rng, 32, 4, false);
            let lr = 4e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 900.0).cos())).max(0.1);
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        let mut erng = Rng::new(9002);
        let (et4, eg4, sl4) = gen_pointer_chasing_batch(&mut erng, 256, 4, false);
        let (acc4, _) = m.eval_masked(&et4, &eg4, 256, sl4);
        let (et6, eg6, sl6) = gen_pointer_chasing_batch(&mut erng, 256, 6, false);
        let (acc6, _) = m.eval_masked(&et6, &eg6, 256, sl6);
        println!("  {:<26} | H=4 Acc = {:6.2}% | Zero-Shot H=6 = {:6.2}% (random=25.0%)", label, acc4 * 100.0, acc6 * 100.0);
    }

    println!("\n[Task 3] 1-Layer Reverse-Order 3-Hop Pointer Chasing (2 interleaved chains, L=1, d=64, H=2)");
    for &(label, kind) in &[
        ("Baseline (RoPE+FA2)", LayerKind::Baseline),
        ("CREA (Causal-only)", LayerKind::Crea),
        ("ASQE (K=5, tau=0.05)", LayerKind::Asqe { k_max: 5, tau: 0.05 }),
    ] {
        let mut m = ArenaLM::new(204, 4, 64, 2, &[(kind, false, 128)], 42);
        let mut rng = Rng::new(3003);
        for step in 1..=900 {
            let (toks, tgts, sl) = gen_pointer_chasing_batch(&mut rng, 32, 3, true);
            let lr = 4e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 900.0).cos())).max(0.1);
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        let mut erng = Rng::new(9003);
        let (et, eg, sl) = gen_pointer_chasing_batch(&mut erng, 256, 3, true);
        let (acc, depth) = m.eval_masked(&et, &eg, 256, sl);
        println!("  {:<26} | Rev H=3 Acc = {:6.2}% | Avg K = {:.2} (random=25.0%)", label, acc * 100.0, depth);
    }

    println!("\n[Task 4] 1-Layer 2D Mutable Relational State Tracking (4x4 cells, 24 overwrites, OOD W=48, L=1, d=64)");
    for &(label, kind) in &[("Baseline (RoPE+FA2)", LayerKind::Baseline), ("Tri-Delta TPR (hd=16)", TPR_DEFAULT)] {
        let mut m = ArenaLM::new(80, 4, 64, 4, &[(kind, true, 128)], 42);
        let mut rng = Rng::new(4004);
        for step in 1..=800 {
            let (toks, tgts, sl) = gen_2d_mutable_state_batch(&mut rng, 32, 24);
            let lr = 4e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 800.0).cos())).max(0.1);
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        let mut erng = Rng::new(9004);
        let (et, eg, sl) = gen_2d_mutable_state_batch(&mut erng, 256, 24);
        let (acc24, _) = m.eval_masked(&et, &eg, 256, sl);
        let (et48, eg48, sl48) = gen_2d_mutable_state_batch(&mut erng, 256, 48);
        let (acc48, _) = m.eval_masked(&et48, &eg48, 256, sl48);
        println!("  {:<26} | W=24 Acc = {:6.2}% | Zero-Shot W=48 = {:6.2}% (random=25.0%)", label, acc24 * 100.0, acc48 * 100.0);
    }

    println!("\n[Task 5] 1-Layer Dyck-4 Bracket Depth Extrapolation (train D<=6, zero-shot D=14..20, L=1, d=64, H=2)");
    for &(label, kind) in &[("Baseline (RoPE+FA2)", LayerKind::Baseline), ("WS-DPS (D=32 Stack)", LayerKind::WsDps)] {
        let mut m = ArenaLM::new(8, 4, 64, 2, &[(kind, true, 128)], 42);
        let mut rng = Rng::new(5005);
        for step in 1..=500 {
            let (toks, tgts, sl) = gen_dyck4_batch(&mut rng, 32, 32, 3, 6);
            let lr = 3e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 500.0).cos())).max(0.1);
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        let mut erng = Rng::new(9005);
        let (et_id, eg_id, sl_id) = gen_dyck4_batch(&mut erng, 128, 32, 3, 6);
        let (acc_id, _) = m.eval_masked(&et_id, &eg_id, 128, sl_id);
        let (et_ood, eg_ood, sl_ood) = gen_dyck4_batch(&mut erng, 128, 64, 14, 20);
        let (acc_ood, _) = m.eval_masked(&et_ood, &eg_ood, 128, sl_ood);
        println!("  {:<26} | ID (D<=6) = {:6.2}% | OOD (D=14..20) = {:6.2}% (random=25.0%)", label, acc_id * 100.0, acc_ood * 100.0);
    }
}

fn gen_parity_batch(rng: &mut Rng, batch: usize, seq_len: usize) -> (Vec<usize>, Vec<Option<usize>>, usize) {
    let mut toks = Vec::with_capacity(batch * seq_len);
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let mut p = 0usize;
        for t in 0..seq_len {
            let bit = (rng.next_u64() & 1) as usize;
            p ^= bit;
            toks.push(bit);
            tgts[b * seq_len + t] = Some(p);
        }
    }
    (toks, tgts, seq_len)
}

pub(crate) fn gen_s3_batch(rng: &mut Rng, batch: usize, seq_len: usize) -> (Vec<usize>, Vec<Option<usize>>, usize) {
    // S3 elements: 0=e, 1=(123), 2=(132), 3=(12), 4=(23), 5=(13)
    // Cayley table: mul[a][b] = a * b (apply b then a)
    const S3_MUL: [[usize; 6]; 6] = [
        [0, 1, 2, 3, 4, 5],
        [1, 2, 0, 5, 3, 4],
        [2, 0, 1, 4, 5, 3],
        [3, 4, 5, 0, 1, 2],
        [4, 5, 3, 2, 0, 1],
        [5, 3, 4, 1, 2, 0],
    ];
    let mut toks = Vec::with_capacity(batch * seq_len);
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let mut state = 0usize;
        for t in 0..seq_len {
            let g = (rng.next_u64() % 6) as usize;
            state = S3_MUL[state][g];
            toks.push(g);
            tgts[b * seq_len + t] = Some(state);
        }
    }
    (toks, tgts, seq_len)
}

fn run_paper_synth_suite(seed: u64) {
    let dim = 128usize;
    let n_heads = 4usize;
    let n_layers = 2usize;
    let dtpr_no   = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 2,           merge_tau: -20.0 };
    let dtpr_st   = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 32 | 8 | 2,  merge_tau: -20.0 };
    let dtpr_dyn  = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
    let ds_gdn    = LayerKind::DeltaStream { qaks_mode: 0, full_gdn: true };
    let models: Vec<(&str, LayerKind, bool)> = vec![
        ("Baseline (RoPE + FA2)",    LayerKind::Baseline, true),
        ("DS-GDN (Gated DeltaNet)",  ds_gdn,              false),
        ("DTPR-H (No-QAKS)",         dtpr_no,             false),
        ("DTPR-H (Static QAKS)",     dtpr_st,             false),
        ("DTPR-H (Dyn-SwiGLU QAKS)", dtpr_dyn,            false),
    ];

    println!("==========================================================================================================");
    println!("  EXP 3: PAPER SYNTHETIC STATE-TRACKING & RELATIONAL MEMORY (d={}, H={}, L={}, seed={})", dim, n_heads, n_layers, seed);
    println!("==========================================================================================================");

    // Task 1: Parity (Z_2)
    println!("\n[Task 1] Parity (Z_2 State Tracking, train L=32, 800 steps -> OOD L=128, L=256)");
    for &(label, kind, rope) in &models {
        let fd = iso_ffn_d(kind, dim, n_heads, 4);
        let cfg: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (kind, rope, fd)).collect();
        let mut m = ArenaLM::new(2, 2, dim, n_heads, &cfg, seed);
        let mut rng = Rng::new(10001 ^ seed);
        for step in 1..=800 {
            let (toks, tgts, sl) = gen_parity_batch(&mut rng, 32, 32);
            let lr = 3e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 800.0).cos())).max(0.1);
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        let mut erng = Rng::new(90001);
        let (t32, g32, _) = gen_parity_batch(&mut erng, 128, 32);
        let (a32, _) = m.eval_masked(&t32, &g32, 128, 32);
        let (t128, g128, _) = gen_parity_batch(&mut erng, 128, 128);
        let (a128, _) = m.eval_masked(&t128, &g128, 128, 128);
        let (t256, g256, _) = gen_parity_batch(&mut erng, 64, 256);
        let (a256, _) = m.eval_masked(&t256, &g256, 64, 256);
        println!("  {:<26} | ID L=32: {:6.2}% | OOD L=128: {:6.2}% | OOD L=256: {:6.2}% (rand=50.0%)",
            label, a32 * 100.0, a128 * 100.0, a256 * 100.0);
        drop(m); backend::clear_pool();
    }

    // Task 2: S_3 Non-Abelian Group Composition
    println!("\n[Task 2] S_3 Non-Abelian Group Composition (train L=32, 1000 steps -> OOD L=128, L=256)");
    for &(label, kind, rope) in &models {
        let fd = iso_ffn_d(kind, dim, n_heads, 4);
        let cfg: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (kind, rope, fd)).collect();
        let mut m = ArenaLM::new(6, 6, dim, n_heads, &cfg, seed);
        let mut rng = Rng::new(20002 ^ seed);
        for step in 1..=1000 {
            let (toks, tgts, sl) = gen_s3_batch(&mut rng, 32, 32);
            let lr = 3e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 1000.0).cos())).max(0.1);
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        let mut erng = Rng::new(90002);
        let (t32, g32, _) = gen_s3_batch(&mut erng, 128, 32);
        let (a32, _) = m.eval_masked(&t32, &g32, 128, 32);
        let (t128, g128, _) = gen_s3_batch(&mut erng, 128, 128);
        let (a128, _) = m.eval_masked(&t128, &g128, 128, 128);
        let (t256, g256, _) = gen_s3_batch(&mut erng, 64, 256);
        let (a256, _) = m.eval_masked(&t256, &g256, 64, 256);
        println!("  {:<26} | ID L=32: {:6.2}% | OOD L=128: {:6.2}% | OOD L=256: {:6.2}% (rand=16.7%)",
            label, a32 * 100.0, a128 * 100.0, a256 * 100.0);
        drop(m); backend::clear_pool();
    }

    // Task 3: 2D Mutable Relational State Tracking
    println!("\n[Task 3] 2D Mutable Relational State Tracking (4x4 cells, train W=24, 800 steps -> OOD W=48)");
    for &(label, kind, rope) in &models {
        let fd = iso_ffn_d(kind, dim, n_heads, 4);
        let cfg: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (kind, rope, fd)).collect();
        let mut m = ArenaLM::new(80, 4, dim, n_heads, &cfg, seed);
        let mut rng = Rng::new(30003 ^ seed);
        for step in 1..=800 {
            let (toks, tgts, sl) = gen_2d_mutable_state_batch(&mut rng, 32, 24);
            let lr = 3e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 800.0).cos())).max(0.1);
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        let mut erng = Rng::new(90003);
        let (et24, eg24, sl24) = gen_2d_mutable_state_batch(&mut erng, 256, 24);
        let (acc24, _) = m.eval_masked(&et24, &eg24, 256, sl24);
        let (et48, eg48, sl48) = gen_2d_mutable_state_batch(&mut erng, 256, 48);
        let (acc48, _) = m.eval_masked(&et48, &eg48, 256, sl48);
        println!("  {:<26} | ID W=24: {:6.2}% | OOD W=48: {:6.2}% (rand=25.0%)",
            label, acc24 * 100.0, acc48 * 100.0);
        drop(m); backend::clear_pool();
    }

    // Task 4: Dyck-4 Bracket Depth Extrapolation
    println!("\n[Task 4] Dyck-4 Bracket Depth Extrapolation (train D<=6, 800 steps -> OOD D=14..20)");
    for &(label, kind, rope) in &models {
        let fd = iso_ffn_d(kind, dim, n_heads, 4);
        let cfg: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (kind, rope, fd)).collect();
        let mut m = ArenaLM::new(8, 4, dim, n_heads, &cfg, seed);
        let mut rng = Rng::new(40004 ^ seed);
        for step in 1..=800 {
            let (toks, tgts, sl) = gen_dyck4_batch(&mut rng, 32, 32, 3, 6);
            let lr = 3e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / 800.0).cos())).max(0.1);
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        let mut erng = Rng::new(90004);
        let (et_id, eg_id, sl_id) = gen_dyck4_batch(&mut erng, 128, 32, 3, 6);
        let (acc_id, _) = m.eval_masked(&et_id, &eg_id, 128, sl_id);
        let (et_ood, eg_ood, sl_ood) = gen_dyck4_batch(&mut erng, 128, 64, 14, 20);
        let (acc_ood, _) = m.eval_masked(&et_ood, &eg_ood, 128, sl_ood);
        println!("  {:<26} | ID D<=6: {:6.2}% | OOD D=14..20: {:6.2}% (rand=25.0%)",
            label, acc_id * 100.0, acc_ood * 100.0);
        drop(m); backend::clear_pool();
    }
}

fn run_paper_s3_only(steps: usize, seed: u64) {
    let dim = 128usize;
    let n_heads = 4usize;
    let n_layers = 2usize;
    let dtpr_no   = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 2,           merge_tau: -20.0 };
    let dtpr_st   = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 32 | 8 | 2,  merge_tau: -20.0 };
    let dtpr_dyn  = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
    let ds_gdn    = LayerKind::DeltaStream { qaks_mode: 0, full_gdn: true };
    let models: Vec<(&str, LayerKind, bool)> = vec![
        ("Baseline (RoPE + FA2)",    LayerKind::Baseline, true),
        ("DS-GDN (Gated DeltaNet)",  ds_gdn,              false),
        ("DTPR-H (No-QAKS)",         dtpr_no,             false),
        ("DTPR-H (Static QAKS)",     dtpr_st,             false),
        ("DTPR-H (Dyn-SwiGLU QAKS)", dtpr_dyn,            false),
    ];
    println!("==========================================================================================================");
    println!("  EXP 3B: S_3 NON-ABELIAN GROUP COMPOSITION ({} steps, d={}, H={}, L={}, seed={})", steps, dim, n_heads, n_layers, seed);
    println!("==========================================================================================================");
    for &(label, kind, rope) in &models {
        let fd = iso_ffn_d(kind, dim, n_heads, 4);
        let cfg: Vec<(LayerKind, bool, usize)> = (0..n_layers).map(|_| (kind, rope, fd)).collect();
        let mut m = ArenaLM::new(6, 6, dim, n_heads, &cfg, seed);
        let mut rng = Rng::new(20002 ^ seed);
        for step in 1..=steps {
            let (toks, tgts, sl) = gen_s3_batch(&mut rng, 32, 32);
            let lr = 3e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / steps as f32).cos())).max(0.1);
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        let mut erng = Rng::new(90002);
        let (t32, g32, _) = gen_s3_batch(&mut erng, 128, 32);
        let (a32, _) = m.eval_masked(&t32, &g32, 128, 32);
        let (t128, g128, _) = gen_s3_batch(&mut erng, 128, 128);
        let (a128, _) = m.eval_masked(&t128, &g128, 128, 128);
        let (t256, g256, _) = gen_s3_batch(&mut erng, 64, 256);
        let (a256, _) = m.eval_masked(&t256, &g256, 64, 256);
        println!("  {:<26} | ID L=32: {:6.2}% | OOD L=128: {:6.2}% | OOD L=256: {:6.2}% (rand=16.7%)",
            label, a32 * 100.0, a128 * 100.0, a256 * 100.0);
        drop(m); backend::clear_pool();
    }
}

// =============================================================================
// PART 2: Unified Iso-Param Equal Wall-Clock Natural Language BPB Arena
// =============================================================================

fn run_lm_arena(train_path: &str, val_path: &str, seconds: f64, fixed_steps: Option<usize>, dim: usize, n_heads: usize, n_layers: usize, seq_len: usize, batch: usize, suite: &str, curve_every: f64, eval_lens: &[usize]) {
    run_lm_arena_cfg(train_path, val_path, seconds, fixed_steps, dim, n_heads, n_layers, seq_len, batch, suite, curve_every, eval_lens, 3e-3, 42);
}

fn run_lm_arena_cfg(train_path: &str, val_path: &str, seconds: f64, fixed_steps: Option<usize>, dim: usize, n_heads: usize, n_layers: usize, seq_len: usize, batch: usize, suite: &str, curve_every: f64, eval_lens: &[usize], lr_max: f32, seed: u64) {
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

    let make_full = |k: LayerKind, rope: bool| -> Vec<(LayerKind, bool, usize)> {
        let fd = iso_ffn_d(k, dim, n_heads, 4);
        (0..n_layers).map(|_| (k, rope, fd)).collect()
    };
    let make_hyb50 = |k: LayerKind, rope_k: bool| -> Vec<(LayerKind, bool, usize)> {
        let fd_b = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
        let fd_k = iso_ffn_d(k, dim, n_heads, 4);
        (0..n_layers).map(|l| if l % 2 == 1 { (k, rope_k, fd_k) } else { (LayerKind::Baseline, true, fd_b) }).collect()
    };

    let configs: Vec<(&str, Vec<(LayerKind, bool, usize)>)> = if suite == "extrap" {
        let mes = LayerKind::MesKv { chunk: 64, cap: 128, tau: 0.85 };
        let mla64 = LayerKind::Mla { kv_rank: 64 };
        let fd_tpr = iso_ffn_d(TPR_DEFAULT, dim, n_heads, 4);
        let fd_mes = iso_ffn_d(mes, dim, n_heads, 4);
        let fd_mla64 = iso_ffn_d(mla64, dim, n_heads, 4);
        let make_tpr_mes_42: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 2 || l == 5 { (mes, true, fd_mes) } else { (TPR_DEFAULT, false, fd_tpr) })
            .collect();
        let make_galois_rope: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| match l {
                2 | 4 => (mes, true, fd_mes),
                5 => (mla64, true, fd_mla64),
                _ => (TPR_DEFAULT, false, fd_tpr),
            })
            .collect();
        let make_galois_nope: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| match l {
                2 | 4 => (mes, true, fd_mes),
                5 => (mla64, false, fd_mla64),
                _ => (TPR_DEFAULT, false, fd_tpr),
            })
            .collect();
        vec![
            ("Baseline (RoPE + FA2)",   make_full(LayerKind::Baseline, true)),
            ("MES-KV (Full, O1)",       make_full(mes, true)),
            ("Tri-Delta TPR (Sig r2)",  make_full(TPR_DEFAULT, false)),
            ("TPR + MES-KV (4:2, O1)",  make_tpr_mes_42),
            ("Galois (3:2:1 RoPE MLA)", make_galois_rope),
            ("Galois (3:2:1 NoPE MLA)", make_galois_nope),
        ]
    } else if suite == "tpr-v2" {
        let mes = LayerKind::MesKv { chunk: 64, cap: 128, tau: 0.85 };
        let mla64 = LayerKind::Mla { kv_rank: 64 };
        let tpr_sig = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 0, freeze: false };
        let tpr_sp = LayerKind::TriDeltaTpr { r2_act: 2, out_gate: false, use_conv: false, topk: 0, freeze: false };
        let tpr_sp_og = LayerKind::TriDeltaTpr { r2_act: 2, out_gate: true, use_conv: false, topk: 0, freeze: false };
        let tpr_sp_c5 = LayerKind::TriDeltaTpr { r2_act: 2, out_gate: false, use_conv: true, topk: 0, freeze: false };
        let tpr_v2 = LayerKind::TriDeltaTpr { r2_act: 2, out_gate: true, use_conv: true, topk: 0, freeze: false };
        let fd_v2 = iso_ffn_d(tpr_v2, dim, n_heads, 4);
        let fd_mes = iso_ffn_d(mes, dim, n_heads, 4);
        let fd_mla64 = iso_ffn_d(mla64, dim, n_heads, 4);
        let make_galois_v2: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| match l {
                2 | 4 => (mes, true, fd_mes),
                5 => (mla64, true, fd_mla64),
                _ => (tpr_v2, false, fd_v2),
            })
            .collect();
        vec![
            ("TPR v1 (Linear)",         make_full(TPR_V1, false)),
            ("TPR + Sigmoid r2/q2",     make_full(tpr_sig, false)),
            ("TPR + Softplus r2/q2",    make_full(tpr_sp, false)),
            ("TPR + SP + OGate",        make_full(tpr_sp_og, false)),
            ("TPR + SP + Conv5",        make_full(tpr_sp_c5, false)),
            ("TPR v2 (SP+OG+Conv5)",    make_full(tpr_v2, false)),
            ("Galois v2 (3:2:1, r64)",  make_galois_v2),
        ]
    } else if suite == "tpr-sparse" {
        let bs_k8 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 8, freeze: false };
        let bs_k4 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
        let bs_f4 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: true };
        let bs_f2 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 2, freeze: true };
        vec![
            ("TD-TPR Dense (100%)",       make_full(TPR_DEFAULT, false)),
            ("BiSparse WY (k=8, 25%)",    make_full(bs_k8, false)),
            ("BiSparse WY (k=4, 6.25%)",  make_full(bs_k4, false)),
            ("BiSparse-Freeze (k=4)",     make_full(bs_f4, false)),
            ("BiSparse-Freeze (k=2)",     make_full(bs_f2, false)),
        ]
    } else if suite == "mes-tpr" {
        let bs_k4 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
        let mes_dense = LayerKind::MesTpr { topk: 0, tau: 0.5, cap: 64, attn_mode: 0, merge_tau: 2.0 };
        let mes_k4 = LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 0, merge_tau: 2.0 };
        vec![
            ("TD-TPR Dense (O1)",         make_full(TPR_DEFAULT, false)),
            ("BiSparse WY (k=4, O1)",     make_full(bs_k4, false)),
            ("MES-TPR Dense (c=64)",      make_full(mes_dense, false)),
            ("MES-TPR BiSparse (k=4)",    make_full(mes_k4, false)),
        ]
    } else if suite == "mes-v2-lm" {
        let bs_k4 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
        let sm1_nm   = LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 0, merge_tau: 2.0 };
        let r2_nm    = LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 1, merge_tau: 2.0 };
        let r3_nm    = LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 2, merge_tau: 2.0 };
        let sm1_m3d  = LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 0, merge_tau: 0.70 };
        let r2_m3d   = LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 1, merge_tau: 0.70 };
        let r3_m3d   = LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 2, merge_tau: 0.70 };
        vec![
            ("BiSparse WY (k=4, O1)",     make_full(bs_k4, false)),
            ("v2 Softmax-1 (NoMerge)",    make_full(sm1_nm, false)),
            ("v2 ReLU^2 (NoMerge)",       make_full(r2_nm, false)),
            ("v2 ReLU^3 (NoMerge)",       make_full(r3_nm, false)),
            ("v2 Softmax-1 + 3D-Merge",   make_full(sm1_m3d, false)),
            ("v2 ReLU^2 + 3D-Merge",      make_full(r2_m3d, false)),
            ("v2 ReLU^3 + 3D-Merge",      make_full(r3_m3d, false)),
        ]
    } else if suite == "auto-lm" {
        let bs_k4 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
        let v2_sm1   = LayerKind::MesTpr { topk: 4, tau: 0.5,  cap: 64, attn_mode: 0, merge_tau: 0.70 };
        let cap_r3   = LayerKind::MesTpr { topk: 4, tau: 0.5,  cap: 64, attn_mode: 2, merge_tau: -1.0 };
        let auto_sm1 = LayerKind::MesTpr { topk: 4, tau: -0.8, cap: 64, attn_mode: 0, merge_tau: -1.0 };
        let auto_r2  = LayerKind::MesTpr { topk: 4, tau: -0.8, cap: 64, attn_mode: 1, merge_tau: -1.0 };
        let auto_r3  = LayerKind::MesTpr { topk: 4, tau: -0.8, cap: 64, attn_mode: 2, merge_tau: -1.0 };
        vec![
            ("BiSparse WY (k=4, O1)",     make_full(bs_k4, false)),
            ("v2 Softmax-1 + Merge0.70",  make_full(v2_sm1, false)),
            ("CapAuto-Merge ReLU^3",      make_full(cap_r3, false)),
            ("Auto-MES Softmax-1 (Z+Cap)",make_full(auto_sm1, false)),
            ("Auto-MES ReLU^2 (Z+Cap)",   make_full(auto_r2, false)),
            ("Auto-MES ReLU^3 (Z+Cap)",   make_full(auto_r3, false)),
        ]
    } else if suite == "learn-lm" {
        let bs_k4 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
        let v2_sm1  = LayerKind::MesTpr { topk: 4, tau:  0.5,  cap: 64, attn_mode: 0, merge_tau:  0.70 };
        let v2_r3   = LayerKind::MesTpr { topk: 4, tau:  0.5,  cap: 64, attn_mode: 2, merge_tau:  0.70 };
        let lt_sm1  = LayerKind::MesTpr { topk: 4, tau: -10.0, cap: 64, attn_mode: 0, merge_tau: -10.0 };
        let lt_r2   = LayerKind::MesTpr { topk: 4, tau: -10.0, cap: 64, attn_mode: 1, merge_tau: -10.0 };
        let lt_r3   = LayerKind::MesTpr { topk: 4, tau: -10.0, cap: 64, attn_mode: 2, merge_tau: -10.0 };
        vec![
            ("BiSparse WY (k=4, O1)",    make_full(bs_k4, false)),
            ("v2 Softmax-1 (Fix 0.5/0.7)", make_full(v2_sm1, false)),
            ("v2 ReLU^3 (Fix 0.5/0.7)",    make_full(v2_r3, false)),
            ("LearnTau Softmax-1",         make_full(lt_sm1, false)),
            ("LearnTau ReLU^2",            make_full(lt_r2, false)),
            ("LearnTau ReLU^3",            make_full(lt_r3, false)),
        ]
    } else if suite == "learn10x-lm" {
        let bs_k4   = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
        let lt1_sm1 = LayerKind::MesTpr { topk: 4, tau: -10.0, cap: 64, attn_mode: 0, merge_tau: -10.0 };
        let lt10_s1 = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 0, merge_tau: -20.0 };
        let lt10_r2 = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 1, merge_tau: -20.0 };
        let lt10_r3 = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 2, merge_tau: -20.0 };
        vec![
            ("BiSparse WY (k=4, O1)",       make_full(bs_k4, false)),
            ("LearnTau-1x Softmax-1",       make_full(lt1_sm1, false)),
            ("LearnTau-10x+Div Softmax-1",  make_full(lt10_s1, false)),
            ("LearnTau-10x+Div ReLU^2",     make_full(lt10_r2, false)),
            ("LearnTau-10x+Div ReLU^3",     make_full(lt10_r3, false)),
        ]
    } else if suite == "qaks-lm" {
        let bs_k4    = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
        let lt10_s1  = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 0, merge_tau: -20.0 };
        let lt10_r3  = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 2, merge_tau: -20.0 };
        let qaks_s1  = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 8 | 0, merge_tau: -20.0 };
        let qaks_r2  = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 8 | 1, merge_tau: -20.0 };
        let qaks_r3  = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 8 | 2, merge_tau: -20.0 };
        vec![
            ("BiSparse WY (k=4, O1)",         make_full(bs_k4, false)),
            ("10x+Div Softmax-1 (No QAKS)",   make_full(lt10_s1, false)),
            ("10x+Div ReLU^3    (No QAKS)",   make_full(lt10_r3, false)),
            ("QAKS + 10x+Div Softmax-1",      make_full(qaks_s1, false)),
            ("QAKS + 10x+Div ReLU^2",         make_full(qaks_r2, false)),
            ("QAKS + 10x+Div ReLU^3",         make_full(qaks_r3, false)),
        ]
    } else if suite == "qaks2-lm" {
        let bs_k4     = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
        let no_qaks   = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 2,             merge_tau: -20.0 };
        let both_16   = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 8 | 2,         merge_tau: -20.0 };
        let both_zero = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 16 | 8 | 2,    merge_tau: -20.0 };
        let r1_16     = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 32 | 8 | 2,    merge_tau: -20.0 };
        let r1_zero   = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 32 | 16 | 8 | 2, merge_tau: -20.0 };
        vec![
            ("BiSparse WY (k=4, O1)",          make_full(bs_k4, false)),
            ("No-QAKS ReLU^3",                 make_full(no_qaks, false)),
            ("QAKS-Both (16.4 deg) ReLU^3",    make_full(both_16, false)),
            ("QAKS-Both (1.6 deg)  ReLU^3",    make_full(both_zero, false)),
            ("QAKS-R1Only (16.4d)  ReLU^3",    make_full(r1_16, false)),
            ("QAKS-R1Only (1.6d)   ReLU^3",    make_full(r1_zero, false)),
        ]
    } else if suite == "dqaks-lm" {
        let bs_k4    = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
        let no_qaks  = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 2,           merge_tau: -20.0 };
        let st_both  = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 8 | 2,       merge_tau: -20.0 };
        let dyn_both = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 2,      merge_tau: -20.0 };
        let dyn_r1   = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2, merge_tau: -20.0 };
        vec![
            ("BiSparse WY (k=4, O1)",         make_full(bs_k4, false)),
            ("No-QAKS ReLU^3",                make_full(no_qaks, false)),
            ("Static QAKS-Both (16.4d)",      make_full(st_both, false)),
            ("Dyn-SwiGLU QAKS-Both",          make_full(dyn_both, false)),
            ("Dyn-SwiGLU QAKS-R1Only",        make_full(dyn_r1, false)),
        ]
    } else if suite == "hqaks-lm" {
        let bs_k4   = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
        let st_both = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 8 | 2,        merge_tau: -20.0 };
        let dyn_r1  = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2,  merge_tau: -20.0 };
        let hyb_0   = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 128 | 16 | 2, merge_tau: -20.0 };
        let hyb_16  = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 128 | 2,      merge_tau: -20.0 };
        vec![
            ("BiSparse WY (k=4, O1)",         make_full(bs_k4, false)),
            ("Static QAKS-Both (16.4d)",      make_full(st_both, false)),
            ("Dyn-SwiGLU QAKS-R1Only",        make_full(dyn_r1, false)),
            ("Hybrid QAKS-R1 (b=0.0d)",       make_full(hyb_0, false)),
            ("Hybrid QAKS-R1 (b=16.4d)",      make_full(hyb_16, false)),
        ]
    } else if suite == "ds-lm" {
        let ds_no  = LayerKind::DeltaStream { qaks_mode: 0, full_gdn: true };
        let ds_st  = LayerKind::DeltaStream { qaks_mode: 1, full_gdn: true };
        let ds_dyn = LayerKind::DeltaStream { qaks_mode: 2, full_gdn: true };
        let mes_r1 = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2, merge_tau: -20.0 };
        vec![
            ("Baseline (RoPE + FA2)",         make_full(LayerKind::Baseline, true)),
            ("DeltaStream Full (No-QAKS)",    make_full(ds_no, false)),
            ("DeltaStream Full (Static)",     make_full(ds_st, false)),
            ("DeltaStream Full (Dyn-SwiGLU)", make_full(ds_dyn, false)),
            ("MES-TPR (Dyn-QAKS-R1Only)",     make_full(mes_r1, false)),
        ]
    } else if suite == "fast-lm" {
        let swa128   = LayerKind::Swa { window: 128 };
        let swa256   = LayerKind::Swa { window: 256 };
        let tpr_half = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 0,  attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
        let dtpr_half= LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0,  attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
        let mes_half = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 512 | 64 | 32 | 2,       merge_tau: -20.0 };
        let fd_swa   = iso_ffn_d(swa256, dim, n_heads, 4);
        let fd_th    = iso_ffn_d(tpr_half, dim, n_heads, 4);
        let fd_mh    = iso_ffn_d(mes_half, dim, n_heads, 4);
        let swa256_th_51_l2: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 2 { (tpr_half, false, fd_th) } else { (swa256, true, fd_swa) })
            .collect();
        let swa256_dth_51_l2: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 2 { (dtpr_half, false, fd_th) } else { (swa256, true, fd_swa) })
            .collect();
        let swa128_th_51_l2: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 2 { (tpr_half, false, fd_th) } else { (swa128, true, fd_swa) })
            .collect();
        let swa256_th_42: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 2 || l == 5 { (tpr_half, false, fd_th) } else { (swa256, true, fd_swa) })
            .collect();
        let swa256_mh_51_l4: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 4 { (mes_half, false, fd_mh) } else { (swa256, true, fd_swa) })
            .collect();
        vec![
            ("Baseline (RoPE + FA2)",       make_full(LayerKind::Baseline, true)),
            ("SWA256 + TPR-H (5:1, L2)",    swa256_th_51_l2),
            ("SWA256 + DTPR-H (5:1, L2)",   swa256_dth_51_l2),
            ("SWA128 + TPR-H (5:1, L2)",    swa128_th_51_l2),
            ("SWA256 + TPR-H (4:2, L2,5)",  swa256_th_42),
            ("SWA256 + MES-H (5:1, L4)",    swa256_mh_51_l4),
        ]
    } else if suite == "scale-300m" {
        let swa256    = LayerKind::Swa { window: 256 };
        let dtpr_st   = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 32 | 8 | 2,  merge_tau: -20.0 };
        let dtpr_dyn  = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
        let ds_gdn    = LayerKind::DeltaStream { qaks_mode: 0, full_gdn: true };
        let fd_swa    = iso_ffn_d(swa256, dim, n_heads, 4);
        let fd_st     = iso_ffn_d(dtpr_st, dim, n_heads, 4);
        let fd_dyn    = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);
        let fd_ds     = iso_ffn_d(ds_gdn, dim, n_heads, 4);
        let swa256_st_51: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l % 6 == 2 { (dtpr_st, false, fd_st) } else { (swa256, true, fd_swa) })
            .collect();
        let swa256_dth_51: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l % 6 == 2 { (dtpr_dyn, false, fd_dyn) } else { (swa256, true, fd_swa) })
            .collect();
        let swa256_ds_51: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l % 6 == 2 { (ds_gdn, false, fd_ds) } else { (swa256, true, fd_swa) })
            .collect();
        vec![
            ("Baseline (RoPE + FA2)",       make_full(LayerKind::Baseline, true)),
            ("SWA256 Only (Control)",       make_full(swa256, true)),
            ("SWA256 + DTPR-H (Static)",    swa256_st_51),
            ("SWA256 + DTPR-H (Dyn)",       swa256_dth_51),
            ("SWA256 + DS-GDN (5:1)",       swa256_ds_51),
        ]
    } else if suite == "paper-ablation" {
        let swa256    = LayerKind::Swa { window: 256 };
        let dtpr_no   = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 2,           merge_tau: -20.0 };
        let dtpr_st   = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 32 | 8 | 2,  merge_tau: -20.0 };
        let dtpr_dyn  = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
        let dtpr_full = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 256 | 64 | 32 | 2,       merge_tau: -20.0 };
        let ds_gdn    = LayerKind::DeltaStream { qaks_mode: 0, full_gdn: true };
        let fd_swa    = iso_ffn_d(swa256, dim, n_heads, 4);
        let fd_no     = iso_ffn_d(dtpr_no, dim, n_heads, 4);
        let fd_st     = iso_ffn_d(dtpr_st, dim, n_heads, 4);
        let fd_dyn    = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);
        let fd_full   = iso_ffn_d(dtpr_full, dim, n_heads, 4);
        let fd_ds     = iso_ffn_d(ds_gdn, dim, n_heads, 4);
        let mk_51 = |k: LayerKind, fd_k: usize| -> Vec<(LayerKind, bool, usize)> {
            (0..n_layers).map(|l| if l % 6 == 2 { (k, false, fd_k) } else { (swa256, true, fd_swa) }).collect()
        };
        let mk_31 = |k: LayerKind, fd_k: usize| -> Vec<(LayerKind, bool, usize)> {
            (0..n_layers).map(|l| if l % 4 == 1 { (k, false, fd_k) } else { (swa256, true, fd_swa) }).collect()
        };
        vec![
            ("Baseline (RoPE + FA2)",     make_full(LayerKind::Baseline, true)),
            ("SWA256 Only (Control)",     make_full(swa256, true)),
            ("SWA256 + DS-GDN (5:1)",     mk_51(ds_gdn, fd_ds)),
            ("SWA+DTPR-H (5:1 NoQAKS)",   mk_51(dtpr_no, fd_no)),
            ("SWA+DTPR-H (5:1 Static)",   mk_51(dtpr_st, fd_st)),
            ("SWA+DTPR-H (5:1 Dyn)",      mk_51(dtpr_dyn, fd_dyn)),
            ("SWA+DTPR-Full (5:1 Dyn)",   mk_51(dtpr_full, fd_full)),
            ("SWA+DTPR-H (3:1 Dyn)",      mk_31(dtpr_dyn, fd_dyn)),
        ]
    } else if suite == "mla" {
        let mes = LayerKind::MesKv { chunk: 64, cap: 128, tau: 0.85 };
        let mla64 = LayerKind::Mla { kv_rank: 64 };
        let mla128 = LayerKind::Mla { kv_rank: 128 };
        let fd_tpr = iso_ffn_d(TPR_DEFAULT, dim, n_heads, 4);
        let fd_mes = iso_ffn_d(mes, dim, n_heads, 4);
        let fd_mla64 = iso_ffn_d(mla64, dim, n_heads, 4);
        let make_tpr_mes_42: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 2 || l == 5 { (mes, true, fd_mes) } else { (TPR_DEFAULT, false, fd_tpr) })
            .collect();
        let make_galois_321: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| match l {
                2 | 4 => (mes, true, fd_mes),
                5 => (mla64, true, fd_mla64),
                _ => (TPR_DEFAULT, false, fd_tpr),
            })
            .collect();
        let make_galois_411: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| match l {
                2 => (mes, true, fd_mes),
                5 => (mla64, true, fd_mla64),
                _ => (TPR_DEFAULT, false, fd_tpr),
            })
            .collect();
        vec![
            ("Baseline (RoPE + FA2)",    make_full(LayerKind::Baseline, true)),
            ("MLA Full (r=64, 8x KV)",   make_full(mla64, true)),
            ("MLA Full (r=128, 4x KV)",  make_full(mla128, true)),
            ("Tri-Delta TPR (Sig r2)",   make_full(TPR_DEFAULT, false)),
            ("TPR + MES-KV (4:2, O1)",   make_tpr_mes_42),
            ("Galois (3:2:1, r64)",      make_galois_321),
            ("Galois (4:1:1, r64)",      make_galois_411),
        ]
    } else if suite == "tpr-mes" {
        let mes = LayerKind::MesKv { chunk: 64, cap: 128, tau: 0.85 };
        let fd_tpr = iso_ffn_d(TPR_DEFAULT, dim, n_heads, 4);
        let fd_mes = iso_ffn_d(mes, dim, n_heads, 4);
        let fd_gga = iso_ffn_d(LayerKind::Gga, dim, n_heads, 4);
        let make_tpr_mes_42: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 2 || l == 5 { (mes, true, fd_mes) } else { (TPR_DEFAULT, false, fd_tpr) })
            .collect();
        let make_tpr_mes_33: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l % 2 == 1 { (mes, true, fd_mes) } else { (TPR_DEFAULT, false, fd_tpr) })
            .collect();
        let make_tpr_gga_33: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l % 2 == 1 { (LayerKind::Gga, false, fd_gga) } else { (TPR_DEFAULT, false, fd_tpr) })
            .collect();
        vec![
            ("Baseline (RoPE + FA2)",   make_full(LayerKind::Baseline, true)),
            ("Hybrid GGA-50% (SO8)",    make_hyb50(LayerKind::Gga, false)),
            ("MES-KV (Full, O1)",       make_full(mes, true)),
            ("Tri-Delta TPR (Sig r2)",  make_full(TPR_DEFAULT, false)),
            ("TPR + MES-KV (4:2, O1)",  make_tpr_mes_42),
            ("TPR + MES-KV (3:3, O1)",  make_tpr_mes_33),
            ("TPR + GGA (3:3)",         make_tpr_gga_33),
        ]
    } else {
        vec![
            ("Baseline (RoPE + FA2)", make_full(LayerKind::Baseline, true)),
            ("Hybrid GGA-50% (SO8)",  make_hyb50(LayerKind::Gga, false)),
            ("DPB-FA (Full, 0-exp)",  make_full(LayerKind::DpbFa, true)),
            ("CREA (Hybrid-50%)",     make_hyb50(LayerKind::Crea, true)),
            ("ASQE (Hyb-50%, K=3)",   make_hyb50(LayerKind::Asqe { k_max: 3, tau: 0.08 }, true)),
            ("Tri-Delta TPR (Full)",  make_full(TPR_DEFAULT, false)),
            ("Tri-Delta TPR (Hyb50)", make_hyb50(TPR_DEFAULT, false)),
            ("WS-DPS (Full, D=32)",   make_full(LayerKind::WsDps, false)),
            ("WS-DPS (Hyb-50%)",      make_hyb50(LayerKind::WsDps, false)),
        ]
    };

    if let Some(st) = fixed_steps {
        println!("\n==========================================================================================================");
        println!("  PART 2B: ISO-PARAM EQUAL-STEP NATURAL LANGUAGE BPB ({} steps/model, d={}, H={}, L={}, T={}, B={})",
            st, dim, n_heads, n_layers, seq_len, batch);
        println!("==========================================================================================================");
    } else {
        println!("\n==========================================================================================================");
        println!("  PART 2: ISO-PARAM EQUAL WALL-CLOCK NATURAL LANGUAGE BPB ARENA ({:.0}s/model, d={}, H={}, L={}, T={}, B={})",
            seconds, dim, n_heads, n_layers, seq_len, batch);
        println!("==========================================================================================================");
    }
    println!("{:<24} | {:>6} | {:>7} | {:>9} | {:>8} | {:>8} | {:>8}",
        "Architecture", "Params", "Steps", "Bytes/s", "Val BPB", "Delta", "Note");
    println!("{}", "-".repeat(106));

    let mut base_bpb = 0.0f32;

    let eval_val = |model: &mut ArenaLM| -> f32 {
        let mut val_loss = 0.0f32;
        for (in_t, tg_t) in &val_batches {
            let (logits, _) = model.forward_logits_eval(in_t, batch, seq_len);
            let (l, _) = backend::cross_entropy(&logits, tg_t, batch * seq_len, 256);
            val_loss += l;
        }
        (val_loss / val_batches.len() as f32) / std::f32::consts::LN_2
    };

    for (idx, (label, layer_cfg)) in configs.iter().enumerate() {
        let mut model = ArenaLM::new(256, 256, dim, n_heads, layer_cfg, seed);
        let n_params = model.param_count();
        let mut trng = Rng::new(12345);

        let mut train_secs = 0.0f64;
        let mut next_curve = curve_every;
        let mut step = 0usize;
        let mut depth_acc = 0.0f32;
        let mut depth_cnt = 0usize;

        while if let Some(max_st) = fixed_steps { step < max_st } else { train_secs < seconds } {
            let st_t0 = Instant::now();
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

            model.zero_grad();
            let (logits, x_pre, x_f, tapes, avg_d) = model.forward_logits(&in_t, batch, seq_len);
            depth_acc += avg_d;
            depth_cnt += 1;
            let (_loss, dlogits) = backend::cross_entropy(&logits, &tg_t, batch * seq_len, 256);
            model.backward(&in_t, batch, seq_len, &dlogits, &x_pre, &x_f, &tapes);
            model.step(lr, 0.01, step);
            backend::sync();
            train_secs += st_t0.elapsed().as_secs_f64();

            if curve_every > 0.0 && train_secs >= next_curve && train_secs < seconds {
                let vb = eval_val(&mut model);
                println!("CURVE | {:<24} | t={:6.2} | step={:5} | bpb={:.4}", label, train_secs, step, vb);
                while next_curve <= train_secs { next_curve += curve_every; }
            }
        }
        let elapsed = train_secs.max(1e-6);
        let bps = (step * batch * seq_len) as f64 / elapsed;
        let val_bpb = eval_val(&mut model);
        if curve_every > 0.0 {
            println!("CURVE | {:<24} | t={:6.2} | step={:5} | bpb={:.4}", label, elapsed, step, val_bpb);
        }
        if idx == 0 { base_bpb = val_bpb; }
        let delta = val_bpb - base_bpb;
        let note = if label.contains("ASQE") {
            format!("avgK={:.2}", depth_acc / depth_cnt.max(1) as f32)
        } else {
            String::new()
        };
        println!("{:<24} | {:>5.2}M | {:>7} | {:>9.0} | {:>8.4} | {:>+8.4} | {}",
            label, n_params as f64 / 1e6, step, bps, val_bpb, delta, note);
        model.print_learned_taus(label);
        if let Some((ref in_t, _)) = val_batches.first() {
            model.print_dyn_qaks_stats(in_t, batch, seq_len);
        }

        if !eval_lens.is_empty() {
            let mut parts = Vec::with_capacity(eval_lens.len());
            for &elen in eval_lens {
                let n_win = ((val_shard.num_tokens as usize).saturating_sub(1) / elen).clamp(1, 4);
                let mut erng = Rng::new(88888 ^ (elen as u64));
                let mut sum = 0.0f32;
                for _ in 0..n_win {
                    let max_off = val_shard.num_tokens - (elen as u64 + 1);
                    let off = erng.next_u64() % max_off;
                    let (seq, tgt) = val_shard.read_window(off, elen).unwrap();
                    let (logits, _) = model.forward_logits_eval(&seq, 1, elen);
                    let (loss, _) = backend::cross_entropy(&logits, &tgt, elen, 256);
                    sum += loss / std::f32::consts::LN_2;
                }
                backend::sync();
                parts.push(format!("L={}: {:.4}", elen, sum / n_win as f32));
                backend::clear_pool();
            }
            println!("EXTRAP | {:<24} | {}", label, parts.join(" | "));
        }
        drop(model);
        backend::clear_pool();
    }
}

fn run_paper_profile(dim: usize, n_heads: usize, n_layers: usize, lens: &[usize], iters: usize) {
    let swa256   = LayerKind::Swa { window: 256 };
    let dtpr_st  = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 32 | 8 | 2,  merge_tau: -20.0 };
    let dtpr_dyn = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
    let ds_gdn   = LayerKind::DeltaStream { qaks_mode: 0, full_gdn: true };
    let fd_b     = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
    let fd_swa   = iso_ffn_d(swa256, dim, n_heads, 4);
    let fd_st    = iso_ffn_d(dtpr_st, dim, n_heads, 4);
    let fd_dyn   = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);
    let fd_ds    = iso_ffn_d(ds_gdn, dim, n_heads, 4);
    let mk_51 = |k: LayerKind, fd_k: usize| -> Vec<(LayerKind, bool, usize)> {
        (0..n_layers).map(|l| if l % 6 == 2 { (k, false, fd_k) } else { (swa256, true, fd_swa) }).collect()
    };
    let configs: Vec<(&str, Vec<(LayerKind, bool, usize)>)> = vec![
        ("Baseline (RoPE + FA2)",    (0..n_layers).map(|_| (LayerKind::Baseline, true, fd_b)).collect()),
        ("SWA256 Only (Control)",    (0..n_layers).map(|_| (swa256, true, fd_swa)).collect()),
        ("SWA256 + DTPR-H (Static)", mk_51(dtpr_st, fd_st)),
        ("SWA256 + DTPR-H (Dyn)",    mk_51(dtpr_dyn, fd_dyn)),
        ("SWA256 + DS-GDN (5:1)",    mk_51(ds_gdn, fd_ds)),
    ];
    println!("==========================================================================================================");
    println!("  EXP 5: NO-GRAD PREFILL LATENCY & THROUGHPUT PROFILE (d={}, H={}, L={}, B=1, iters={})", dim, n_heads, n_layers, iters);
    println!("==========================================================================================================");
    for (label, cfg) in &configs {
        let model = ArenaLM::new(256, 256, dim, n_heads, cfg, 42);
        let n_params = model.param_count();
        let mut parts = Vec::new();
        for &tlen in lens {
            let toks: Vec<usize> = (0..tlen).map(|i| i % 256).collect();
            // warmup
            let _ = model.forward_logits_eval(&toks, 1, tlen);
            backend::sync();
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = model.forward_logits_eval(&toks, 1, tlen);
            }
            backend::sync();
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let tps = (tlen as f64) / (ms / 1000.0);
            parts.push(format!("T={}: {:7.1}ms ({:7.0} tok/s)", tlen, ms, tps));
            backend::clear_pool();
        }
        println!("  {:<24} ({:>6.2}M) | {}", label, n_params as f64 / 1e6, parts.join(" | "));
        drop(model);
        backend::clear_pool();
    }
}

fn run_speed_bench(dim: usize, n_heads: usize, n_layers: usize, seq_len: usize, batch: usize, iters: usize, mla_focus: bool) {
    let make_full = |k: LayerKind, rope: bool| -> Vec<(LayerKind, bool, usize)> {
        let fd = iso_ffn_d(k, dim, n_heads, 4);
        (0..n_layers).map(|_| (k, rope, fd)).collect()
    };
    let make_hyb50 = |k: LayerKind, rope_k: bool| -> Vec<(LayerKind, bool, usize)> {
        let fd_b = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
        let fd_k = iso_ffn_d(k, dim, n_heads, 4);
        (0..n_layers).map(|l| if l % 2 == 1 { (k, rope_k, fd_k) } else { (LayerKind::Baseline, true, fd_b) }).collect()
    };
    let mes = LayerKind::MesKv { chunk: 64, cap: 128, tau: 0.85 };
    let mla64 = LayerKind::Mla { kv_rank: 64 };
    let mla128 = LayerKind::Mla { kv_rank: 128 };
    let fd_tpr = iso_ffn_d(TPR_DEFAULT, dim, n_heads, 4);
    let fd_mes = iso_ffn_d(mes, dim, n_heads, 4);
    let fd_gga = iso_ffn_d(LayerKind::Gga, dim, n_heads, 4);
    let fd_mla64 = iso_ffn_d(mla64, dim, n_heads, 4);
    let make_tpr_mes_42: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if l == 2 || l == 5 { (mes, true, fd_mes) } else { (TPR_DEFAULT, false, fd_tpr) })
        .collect();
    let make_tpr_mes_33: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if l % 2 == 1 { (mes, true, fd_mes) } else { (TPR_DEFAULT, false, fd_tpr) })
        .collect();
    let make_tpr_gga_33: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if l % 2 == 1 { (LayerKind::Gga, false, fd_gga) } else { (TPR_DEFAULT, false, fd_tpr) })
        .collect();
    let make_galois_321: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| match l {
            2 | 4 => (mes, true, fd_mes),
            5 => (mla64, true, fd_mla64),
            _ => (TPR_DEFAULT, false, fd_tpr),
        })
        .collect();
    let make_galois_411: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| match l {
            2 => (mes, true, fd_mes),
            5 => (mla64, true, fd_mla64),
            _ => (TPR_DEFAULT, false, fd_tpr),
        })
        .collect();

    let configs: Vec<(&str, Vec<(LayerKind, bool, usize)>)> = if mla_focus {
        vec![
            ("Baseline (RoPE + FA2)",    make_full(LayerKind::Baseline, true)),
            ("MLA Full (r=64, 8x KV)",   make_full(mla64, true)),
            ("MLA Full (r=128, 4x KV)",  make_full(mla128, true)),
            ("Tri-Delta TPR (Sig r2)",   make_full(TPR_DEFAULT, false)),
            ("TPR + MES-KV (4:2, O1)",   make_tpr_mes_42),
            ("Galois (3:2:1, r64)",      make_galois_321),
            ("Galois (4:1:1, r64)",      make_galois_411),
        ]
    } else {
        vec![
            ("Baseline (RoPE + FA2)",   make_full(LayerKind::Baseline, true)),
            ("Hybrid GGA-50% (SO8)",    make_hyb50(LayerKind::Gga, false)),
            ("MES-KV (Full, O1)",       make_full(mes, true)),
            ("Tri-Delta TPR (Sig r2)",  make_full(TPR_DEFAULT, false)),
            ("TPR + MES-KV (4:2, O1)",  make_tpr_mes_42),
            ("TPR + MES-KV (3:3, O1)",  make_tpr_mes_33),
            ("TPR + GGA (3:3)",         make_tpr_gga_33),
        ]
    };

    let rows = batch * seq_len;
    let mut rng = Rng::new(2048);
    let in_t: Vec<usize> = (0..rows).map(|_| (rng.next_u64() % 256) as usize).collect();
    let tg_t: Vec<usize> = (0..rows).map(|_| (rng.next_u64() % 256) as usize).collect();

    println!("\n==========================================================================================================");
    println!("  SPEED BENCHMARK (no training, d={}, H={}, L={}, T={}, B={}, {} tok/step, {} iters)",
        dim, n_heads, n_layers, seq_len, batch, rows, iters);
    println!("==========================================================================================================");
    println!("{:<24} | {:>10} | {:>8} | {:>10} | {:>8} | {:>7}",
        "Architecture", "Fwd B/s", "Fwd ms", "F+B B/s", "F+B ms", "vs FA2");
    println!("{}", "-".repeat(82));

    let mut base_fb_bps = 0.0f64;
    for (idx, (label, layer_cfg)) in configs.iter().enumerate() {
        let mut model = ArenaLM::new(256, 256, dim, n_heads, layer_cfg, 42);
        // Warmup
        for _ in 0..3 {
            let (logits, x_pre, x_f, tapes, _) = model.forward_logits(&in_t, batch, seq_len);
            let (_, dlogits) = backend::cross_entropy(&logits, &tg_t, rows, 256);
            model.backward(&in_t, batch, seq_len, &dlogits, &x_pre, &x_f, &tapes);
            model.zero_grad();
        }
        backend::sync();

        // Forward-only timing
        let t_f0 = Instant::now();
        for _ in 0..iters {
            let _ = model.forward_logits(&in_t, batch, seq_len);
        }
        backend::sync();
        let f_el = t_f0.elapsed().as_secs_f64();
        let fwd_bps = (iters * rows) as f64 / f_el;
        let fwd_ms = f_el * 1000.0 / iters as f64;

        // Forward + Backward timing
        let t_fb0 = Instant::now();
        for _ in 0..iters {
            model.zero_grad();
            let (logits, x_pre, x_f, tapes, _) = model.forward_logits(&in_t, batch, seq_len);
            let (_, dlogits) = backend::cross_entropy(&logits, &tg_t, rows, 256);
            model.backward(&in_t, batch, seq_len, &dlogits, &x_pre, &x_f, &tapes);
        }
        backend::sync();
        let fb_el = t_fb0.elapsed().as_secs_f64();
        let fb_bps = (iters * rows) as f64 / fb_el;
        let fb_ms = fb_el * 1000.0 / iters as f64;

        if idx == 0 { base_fb_bps = fb_bps; }
        println!("{:<24} | {:>10.0} | {:>7.2}ms | {:>10.0} | {:>7.2}ms | {:>6.2}x",
            label, fwd_bps, fwd_ms, fb_bps, fb_ms, fb_bps / base_fb_bps);
        drop(model);
        backend::clear_pool();
    }
}

/// Long-Range Multi-Query Associative Recall / Needle-in-a-Haystack (MQAR / NIAH)
/// Single-token atomic KV binding isolates pure long-range memory & state capacity from 2-token shift-head grokking.
/// Vocab (448):
///   0..384   = atomic (k, v) write token (k * 8 + v, 48 keys x 8 values; out_vocab = 8, random = 12.5%)
///   384..400 = 16 haystack distractor tokens
///   400..448 = query token (400 + k), target = Some(v)
/// - `scatter_queries = true` (ID train/eval): KV writes at prefix, queries scattered in haystack.
/// - `scatter_queries = false` (Strict NIAH OOD): KV writes at prefix (0..n_kv), pure distractors,
///   all queries at the very end (seq_len - n_q .. seq_len) for maximum write-to-read distance ~L.
fn gen_mqar_batch(
    rng: &mut Rng,
    batch: usize,
    seq_len: usize,
    n_kv: usize,
    n_q: usize,
    scatter_queries: bool,
) -> (Vec<usize>, Vec<Option<usize>>) {
    assert!(seq_len >= n_kv + n_q, "seq_len too small for n_kv and n_q");
    assert!(n_kv <= 48 && n_q <= n_kv);
    let mut toks = vec![0usize; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let base = b * seq_len;

        // Random permutation of 48 keys (all 48 keys trained uniformly even when n_kv=16)
        let mut keys: Vec<usize> = (0..48).collect();
        for i in 0..n_kv {
            let j = i + (rng.next_u64() as usize % (48 - i));
            keys.swap(i, j);
        }
        let mut vals = Vec::with_capacity(n_kv);
        for _ in 0..n_kv {
            vals.push((rng.next_u64() as usize) % 8);
        }

        // Fill entire sequence with random haystack distractors first (384..400)
        for t in 0..seq_len {
            toks[base + t] = 384 + ((rng.next_u64() as usize) % 16);
        }
        // Write atomic (k, v) tokens at prefix 0..n_kv
        for i in 0..n_kv {
            toks[base + i] = keys[i] * 8 + vals[i];
        }

        // Pick n_q distinct queried KV indices
        let mut q_idx: Vec<usize> = (0..n_kv).collect();
        for i in 0..n_q {
            let j = i + (rng.next_u64() as usize % (n_kv - i));
            q_idx.swap(i, j);
        }

        if scatter_queries {
            let n_slots = seq_len - n_kv;
            let mut slot_ids: Vec<usize> = (0..n_slots).collect();
            for j in 0..n_q {
                let r = j + (rng.next_u64() as usize % (n_slots - j));
                slot_ids.swap(j, r);
            }
            for j in 0..n_q {
                let pos = n_kv + slot_ids[j];
                let idx = q_idx[j];
                toks[base + pos] = 400 + keys[idx];
                tgts[base + pos] = Some(vals[idx]);
            }
        } else {
            // Strict NIAH: all queries at the very end of the sequence
            let q_start = seq_len - n_q;
            for j in 0..n_q {
                let idx = q_idx[j];
                toks[base + q_start + j] = 400 + keys[idx];
                tgts[base + q_start + j] = Some(vals[idx]);
            }
        }
    }
    (toks, tgts)
}

fn run_mqar_suite(steps: usize, dim: usize, n_heads: usize, n_layers: usize, train_len: usize, batch: usize, sparse_only: bool) {
    let n_kv_train = 16usize;
    let n_q_train = 16usize;
    let head_dim = dim / n_heads;
    let mla_rank = (dim / 4).max(32);
    let make_full = |k: LayerKind, rope: bool| -> Vec<(LayerKind, bool, usize)> {
        let fd = iso_ffn_d(k, dim, n_heads, 4);
        (0..n_layers).map(|_| (k, rope, fd)).collect()
    };
    let mes = LayerKind::MesKv { chunk: 64, cap: 128, tau: 0.85 };
    let mla = LayerKind::Mla { kv_rank: mla_rank };
    let fd_tpr = iso_ffn_d(TPR_DEFAULT, dim, n_heads, 4);
    let fd_mes = iso_ffn_d(mes, dim, n_heads, 4);
    let fd_mla = iso_ffn_d(mla, dim, n_heads, 4);
    let make_tpr_mes_42: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if l == 2 || l == 5 { (mes, true, fd_mes) } else { (TPR_DEFAULT, false, fd_tpr) })
        .collect();
    let make_tpr_mla_51_nope: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| if l == 5 { (mla, false, fd_mla) } else { (TPR_DEFAULT, false, fd_tpr) })
        .collect();
    let make_galois_321_nope: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| match l {
            2 | 4 => (mes, true, fd_mes),
            5 => (mla, false, fd_mla),
            _ => (TPR_DEFAULT, false, fd_tpr),
        })
        .collect();

    let configs: Vec<(&str, Vec<(LayerKind, bool, usize)>)> = if sparse_only {
        let bs_k8 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 8, freeze: false };
        let bs_k4 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
        let bs_f4 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: true };
        let bs_f2 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 2, freeze: true };
        vec![
            ("TD-TPR Dense (100%)",      make_full(TPR_DEFAULT, false)),
            ("BiSparse WY (k=8, 25%)",   make_full(bs_k8, false)),
            ("BiSparse WY (k=4, 6.25%)", make_full(bs_k4, false)),
            ("BiSparse-Freeze (k=4)",    make_full(bs_f4, false)),
            ("BiSparse-Freeze (k=2)",    make_full(bs_f2, false)),
        ]
    } else {
        vec![
            ("Baseline (RoPE + FA2)",    make_full(LayerKind::Baseline, true)),
            ("NoPE MLA (Full, r=32)",    make_full(mla, false)),
            ("MES-KV (Full, O1)",        make_full(mes, true)),
            ("Tri-Delta TPR (Sig r2)",   make_full(TPR_DEFAULT, false)),
            ("TPR + MES-KV (4:2, O1)",   make_tpr_mes_42),
            ("TPR + NoPE MLA (5:1)",     make_tpr_mla_51_nope),
            ("Galois (3:2:1 NoPE MLA)",  make_galois_321_nope),
        ]
    };

    // Eval scenarios: (label, seq_len, n_kv, n_q, eval_batch, n_batches, scatter)
    let eval_cases: Vec<(&str, usize, usize, usize, usize, usize, bool)> = vec![
        ("ID 256/16",   train_len, 16, 16, 16, 2, true),
        ("OOD 1K/16",   1024,      16, 16,  8, 2, false),
        ("OOD 4K/16",   4096,      16, 16,  2, 8, false),
        ("OOD 1K/48*",  1024,      48, 32,  4, 4, false),
    ];

    println!("\n==========================================================================================================");
    println!("  LONG-RANGE MQAR / NIAH BENCHMARK (d={}, H={}, hd={}, L={}, train L={}, KV={}, Q={}, B={}, {} steps)",
        dim, n_heads, head_dim, n_layers, train_len, n_kv_train, n_q_train, batch, steps);
    println!("  Vocab=448 (48x8 atomic KV writes, 16 distractors, 48 queries), Random Chance = 12.50%");
    println!("  Train/ID: Scattered queries | OOD: Strict end-of-sequence NIAH (max distance ~L)");
    println!("  *OOD 1K/48 tests 3x KV capacity (48 KV pairs > head_dim={} linear state rank)", head_dim);
    println!("==========================================================================================================");

    let mut summary: Vec<(String, f64, f64, Vec<f32>)> = Vec::new();
    for (label, layer_cfg) in &configs {
        let mut model = ArenaLM::new(448, 8, dim, n_heads, layer_cfg, 42);
        let params_m = model.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20261211);
        let t0 = Instant::now();
        let warmup = (steps / 20).clamp(15, 50);
        for step in 1..=steps {
            let (toks, tgts) = gen_mqar_batch(&mut rng, batch, train_len, n_kv_train, n_q_train, true);
            let lr = if step <= warmup {
                1.5e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
                1.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (loss, acc, _) = model.train_step_masked(&toks, &tgts, batch, train_len, lr, step);
            if step % (steps / 4).max(1) == 0 || step == steps {
                println!("  [{:<24}] step {:>4}/{} | loss={:.4} | train_acc={:6.2}% | {:.1}s",
                    label, step, steps, loss, acc * 100.0, t0.elapsed().as_secs_f64());
            }
        }
        backend::sync();
        let train_secs = t0.elapsed().as_secs_f64();

        let mut accs = Vec::with_capacity(eval_cases.len());
        for &(_cname, elen, nkv, nq, eb, nb, scatter) in &eval_cases {
            backend::clear_pool();
            let mut erng = Rng::new(99900 + elen as u64 + nkv as u64);
            let mut acc_sum = 0.0f32;
            for _ in 0..nb {
                let (et, eg) = gen_mqar_batch(&mut erng, eb, elen, nkv, nq, scatter);
                let (acc, _) = model.eval_masked(&et, &eg, eb, elen);
                acc_sum += acc;
            }
            accs.push(acc_sum / nb as f32 * 100.0);
        }
        println!("  => {:<24} | {:.2}M | {:5.1}s | ID 256/16: {:6.2}% | 1K/16: {:6.2}% | 4K/16: {:6.2}% | 1K/48*: {:6.2}%\n",
            label, params_m, train_secs, accs[0], accs[1], accs[2], accs[3]);
        summary.push((label.to_string(), params_m, train_secs, accs));
        drop(model);
        backend::clear_pool();
    }

    println!("==========================================================================================================");
    println!("  MQAR / NIAH SUMMARY (Exact Accuracy %, higher is better, random = 12.50%)");
    println!("==========================================================================================================");
    println!("{:<26} | {:>6} | {:>6} | {:>10} | {:>10} | {:>10} | {:>10}",
        "Architecture", "Params", "Time", "ID 256/16", "OOD 1K/16", "OOD 4K/16", "OOD 1K/48*");
    println!("{}", "-".repeat(94));
    for (label, pm, secs, accs) in &summary {
        println!("{:<26} | {:>5.2}M | {:>5.1}s | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>9.2}%",
            label, pm, secs, accs[0], accs[1], accs[2], accs[3]);
    }
}

/// Hard-MQAR (Extreme Capacity & 16x Length Extrapolation NIAH):
/// 256 distinct keys x 8 distinct values = 2048 atomic KV tokens (0..2048)
/// + 16 haystack distractors (2048..2064) + 256 queries (2064..2320) = 2320 vocab.
/// Output head = 8 classes (random chance = 12.50%).
pub(crate) fn gen_hard_mqar_batch(
    rng: &mut Rng,
    batch: usize,
    seq_len: usize,
    n_kv: usize,
    n_q: usize,
    scatter_queries: bool,
) -> (Vec<usize>, Vec<Option<usize>>) {
    const N_KEYS: usize = 256;
    const N_VALS: usize = 8;
    const DIST_BASE: usize = N_KEYS * N_VALS; // 2048
    const Q_BASE: usize = DIST_BASE + 16;     // 2064
    assert!(seq_len >= n_kv + n_q, "seq_len too small for n_kv + n_q");
    assert!(n_kv <= N_KEYS && n_q <= n_kv);
    let mut toks = vec![0usize; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let base = b * seq_len;
        let mut keys: Vec<usize> = (0..N_KEYS).collect();
        for i in 0..n_kv {
            let j = i + (rng.next_u64() as usize % (N_KEYS - i));
            keys.swap(i, j);
        }
        let mut vals = Vec::with_capacity(n_kv);
        for _ in 0..n_kv {
            vals.push((rng.next_u64() as usize) % N_VALS);
        }
        for t in 0..seq_len {
            toks[base + t] = DIST_BASE + ((rng.next_u64() as usize) % 16);
        }
        for i in 0..n_kv {
            toks[base + i] = keys[i] * N_VALS + vals[i];
        }
        let mut q_idx: Vec<usize> = (0..n_kv).collect();
        for i in 0..n_q {
            let j = i + (rng.next_u64() as usize % (n_kv - i));
            q_idx.swap(i, j);
        }
        if scatter_queries {
            let n_slots = seq_len - n_kv;
            let mut slot_ids: Vec<usize> = (0..n_slots).collect();
            for j in 0..n_q {
                let r = j + (rng.next_u64() as usize % (n_slots - j));
                slot_ids.swap(j, r);
            }
            for j in 0..n_q {
                let pos = n_kv + slot_ids[j];
                let idx = q_idx[j];
                toks[base + pos] = Q_BASE + keys[idx];
                tgts[base + pos] = Some(vals[idx]);
            }
        } else {
            let q_start = seq_len - n_q;
            for j in 0..n_q {
                let idx = q_idx[j];
                toks[base + q_start + j] = Q_BASE + keys[idx];
                tgts[base + q_start + j] = Some(vals[idx]);
            }
        }
    }
    (toks, tgts)
}

fn run_hard_mqar_suite(steps: usize, dim: usize, n_heads: usize, n_layers: usize, train_len: usize, batch: usize) {
    let n_kv_train = 64usize;
    let n_q_train = 32usize;
    let head_dim = dim / n_heads;
    let mla_rank = (dim / 4).max(32);
    let make_full = |k: LayerKind, rope: bool| -> Vec<(LayerKind, bool, usize)> {
        let fd = iso_ffn_d(k, dim, n_heads, 4);
        (0..n_layers).map(|_| (k, rope, fd)).collect()
    };
    let mes = LayerKind::MesKv { chunk: 64, cap: 128, tau: 0.85 };
    let mla = LayerKind::Mla { kv_rank: mla_rank };
    let bs_k4 = LayerKind::TriDeltaTpr { r2_act: 1, out_gate: false, use_conv: false, topk: 4, freeze: false };
    let mes_tpr_dense = LayerKind::MesTpr { topk: 0, tau: 0.5, cap: 64, attn_mode: 0, merge_tau: 2.0 };
    let mes_tpr_k4 = LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 0, merge_tau: 2.0 };

    let configs: Vec<(&str, Vec<(LayerKind, bool, usize)>, bool)> = vec![
        ("Baseline (RoPE + FA2)",    make_full(LayerKind::Baseline, true), false),
        ("NoPE MLA (Full, r=32)",    make_full(mla, false),                false),
        ("MES-KV (Full, O1 c=128)",  make_full(mes, true),                 false),
        ("TD-TPR Dense (O1)",        make_full(TPR_DEFAULT, false),        false),
        ("BiSparse WY (k=4, O1)",    make_full(bs_k4, false),              false),
        ("MES-TPR Dense (c=64)",     make_full(mes_tpr_dense, false),      true),
        ("MES-TPR BiSparse (k=4)",   make_full(mes_tpr_k4, false),         true),
    ];

    // Eval scenarios: (label, seq_len, n_kv, n_q, eval_batch, n_batches, scatter)
    let eval_cases: Vec<(&str, usize, usize, usize, usize, usize, bool)> = vec![
        ("ID 512/64",   train_len, 64,  32, 16, 2, true),
        ("OOD 2K/128",  2048,      128, 32,  4, 4, false),
        ("OOD 4K/192",  4096,      192, 32,  2, 4, false),
        ("OOD 8K/256*", 8192,      256, 32,  1, 8, false),
    ];

    println!("\n================================================================================================================");
    println!("  HARD-MQAR / EXTREME NIAH BENCHMARK (d={}, H={}, hd={}, L={}, train L={}, KV={}, Q={}, B={}, {} steps)",
        dim, n_heads, head_dim, n_layers, train_len, n_kv_train, n_q_train, batch, steps);
    println!("  Vocab=2320 (256 keys x 8 values atomic KV, 16 distractors, 256 queries), Random = 12.50%");
    println!("  OOD 8K/256* saturates 100% of 16x16=256 TPR state slots (8x hd={} rank, 16x train length!)", head_dim);
    println!("================================================================================================================");

    let mut summary: Vec<(String, f64, f64, Vec<f32>)> = Vec::new();
    let mut sweep_rows: Vec<(String, Vec<(f32, f32)>)> = Vec::new();

    for (label, layer_cfg, do_sweep) in &configs {
        let mut model = ArenaLM::new(2320, 8, dim, n_heads, layer_cfg, 42);
        let params_m = model.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20261211);
        let t0 = Instant::now();
        let warmup = (steps / 20).clamp(20, 60);
        for step in 1..=steps {
            let (toks, tgts) = gen_hard_mqar_batch(&mut rng, batch, train_len, n_kv_train, n_q_train, true);
            let lr = if step <= warmup {
                2.0e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (loss, acc, _) = model.train_step_masked(&toks, &tgts, batch, train_len, lr, step);
            if step % (steps / 4).max(1) == 0 || step == steps {
                println!("  [{:<24}] step {:>4}/{} | loss={:.4} | train_acc={:6.2}% | {:.1}s",
                    label, step, steps, loss, acc * 100.0, t0.elapsed().as_secs_f64());
            }
        }
        backend::sync();
        let train_secs = t0.elapsed().as_secs_f64();

        let eval_all = |m: &ArenaLM| -> Vec<(f32, f32)> {
            let mut out = Vec::with_capacity(eval_cases.len());
            for &(_cname, elen, nkv, nq, eb, nb, scatter) in &eval_cases {
                backend::clear_pool();
                let mut erng = Rng::new(77700 + elen as u64 + nkv as u64);
                let mut acc_sum = 0.0f32;
                let mut bf_sum = 0.0f32;
                for _ in 0..nb {
                    let (et, eg) = gen_hard_mqar_batch(&mut erng, eb, elen, nkv, nq, scatter);
                    let (acc, _, bf) = m.eval_masked_with_bank(&et, &eg, eb, elen);
                    acc_sum += acc;
                    bf_sum += bf;
                }
                out.push((acc_sum / nb as f32 * 100.0, bf_sum / nb as f32 * 100.0));
            }
            out
        };

        let res = eval_all(&model);
        let accs: Vec<f32> = res.iter().map(|x| x.0).collect();
        println!("  => {:<24} | {:.2}M | {:5.1}s | ID 512/64: {:6.2}% | 2K/128: {:6.2}% | 4K/192: {:6.2}% | 8K/256*: {:6.2}%",
            label, params_m, train_secs, accs[0], accs[1], accs[2], accs[3]);
        summary.push((label.to_string(), params_m, train_secs, accs));

        if *do_sweep {
            let knobs: Vec<(&str, f32, usize)> = vec![
                ("O(1) Pure TPR (tau=1e9)",       1e9, 0),
                ("O(1) Bounded (tau=0.5, c=64)",  0.5, 64),
                ("O(1) Expanded (tau=0.5, c=256)",0.5, 256),
                ("O(L) Adaptive (tau=0.5, c=0)",  0.5, 0),
                ("O(L) Full Exact (tau=0.0, c=0)",0.0, 0),
            ];
            println!("  --- Inference-Time O(1) ~ O(L) Elastic Sweep (SAME trained {} weights) ---", label);
            for (klabel, tau, cap) in knobs {
                model.set_mes_tpr_knobs(tau, cap);
                let k_res = eval_all(&model);
                println!("     {:<32} | 512/64: {:6.2}% ({:4.1}%L) | 2K/128: {:6.2}% ({:4.1}%L) | 4K/192: {:6.2}% ({:4.1}%L) | 8K/256*: {:6.2}% ({:4.1}%L)",
                    klabel,
                    k_res[0].0, k_res[0].1,
                    k_res[1].0, k_res[1].1,
                    k_res[2].0, k_res[2].1,
                    k_res[3].0, k_res[3].1,
                );
                sweep_rows.push((format!("{} | {}", label, klabel), k_res));
            }
        }
        println!();
        drop(model);
        backend::clear_pool();
    }

    println!("================================================================================================================");
    println!("  HARD-MQAR / EXTREME NIAH SUMMARY (Exact Accuracy %, higher is better, random = 12.50%)");
    println!("================================================================================================================");
    println!("{:<26} | {:>6} | {:>6} | {:>10} | {:>10} | {:>10} | {:>10}",
        "Architecture", "Params", "Time", "ID 512/64", "OOD 2K/128", "OOD 4K/192", "OOD 8K/256*");
    println!("{}", "-".repeat(94));
    for (label, pm, secs, accs) in &summary {
        println!("{:<26} | {:>5.2}M | {:>5.1}s | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>9.2}%",
            label, pm, secs, accs[0], accs[1], accs[2], accs[3]);
    }
    if !sweep_rows.is_empty() {
        println!("\n================================================================================================================");
        println!("  MES-TPR INFERENCE-TIME ELASTICITY SWEEP (Acc% / Effective Bank % of L, Zero Retraining)");
        println!("================================================================================================================");
        for (name, r) in &sweep_rows {
            println!("  {:<58} | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%)",
                name, r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1, r[3].0, r[3].1);
        }
    }
}

fn run_mes_v2_mqar_suite(steps: usize, dim: usize, n_heads: usize, n_layers: usize, train_len: usize, batch: usize) {
    let n_kv_train = 64usize;
    let n_q_train = 32usize;
    let head_dim = dim / n_heads;
    let make_full = |k: LayerKind| -> Vec<(LayerKind, bool, usize)> {
        let fd = iso_ffn_d(k, dim, n_heads, 4);
        (0..n_layers).map(|_| (k, false, fd)).collect()
    };

    let configs: Vec<(&str, LayerKind)> = vec![
        ("Softmax-1 | NoMerge",   LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 0, merge_tau: 2.0 }),
        ("ReLU^2    | NoMerge",   LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 1, merge_tau: 2.0 }),
        ("ReLU^3    | NoMerge",   LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 2, merge_tau: 2.0 }),
        ("Softmax-1 | 3D-Merge",  LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 0, merge_tau: 0.70 }),
        ("ReLU^2    | 3D-Merge",  LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 1, merge_tau: 0.70 }),
        ("ReLU^3    | 3D-Merge",  LayerKind::MesTpr { topk: 4, tau: 0.5, cap: 64, attn_mode: 2, merge_tau: 0.70 }),
    ];

    let eval_cases: Vec<(&str, usize, usize, usize, usize, usize, bool)> = vec![
        ("ID 512/64",   train_len, 64,  32, 16, 2, true),
        ("OOD 2K/128",  2048,      128, 32,  4, 4, false),
        ("OOD 4K/192",  4096,      192, 32,  2, 4, false),
        ("OOD 8K/256*", 8192,      256, 32,  1, 8, false),
    ];

    println!("\n========================================================================================================================");
    println!("  MES-TPR v2 2x3 FACTORIAL HARD-MQAR (Zero-Softmax x 3D Kronecker Merge, BiSparse k=4)");
    println!("  d={}, H={}, hd={}, L={}, train L={}, KV={}, Q={}, B={}, {} steps | merge_tau=0.70 | Random = 12.50%",
        dim, n_heads, head_dim, n_layers, train_len, n_kv_train, n_q_train, batch, steps);
    println!("========================================================================================================================");

    let mut summary: Vec<(String, f64, Vec<(f32, f32)>)> = Vec::new();
    let mut sweep_rows: Vec<(String, Vec<(f32, f32)>)> = Vec::new();

    for (label, kind) in &configs {
        let layer_cfg = make_full(*kind);
        let mut model = ArenaLM::new(2320, 8, dim, n_heads, &layer_cfg, 42);
        let mut rng = Rng::new(20261211);
        let t0 = Instant::now();
        let warmup = (steps / 20).clamp(20, 60);
        for step in 1..=steps {
            let (toks, tgts) = gen_hard_mqar_batch(&mut rng, batch, train_len, n_kv_train, n_q_train, true);
            let lr = if step <= warmup {
                2.0e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (loss, acc, _) = model.train_step_masked(&toks, &tgts, batch, train_len, lr, step);
            if step % (steps / 4).max(1) == 0 || step == steps {
                println!("  [{:<22}] step {:>4}/{} | loss={:.4} | train_acc={:6.2}% | {:.1}s",
                    label, step, steps, loss, acc * 100.0, t0.elapsed().as_secs_f64());
            }
        }
        backend::sync();
        let train_secs = t0.elapsed().as_secs_f64();

        let eval_all = |m: &ArenaLM| -> Vec<(f32, f32)> {
            let mut out = Vec::with_capacity(eval_cases.len());
            for &(_cname, elen, nkv, nq, eb, nb, scatter) in &eval_cases {
                backend::clear_pool();
                let mut erng = Rng::new(77700 + elen as u64 + nkv as u64);
                let mut acc_sum = 0.0f32;
                let mut bf_sum = 0.0f32;
                for _ in 0..nb {
                    let (et, eg) = gen_hard_mqar_batch(&mut erng, eb, elen, nkv, nq, scatter);
                    let (acc, _, bf) = m.eval_masked_with_bank(&et, &eg, eb, elen);
                    acc_sum += acc;
                    bf_sum += bf;
                }
                out.push((acc_sum / nb as f32 * 100.0, bf_sum / nb as f32 * 100.0));
            }
            out
        };

        let res = eval_all(&model);
        println!("  => {:<22} | {:5.1}s | 512: {:6.2}% ({:4.1}%) | 2K: {:6.2}% ({:4.1}%) | 4K: {:6.2}% ({:4.1}%) | 8K*: {:6.2}% ({:4.1}%)",
            label, train_secs, res[0].0, res[0].1, res[1].0, res[1].1, res[2].0, res[2].1, res[3].0, res[3].1);
        summary.push((label.to_string(), train_secs, res));

        let knobs: Vec<(&str, f32, usize)> = vec![
            ("O(1) Pure TPR (tau=1e9)",       1e9, 0),
            ("O(1) Bounded (tau=0.5, c=64)",  0.5, 64),
            ("O(1) Expanded (tau=0.5, c=256)",0.5, 256),
            ("O(L) Adaptive (tau=0.5, c=0)",  0.5, 0),
            ("O(L) Full Exact (tau=0.0, c=0)",0.0, 0),
        ];
        println!("  --- Elastic Sweep ({}) ---", label);
        for (klabel, tau, cap) in knobs {
            model.set_mes_tpr_knobs(tau, cap);
            let k_res = eval_all(&model);
            println!("     {:<32} | 512: {:6.2}% ({:4.1}%) | 2K: {:6.2}% ({:4.1}%) | 4K: {:6.2}% ({:4.1}%) | 8K*: {:6.2}% ({:4.1}%)",
                klabel,
                k_res[0].0, k_res[0].1, k_res[1].0, k_res[1].1,
                k_res[2].0, k_res[2].1, k_res[3].0, k_res[3].1,
            );
            sweep_rows.push((format!("{} | {}", label, klabel), k_res));
        }
        println!();
        drop(model);
        backend::clear_pool();
    }

    println!("========================================================================================================================");
    println!("  MES-TPR v2 FACTORIAL SUMMARY (Default train knob tau=0.5, c=64 | Acc% and Active Bank % of L)");
    println!("========================================================================================================================");
    for (label, secs, r) in &summary {
        println!("  {:<22} | {:5.1}s | 512: {:6.2}% ({:4.1}%) | 2K: {:6.2}% ({:4.1}%) | 4K: {:6.2}% ({:4.1}%) | 8K*: {:6.2}% ({:4.1}%)",
            label, secs, r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1, r[3].0, r[3].1);
    }
    println!("\n========================================================================================================================");
    println!("  MES-TPR v2 FULL ELASTICITY MATRIX (All 6 Models x 5 Inference Knobs)");
    println!("========================================================================================================================");
    for (name, r) in &sweep_rows {
        println!("  {:<56} | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%)",
            name, r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1, r[3].0, r[3].1);
    }
}

fn run_auto_mes_mqar_suite(steps: usize, dim: usize, n_heads: usize, n_layers: usize, train_len: usize, batch: usize) {
    let n_kv_train = 64usize;
    let n_q_train = 32usize;
    let head_dim = dim / n_heads;
    let make_full = |k: LayerKind| -> Vec<(LayerKind, bool, usize)> {
        let fd = iso_ffn_d(k, dim, n_heads, 4);
        (0..n_layers).map(|_| (k, false, fd)).collect()
    };

    // Compare Fixed-0.70 ref vs Plan 1 (CapAuto) vs Plan 1+2 (Full Auto Z-score + CapAuto) across Softmax-1/ReLU^2/ReLU^3
    let configs: Vec<(&str, LayerKind, f32)> = vec![
        ("v2 ReLU^3 (Fix 0.70)",      LayerKind::MesTpr { topk: 4, tau:  0.5, cap: 64, attn_mode: 2, merge_tau:  0.70 },  0.5),
        ("CapAuto ReLU^3 (Plan1)",    LayerKind::MesTpr { topk: 4, tau:  0.5, cap: 64, attn_mode: 2, merge_tau: -1.00 },  0.5),
        ("Auto-MES Softmax-1 (1+2)",  LayerKind::MesTpr { topk: 4, tau: -0.8, cap: 64, attn_mode: 0, merge_tau: -1.00 }, -0.8),
        ("Auto-MES ReLU^2    (1+2)",  LayerKind::MesTpr { topk: 4, tau: -0.8, cap: 64, attn_mode: 1, merge_tau: -1.00 }, -0.8),
        ("Auto-MES ReLU^3    (1+2)",  LayerKind::MesTpr { topk: 4, tau: -0.8, cap: 64, attn_mode: 2, merge_tau: -1.00 }, -0.8),
    ];

    let eval_cases: Vec<(&str, usize, usize, usize, usize, usize, bool)> = vec![
        ("ID 512/64",   train_len, 64,  32, 16, 2, true),
        ("OOD 2K/128",  2048,      128, 32,  4, 4, false),
        ("OOD 4K/192",  4096,      192, 32,  2, 4, false),
        ("OOD 8K/256*", 8192,      256, 32,  1, 8, false),
    ];

    println!("\n========================================================================================================================");
    println!("  AUTO-MES-TPR HARD-MQAR (Plan 1: Capacity-Triggered Auto 3D-Merge + Plan 2: Causal EMA Z-score Auto tau_surp)");
    println!("  d={}, H={}, hd={}, L={}, train L={}, KV={}, Q={}, B={}, {} steps | BiSparse k=4 | Random = 12.50%",
        dim, n_heads, head_dim, n_layers, train_len, n_kv_train, n_q_train, batch, steps);
    println!("========================================================================================================================");

    let mut summary: Vec<(String, f64, Vec<(f32, f32)>)> = Vec::new();
    let mut sweep_rows: Vec<(String, Vec<(f32, f32)>)> = Vec::new();

    for (label, kind, base_tau) in &configs {
        let layer_cfg = make_full(*kind);
        let mut model = ArenaLM::new(2320, 8, dim, n_heads, &layer_cfg, 42);
        let mut rng = Rng::new(20261211);
        let t0 = Instant::now();
        let warmup = (steps / 20).clamp(20, 60);
        for step in 1..=steps {
            let (toks, tgts) = gen_hard_mqar_batch(&mut rng, batch, train_len, n_kv_train, n_q_train, true);
            let lr = if step <= warmup {
                2.0e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (loss, acc, _) = model.train_step_masked(&toks, &tgts, batch, train_len, lr, step);
            if step % (steps / 4).max(1) == 0 || step == steps {
                println!("  [{:<25}] step {:>4}/{} | loss={:.4} | train_acc={:6.2}% | {:.1}s",
                    label, step, steps, loss, acc * 100.0, t0.elapsed().as_secs_f64());
            }
        }
        backend::sync();
        let train_secs = t0.elapsed().as_secs_f64();

        let eval_all = |m: &ArenaLM| -> Vec<(f32, f32)> {
            let mut out = Vec::with_capacity(eval_cases.len());
            for &(_cname, elen, nkv, nq, eb, nb, scatter) in &eval_cases {
                backend::clear_pool();
                let mut erng = Rng::new(77700 + elen as u64 + nkv as u64);
                let mut acc_sum = 0.0f32;
                let mut bf_sum = 0.0f32;
                for _ in 0..nb {
                    let (et, eg) = gen_hard_mqar_batch(&mut erng, eb, elen, nkv, nq, scatter);
                    let (acc, _, bf) = m.eval_masked_with_bank(&et, &eg, eb, elen);
                    acc_sum += acc;
                    bf_sum += bf;
                }
                out.push((acc_sum / nb as f32 * 100.0, bf_sum / nb as f32 * 100.0));
            }
            out
        };

        let res = eval_all(&model);
        println!("  => {:<25} | {:5.1}s | 512: {:6.2}% ({:4.1}%) | 2K: {:6.2}% ({:4.1}%) | 4K: {:6.2}% ({:4.1}%) | 8K*: {:6.2}% ({:4.1}%)",
            label, train_secs, res[0].0, res[0].1, res[1].0, res[1].1, res[2].0, res[2].1, res[3].0, res[3].1);
        summary.push((label.to_string(), train_secs, res));

        if matches!(kind, LayerKind::MesTpr { .. }) {
            let knobs: Vec<(&str, f32, usize)> = vec![
                ("O(1) Pure TPR (off)",      1e9,       0),
                ("O(1) Bounded (c=64)",      *base_tau, 64),
                ("O(1) Expanded (c=256)",    *base_tau, 256),
                ("O(L) Adaptive (c=0)",      *base_tau, 0),
                ("O(L) Full Exact (tau=0)",  0.0,       0),
            ];
            println!("  --- Elastic Sweep ({}) ---", label);
            for (klabel, tau, cap) in knobs {
                model.set_mes_tpr_knobs(tau, cap);
                let k_res = eval_all(&model);
                println!("     {:<28} | 512: {:6.2}% ({:4.1}%) | 2K: {:6.2}% ({:4.1}%) | 4K: {:6.2}% ({:4.1}%) | 8K*: {:6.2}% ({:4.1}%)",
                    klabel,
                    k_res[0].0, k_res[0].1, k_res[1].0, k_res[1].1,
                    k_res[2].0, k_res[2].1, k_res[3].0, k_res[3].1,
                );
                sweep_rows.push((format!("{} | {}", label, klabel), k_res));
            }
        }
        println!();
        drop(model);
        backend::clear_pool();
    }

    println!("========================================================================================================================");
    println!("  AUTO-MES-TPR HARD-MQAR SUMMARY (Train knob c=64 | Acc% and Active Bank % of L)");
    println!("========================================================================================================================");
    for (label, secs, r) in &summary {
        println!("  {:<25} | {:5.1}s | 512: {:6.2}% ({:4.1}%) | 2K: {:6.2}% ({:4.1}%) | 4K: {:6.2}% ({:4.1}%) | 8K*: {:6.2}% ({:4.1}%)",
            label, secs, r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1, r[3].0, r[3].1);
    }
    println!("\n========================================================================================================================");
    println!("  AUTO-MES-TPR FULL ELASTICITY MATRIX (All 5 Models x 5 Inference Knobs)");
    println!("========================================================================================================================");
    for (name, r) in &sweep_rows {
        println!("  {:<56} | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%)",
            name, r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1, r[3].0, r[3].1);
    }
}

fn run_learn_tau_mqar_suite(steps: usize, dim: usize, n_heads: usize, n_layers: usize, train_len: usize, batch: usize, mode_id: u8) {
    let n_kv_train = 64usize;
    let n_q_train = 32usize;
    let head_dim = dim / n_heads;
    let make_full = |k: LayerKind| -> Vec<(LayerKind, bool, usize)> {
        let fd = iso_ffn_d(k, dim, n_heads, 4);
        let use_rope = matches!(k, LayerKind::Baseline);
        (0..n_layers).map(|_| (k, use_rope, fd)).collect()
    };

    let configs: Vec<(&str, Vec<(LayerKind, bool, usize)>, bool, f32)> = if mode_id == 7 {
        let swa128   = LayerKind::Swa { window: 128 };
        let swa256   = LayerKind::Swa { window: 256 };
        let mes_pure = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 0, attn_mode: 256 | 64 | 32 | 2, merge_tau: -20.0 };
        let ds_full  = LayerKind::DeltaStream { qaks_mode: 2, full_gdn: true };
        let fd_swa  = iso_ffn_d(swa256, dim, n_heads, 4);
        let fd_pure = iso_ffn_d(mes_pure, dim, n_heads, 4);
        let fd_ds   = iso_ffn_d(ds_full, dim, n_heads, 4);
        let swa256_tpr_51_l3: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 3 { (mes_pure, false, fd_pure) } else { (swa256, true, fd_swa) })
            .collect();
        let swa256_ds_51_l3: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 3 { (ds_full, false, fd_ds) } else { (swa256, true, fd_swa) })
            .collect();
        let swa128_ds_42: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 2 || l == 5 { (ds_full, false, fd_ds) } else { (swa128, true, fd_swa) })
            .collect();
        let swa256_ds_42: Vec<(LayerKind, bool, usize)> = (0..n_layers)
            .map(|l| if l == 2 || l == 5 { (ds_full, false, fd_ds) } else { (swa256, true, fd_swa) })
            .collect();
        vec![
            ("Baseline (RoPE + FA2)",       make_full(LayerKind::Baseline), false, 0.0),
            ("SWA256 + TPR (5:1, L3)",      swa256_tpr_51_l3,               false, 0.0),
            ("SWA256 + DS-GDN (5:1, L3)",   swa256_ds_51_l3,                false, 0.0),
            ("SWA128 + DS-GDN (4:2, L2,5)", swa128_ds_42,                   false, 0.0),
            ("SWA256 + DS-GDN (4:2, L2,5)", swa256_ds_42,                   false, 0.0),
        ]
    } else {
        let raw_cfgs: Vec<(&str, LayerKind, f32)> = if mode_id == 6 {
        vec![
            ("Baseline (RoPE + FA2)",         LayerKind::Baseline, 0.0),
            ("DeltaStream Full (No-QAKS)",    LayerKind::DeltaStream { qaks_mode: 0, full_gdn: true }, 0.0),
            ("DeltaStream Full (Static)",     LayerKind::DeltaStream { qaks_mode: 1, full_gdn: true }, 0.0),
            ("DeltaStream Full (Dyn-SwiGLU)", LayerKind::DeltaStream { qaks_mode: 2, full_gdn: true }, 0.0),
            ("MES-TPR (Dyn-QAKS-R1Only)",     LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2, merge_tau: -20.00 }, -20.0),
        ]
    } else if mode_id == 5 {
        vec![
            ("No-QAKS ReLU^3",                LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 2,            merge_tau: -20.00 }, -20.0),
            ("Dyn-SwiGLU QAKS-R1Only",        LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2,  merge_tau: -20.00 }, -20.0),
            ("Hybrid QAKS-R1 (b=0.0d)",       LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 128 | 16 | 2, merge_tau: -20.00 }, -20.0),
            ("Hybrid QAKS-R1 (b=16.4d)",      LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 128 | 2,      merge_tau: -20.00 }, -20.0),
        ]
    } else if mode_id == 4 {
        vec![
            ("No-QAKS ReLU^3",                LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 2,           merge_tau: -20.00 }, -20.0),
            ("Static QAKS-Both (16.4d)",      LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 8 | 2,       merge_tau: -20.00 }, -20.0),
            ("Dyn-SwiGLU QAKS-Both",          LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 2,      merge_tau: -20.00 }, -20.0),
            ("Dyn-SwiGLU QAKS-R1Only",        LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2, merge_tau: -20.00 }, -20.0),
        ]
    } else if mode_id == 3 {
        vec![
            ("No-QAKS ReLU^3",                LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 2,               merge_tau: -20.00 }, -20.0),
            ("QAKS-Both (1.6 deg) ReLU^3",    LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 16 | 8 | 2,      merge_tau: -20.00 }, -20.0),
            ("QAKS-R1Only (16.4d) ReLU^3",    LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 32 | 8 | 2,      merge_tau: -20.00 }, -20.0),
            ("QAKS-R1Only (1.6d)  ReLU^3",    LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 32 | 16 | 8 | 2, merge_tau: -20.00 }, -20.0),
        ]
    } else if mode_id == 2 {
        vec![
            ("10x+Div Softmax-1 (No QAKS)", LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 0,     merge_tau: -20.00 }, -20.0),
            ("10x+Div ReLU^3    (No QAKS)", LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 2,     merge_tau: -20.00 }, -20.0),
            ("QAKS + 10x+Div Softmax-1",    LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 8 | 0, merge_tau: -20.00 }, -20.0),
            ("QAKS + 10x+Div ReLU^3",       LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 8 | 2, merge_tau: -20.00 }, -20.0),
        ]
    } else if mode_id == 1 {
        vec![
            ("LearnTau-1x ReLU^3",         LayerKind::MesTpr { topk: 4, tau: -10.0, cap: 64, attn_mode: 2, merge_tau: -10.00 }, -10.0),
            ("LearnTau-10x+Div Softmax-1", LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 0, merge_tau: -20.00 }, -20.0),
            ("LearnTau-10x+Div ReLU^2",    LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 1, merge_tau: -20.00 }, -20.0),
            ("LearnTau-10x+Div ReLU^3",    LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 2, merge_tau: -20.00 }, -20.0),
        ]
    } else {
        vec![
            ("v2 ReLU^3 (Fix 0.5/0.7)", LayerKind::MesTpr { topk: 4, tau:   0.5, cap: 64, attn_mode: 2, merge_tau:   0.70 },   0.5),
            ("LearnTau Softmax-1",      LayerKind::MesTpr { topk: 4, tau: -10.0, cap: 64, attn_mode: 0, merge_tau: -10.00 }, -10.0),
            ("LearnTau ReLU^2",         LayerKind::MesTpr { topk: 4, tau: -10.0, cap: 64, attn_mode: 1, merge_tau: -10.00 }, -10.0),
            ("LearnTau ReLU^3",         LayerKind::MesTpr { topk: 4, tau: -10.0, cap: 64, attn_mode: 2, merge_tau: -10.00 }, -10.0),
        ]
    };
        raw_cfgs.into_iter().map(|(l, k, t)| {
            let has_bank = matches!(k, LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 256) == 0);
            (l, make_full(k), has_bank, t)
        }).collect()
    };

    let eval_cases: Vec<(&str, usize, usize, usize, usize, usize, bool)> = vec![
        ("ID 512/64",   train_len, 64,  32, 16, 2, true),
        ("OOD 2K/128",  2048,      128, 32,  4, 4, false),
        ("OOD 4K/192",  4096,      192, 32,  2, 4, false),
        ("OOD 8K/256*", 8192,      256, 32,  1, 8, false),
    ];

    println!("\n========================================================================================================================");
    println!("  LEARN-TAU MES-TPR HARD-MQAR (Gradient-Optimized Per-Head Learnable tau_surp & tau_merge)");
    println!("  d={}, H={}, hd={}, L={}, train L={}, KV={}, Q={}, B={}, {} steps | BiSparse k=4 | Random = 12.50%",
        dim, n_heads, head_dim, n_layers, train_len, n_kv_train, n_q_train, batch, steps);
    println!("========================================================================================================================");

    let mut summary: Vec<(String, f64, Vec<(f32, f32)>)> = Vec::new();
    let mut sweep_rows: Vec<(String, Vec<(f32, f32)>)> = Vec::new();

    for (label, layer_cfg, has_bank, base_tau) in &configs {
        let mut model = ArenaLM::new(2320, 8, dim, n_heads, layer_cfg, 42);
        let mut rng = Rng::new(20261211);
        let t0 = Instant::now();
        let warmup = (steps / 20).clamp(20, 60);
        for step in 1..=steps {
            let (toks, tgts) = gen_hard_mqar_batch(&mut rng, batch, train_len, n_kv_train, n_q_train, true);
            let lr = if step <= warmup {
                2.0e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (loss, acc, _) = model.train_step_masked(&toks, &tgts, batch, train_len, lr, step);
            if step % (steps / 4).max(1) == 0 || step == steps {
                println!("  [{:<25}] step {:>4}/{} | loss={:.4} | train_acc={:6.2}% | {:.1}s",
                    label, step, steps, loss, acc * 100.0, t0.elapsed().as_secs_f64());
            }
        }
        backend::sync();
        let train_secs = t0.elapsed().as_secs_f64();
        model.print_learned_taus(label);
        {
            let mut drng = Rng::new(77700 + train_len as u64 + n_kv_train as u64);
            let (dtoks, _) = gen_hard_mqar_batch(&mut drng, batch, train_len, n_kv_train, n_q_train, false);
            model.print_dyn_qaks_stats(&dtoks, batch, train_len);
        }

        let eval_all = |m: &ArenaLM| -> Vec<(f32, f32)> {
            let mut out = Vec::with_capacity(eval_cases.len());
            for &(_cname, elen, nkv, nq, eb, nb, scatter) in &eval_cases {
                backend::clear_pool();
                let mut erng = Rng::new(77700 + elen as u64 + nkv as u64);
                let mut acc_sum = 0.0f32;
                let mut bf_sum = 0.0f32;
                for _ in 0..nb {
                    let (et, eg) = gen_hard_mqar_batch(&mut erng, eb, elen, nkv, nq, scatter);
                    let (acc, _, bf) = m.eval_masked_with_bank(&et, &eg, eb, elen);
                    acc_sum += acc;
                    bf_sum += bf;
                }
                out.push((acc_sum / nb as f32 * 100.0, bf_sum / nb as f32 * 100.0));
            }
            out
        };

        let res = eval_all(&model);
        println!("  => {:<25} | {:5.1}s | 512: {:6.2}% ({:4.1}%) | 2K: {:6.2}% ({:4.1}%) | 4K: {:6.2}% ({:4.1}%) | 8K*: {:6.2}% ({:4.1}%)",
            label, train_secs, res[0].0, res[0].1, res[1].0, res[1].1, res[2].0, res[2].1, res[3].0, res[3].1);
        summary.push((label.to_string(), train_secs, res));

        if *has_bank {
            let knobs: Vec<(&str, f32, usize)> = vec![
                ("O(1) Pure TPR (off)",      1e9,       0),
                ("O(1) Bounded (c=64)",      *base_tau, 64),
                ("O(1) Expanded (c=256)",    *base_tau, 256),
                ("O(L) Adaptive (c=0)",      *base_tau, 0),
                ("O(L) Full Exact (tau=0)",  0.0,       0),
            ];
            println!("  --- Elastic Sweep ({}) ---", label);
            for (klabel, tau, cap) in knobs {
                model.set_mes_tpr_knobs(tau, cap);
                let k_res = eval_all(&model);
                println!("     {:<28} | 512: {:6.2}% ({:4.1}%) | 2K: {:6.2}% ({:4.1}%) | 4K: {:6.2}% ({:4.1}%) | 8K*: {:6.2}% ({:4.1}%)",
                    klabel,
                    k_res[0].0, k_res[0].1, k_res[1].0, k_res[1].1,
                    k_res[2].0, k_res[2].1, k_res[3].0, k_res[3].1,
                );
                sweep_rows.push((format!("{} | {}", label, klabel), k_res));
            }
        }
        println!();
        drop(model);
        backend::clear_pool();
    }

    println!("========================================================================================================================");
    println!("  LEARN-TAU MES-TPR HARD-MQAR SUMMARY (Train knob c=64 | Acc% and Active Bank % of L)");
    println!("========================================================================================================================");
    for (label, secs, r) in &summary {
        println!("  {:<25} | {:5.1}s | 512: {:6.2}% ({:4.1}%) | 2K: {:6.2}% ({:4.1}%) | 4K: {:6.2}% ({:4.1}%) | 8K*: {:6.2}% ({:4.1}%)",
            label, secs, r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1, r[3].0, r[3].1);
    }
    println!("\n========================================================================================================================");
    println!("  LEARN-TAU MES-TPR FULL ELASTICITY MATRIX (All 4 Models x 5 Inference Knobs)");
    println!("========================================================================================================================");
    for (name, r) in &sweep_rows {
        println!("  {:<56} | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%) | {:6.2}% ({:4.1}%)",
            name, r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1, r[3].0, r[3].1);
    }
}

pub fn run_arch_arena_cli(args: &[String]) {
    let mode = args.first().map(|s| s.as_str()).unwrap_or("all");
    let mut seconds = 30.0f64;
    let mut fixed_steps: Option<usize> = None;
    let mut seq_len: usize = 512;
    let mut batch_opt: Option<usize> = None;
    let mut iters: usize = 20;
    let mut curve_every: f64 = 0.0;
    let mut eval_lens: Vec<usize> = Vec::new();
    let mut dim_opt: Option<usize> = None;
    let mut heads_opt: Option<usize> = None;
    let mut layers_opt: Option<usize> = None;
    let mut lr_opt: Option<f32> = None;
    let mut seed: u64 = 42;
    let mut train_path = "/home/nixos/.hyph/data/train.bin".to_string();
    let mut val_path = "/home/nixos/.hyph/data/val.bin".to_string();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => { seconds = args[i + 1].parse().unwrap(); i += 2; }
            "--steps" if i + 1 < args.len() => { fixed_steps = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--seq-len" if i + 1 < args.len() => { seq_len = args[i + 1].parse().unwrap(); i += 2; }
            "--batch" if i + 1 < args.len() => { batch_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--iters" if i + 1 < args.len() => { iters = args[i + 1].parse().unwrap(); i += 2; }
            "--curve-every" if i + 1 < args.len() => { curve_every = args[i + 1].parse().unwrap(); i += 2; }
            "--dim" if i + 1 < args.len() => { dim_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--heads" if i + 1 < args.len() => { heads_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--layers" if i + 1 < args.len() => { layers_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--lr" if i + 1 < args.len() => { lr_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--seed" if i + 1 < args.len() => { seed = args[i + 1].parse().unwrap(); i += 2; }
            "--eval-lens" if i + 1 < args.len() => {
                eval_lens = args[i + 1].split(',').filter_map(|s| s.trim().parse().ok()).collect();
                i += 2;
            }
            "--train" if i + 1 < args.len() => { train_path = args[i + 1].clone(); i += 2; }
            "--val" if i + 1 < args.len() => { val_path = args[i + 1].clone(); i += 2; }
            _ => { i += 1; }
        }
    }
    let batch = batch_opt.unwrap_or_else(|| (4096 / seq_len).max(1));
    if mode == "synth" || mode == "all" {
        run_synth_suite();
    }
    if mode == "lm" || mode == "all" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "all", curve_every, &eval_lens);
    }
    if mode == "tpr-mes" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "tpr-mes", curve_every, &eval_lens);
    }
    if mode == "tpr-v2" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "tpr-v2", curve_every, &eval_lens);
    }
    if mode == "tpr-sparse" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "tpr-sparse", curve_every, &eval_lens);
    }
    if mode == "mes-tpr" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "mes-tpr", curve_every, &eval_lens);
    }
    if mode == "mes-v2-lm" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "mes-v2-lm", curve_every, &eval_lens);
    }
    if mode == "mes-v2-mqar" {
        let steps = fixed_steps.unwrap_or(1200);
        let mqar_batch = batch_opt.unwrap_or(16);
        run_mes_v2_mqar_suite(steps, 128, 4, 6, seq_len, mqar_batch);
    }
    if mode == "auto-lm" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "auto-lm", curve_every, &eval_lens);
    }
    if mode == "auto-mqar" {
        let steps = fixed_steps.unwrap_or(1200);
        let mqar_batch = batch_opt.unwrap_or(16);
        run_auto_mes_mqar_suite(steps, 128, 4, 6, seq_len, mqar_batch);
    }
    if mode == "learn-lm" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "learn-lm", curve_every, &eval_lens);
    }
    if mode == "learn-mqar" {
        let steps = fixed_steps.unwrap_or(1200);
        let mqar_batch = batch_opt.unwrap_or(16);
        run_learn_tau_mqar_suite(steps, 128, 4, 6, seq_len, mqar_batch, 0);
    }
    if mode == "learn10x-lm" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "learn10x-lm", curve_every, &eval_lens);
    }
    if mode == "learn10x-mqar" {
        let steps = fixed_steps.unwrap_or(1200);
        let mqar_batch = batch_opt.unwrap_or(16);
        run_learn_tau_mqar_suite(steps, 128, 4, 6, seq_len, mqar_batch, 1);
    }
    if mode == "qaks-lm" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "qaks-lm", curve_every, &eval_lens);
    }
    if mode == "qaks-mqar" {
        let steps = fixed_steps.unwrap_or(1200);
        let mqar_batch = batch_opt.unwrap_or(16);
        run_learn_tau_mqar_suite(steps, 128, 4, 6, seq_len, mqar_batch, 2);
    }
    if mode == "qaks2-lm" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "qaks2-lm", curve_every, &eval_lens);
    }
    if mode == "qaks2-mqar" {
        let steps = fixed_steps.unwrap_or(1200);
        let mqar_batch = batch_opt.unwrap_or(16);
        run_learn_tau_mqar_suite(steps, 128, 4, 6, seq_len, mqar_batch, 3);
    }
    if mode == "dqaks-lm" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "dqaks-lm", curve_every, &eval_lens);
    }
    if mode == "dqaks-mqar" {
        let steps = fixed_steps.unwrap_or(1200);
        let mqar_batch = batch_opt.unwrap_or(16);
        run_learn_tau_mqar_suite(steps, 128, 4, 6, seq_len, mqar_batch, 4);
    }
    if mode == "hqaks-lm" {
        let lens = if eval_lens.is_empty() { vec![512, 2048, 8192, 16384, 32768] } else { eval_lens.clone() };
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "hqaks-lm", curve_every, &lens);
    }
    if mode == "hqaks-mqar" {
        let steps = fixed_steps.unwrap_or(1200);
        let mqar_batch = batch_opt.unwrap_or(16);
        run_learn_tau_mqar_suite(steps, 128, 4, 6, seq_len, mqar_batch, 5);
    }
    if mode == "ds-lm" {
        let lens = if eval_lens.is_empty() { vec![512, 2048, 8192, 16384, 32768] } else { eval_lens.clone() };
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "ds-lm", curve_every, &lens);
    }
    if mode == "ds-mqar" {
        let steps = fixed_steps.unwrap_or(1200);
        let mqar_batch = batch_opt.unwrap_or(16);
        run_learn_tau_mqar_suite(steps, 128, 4, 6, seq_len, mqar_batch, 6);
    }
    if mode == "fast-lm" {
        let lens = if eval_lens.is_empty() { vec![512, 2048, 8192, 16384, 32768] } else { eval_lens.clone() };
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "fast-lm", curve_every, &lens);
    }
    if mode == "scale-300m" {
        let d = dim_opt.unwrap_or(1024);
        let h = heads_opt.unwrap_or(16);
        let l = layers_opt.unwrap_or(24);
        let lr = lr_opt.unwrap_or(6e-4);
        let b = batch_opt.unwrap_or(2);
        let lens = if eval_lens.is_empty() { vec![512, 2048, 4096] } else { eval_lens.clone() };
        run_lm_arena_cfg(&train_path, &val_path, seconds, fixed_steps, d, h, l, seq_len, b, "scale-300m", curve_every, &lens, lr, seed);
    }
    if mode == "paper-synth" {
        run_paper_synth_suite(seed);
    }
    if mode == "paper-s3" {
        let steps = fixed_steps.unwrap_or(2500);
        run_paper_s3_only(steps, seed);
    }
    if mode == "paper-profile" {
        let d = dim_opt.unwrap_or(1024);
        let h = heads_opt.unwrap_or(16);
        let l = layers_opt.unwrap_or(24);
        let lens = if eval_lens.is_empty() { vec![512, 2048, 8192, 16384, 32768] } else { eval_lens.clone() };
        run_paper_profile(d, h, l, &lens, iters.min(5));
    }
    if mode == "paper-ablation" {
        let d = dim_opt.unwrap_or(512);
        let h = heads_opt.unwrap_or(8);
        let l = layers_opt.unwrap_or(16);
        let lr = lr_opt.unwrap_or(1e-3);
        let b = batch_opt.unwrap_or(4);
        let lens = if eval_lens.is_empty() { vec![512, 2048, 8192] } else { eval_lens.clone() };
        run_lm_arena_cfg(&train_path, &val_path, seconds, fixed_steps, d, h, l, seq_len, b, "paper-ablation", curve_every, &lens, lr, seed);
    }
    if mode == "fast-mqar" {
        let steps = fixed_steps.unwrap_or(1200);
        let mqar_batch = batch_opt.unwrap_or(16);
        run_learn_tau_mqar_suite(steps, 128, 4, 6, seq_len, mqar_batch, 7);
    }
    if mode == "extrap" {
        let lens = if eval_lens.is_empty() { vec![512, 2048, 8192, 16384, 32768] } else { eval_lens.clone() };
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "extrap", curve_every, &lens);
    }
    if mode == "mqar" || mode == "sparse-mqar" {
        let steps = fixed_steps.unwrap_or(1500);
        let mqar_len = if seq_len == 512 { 256 } else { seq_len };
        let mqar_batch = batch_opt.unwrap_or(16);
        run_mqar_suite(steps, 128, 4, 6, mqar_len, mqar_batch, mode == "sparse-mqar");
    }
    if mode == "hard-mqar" {
        let steps = fixed_steps.unwrap_or(1600);
        let mqar_batch = batch_opt.unwrap_or(16);
        run_hard_mqar_suite(steps, 128, 4, 6, seq_len, mqar_batch);
    }
    if mode == "mla" {
        run_lm_arena(&train_path, &val_path, seconds, fixed_steps, 256, 4, 6, seq_len, batch, "mla", curve_every, &eval_lens);
    }
    if mode == "speed" {
        run_speed_bench(256, 4, 6, seq_len, batch, iters, false);
    }
    if mode == "mla-speed" {
        run_speed_bench(256, 4, 6, seq_len, batch, iters, true);
    }
}
