//! Heterogeneous Stateful Memory MoE (`Router -> [MESKV #0, MESKV #1, MESTPR #0, MESTPR #1]`)
//! + Tied-Key Shared-Bank Looped Iterative Reasoning (`galois mes-moe` / `mes_moe_runner`).
//!
//! Architecture:
//!   1. **4-Expert Head-Sharded Batched Memory MoE (`MesMoeBlock`)**:
//!      - Expert 0 & Expert 1: Two independent sharded `NoPE MES-KV (+ Dyn-SwiGLU QAKS)` slot banks
//!        (`d_kv = d/2`, `d_ke = d/4` per expert), executed in a single fused CUDA `mes_kv_fwd` call
//!        (zero gather/scatter, preserving `chunk=64` SMEM64 `use_flash64` fast path at `hd=64` and
//!        supporting zero-retraining Post-Hoc Elastic capacity expansion `c=64 -> 256`).
//!      - Expert 2 & Expert 3: Two independent sharded `MES-TPR` (`Dyn-SwiGLU QAKS-R1Only` + `ReLU^3`
//!        3D-Merge Elastic Overflow + `LearnTau-10x+Div`) orthogonal state trackers (`d_tpr = d/2`,
//!        `d_te = d/4` per expert), executed in a single fused CUDA `tri_delta_tpr` + `kron_overflow_v2` call.
//!      - **Key-Query Aligned 4-Expert Router + Aux-Loss-Free Bias Balancing**:
//!        - Inter-family gate `p_kv = sigmoid(h1 · w_fam + b_fam + b_fam_bal)` routes between `[MESKV]` and `[MESTPR]`.
//!        - Intra-family shard router `w_kv_sh` scores QAKS-aligned write key `uk_w` at write time and query `uq_r`
//!          at read time (`w_tpr_sh` scores `r1_eff` at write time and `q1` at read time), guaranteeing that
//!          writes and future queries for the same key land on the exact same expert shard (`#0` vs `#1`)!
//!        - Stop-grad running balance biases (`b_fam_bal`, `b_kv_bal`, `b_tpr_bal`) prevent modality/shard collapse
//!          without polluting task gradients.
//!   2. **Tied-Key Shared-Bank Looped Memory MoE (`LoopedMesMoeCore`)**:
//!      - Loop 0 builds immutable causal per-chunk BF16 `MES-KV #0, #1` bank snapshots (`mes_kv_fwd_shared`)
//!        and immutable `FastWeight/TPR #0, #1` states using Tied `W_q`.
//!      - Loops `z = 1..Z` perform stationary Tied-Key Read-Only 4-Expert Routed queries (`mes_kv_readonly_fwd`),
//!        enabling zero-shot multi-hop depth extrapolation (`Train Z=1..4 -> Zero-Shot Z=5..8`) without DeltaStream's slow trunk.

use std::cell::Cell;
use std::fs;
use std::time::Instant;

use crate::arch_arena::{gen_hard_mqar_batch, gen_s3_batch, iso_ffn_d, ArenaLM, LayerKind};
use crate::backend::{self, Buf, DeltaFlowV11Out, KronBankV2Tape, MesKvSharedTape, MesKvTape};
use crate::data::TokenShard;
use crate::deltastream_v11::{make_deltaflow_schedule, make_ds11_3tier_schedule, DeltaStreamV11Model, RtcConfig};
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

struct MoeParam {
    w: Buf,
    g: Buf,
    m: Buf,
    v: Buf,
    wd_mult: f32,
    lr_mult: f32,
}

impl MoeParam {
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

fn make_dyn_qaks_w(dim: usize, n_heads: usize, std_d: f32, rng: &mut Rng) -> Buf {
    let mut w = rng.normal_buf(dim * 2 * n_heads, 0.25 * std_d).to_vec();
    for row in 0..dim {
        for hi in 0..n_heads {
            w[row * (2 * n_heads) + hi * 2] *= 0.2; // 0.05 * std_d -> ~0 deg at init, clean grad on 2-tok induction
        }
    }
    Buf::from_slice(&w)
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum MoeLayerSpec {
    /// Local Causal Sliding-Window FlashAttention-2 (`RoPE`)
    Swa { window: usize },
    /// 4-Expert Heterogeneous Memory MoE: `Router -> [MESKV #0, MESKV #1, MESTPR/DTPR #0, MESTPR/DTPR #1]`
    MesMoe {
        chunk_kv: usize,
        cap_kv: usize,
        tau_kv: f32,
        cap_tpr: usize,
        topk_tpr: u8,
        use_kv_qaks: bool,
        use_tpr_bank: bool,
        half_tpr: bool,
        use_balance: bool,
    },
}

pub fn moe_layer_mixer_params(spec: MoeLayerSpec, d: usize, n_heads: usize) -> usize {
    let hd = d / n_heads;
    match spec {
        MoeLayerSpec::Swa { .. } => 3 * d * d + 2 * hd + d * d,
        MoeLayerSpec::MesMoe { use_kv_qaks, use_tpr_bank, half_tpr, .. } => {
            let d_kv = d;
            let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 { 64 } else { 32 };
            let h_kv = d_kv / hd_kv;
            let d_tpr = if half_tpr { d / 2 } else { d };
            let h_tpr = d_tpr / 16;
            let qaks_kv_p = if use_kv_qaks { d * 2 * h_kv } else { 0 };
            let kv_p = d * 3 * d_kv + 2 * hd_kv + qaks_kv_p + 3 * d * h_kv;
            let tpr_bank_p = if use_tpr_bank { d * h_tpr + 2 * h_tpr } else { 0 };
            let tpr_p = d * 5 * d_tpr + d * 2 * h_tpr + d * 2 * h_tpr + tpr_bank_p;
            let router_p = d + 1 + (d_kv / 2) + (d_tpr / 2);
            kv_p + tpr_p + router_p + (d_kv + d_tpr) * d + 2 * d // includes [(d_kv+d_tpr) -> d] o_w & Sandwich post_norm1/2
        }
    }
}

pub fn moe_iso_ffn_d(spec: MoeLayerSpec, d: usize, n_heads: usize, base_mult: usize) -> usize {
    let hd = d / n_heads;
    let base_mixer = 4 * d * d + 2 * hd;
    let base_total = base_mixer + 2 * d * (base_mult * d);
    let my_mixer = moe_layer_mixer_params(spec, d, n_heads);
    let rem = base_total.saturating_sub(my_mixer);
    let raw = rem / (2 * d);
    ((raw + 15) / 16 * 16).max(64)
}

// =============================================================================
// 4-Expert CUDA Router Tape (`Router -> [MESKV_0, MESKV_1, MESTPR_0, MESTPR_1]`)
// =============================================================================

struct RouterOut {
    probs4: Buf,         // [rows * 4] on GPU: (p_kv, s_kv0_w, s_kv0_r, s_tpr0_r)
    beta_kv_routed: Buf, // [rows * h_kv] on GPU
}

const GAMMA_SHARD_KV: f32 = 2.0;

// =============================================================================
// Block Implementation (`SWA` or `MesMoe` 4-Expert Heterogeneous Memory MoE)
// =============================================================================

struct MesMoeBlock {
    spec: MoeLayerSpec,
    ffn_d: usize,
    norm1: MoeParam,
    post_norm1: MoeParam,
    norm2: MoeParam,
    post_norm2: MoeParam,

    // For SWA
    swa_qkv: Option<MoeParam>,
    swa_qn: Option<MoeParam>,
    swa_kn: Option<MoeParam>,

    // For MesMoe: Expert 0 & 1 (`MESKV #0`, `MESKV #1`)
    kv_qkv: Option<MoeParam>,
    kv_qn: Option<MoeParam>,
    kv_kn: Option<MoeParam>,
    kv_qaks: Option<MoeParam>,
    kv_beta: Option<MoeParam>,
    kv_gloc: Option<MoeParam>,
    kv_gglb: Option<MoeParam>,

    // For MesMoe: Expert 2 & 3 (`MESTPR #0`, `MESTPR #1`)
    tpr_main: Option<MoeParam>,
    tpr_gates: Option<MoeParam>,
    tpr_qaks: Option<MoeParam>,
    tpr_alpha: Option<MoeParam>,
    tpr_tau_surp: Option<MoeParam>,
    tpr_tau_merge: Option<MoeParam>,

    // 4-Expert Key-Query Aligned Router + Aux-Loss-Free Running Biases
    r_wfam: Option<MoeParam>,
    r_bfam: Option<MoeParam>,
    r_wkv_sh: Option<MoeParam>,
    r_wtpr_sh: Option<MoeParam>,
    bal_fam: Cell<f32>,
    bal_kv: Cell<f32>,
    bal_tpr: Cell<f32>,
    fwd_tick: Cell<usize>,
    last_gates: Cell<[f32; 4]>,

    o_w: MoeParam,
    ffn_w1: MoeParam,
    ffn_w2: MoeParam,
}

enum MoeMixerTape {
    Swa {
        q_pre: Buf,
        k_pre: Buf,
        v_pre: Buf,
        q_attn: Buf,
        k_attn: Buf,
        o_attn: Buf,
        lse: Buf,
    },
    MesMoe {
        d_kv: usize,
        h_kv: usize,
        hd_kv: usize,
        d_tpr: usize,
        h_tpr: usize,
        // KV experts tape
        q_pre_kv: Buf,
        k_pre_kv: Buf,
        v_pre_kv: Buf,
        q_norm_kv: Buf,
        k_norm_kv: Buf,
        k_eff_kv: Option<Buf>,
        k_inv_kv: Option<Buf>,
        gv_kv: Option<Buf>,
        gloc_kv: Buf,
        gglb_kv: Buf,
        o_swa_kv: Buf,
        lse_swa_kv: Buf,
        o_lm_kv: Buf,
        lse_lm_kv: Buf,
        mes_tape: MesKvTape,
        y_kv: Buf,
        // TPR experts tape
        r1: Buf,
        r1_inv: Buf,
        r2: Buf,
        r2_inv: Buf,
        r1_sh: Buf,
        r1_sh_inv: Buf,
        gv_tpr: Buf,
        q1: Buf,
        q1_inv: Buf,
        q2: Buf,
        q2_inv: Buf,
        f: Buf,
        gamma: Buf,
        beta_tpr_raw: Buf,
        s_ckpt_tpr: Buf,
        surp_tpr: Option<Buf>,
        alpha_tpr: Option<Buf>,
        bank_tape_tpr: Option<KronBankV2Tape>,
        y_tpr: Buf,
        // Router tape
        ro: RouterOut,
    },
}

struct MoeBlockTape {
    rows: usize,
    batch: usize,
    seq_len: usize,
    x_in: Buf,
    h1: Buf,
    mixer_tape: MoeMixerTape,
    y_comb: Buf,
    o_proj: Buf,
    x_mid: Buf,
    h2: Buf,
    f1: Buf,
    f_act: Buf,
    f2: Buf,
}

impl MesMoeBlock {
    fn new(spec: MoeLayerSpec, d: usize, n_heads: usize, n_layers: usize, ffn_d: usize, rng: &mut Rng) -> Self {
        let hd = d / n_heads;
        let std_d = 1.0 / (d as f32).sqrt();
        let std_out = 1.0 / ((2.0 * n_layers as f32) * d as f32).sqrt();

        let (
            swa_qkv, swa_qn, swa_kn,
            kv_qkv, kv_qn, kv_kn, kv_qaks, kv_beta, kv_gloc, kv_gglb,
            tpr_main, tpr_gates, tpr_qaks, tpr_alpha, tpr_tau_surp, tpr_tau_merge,
            r_wfam, r_bfam, r_wkv_sh, r_wtpr_sh,
        ) = match spec {
            MoeLayerSpec::Swa { .. } => (
                Some(MoeParam::new(rng.normal_buf(d * 3 * d, std_d), 1.0, 1.0)),
                Some(MoeParam::new(Buf::from_slice(&vec![1.0f32; hd]), 0.0, 1.0)),
                Some(MoeParam::new(Buf::from_slice(&vec![1.0f32; hd]), 0.0, 1.0)),
                None, None, None, None, None, None, None,
                None, None, None, None, None, None,
                None, None, None, None,
            ),
            MoeLayerSpec::MesMoe { use_kv_qaks, use_tpr_bank, half_tpr, .. } => {
                let d_kv = d;
                let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 { 64 } else { 32 };
                let h_kv = d_kv / hd_kv;
                let d_tpr = if half_tpr { d / 2 } else { d };
                let h_tpr = d_tpr / 16;

                let (tpr_alpha, tpr_tau_surp, tpr_tau_merge) = if use_tpr_bank {
                    let ts_init: Vec<f32> = (0..h_tpr).map(|hi| {
                        let u = if h_tpr > 1 { hi as f32 / (h_tpr - 1) as f32 } else { 0.5 };
                        let ts = 0.25 + 0.50 * u;
                        (ts.exp() - 1.0).max(1e-4).ln()
                    }).collect();
                    let tm_init: Vec<f32> = (0..h_tpr).map(|hi| {
                        let perm = (hi * 3 + 1) % h_tpr.max(1);
                        let u = if h_tpr > 1 { perm as f32 / (h_tpr - 1) as f32 } else { 0.5 };
                        let tm = 0.45 + 0.45 * u;
                        (tm / (1.0 - tm)).ln()
                    }).collect();
                    (
                        Some(MoeParam::new(rng.normal_buf(d * h_tpr, 0.1 * std_d), 1.0, 1.0)),
                        Some(MoeParam::new(Buf::from_slice(&ts_init), 0.0, 10.0)),
                        Some(MoeParam::new(Buf::from_slice(&tm_init), 0.0, 10.0)),
                    )
                } else {
                    (None, None, None)
                };

                let qaks_kv = if use_kv_qaks {
                    Some(MoeParam::new(make_dyn_qaks_w(d, h_kv, std_d, rng), 1.0, 1.0))
                } else {
                    None
                };

                let std_ke = 1.0 / ((d_kv / 2) as f32).sqrt();
                let std_te = 1.0 / ((d_tpr / 2) as f32).sqrt();

                (
                    None, None, None,
                    Some(MoeParam::new(rng.normal_buf(d * 3 * d_kv, std_d), 1.0, 1.0)),
                    Some(MoeParam::new(Buf::from_slice(&vec![1.0f32; hd_kv]), 0.0, 1.0)),
                    Some(MoeParam::new(Buf::from_slice(&vec![1.0f32; hd_kv]), 0.0, 1.0)),
                    qaks_kv,
                    Some(MoeParam::new(rng.normal_buf(d * h_kv, 0.1 * std_d), 1.0, 1.0)),
                    Some(MoeParam::new(rng.normal_buf(d * h_kv, 0.1 * std_d), 1.0, 1.0)),
                    Some(MoeParam::new(rng.normal_buf(d * h_kv, 0.1 * std_d), 1.0, 1.0)),
                    Some(MoeParam::new(rng.normal_buf(d * 5 * d_tpr, std_d), 1.0, 1.0)),
                    Some(MoeParam::new(rng.normal_buf(d * 2 * h_tpr, 0.1 * std_d), 1.0, 1.0)),
                    Some(MoeParam::new(make_dyn_qaks_w(d, h_tpr, std_d, rng), 1.0, 1.0)),
                    tpr_alpha,
                    tpr_tau_surp,
                    tpr_tau_merge,
                    Some(MoeParam::new(rng.normal_buf(d, 0.2 * std_d), 0.0, 4.0)),
                    Some(MoeParam::new(Buf::from_slice(&[0.0f32]), 0.0, 4.0)),
                    Some(MoeParam::new(rng.normal_buf(d_kv / 2, 0.5 * std_ke), 0.0, 2.0)),
                    Some(MoeParam::new(rng.normal_buf(d_tpr / 2, 0.5 * std_te), 0.0, 2.0)),
                )
            }
        };

        let o_in_d = match spec {
            MoeLayerSpec::Swa { .. } => d,
            MoeLayerSpec::MesMoe { half_tpr, .. } => d + if half_tpr { d / 2 } else { d },
        };
        let std_o = 1.0 / ((2.0 * n_layers as f32) * (o_in_d as f32)).sqrt();
        let _ = std_out;

        Self {
            spec,
            ffn_d,
            norm1: MoeParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            post_norm1: MoeParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            norm2: MoeParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            post_norm2: MoeParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            swa_qkv, swa_qn, swa_kn,
            kv_qkv, kv_qn, kv_kn, kv_qaks, kv_beta, kv_gloc, kv_gglb,
            tpr_main, tpr_gates, tpr_qaks, tpr_alpha, tpr_tau_surp, tpr_tau_merge,
            r_wfam, r_bfam, r_wkv_sh, r_wtpr_sh,
            bal_fam: Cell::new(0.0),
            bal_kv: Cell::new(0.0),
            bal_tpr: Cell::new(0.0),
            fwd_tick: Cell::new(0),
            last_gates: Cell::new([0.25; 4]),
            o_w: MoeParam::new(rng.normal_buf(o_in_d * d, std_o), 1.0, 1.0),
            ffn_w1: MoeParam::new(rng.normal_buf(d * ffn_d, std_d), 1.0, 1.0),
            ffn_w2: MoeParam::new(
                rng.normal_buf(ffn_d * d, 1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt()),
                1.0,
                1.0,
            ),
        }
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a MoeParam>) {
        out.push(&self.norm1);
        out.push(&self.post_norm1);
        out.push(&self.norm2);
        out.push(&self.post_norm2);
        for opt in [
            &self.swa_qkv, &self.swa_qn, &self.swa_kn,
            &self.kv_qkv, &self.kv_qn, &self.kv_kn, &self.kv_qaks, &self.kv_beta, &self.kv_gloc, &self.kv_gglb,
            &self.tpr_main, &self.tpr_gates, &self.tpr_qaks, &self.tpr_alpha, &self.tpr_tau_surp, &self.tpr_tau_merge,
            &self.r_wfam, &self.r_bfam, &self.r_wkv_sh, &self.r_wtpr_sh,
        ] {
            if let Some(ref p) = opt {
                out.push(p);
            }
        }
        out.push(&self.o_w);
        out.push(&self.ffn_w1);
        out.push(&self.ffn_w2);
    }

    fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut MoeParam>) {
        out.push(&mut self.norm1);
        out.push(&mut self.post_norm1);
        out.push(&mut self.norm2);
        out.push(&mut self.post_norm2);
        for opt in [
            &mut self.swa_qkv, &mut self.swa_qn, &mut self.swa_kn,
            &mut self.kv_qkv, &mut self.kv_qn, &mut self.kv_kn, &mut self.kv_qaks, &mut self.kv_beta, &mut self.kv_gloc, &mut self.kv_gglb,
            &mut self.tpr_main, &mut self.tpr_gates, &mut self.tpr_qaks, &mut self.tpr_alpha, &mut self.tpr_tau_surp, &mut self.tpr_tau_merge,
            &mut self.r_wfam, &mut self.r_bfam, &mut self.r_wkv_sh, &mut self.r_wtpr_sh,
        ] {
            if let Some(ref mut p) = opt {
                out.push(p);
            }
        }
        out.push(&mut self.o_w);
        out.push(&mut self.ffn_w1);
        out.push(&mut self.ffn_w2);
    }

    fn forward(
        &self,
        x_in: &Buf,
        batch: usize,
        seq_len: usize,
        d: usize,
        n_heads: usize,
        keep_tape: bool,
        update_balance: bool,
    ) -> (Buf, Option<MoeBlockTape>) {
        let rows = batch * seq_len;
        let hd = d / n_heads;
        let h1 = backend::rmsnorm(x_in, &self.norm1.w, rows, d, 1e-6);

        let (y_comb, mixer_tape) = match self.spec {
            MoeLayerSpec::Swa { window } => {
                let qkv = backend::linear(&h1, &self.swa_qkv.as_ref().unwrap().w, rows, d, 3 * d);
                let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
                let mut q_attn = backend::rmsnorm(&q_pre, &self.swa_qn.as_ref().unwrap().w, rows * n_heads, hd, 1e-6);
                let mut k_attn = backend::rmsnorm(&k_pre, &self.swa_kn.as_ref().unwrap().w, rows * n_heads, hd, 1e-6);
                backend::rope_qk_inplace_batched(&mut q_attn, &mut k_attn, batch, seq_len, n_heads, hd, 0, 10000.0);
                let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
                    &q_attn, &k_attn, &v_pre, batch, seq_len, n_heads, hd, Some(window),
                );
                let yc = clone_buf(&o_attn);
                (
                    yc,
                    MoeMixerTape::Swa { q_pre, k_pre, v_pre, q_attn, k_attn, o_attn, lse },
                )
            }
            MoeLayerSpec::MesMoe {
                chunk_kv,
                cap_kv,
                tau_kv,
                cap_tpr,
                topk_tpr,
                use_kv_qaks,
                use_tpr_bank,
                half_tpr,
                use_balance,
            } => {
                let d_kv = d;
                let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 { 64 } else { 32 };
                let h_kv = d_kv / hd_kv;
                let d_tpr = if half_tpr { d / 2 } else { d };
                let h_tpr = d_tpr / 16;

                // 1. Prep MESKV #0 & #1 projections (Pure NoPE or +QAKS Exact Episodic KV Banks)
                let qkv_kv = backend::linear(&h1, &self.kv_qkv.as_ref().unwrap().w, rows, d, 3 * d_kv);
                let (q_pre_kv, k_pre_kv, v_pre_kv) = backend::qkv_split(&qkv_kv, rows, d_kv);
                let q_norm_kv = backend::rmsnorm(&q_pre_kv, &self.kv_qn.as_ref().unwrap().w, rows * h_kv, hd_kv, 1e-6);
                let k_norm_kv = backend::rmsnorm(&k_pre_kv, &self.kv_kn.as_ref().unwrap().w, rows * h_kv, hd_kv, 1e-6);

                let (k_eff_kv_opt, k_inv_kv_opt, gv_kv_opt) = if use_kv_qaks {
                    let gv = backend::linear(&h1, &self.kv_qaks.as_ref().unwrap().w, rows, d, 2 * h_kv);
                    let (ke, ki) = backend::ds11_qaks_swiglu_fwd(
                        &k_norm_kv, &q_norm_kv, &gv, batch, seq_len, h_kv, hd_kv,
                    );
                    (Some(ke), Some(ki), Some(gv))
                } else {
                    (None, None, None)
                };
                let k_kv_ref = k_eff_kv_opt.as_ref().unwrap_or(&k_norm_kv);
                let beta_kv_raw = backend::linear(&h1, &self.kv_beta.as_ref().unwrap().w, rows, d, h_kv);
                let gloc_kv = backend::linear(&h1, &self.kv_gloc.as_ref().unwrap().w, rows, d, h_kv);
                let gglb_kv = backend::linear(&h1, &self.kv_gglb.as_ref().unwrap().w, rows, d, h_kv);

                // 2. Prep MESTPR / Pure DTPR-H #0 & #1 projections + Dyn-SwiGLU QAKS-R1Only
                let proj_tpr = backend::linear(&h1, &self.tpr_main.as_ref().unwrap().w, rows, d, 5 * d_tpr);
                let gates_tpr = backend::linear(&h1, &self.tpr_gates.as_ref().unwrap().w, rows, d, 2 * h_tpr);
                let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta_tpr_raw) =
                    backend::tpr_prep_fwd(&proj_tpr, &gates_tpr, rows, h_tpr, 1, topk_tpr);
                let gv_tpr = backend::linear(&h1, &self.tpr_qaks.as_ref().unwrap().w, rows, d, 2 * h_tpr);
                let (r1_sh, r1_sh_inv) = backend::qaks_swiglu_fwd(&r1, &q1, &gv_tpr, None, batch, seq_len, h_tpr);
                let alpha_tpr_opt = if use_tpr_bank {
                    Some(backend::linear(&h1, &self.tpr_alpha.as_ref().unwrap().w, rows, d, h_tpr))
                } else {
                    None
                };

                // 3. Key-Query Aligned 4-Expert CUDA Router (`Router -> [MESKV_0, MESKV_1, TPR_0, TPR_1]`)
                let tick = self.fwd_tick.get();
                let sample_gates = if update_balance && keep_tape {
                    self.fwd_tick.set(tick + 1);
                    tick % 4 == 0
                } else {
                    false
                };
                let z_fam_raw = backend::linear(&h1, &self.r_wfam.as_ref().unwrap().w, rows, d, 1);
                let (probs4, beta_kv_routed, mean_gates_opt) = backend::moe4_prep_fwd(
                    &z_fam_raw,
                    &self.r_bfam.as_ref().unwrap().w,
                    k_kv_ref,
                    &q_norm_kv,
                    &beta_kv_raw,
                    &q1,
                    &self.r_wkv_sh.as_ref().unwrap().w,
                    &self.r_wtpr_sh.as_ref().unwrap().w,
                    self.bal_fam.get(),
                    self.bal_kv.get(),
                    self.bal_tpr.get(),
                    sample_gates,
                    rows,
                    d_kv,
                    h_kv,
                    d_tpr,
                );
                let ro = RouterOut { probs4, beta_kv_routed };

                // Aux-Loss-Free Bias Update (stop-grad: [0.05, 0.95] starvation guardrail on family, 50/50 within shards)
                if let Some(mg) = mean_gates_opt {
                    self.last_gates.set(mg);
                    if use_balance && update_balance && keep_tape {
                        let pk_mean = mg[0] + mg[1];
                        let pt_mean = mg[2] + mg[3];
                        let kv0_frac = mg[0] / pk_mean.max(1e-4);
                        let tpr0_frac = mg[2] / pt_mean.max(1e-4);
                        let bf_cur = self.bal_fam.get();
                        let bf_next = if pk_mean < 0.05 {
                            (bf_cur + 0.15 * (0.05 - pk_mean)).clamp(-2.5, 2.5)
                        } else if pk_mean > 0.95 {
                            (bf_cur + 0.15 * (0.95 - pk_mean)).clamp(-2.5, 2.5)
                        } else {
                            bf_cur * 0.98
                        };
                        self.bal_fam.set(bf_next);
                        if pk_mean > 0.04 {
                            self.bal_kv.set((self.bal_kv.get() + 0.12 * (0.5 - kv0_frac)).clamp(-2.0, 2.0));
                        }
                        if pt_mean > 0.04 {
                            self.bal_tpr.set((self.bal_tpr.get() + 0.12 * (0.5 - tpr0_frac)).clamp(-2.0, 2.0));
                        }
                    }
                }

                // 4. Batched Fused Execution of MESKV #0 + #1
                let (o_swa_kv, lse_swa_kv) = backend::online_sdpa_fwd_lse_batched(
                    &q_norm_kv, k_kv_ref, &v_pre_kv, batch, seq_len, h_kv, hd_kv, Some(chunk_kv),
                );
                let (mes_tape, o_lm_kv, lse_lm_kv) = backend::mes_kv_fwd(
                    &q_norm_kv, k_kv_ref, &v_pre_kv, &ro.beta_kv_routed,
                    batch, seq_len, h_kv, hd_kv, chunk_kv, cap_kv, tau_kv,
                );
                let y_kv = backend::mes_lse_merge_fwd(
                    &o_swa_kv, &lse_swa_kv, &o_lm_kv, &lse_lm_kv, &gloc_kv, &gglb_kv,
                    batch, seq_len, h_kv, hd_kv,
                );

                // 5. Batched Fused Execution of MESTPR (3D Bank) OR Pure DTPR-H (Zero Bank!) #0 + #1
                let (y_tpr, s_ckpt_tpr, surp_tpr_opt, bank_tape_tpr_opt) = if use_tpr_bank {
                    let (y_base_tpr, s_ckpt, surp) = backend::tri_delta_tpr_fwd_surp(
                        &r1_sh, &r2, &q1, &q2, &f, &gamma, &beta_tpr_raw, batch, seq_len, h_tpr,
                    );
                    let (y_out, bt) = backend::kron_overflow_v2_fwd(
                        &r1_sh,
                        &r2,
                        &q1,
                        &q2,
                        &f,
                        &y_base_tpr,
                        alpha_tpr_opt.as_ref().unwrap(),
                        &surp,
                        Some(&self.tpr_tau_surp.as_ref().unwrap().w),
                        Some(&self.tpr_tau_merge.as_ref().unwrap().w),
                        -20.0,
                        -20.0,
                        -2.0,
                        cap_tpr,
                        2, // ReLU^3 + 3D Merge
                        batch,
                        seq_len,
                        h_tpr,
                    );
                    (y_out, s_ckpt, Some(surp), Some(bt))
                } else {
                    let (y_pure, s_ckpt) = backend::tri_delta_tpr_fwd(
                        &r1_sh, &r2, &q1, &q2, &f, &gamma, &beta_tpr_raw, batch, seq_len, h_tpr,
                    );
                    (y_pure, s_ckpt, None, None)
                };

                // 6. Router-Weighted Readout Combination across the 4 Experts on GPU -> [rows, d_kv + d_tpr]
                let y_comb = backend::moe4_combine_fwd(&y_kv, &y_tpr, &ro.probs4, rows, d_kv, h_kv, d_tpr);

                (
                    y_comb,
                    MoeMixerTape::MesMoe {
                        d_kv,
                        h_kv,
                        hd_kv,
                        d_tpr,
                        h_tpr,
                        q_pre_kv,
                        k_pre_kv,
                        v_pre_kv,
                        q_norm_kv,
                        k_norm_kv,
                        k_eff_kv: k_eff_kv_opt,
                        k_inv_kv: k_inv_kv_opt,
                        gv_kv: gv_kv_opt,
                        gloc_kv,
                        gglb_kv,
                        o_swa_kv,
                        lse_swa_kv,
                        o_lm_kv,
                        lse_lm_kv,
                        mes_tape,
                        y_kv,
                        r1,
                        r1_inv,
                        r2,
                        r2_inv,
                        r1_sh,
                        r1_sh_inv,
                        gv_tpr,
                        q1,
                        q1_inv,
                        q2,
                        q2_inv,
                        f,
                        gamma,
                        beta_tpr_raw,
                        s_ckpt_tpr,
                        surp_tpr: surp_tpr_opt,
                        alpha_tpr: alpha_tpr_opt,
                        bank_tape_tpr: bank_tape_tpr_opt,
                        y_tpr,
                        ro,
                    },
                )
            }
        };

        // Sandwich RMSNorm on Mixer & FFN branches
        let o_in_d = match self.spec {
            MoeLayerSpec::Swa { .. } => d,
            MoeLayerSpec::MesMoe { half_tpr, .. } => d + if half_tpr { d / 2 } else { d },
        };
        let o_proj = backend::linear(&y_comb, &self.o_w.w, rows, o_in_d, d);
        let o_sand = backend::rmsnorm(&o_proj, &self.post_norm1.w, rows, d, 1e-6);
        let x_mid = backend::axpy(x_in, &o_sand, 1.0);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, d, 1e-6);
        let f1 = backend::linear(&h2, &self.ffn_w1.w, rows, d, self.ffn_d);
        let f_act = backend::relu2(&f1);
        let f2 = backend::linear(&f_act, &self.ffn_w2.w, rows, self.ffn_d, d);
        let f_sand = backend::rmsnorm(&f2, &self.post_norm2.w, rows, d, 1e-6);
        let x_out = backend::axpy(&x_mid, &f_sand, 1.0);

        let tape = if keep_tape {
            Some(MoeBlockTape {
                rows,
                batch,
                seq_len,
                x_in: clone_buf(x_in),
                h1,
                mixer_tape,
                y_comb,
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
        (x_out, tape)
    }

    fn backward(&mut self, dx_out: &Buf, tp: &MoeBlockTape, d: usize, n_heads: usize) -> Buf {
        let rows = tp.rows;
        let batch = tp.batch;
        let seq_len = tp.seq_len;
        let hd = d / n_heads;

        let df2 = backend::rmsnorm_backward(&tp.f2, &self.post_norm2.w, dx_out, &mut self.post_norm2.g, rows, d, 1e-6);
        let df_act = backend::linear_backward(&df2, &tp.f_act, &self.ffn_w2.w, &mut self.ffn_w2.g, rows, self.ffn_d, d);
        let df1 = backend::relu2_backward(&tp.f1, &df_act);
        let dh2 = backend::linear_backward(&df1, &tp.h2, &self.ffn_w1.w, &mut self.ffn_w1.g, rows, d, self.ffn_d);
        let dx_mid_n = backend::rmsnorm_backward(&tp.x_mid, &self.norm2.w, &dh2, &mut self.norm2.g, rows, d, 1e-6);
        let dx_mid = backend::axpy(dx_out, &dx_mid_n, 1.0);

        let o_in_d = match self.spec {
            MoeLayerSpec::Swa { .. } => d,
            MoeLayerSpec::MesMoe { half_tpr, .. } => d + if half_tpr { d / 2 } else { d },
        };
        let do_proj = backend::rmsnorm_backward(&tp.o_proj, &self.post_norm1.w, &dx_mid, &mut self.post_norm1.g, rows, d, 1e-6);
        let dy_comb = backend::linear_backward(&do_proj, &tp.y_comb, &self.o_w.w, &mut self.o_w.g, rows, o_in_d, d);

        let dh1 = match (&self.spec, &tp.mixer_tape) {
            (
                MoeLayerSpec::Swa { window },
                MoeMixerTape::Swa { q_pre, k_pre, v_pre, q_attn, k_attn, o_attn, lse },
            ) => {
                let (mut dq, mut dk, dv) = backend::online_sdpa_backward_batched(
                    q_attn, k_attn, v_pre, o_attn, &dy_comb, lse, batch, seq_len, n_heads, hd, Some(*window),
                );
                backend::rope_qk_backward_inplace_batched(&mut dq, &mut dk, batch, seq_len, n_heads, hd, 0, 10000.0);
                let qn = self.swa_qn.as_mut().unwrap();
                let kn = self.swa_kn.as_mut().unwrap();
                let dq_pre = backend::rmsnorm_backward(q_pre, &qn.w, &dq, &mut qn.g, rows * n_heads, hd, 1e-6);
                let dk_pre = backend::rmsnorm_backward(k_pre, &kn.w, &dk, &mut kn.g, rows * n_heads, hd, 1e-6);
                let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv, rows, d);
                let sw = self.swa_qkv.as_mut().unwrap();
                backend::linear_backward(&dqkv, &tp.h1, &sw.w, &mut sw.g, rows, d, 3 * d)
            }
            (
                MoeLayerSpec::MesMoe { chunk_kv, topk_tpr, use_kv_qaks, use_tpr_bank, .. },
                MoeMixerTape::MesMoe {
                    d_kv, h_kv, hd_kv, d_tpr, h_tpr,
                    q_pre_kv, k_pre_kv, v_pre_kv, q_norm_kv, k_norm_kv, k_eff_kv, k_inv_kv, gv_kv,
                    gloc_kv, gglb_kv, o_swa_kv, lse_swa_kv, o_lm_kv, lse_lm_kv, mes_tape, y_kv,
                    r1, r1_inv, r2, r2_inv, r1_sh, r1_sh_inv, gv_tpr, q1, q1_inv, q2, q2_inv,
                    f, gamma, beta_tpr_raw, s_ckpt_tpr, surp_tpr, alpha_tpr, bank_tape_tpr, y_tpr, ro,
                },
            ) => {
                // First split dy_comb into (dy_kv, dy_tpr) on GPU using forward router gates
                let (dy_kv_buf, dy_tpr_buf) = backend::moe4_split_dy(&dy_comb, &ro.probs4, rows, *d_kv, *h_kv, *d_tpr);

                // Backward through MESKV #0 + #1
                let k_kv_ref = k_eff_kv.as_ref().unwrap_or(k_norm_kv);
                let (o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                    o_swa_kv, lse_swa_kv, o_lm_kv, lse_lm_kv, gloc_kv, gglb_kv, &dy_kv_buf,
                    batch, seq_len, *h_kv, *hd_kv,
                );
                let (dq_swa, mut dk_eff_kv_g, mut dv_kv_g) = backend::online_sdpa_backward_batched(
                    q_norm_kv, k_kv_ref, v_pre_kv, &o_union, &do_swa, lse_swa_kv,
                    batch, seq_len, *h_kv, *hd_kv, Some(*chunk_kv),
                );
                let (dq_mes, dbeta_kv_routed) = backend::mes_kv_bwd(
                    q_norm_kv, k_kv_ref, v_pre_kv, &ro.beta_kv_routed, mes_tape,
                    &o_union, &do_lm, lse_lm_kv, &mut dk_eff_kv_g, &mut dv_kv_g,
                    batch, seq_len, *h_kv, *hd_kv,
                );
                let mut dq_norm_kv_g = backend::axpy(&dq_swa, &dq_mes, 1.0);

                // Backward through MESTPR (3D Bank) OR Pure DTPR-H #0 + #1
                let (mut dr1_eff_g, mut dr2_g, mut dq1_g, mut dq2_g, mut df_g, dgam_g, dbeta_tpr_raw) =
                    backend::tri_delta_tpr_bwd(
                        r1_sh, r2, q1, q2, f, gamma, beta_tpr_raw, s_ckpt_tpr,
                        &dy_tpr_buf, batch, seq_len, *h_tpr,
                    );
                let dalpha_tpr_opt = if *use_tpr_bank {
                    let ts_p = self.tpr_tau_surp.as_mut().unwrap();
                    let tm_p = self.tpr_tau_merge.as_mut().unwrap();
                    Some(backend::kron_overflow_v2_bwd_accum(
                        bank_tape_tpr.as_ref().unwrap(),
                        r1_sh,
                        r2,
                        f,
                        surp_tpr.as_ref().unwrap(),
                        Some(&ts_p.w),
                        Some(&tm_p.w),
                        q1,
                        q2,
                        alpha_tpr.as_ref().unwrap(),
                        &dy_tpr_buf,
                        &mut dr1_eff_g,
                        &mut dr2_g,
                        &mut dq1_g,
                        &mut dq2_g,
                        &mut df_g,
                        Some(&mut ts_p.g),
                        Some(&mut tm_p.g),
                        -20.0,
                        -20.0,
                        -2.0,
                        2,
                        batch,
                        seq_len,
                        *h_tpr,
                    ))
                } else {
                    None
                };

                // Backward through 4-Expert Key-Query Aligned CUDA Router
                let r_bfam = self.r_bfam.as_mut().unwrap();
                let r_wkvs = self.r_wkv_sh.as_mut().unwrap();
                let r_wtprs = self.r_wtpr_sh.as_mut().unwrap();
                let dz_fam = backend::moe4_router_bwd(
                    &dy_comb,
                    y_kv,
                    y_tpr,
                    &ro.probs4,
                    k_kv_ref,
                    q_norm_kv,
                    q1,
                    &dbeta_kv_routed,
                    &r_wkvs.w,
                    &r_wtprs.w,
                    &mut r_bfam.g,
                    &mut r_wkvs.g,
                    &mut r_wtprs.g,
                    &mut dq_norm_kv_g,
                    &mut dk_eff_kv_g,
                    &mut dq1_g,
                    rows,
                    *d_kv,
                    *h_kv,
                    *d_tpr,
                );
                let r_wfam = self.r_wfam.as_mut().unwrap();
                let dh1_router = backend::linear_backward(&dz_fam, &tp.h1, &r_wfam.w, &mut r_wfam.g, rows, d, 1);

                // Finish KV QAKS + RMSNorm + QKV linear backward
                let mut dh1_kv_qaks = None;
                let dk_norm_kv_g = if *use_kv_qaks {
                    let wq = self.kv_qaks.as_mut().unwrap();
                    let (dkn, dgv) = backend::ds11_qaks_swiglu_bwd_accum(
                        k_norm_kv,
                        q_norm_kv,
                        k_eff_kv.as_ref().unwrap(),
                        k_inv_kv.as_ref().unwrap(),
                        gv_kv.as_ref().unwrap(),
                        &dk_eff_kv_g,
                        &mut dq_norm_kv_g,
                        batch,
                        seq_len,
                        *h_kv,
                        *hd_kv,
                    );
                    dh1_kv_qaks = Some(backend::linear_backward(&dgv, &tp.h1, &wq.w, &mut wq.g, rows, d, 2 * *h_kv));
                    dkn
                } else {
                    dk_eff_kv_g
                };
                let qn_kv = self.kv_qn.as_mut().unwrap();
                let kn_kv = self.kv_kn.as_mut().unwrap();
                let dq_pre_kv_g = backend::rmsnorm_backward(q_pre_kv, &qn_kv.w, &dq_norm_kv_g, &mut qn_kv.g, rows * *h_kv, *hd_kv, 1e-6);
                let dk_pre_kv_g = backend::rmsnorm_backward(k_pre_kv, &kn_kv.w, &dk_norm_kv_g, &mut kn_kv.g, rows * *h_kv, *hd_kv, 1e-6);
                let dqkv_kv_g = backend::qkv_merge(&dq_pre_kv_g, &dk_pre_kv_g, &dv_kv_g, rows, *d_kv);
                let wqkv_kv = self.kv_qkv.as_mut().unwrap();
                let mut dh1_acc = backend::linear_backward(&dqkv_kv_g, &tp.h1, &wqkv_kv.w, &mut wqkv_kv.g, rows, d, 3 * *d_kv);

                let wb_kv = self.kv_beta.as_mut().unwrap();
                let dh1_bkv = backend::linear_backward(&dbeta_kv_routed, &tp.h1, &wb_kv.w, &mut wb_kv.g, rows, d, *h_kv);
                let wgl = self.kv_gloc.as_mut().unwrap();
                let dh1_gl = backend::linear_backward(&dgloc, &tp.h1, &wgl.w, &mut wgl.g, rows, d, *h_kv);
                let wgg = self.kv_gglb.as_mut().unwrap();
                let dh1_gg = backend::linear_backward(&dgglb, &tp.h1, &wgg.w, &mut wgg.g, rows, d, *h_kv);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_bkv, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_gl, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_gg, 1.0);
                if let Some(ref dhq) = dh1_kv_qaks {
                    dh1_acc = backend::axpy(&dh1_acc, dhq, 1.0);
                }

                // Finish TPR QAKS + Prep + Linear backward
                let (dr1_n, dgv_tpr) = backend::qaks_swiglu_bwd_accum(
                    r1, q1, r1_sh, r1_sh_inv, gv_tpr, None, &dr1_eff_g, &mut dq1_g, None, batch, seq_len, *h_tpr,
                );
                let (dproj_tpr, dgates_tpr) = backend::tpr_prep_bwd(
                    r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, gamma, beta_tpr_raw,
                    &dr1_n, &dr2_g, &dq1_g, &dq2_g, &df_g, &dgam_g, &dbeta_tpr_raw,
                    rows, *h_tpr, 1, *topk_tpr,
                );
                let w_tm = self.tpr_main.as_mut().unwrap();
                let dh1_tm = backend::linear_backward(&dproj_tpr, &tp.h1, &w_tm.w, &mut w_tm.g, rows, d, 5 * *d_tpr);
                let w_tg = self.tpr_gates.as_mut().unwrap();
                let dh1_tg = backend::linear_backward(&dgates_tpr, &tp.h1, &w_tg.w, &mut w_tg.g, rows, d, 2 * *h_tpr);
                let w_tq = self.tpr_qaks.as_mut().unwrap();
                let dh1_tq = backend::linear_backward(&dgv_tpr, &tp.h1, &w_tq.w, &mut w_tq.g, rows, d, 2 * *h_tpr);

                dh1_acc = backend::axpy(&dh1_acc, &dh1_tm, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_tg, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_tq, 1.0);
                if let Some(ref dalpha_tpr) = dalpha_tpr_opt {
                    let w_ta = self.tpr_alpha.as_mut().unwrap();
                    let dh1_ta = backend::linear_backward(dalpha_tpr, &tp.h1, &w_ta.w, &mut w_ta.g, rows, d, *h_tpr);
                    dh1_acc = backend::axpy(&dh1_acc, &dh1_ta, 1.0);
                }
                backend::axpy(&dh1_acc, &dh1_router, 1.0)
            }
            _ => unreachable!(),
        };

        let dx_in_n = backend::rmsnorm_backward(&tp.x_in, &self.norm1.w, &dh1, &mut self.norm1.g, rows, d, 1e-6);
        backend::axpy(&dx_mid, &dx_in_n, 1.0)
    }
}

// =============================================================================
// Tied-Key Shared-Bank Looped 4-Expert Memory MoE Core (`LoopedMesMoeCore`)
// =============================================================================
//
// Combines Galois's `Shared-Bank Looped MES-KV` (`mes_kv_fwd_shared` + `mes_kv_readonly_fwd`)
// with our 4-Expert Key-Query Aligned Router (`[MESKV #0, MESKV #1, FastWeight/TPR #0, #1]`)
// and Tied-Key `W_q` invariance so multi-hop reasoning extrapolates zero-shot to arbitrary Z!

#[derive(Clone, Copy)]
pub struct LoopedMoeConfig {
    pub z_steps: usize,
    pub chunk_kv: usize,
    pub cap_kv: usize,
    pub tau_kv: f32,
}

struct LoopedMesMoeCore {
    cfg: LoopedMoeConfig,
    norm_mem: MoeParam,
    // Tied W_q for MESKV #0,#1 [d, d_kv] and FastWeight/TPR #0,#1 [d, d_fw]
    w_q_kv: MoeParam,
    w_v_kv: MoeParam,
    theta_kv: MoeParam,
    w_beta_kv: MoeParam,
    gloc_z: MoeParam,
    gglb_z: MoeParam,
    norm_out_kv: MoeParam,

    w_q_fw: MoeParam,
    w_v_fw: MoeParam,
    theta_fw: MoeParam,
    b_a_fw: MoeParam,
    b_b_fw: MoeParam,
    norm_out_fw: MoeParam,

    // 4-Expert Key-Query Aligned Router inside Looped Core
    r_wfam: MoeParam,
    r_bfam: MoeParam,
    r_wkv_sh: MoeParam,
    r_wfw_sh: MoeParam,

    // Stationary gated step update (no step embedding!)
    norm_z: MoeParam,
    w_uh: MoeParam,
    w_ur: MoeParam,
    b_u: MoeParam,
    w_r: MoeParam,
    w_post: MoeParam,
    post_norm_z: MoeParam,
}

struct LoopedStepTape {
    h_in: Buf,
    hz: Buf,
    q_raw_kv: Buf,
    q_kv: Buf,
    q_raw_fw: Buf,
    q_fw: Buf,
    o_swa: Buf,
    lse_swa: Buf,
    o_ro: Buf,
    lse_ro: Buf,
    y_kv_raw: Buf,
    y_kv_n: Buf,
    df_out: DeltaFlowV11Out,
    y_fw_n: Buf,
    p_kv: Vec<f32>,
    s_kv0_r: Vec<f32>,
    s_fw0_r: Vec<f32>,
    uq_kv: Vec<f32>,
    uq_fw: Vec<f32>,
    r_routed: Buf,
    u_gate: Buf,
    r_proj: Buf,
}

struct LoopedMoeTape {
    batch: usize,
    seq_len: usize,
    d_kv: usize,
    h_kv: usize,
    hd_kv: usize,
    d_fw: usize,
    h_fw: usize,
    hd_fw: usize,
    h0: Buf,
    hz0: Buf,
    k_raw_kv0: Buf,
    k_norm_kv0: Buf,
    k_eff_kv0: Buf,
    k_inv_kv0: Buf,
    v_kv0: Buf,
    beta_kv_raw: Buf,
    beta_kv_routed: Buf,
    s_kv0_w: Vec<f32>,
    uk_kv_w: Vec<f32>,
    shared_kv: MesKvSharedTape,
    gloc_bcast: Buf,
    gglb_bcast: Buf,
    k_raw_fw0: Buf,
    k_norm_fw0: Buf,
    k_eff_fw0: Buf,
    k_inv_fw0: Buf,
    v_fw0: Buf,
    al_fw: Buf,
    be_fw_raw: Buf,
    be_fw_routed: Buf,
    s_fw0_w: Vec<f32>,
    uk_fw_w: Vec<f32>,
    steps: Vec<LoopedStepTape>,
    h_final: Buf,
    z_proj: Buf,
}

impl LoopedMesMoeCore {
    fn new(cfg: LoopedMoeConfig, d: usize, rng: &mut Rng) -> Self {
        let d_kv = d / 2;
        let hd_kv = 32usize;
        let h_kv = d_kv / hd_kv; // e.g., d=128 -> h_kv=2; d=256 -> h_kv=4
        let d_fw = d / 2;
        let hd_fw = 32usize;
        let h_fw = d_fw / hd_fw;
        let std_d = 1.0 / (d as f32).sqrt();
        let std_ke = 1.0 / ((d_kv / 2) as f32).sqrt();

        Self {
            cfg,
            norm_mem: MoeParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            w_q_kv: MoeParam::new(rng.normal_buf(d * d_kv, std_d), 1.0, 1.5),
            w_v_kv: MoeParam::new(rng.normal_buf(d * d_kv, std_d), 1.0, 1.5),
            theta_kv: MoeParam::new(Buf::from_slice(&vec![2.8f32; h_kv]), 0.0, 3.0),
            w_beta_kv: MoeParam::new(rng.normal_buf(d * h_kv, 0.1 * std_d), 1.0, 1.0),
            gloc_z: MoeParam::new(Buf::from_slice(&vec![0.5f32; h_kv]), 0.0, 1.0),
            gglb_z: MoeParam::new(Buf::from_slice(&vec![0.5f32; h_kv]), 0.0, 1.0),
            norm_out_kv: MoeParam::new(Buf::from_slice(&vec![1.0; d_kv]), 0.0, 1.0),

            w_q_fw: MoeParam::new(rng.normal_buf(d * d_fw, std_d), 1.0, 1.5),
            w_v_fw: MoeParam::new(rng.normal_buf(d * d_fw, std_d), 1.0, 1.5),
            theta_fw: MoeParam::new(Buf::from_slice(&vec![2.8f32; h_fw]), 0.0, 3.0),
            b_a_fw: MoeParam::new(Buf::from_slice(&vec![4.2f32; h_fw]), 0.0, 1.0),
            b_b_fw: MoeParam::new(Buf::from_slice(&vec![0.0f32; h_fw]), 0.0, 1.0),
            norm_out_fw: MoeParam::new(Buf::from_slice(&vec![1.0; d_fw]), 0.0, 1.0),

            r_wfam: MoeParam::new(rng.normal_buf(d, 0.2 * std_d), 0.0, 2.0),
            r_bfam: MoeParam::new(Buf::from_slice(&[0.0f32]), 0.0, 2.0),
            r_wkv_sh: MoeParam::new(rng.normal_buf(d_kv / 2, 0.5 * std_ke), 0.0, 2.0),
            r_wfw_sh: MoeParam::new(rng.normal_buf(d_fw / 2, 0.5 * std_ke), 0.0, 2.0),

            norm_z: MoeParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            w_uh: MoeParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            w_ur: MoeParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            b_u: MoeParam::new(Buf::from_slice(&vec![0.5f32; d]), 0.0, 1.0),
            w_r: MoeParam::new(rng.normal_buf(d * d, std_d), 1.0, 1.0),
            w_post: MoeParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            post_norm_z: MoeParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
        }
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a MoeParam>) {
        out.extend([
            &self.norm_mem, &self.w_q_kv, &self.w_v_kv, &self.theta_kv, &self.w_beta_kv,
            &self.gloc_z, &self.gglb_z, &self.norm_out_kv,
            &self.w_q_fw, &self.w_v_fw, &self.theta_fw, &self.b_a_fw, &self.b_b_fw, &self.norm_out_fw,
            &self.r_wfam, &self.r_bfam, &self.r_wkv_sh, &self.r_wfw_sh,
            &self.norm_z, &self.w_uh, &self.w_ur, &self.b_u, &self.w_r, &self.w_post, &self.post_norm_z,
        ]);
    }

    fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut MoeParam>) {
        out.extend([
            &mut self.norm_mem, &mut self.w_q_kv, &mut self.w_v_kv, &mut self.theta_kv, &mut self.w_beta_kv,
            &mut self.gloc_z, &mut self.gglb_z, &mut self.norm_out_kv,
            &mut self.w_q_fw, &mut self.w_v_fw, &mut self.theta_fw, &mut self.b_a_fw, &mut self.b_b_fw, &mut self.norm_out_fw,
            &mut self.r_wfam, &mut self.r_bfam, &mut self.r_wkv_sh, &mut self.r_wfw_sh,
            &mut self.norm_z, &mut self.w_uh, &mut self.w_ur, &mut self.b_u, &mut self.w_r, &mut self.w_post, &mut self.post_norm_z,
        ]);
    }

    fn forward(
        &self,
        h0: &Buf,
        batch: usize,
        seq_len: usize,
        d: usize,
        z_override: Option<usize>,
        keep_tape: bool,
    ) -> (Buf, Option<LoopedMoeTape>) {
        let z_steps = z_override.unwrap_or(self.cfg.z_steps);
        if z_steps == 0 {
            return (clone_buf(h0), None);
        }
        let rows = batch * seq_len;
        let d_kv = d / 2;
        let hd_kv = 32usize;
        let h_kv = d_kv / hd_kv;
        let d_ke = d_kv / 2;
        let d_fw = d / 2;
        let hd_fw = 32usize;
        let h_fw = d_fw / hd_fw;
        let d_fe = d_fw / 2;
        let ug = unit_l2_gamma(32);

        // Loop 0: Write & Snapshot immutable causal 4-Expert states `[MESKV #0, MESKV #1, FW #0, FW #1]`
        let hz0 = backend::rmsnorm(h0, &self.norm_mem.w, rows, d, 1e-6);
        let k_raw_kv0 = backend::linear(&hz0, &self.w_q_kv.w, rows, d, d_kv);
        let k_norm_kv0 = backend::rmsnorm(&k_raw_kv0, &ug, rows * h_kv, hd_kv, 1e-6);
        let (k_eff_kv0, k_inv_kv0) = backend::ds11_qaks_shift_fwd(
            &k_norm_kv0, &k_norm_kv0, &self.theta_kv.w, batch, seq_len, h_kv, hd_kv,
        );
        let v_kv0 = backend::linear(&hz0, &self.w_v_kv.w, rows, d, d_kv);
        let beta_kv_raw = backend::linear(&hz0, &self.w_beta_kv.w, rows, d, h_kv);

        let k_raw_fw0 = backend::linear(&hz0, &self.w_q_fw.w, rows, d, d_fw);
        let k_norm_fw0 = backend::rmsnorm(&k_raw_fw0, &ug, rows * h_fw, hd_fw, 1e-6);
        let (k_eff_fw0, k_inv_fw0) = backend::ds11_qaks_shift_fwd(
            &k_norm_fw0, &k_norm_fw0, &self.theta_fw.w, batch, seq_len, h_fw, hd_fw,
        );
        let v_fw0 = backend::linear(&hz0, &self.w_v_fw.w, rows, d, d_fw);
        let zeros_fw = Buf::zeros(rows * h_fw);
        let al_fw = backend::sigmoid_bias(&zeros_fw, &self.b_a_fw.w, rows, h_fw);
        let be_fw_raw = backend::sigmoid_bias(&zeros_fw, &self.b_b_fw.w, rows, h_fw);

        // Key-Aligned Write Shard Routing for Loop 0
        let kv_k_v = k_eff_kv0.to_vec();
        let fw_k_v = k_eff_fw0.to_vec();
        let bkv_v = beta_kv_raw.to_vec();
        let bfw_v = be_fw_raw.to_vec();
        let wks = self.r_wkv_sh.w.to_vec();
        let wfs = self.r_wfw_sh.w.to_vec();

        let mut s_kv0_w = Vec::with_capacity(rows);
        let mut uk_kv_w = vec![0.0f32; rows * d_ke];
        let mut beta_kv_routed_v = vec![0.0f32; rows * h_kv];
        let mut s_fw0_w = Vec::with_capacity(rows);
        let mut uk_fw_w = vec![0.0f32; rows * d_fe];
        let mut be_fw_routed_v = vec![0.0f32; rows * h_fw];

        for n in 0..rows {
            let mut dkw = 0.0f32;
            for j in 0..d_ke {
                let u = kv_k_v[n * d_kv + j] + kv_k_v[n * d_kv + d_ke + j];
                uk_kv_w[n * d_ke + j] = u;
                dkw += u * wks[j];
            }
            let skw = 1.0 / (1.0 + (-dkw).exp());
            s_kv0_w.push(skw);
            let sh0 = GAMMA_SHARD_KV * (2.0 * skw - 1.0);
            for h in 0..(h_kv / 2) {
                beta_kv_routed_v[n * h_kv + h] = bkv_v[n * h_kv + h] + sh0;
            }
            for h in (h_kv / 2)..h_kv {
                beta_kv_routed_v[n * h_kv + h] = bkv_v[n * h_kv + h] - sh0;
            }

            let mut dfw = 0.0f32;
            for j in 0..d_fe {
                let u = fw_k_v[n * d_fw + j] + fw_k_v[n * d_fw + d_fe + j];
                uk_fw_w[n * d_fe + j] = u;
                dfw += u * wfs[j];
            }
            let sfw = 1.0 / (1.0 + (-dfw).exp());
            s_fw0_w.push(sfw);
            let sc0 = 0.5 + 0.5 * sfw;
            let sc1 = 0.5 + 0.5 * (1.0 - sfw);
            for h in 0..(h_fw / 2) {
                be_fw_routed_v[n * h_fw + h] = bfw_v[n * h_fw + h] * sc0;
            }
            for h in (h_fw / 2)..h_fw {
                be_fw_routed_v[n * h_fw + h] = bfw_v[n * h_fw + h] * sc1;
            }
        }
        let beta_kv_routed = Buf::from_slice(&beta_kv_routed_v);
        let be_fw_routed = Buf::from_slice(&be_fw_routed_v);

        let (shared_kv, _o0, _lse0) = backend::mes_kv_fwd_shared(
            &k_norm_kv0,
            &k_eff_kv0,
            &v_kv0,
            &beta_kv_routed,
            batch,
            seq_len,
            h_kv,
            hd_kv,
            self.cfg.chunk_kv,
            self.cfg.cap_kv,
            self.cfg.tau_kv,
        );

        let gl_v = self.gloc_z.w.to_vec();
        let gg_v = self.gglb_z.w.to_vec();
        let mut gl_b = vec![0.0f32; rows * h_kv];
        let mut gg_b = vec![0.0f32; rows * h_kv];
        for n in 0..rows {
            for h in 0..h_kv {
                gl_b[n * h_kv + h] = gl_v[h];
                gg_b[n * h_kv + h] = gg_v[h];
            }
        }
        let gloc_bcast = Buf::from_slice(&gl_b);
        let gglb_bcast = Buf::from_slice(&gg_b);

        // Loops z = 1..=z_steps: Stationary Tied-Key Read-Only 4-Expert Routed Hops
        let mut h_cur = clone_buf(h0);
        let mut steps = if keep_tape { Vec::with_capacity(z_steps) } else { Vec::new() };
        let bf0 = self.r_bfam.w.to_vec()[0];

        for _z in 1..=z_steps {
            let h_in = clone_buf(&h_cur);
            let hz = backend::rmsnorm(&h_in, &self.norm_z.w, rows, d, 1e-6);

            let q_raw_kv = backend::linear(&hz, &self.w_q_kv.w, rows, d, d_kv);
            let q_kv = backend::rmsnorm(&q_raw_kv, &ug, rows * h_kv, hd_kv, 1e-6);
            let q_raw_fw = backend::linear(&hz, &self.w_q_fw.w, rows, d, d_fw);
            let q_fw = backend::rmsnorm(&q_raw_fw, &ug, rows * h_fw, hd_fw, 1e-6);

            // Read-Only MESKV #0 + #1 (intra-chunk window + cross-chunk BF16 snapshot bank)
            let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(
                &q_kv, &k_eff_kv0, &v_kv0, batch, seq_len, h_kv, hd_kv, Some(self.cfg.chunk_kv),
            );
            let (o_ro, lse_ro) = backend::mes_kv_readonly_fwd(
                &q_kv, &shared_kv, batch, seq_len, h_kv, hd_kv,
            );
            let y_kv_raw = backend::mes_lse_merge_fwd(
                &o_swa, &lse_swa, &o_ro, &lse_ro, &gloc_bcast, &gglb_bcast,
                batch, seq_len, h_kv, hd_kv,
            );
            let y_kv_n = backend::rmsnorm(&y_kv_raw, &self.norm_out_kv.w, rows, d_kv, 1e-6);

            // Read-Only FastWeight/TPR #0 + #1
            let df_out = backend::ds11_deltaflow_fwd(
                &q_fw, &k_eff_fw0, &v_fw0, &al_fw, &be_fw_routed, None, None, batch, seq_len, h_fw, hd_fw,
            );
            let y_fw_n = backend::rmsnorm(&df_out.out, &self.norm_out_fw.w, rows, d_fw, 1e-6);

            // 4-Expert Readout Routing at Hop z
            let z_fam_v = backend::linear(&hz, &self.r_wfam.w, rows, d, 1).to_vec();
            let qkv_v = q_kv.to_vec();
            let qfw_v = q_fw.to_vec();
            let yk_v = y_kv_n.to_vec();
            let yf_v = y_fw_n.to_vec();

            let mut p_kv = Vec::with_capacity(rows);
            let mut s_kv0_r = Vec::with_capacity(rows);
            let mut s_fw0_r = Vec::with_capacity(rows);
            let mut uq_kv = vec![0.0f32; rows * d_ke];
            let mut uq_fw = vec![0.0f32; rows * d_fe];
            let mut r_routed_v = vec![0.0f32; rows * d];

            for n in 0..rows {
                let pk = 1.0 / (1.0 + (-(z_fam_v[n] + bf0)).exp());
                let pt = 1.0 - pk;
                p_kv.push(pk);

                let mut dqr = 0.0f32;
                for j in 0..d_ke {
                    let u = qkv_v[n * d_kv + j] + qkv_v[n * d_kv + d_ke + j];
                    uq_kv[n * d_ke + j] = u;
                    dqr += u * wks[j];
                }
                let skr = 1.0 / (1.0 + (-dqr).exp());
                s_kv0_r.push(skr);

                let mut dfr = 0.0f32;
                for j in 0..d_fe {
                    let u = qfw_v[n * d_fw + j] + qfw_v[n * d_fw + d_fe + j];
                    uq_fw[n * d_fe + j] = u;
                    dfr += u * wfs[j];
                }
                let sfr = 1.0 / (1.0 + (-dfr).exp());
                s_fw0_r.push(sfr);

                let g0 = 4.0 * pk * skr;
                let g1 = 4.0 * pk * (1.0 - skr);
                let g2 = 4.0 * pt * sfr;
                let g3 = 4.0 * pt * (1.0 - sfr);
                for j in 0..d_ke {
                    r_routed_v[n * d + j] = g0 * yk_v[n * d_kv + j];
                    r_routed_v[n * d + d_ke + j] = g1 * yk_v[n * d_kv + d_ke + j];
                }
                for j in 0..d_fe {
                    r_routed_v[n * d + d_kv + j] = g2 * yf_v[n * d_fw + j];
                    r_routed_v[n * d + d_kv + d_fe + j] = g3 * yf_v[n * d_fw + d_fe + j];
                }
            }
            let r_routed = Buf::from_slice(&r_routed_v);

            let uh = backend::linear(&h_in, &self.w_uh.w, rows, d, d);
            let ur = backend::linear(&r_routed, &self.w_ur.w, rows, d, d);
            let u_pre = backend::axpy(&uh, &ur, 1.0);
            let u_gate = backend::sigmoid_bias(&u_pre, &self.b_u.w, rows, d);
            let r_proj = backend::linear(&r_routed, &self.w_r.w, rows, d, d);

            let hp = h_in.to_vec();
            let rp = r_proj.to_vec();
            let ug_v = u_gate.to_vec();
            let hn: Vec<f32> = hp
                .iter()
                .zip(rp.iter())
                .zip(ug_v.iter())
                .map(|((&h, &r), &u)| (1.0 - u) * h + u * r)
                .collect();
            h_cur = Buf::from_slice(&hn);

            if keep_tape {
                steps.push(LoopedStepTape {
                    h_in, hz, q_raw_kv, q_kv, q_raw_fw, q_fw,
                    o_swa, lse_swa, o_ro, lse_ro, y_kv_raw, y_kv_n,
                    df_out, y_fw_n, p_kv, s_kv0_r, s_fw0_r, uq_kv, uq_fw,
                    r_routed, u_gate, r_proj,
                });
            }
        }

        let z_proj = backend::linear(&h_cur, &self.w_post.w, rows, d, d);
        let z_sand = backend::rmsnorm(&z_proj, &self.post_norm_z.w, rows, d, 1e-6);
        let x_out = backend::axpy(h0, &z_sand, 1.0);

        let tape = if keep_tape {
            Some(LoopedMoeTape {
                batch, seq_len, d_kv, h_kv, hd_kv, d_fw, h_fw, hd_fw,
                h0: clone_buf(h0), hz0,
                k_raw_kv0, k_norm_kv0, k_eff_kv0, k_inv_kv0, v_kv0,
                beta_kv_raw, beta_kv_routed, s_kv0_w, uk_kv_w, shared_kv,
                gloc_bcast, gglb_bcast,
                k_raw_fw0, k_norm_fw0, k_eff_fw0, k_inv_fw0, v_fw0,
                al_fw, be_fw_raw, be_fw_routed, s_fw0_w, uk_fw_w,
                steps, h_final: h_cur, z_proj,
            })
        } else {
            None
        };
        (x_out, tape)
    }

    fn backward(&mut self, dx_out: &Buf, tp: &LoopedMoeTape, d: usize) -> Buf {
        let batch = tp.batch;
        let seq_len = tp.seq_len;
        let rows = batch * seq_len;
        let d_kv = tp.d_kv;
        let h_kv = tp.h_kv;
        let hd_kv = tp.hd_kv;
        let d_ke = d_kv / 2;
        let d_fw = tp.d_fw;
        let h_fw = tp.h_fw;
        let hd_fw = tp.hd_fw;
        let d_fe = d_fw / 2;
        let ug = unit_l2_gamma(32);

        let dz_proj = backend::rmsnorm_backward(
            &tp.z_proj, &self.post_norm_z.w, dx_out, &mut self.post_norm_z.g, rows, d, 1e-6,
        );
        let mut dh = backend::linear_backward(&dz_proj, &tp.h_final, &self.w_post.w, &mut self.w_post.g, rows, d, d);

        let n_chunks = tp.shared_kv.n_chunks;
        let mut ext_gk_acc = Buf::zeros(n_chunks * batch * h_kv * self.cfg.cap_kv * hd_kv);
        let mut ext_gv_acc = Buf::zeros(n_chunks * batch * h_kv * self.cfg.cap_kv * hd_kv);
        let mut dk_eff_kv0_acc = Buf::zeros(rows * d_kv);
        let mut dv_kv0_acc = Buf::zeros(rows * d_kv);
        let mut dgloc_acc = vec![0.0f32; h_kv];
        let mut dgglb_acc = vec![0.0f32; h_kv];

        let mut dk_eff_fw0_acc = Buf::zeros(rows * d_fw);
        let mut dv_fw0_acc = Buf::zeros(rows * d_fw);
        let mut dal_fw_acc = Buf::zeros(rows * h_fw);
        let mut dbe_fw_routed_acc = Buf::zeros(rows * h_fw);

        for st in tp.steps.iter().rev() {
            // Gated lerp backward
            let hp = st.h_in.to_vec();
            let rp = st.r_proj.to_vec();
            let ug_v = st.u_gate.to_vec();
            let dy = dh.to_vec();
            let mut dh_lerp = Vec::with_capacity(rows * d);
            let mut dr_proj = Vec::with_capacity(rows * d);
            let mut du_gate = Vec::with_capacity(rows * d);
            for i in 0..(rows * d) {
                let g = dy[i];
                let u = ug_v[i];
                dh_lerp.push(g * (1.0 - u));
                dr_proj.push(g * u);
                du_gate.push(g * (rp[i] - hp[i]));
            }
            let dh_lerp = Buf::from_slice(&dh_lerp);
            let dr_proj = Buf::from_slice(&dr_proj);
            let du_gate = Buf::from_slice(&du_gate);

            let dr_from_p = backend::linear_backward(&dr_proj, &st.r_routed, &self.w_r.w, &mut self.w_r.g, rows, d, d);
            let du_pre = backend::sigmoid_bias_bwd(&st.u_gate, &du_gate, &mut self.b_u.g, rows, d);
            let dh_from_u = backend::linear_backward(&du_pre, &st.h_in, &self.w_uh.w, &mut self.w_uh.g, rows, d, d);
            let dr_from_u = backend::linear_backward(&du_pre, &st.r_routed, &self.w_ur.w, &mut self.w_ur.g, rows, d, d);
            let dr_routed = backend::axpy(&dr_from_p, &dr_from_u, 1.0);

            // 4-Expert Readout Router backward at Hop z
            let dr_v = dr_routed.to_vec();
            let yk_v = st.y_kv_n.to_vec();
            let yf_v = st.y_fw_n.to_vec();
            let wks = self.r_wkv_sh.w.to_vec();
            let wfs = self.r_wfw_sh.w.to_vec();
            let mut dw_ks = self.r_wkv_sh.g.to_vec();
            let mut dw_fs = self.r_wfw_sh.g.to_vec();

            let mut dy_kv_n = vec![0.0f32; rows * d_kv];
            let mut dy_fw_n = vec![0.0f32; rows * d_fw];
            let mut dz_fam_v = vec![0.0f32; rows];
            let mut db_fam_acc = 0.0f32;
            let mut dq_kv_extra = vec![0.0f32; rows * d_kv];
            let mut dq_fw_extra = vec![0.0f32; rows * d_fw];

            for n in 0..rows {
                let pk = st.p_kv[n];
                let pt = 1.0 - pk;
                let skr = st.s_kv0_r[n];
                let sfr = st.s_fw0_r[n];
                let g0 = 4.0 * pk * skr;
                let g1 = 4.0 * pk * (1.0 - skr);
                let g2 = 4.0 * pt * sfr;
                let g3 = 4.0 * pt * (1.0 - sfr);

                let mut dot0 = 0.0f32;
                let mut dot1 = 0.0f32;
                for j in 0..d_ke {
                    let dy0 = dr_v[n * d + j];
                    let dy1 = dr_v[n * d + d_ke + j];
                    dy_kv_n[n * d_kv + j] = g0 * dy0;
                    dy_kv_n[n * d_kv + d_ke + j] = g1 * dy1;
                    dot0 += dy0 * yk_v[n * d_kv + j];
                    dot1 += dy1 * yk_v[n * d_kv + d_ke + j];
                }
                let mut dot2 = 0.0f32;
                let mut dot3 = 0.0f32;
                for j in 0..d_fe {
                    let dy2 = dr_v[n * d + d_kv + j];
                    let dy3 = dr_v[n * d + d_kv + d_fe + j];
                    dy_fw_n[n * d_fw + j] = g2 * dy2;
                    dy_fw_n[n * d_fw + d_fe + j] = g3 * dy3;
                    dot2 += dy2 * yf_v[n * d_fw + j];
                    dot3 += dy3 * yf_v[n * d_fw + d_fe + j];
                }
                let dg0 = 4.0 * dot0;
                let dg1 = 4.0 * dot1;
                let dg2 = 4.0 * dot2;
                let dg3 = 4.0 * dot3;

                let dp_kv = dg0 * skr + dg1 * (1.0 - skr) - dg2 * sfr - dg3 * (1.0 - sfr);
                let dz_f = dp_kv * pk * pt;
                dz_fam_v[n] = dz_f;
                db_fam_acc += dz_f;

                let dz_kr = pk * (dg0 - dg1) * skr * (1.0 - skr);
                for j in 0..d_ke {
                    dw_ks[j] += dz_kr * st.uq_kv[n * d_ke + j];
                    let gq = dz_kr * wks[j];
                    dq_kv_extra[n * d_kv + j] += gq;
                    dq_kv_extra[n * d_kv + d_ke + j] += gq;
                }
                let dz_fr = pt * (dg2 - dg3) * sfr * (1.0 - sfr);
                for j in 0..d_fe {
                    dw_fs[j] += dz_fr * st.uq_fw[n * d_fe + j];
                    let gq = dz_fr * wfs[j];
                    dq_fw_extra[n * d_fw + j] += gq;
                    dq_fw_extra[n * d_fw + d_fe + j] += gq;
                }
            }
            let mut bf_g = self.r_bfam.g.to_vec();
            bf_g[0] += db_fam_acc;
            self.r_bfam.g = Buf::from_slice(&bf_g);
            self.r_wkv_sh.g = Buf::from_slice(&dw_ks);
            self.r_wfw_sh.g = Buf::from_slice(&dw_fs);

            let dhz_fam = backend::linear_backward(&Buf::from_slice(&dz_fam_v), &st.hz, &self.r_wfam.w, &mut self.r_wfam.g, rows, d, 1);

            // Backward through Read-Only MESKV #0 + #1
            let dy_kv_raw = backend::rmsnorm_backward(
                &st.y_kv_raw, &self.norm_out_kv.w, &Buf::from_slice(&dy_kv_n), &mut self.norm_out_kv.g, rows, d_kv, 1e-6,
            );
            let (o_union, do_swa, do_ro, dgloc_b, dgglb_b) = backend::mes_lse_merge_bwd(
                &st.o_swa, &st.lse_swa, &st.o_ro, &st.lse_ro, &tp.gloc_bcast, &tp.gglb_bcast,
                &dy_kv_raw, batch, seq_len, h_kv, hd_kv,
            );
            let dgl_v = dgloc_b.to_vec();
            let dgg_v = dgglb_b.to_vec();
            for n in 0..rows {
                for h in 0..h_kv {
                    dgloc_acc[h] += dgl_v[n * h_kv + h];
                    dgglb_acc[h] += dgg_v[n * h_kv + h];
                }
            }
            let (dq_swa, dk_swa, dv_swa) = backend::online_sdpa_backward_batched(
                &st.q_kv, &tp.k_eff_kv0, &tp.v_kv0, &o_union, &do_swa, &st.lse_swa,
                batch, seq_len, h_kv, hd_kv, Some(self.cfg.chunk_kv),
            );
            dk_eff_kv0_acc = backend::axpy(&dk_eff_kv0_acc, &dk_swa, 1.0);
            dv_kv0_acc = backend::axpy(&dv_kv0_acc, &dv_swa, 1.0);

            let dq_ro = backend::mes_kv_readonly_bwd(
                &st.q_kv, &tp.shared_kv, &o_union, &do_ro, &st.lse_ro,
                Some(&mut ext_gk_acc), Some(&mut ext_gv_acc),
                batch, seq_len, h_kv, hd_kv,
            );
            let mut dq_kv = backend::axpy(&dq_swa, &dq_ro, 1.0);
            dq_kv = backend::axpy(&dq_kv, &Buf::from_slice(&dq_kv_extra), 1.0);

            // Backward through Read-Only FastWeight/TPR #0 + #1
            let dy_fw_raw = backend::rmsnorm_backward(
                &st.df_out.out, &self.norm_out_fw.w, &Buf::from_slice(&dy_fw_n), &mut self.norm_out_fw.g, rows, d_fw, 1e-6,
            );
            let df_grads = backend::ds11_deltaflow_bwd(
                &st.q_fw, &tp.k_eff_fw0, &tp.v_fw0, &tp.al_fw, &tp.be_fw_routed,
                None, None, &st.df_out.s_ckpt, &st.df_out.res_norm,
                &dy_fw_raw, None, None, None, None, batch, seq_len, h_fw, hd_fw,
            );
            dk_eff_fw0_acc = backend::axpy(&dk_eff_fw0_acc, &df_grads.dk, 1.0);
            dv_fw0_acc = backend::axpy(&dv_fw0_acc, &df_grads.dv, 1.0);
            dal_fw_acc = backend::axpy(&dal_fw_acc, &df_grads.dalpha_sig, 1.0);
            dbe_fw_routed_acc = backend::axpy(&dbe_fw_routed_acc, &df_grads.dbeta_sig, 1.0);
            let dq_fw = backend::axpy(&df_grads.dq, &Buf::from_slice(&dq_fw_extra), 1.0);

            let mut dummy_g = Buf::zeros(32);
            let dq_raw_kv = backend::rmsnorm_backward(&st.q_raw_kv, &ug, &dq_kv, &mut dummy_g, rows * h_kv, hd_kv, 1e-6);
            let dhz_kv = backend::linear_backward(&dq_raw_kv, &st.hz, &self.w_q_kv.w, &mut self.w_q_kv.g, rows, d, d_kv);

            let dq_raw_fw = backend::rmsnorm_backward(&st.q_raw_fw, &ug, &dq_fw, &mut dummy_g, rows * h_fw, hd_fw, 1e-6);
            let dhz_fw = backend::linear_backward(&dq_raw_fw, &st.hz, &self.w_q_fw.w, &mut self.w_q_fw.g, rows, d, d_fw);

            let mut dhz = backend::axpy(&dhz_kv, &dhz_fw, 1.0);
            dhz = backend::axpy(&dhz, &dhz_fam, 1.0);
            let dh_from_q = backend::rmsnorm_backward(&st.h_in, &self.norm_z.w, &dhz, &mut self.norm_z.g, rows, d, 1e-6);

            dh = backend::axpy(&dh_lerp, &dh_from_u, 1.0);
            dh = backend::axpy(&dh, &dh_from_q, 1.0);
        }

        // Accumulate gloc_z, gglb_z
        {
            let mut glg = self.gloc_z.g.to_vec();
            let mut ggg = self.gglb_z.g.to_vec();
            for h in 0..h_kv {
                glg[h] += dgloc_acc[h];
                ggg[h] += dgglb_acc[h];
            }
            self.gloc_z.g = Buf::from_slice(&glg);
            self.gglb_z.g = Buf::from_slice(&ggg);
        }

        // Backward through Loop 0 Shared-Bank MES-KV write (`mes_kv_bwd_shared` with dout = 0, propagating ext_gk/ext_gv!)
        let zero_o = Buf::zeros(rows * d_kv);
        let zero_lse = Buf::zeros(batch * h_kv * seq_len);
        let (_dq_dummy, dbeta_kv_routed) = backend::mes_kv_bwd_shared(
            &tp.k_norm_kv0,
            &tp.k_eff_kv0,
            &tp.v_kv0,
            &tp.beta_kv_routed,
            &tp.shared_kv,
            Some(&ext_gk_acc),
            Some(&ext_gv_acc),
            &zero_o,
            &zero_o,
            &zero_lse,
            &mut dk_eff_kv0_acc,
            &mut dv_kv0_acc,
            batch,
            seq_len,
            h_kv,
            hd_kv,
        );

        // Backward through Loop 0 Write Shard Routing
        let db_kv_v = dbeta_kv_routed.to_vec();
        let db_fw_v = dbe_fw_routed_acc.to_vec();
        let bfw_raw_v = tp.be_fw_raw.to_vec();
        let wks = self.r_wkv_sh.w.to_vec();
        let wfs = self.r_wfw_sh.w.to_vec();
        let mut dw_ks = self.r_wkv_sh.g.to_vec();
        let mut dw_fs = self.r_wfw_sh.g.to_vec();
        let mut dk_kv_v = dk_eff_kv0_acc.to_vec();
        let mut dk_fw_v = dk_eff_fw0_acc.to_vec();
        let mut dbe_fw_raw_v = vec![0.0f32; rows * h_fw];

        for n in 0..rows {
            let skw = tp.s_kv0_w[n];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            for h in 0..(h_kv / 2) { s0 += db_kv_v[n * h_kv + h]; }
            for h in (h_kv / 2)..h_kv { s1 += db_kv_v[n * h_kv + h]; }
            let dz_kw = 2.0 * GAMMA_SHARD_KV * (s0 - s1) * skw * (1.0 - skw);
            for j in 0..d_ke {
                dw_ks[j] += dz_kw * tp.uk_kv_w[n * d_ke + j];
                let gk = dz_kw * wks[j];
                dk_kv_v[n * d_kv + j] += gk;
                dk_kv_v[n * d_kv + d_ke + j] += gk;
            }

            let sfw = tp.s_fw0_w[n];
            let sc0 = 0.5 + 0.5 * sfw;
            let sc1 = 0.5 + 0.5 * (1.0 - sfw);
            let mut dsfw = 0.0f32;
            for h in 0..(h_fw / 2) {
                let g = db_fw_v[n * h_fw + h];
                dbe_fw_raw_v[n * h_fw + h] = g * sc0;
                dsfw += g * bfw_raw_v[n * h_fw + h] * 0.5;
            }
            for h in (h_fw / 2)..h_fw {
                let g = db_fw_v[n * h_fw + h];
                dbe_fw_raw_v[n * h_fw + h] = g * sc1;
                dsfw -= g * bfw_raw_v[n * h_fw + h] * 0.5;
            }
            let dz_fw = dsfw * sfw * (1.0 - sfw);
            for j in 0..d_fe {
                dw_fs[j] += dz_fw * tp.uk_fw_w[n * d_fe + j];
                let gk = dz_fw * wfs[j];
                dk_fw_v[n * d_fw + j] += gk;
                dk_fw_v[n * d_fw + d_fe + j] += gk;
            }
        }
        self.r_wkv_sh.g = Buf::from_slice(&dw_ks);
        self.r_wfw_sh.g = Buf::from_slice(&dw_fs);
        dk_eff_kv0_acc = Buf::from_slice(&dk_kv_v);
        dk_eff_fw0_acc = Buf::from_slice(&dk_fw_v);

        let _ = backend::sigmoid_bias_bwd(&tp.al_fw, &dal_fw_acc, &mut self.b_a_fw.g, rows, h_fw);
        let _ = backend::sigmoid_bias_bwd(&tp.be_fw_raw, &Buf::from_slice(&dbe_fw_raw_v), &mut self.b_b_fw.g, rows, h_fw);

        let mut dkn_kv_q = Buf::zeros(rows * d_kv);
        let dkn_kv_k = backend::ds11_qaks_shift_bwd_accum(
            &tp.k_norm_kv0, &tp.k_norm_kv0, &tp.k_eff_kv0, &tp.k_inv_kv0,
            &self.theta_kv.w, &dk_eff_kv0_acc, &mut dkn_kv_q, &mut self.theta_kv.g,
            batch, seq_len, h_kv, hd_kv,
        );
        let dkn_kv = backend::axpy(&dkn_kv_k, &dkn_kv_q, 1.0);

        let mut dkn_fw_q = Buf::zeros(rows * d_fw);
        let dkn_fw_k = backend::ds11_qaks_shift_bwd_accum(
            &tp.k_norm_fw0, &tp.k_norm_fw0, &tp.k_eff_fw0, &tp.k_inv_fw0,
            &self.theta_fw.w, &dk_eff_fw0_acc, &mut dkn_fw_q, &mut self.theta_fw.g,
            batch, seq_len, h_fw, hd_fw,
        );
        let dkn_fw = backend::axpy(&dkn_fw_k, &dkn_fw_q, 1.0);

        let mut dummy_g = Buf::zeros(32);
        let dkr_kv = backend::rmsnorm_backward(&tp.k_raw_kv0, &ug, &dkn_kv, &mut dummy_g, rows * h_kv, hd_kv, 1e-6);
        let dkr_fw = backend::rmsnorm_backward(&tp.k_raw_fw0, &ug, &dkn_fw, &mut dummy_g, rows * h_fw, hd_fw, 1e-6);

        let mut dhz0 = backend::linear_backward(&dkr_kv, &tp.hz0, &self.w_q_kv.w, &mut self.w_q_kv.g, rows, d, d_kv);
        let dhz0_vk = backend::linear_backward(&dv_kv0_acc, &tp.hz0, &self.w_v_kv.w, &mut self.w_v_kv.g, rows, d, d_kv);
        let dhz0_bk = backend::linear_backward(&dbeta_kv_routed, &tp.hz0, &self.w_beta_kv.w, &mut self.w_beta_kv.g, rows, d, h_kv);
        let dhz0_kf = backend::linear_backward(&dkr_fw, &tp.hz0, &self.w_q_fw.w, &mut self.w_q_fw.g, rows, d, d_fw);
        let dhz0_vf = backend::linear_backward(&dv_fw0_acc, &tp.hz0, &self.w_v_fw.w, &mut self.w_v_fw.g, rows, d, d_fw);

        dhz0 = backend::axpy(&dhz0, &dhz0_vk, 1.0);
        dhz0 = backend::axpy(&dhz0, &dhz0_bk, 1.0);
        dhz0 = backend::axpy(&dhz0, &dhz0_kf, 1.0);
        dhz0 = backend::axpy(&dhz0, &dhz0_vf, 1.0);

        let dh0_mem = backend::rmsnorm_backward(&tp.h0, &self.norm_mem.w, &dhz0, &mut self.norm_mem.g, rows, d, 1e-6);
        let mut dh0 = backend::axpy(dx_out, &dh, 1.0);
        dh0 = backend::axpy(&dh0, &dh0_mem, 1.0);
        dh0
    }
}

// =============================================================================
// Full MesMoeLM Model (Supports Pure MesMoe, SWA + MesMoe Hybrid, & Looped-MesMoe)
// =============================================================================

pub struct MesMoeLM {
    pub in_vocab: usize,
    pub out_vocab: usize,
    pub dim: usize,
    pub n_heads: usize,
    emb: MoeParam,
    blocks: Vec<MesMoeBlock>,
    looped: Option<LoopedMesMoeCore>,
    norm_f: MoeParam,
    head_w: MoeParam,
}

pub struct MesMoeModelTape {
    block_tapes: Vec<MoeBlockTape>,
    looped_tape: Option<LoopedMoeTape>,
    x_pre_nf: Buf,
    x_f: Buf,
}

impl MesMoeLM {
    pub fn new(
        in_vocab: usize,
        out_vocab: usize,
        dim: usize,
        n_heads: usize,
        layers: &[(MoeLayerSpec, usize)],
        looped_cfg: Option<LoopedMoeConfig>,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let std_d = 1.0 / (dim as f32).sqrt();
        let n_layers = layers.len();
        let emb = MoeParam::new(rng.normal_buf(in_vocab * dim, 0.05), 1.0, 1.0);
        let mut blocks = Vec::with_capacity(n_layers);
        for &(spec, ffn_d) in layers {
            blocks.push(MesMoeBlock::new(spec, dim, n_heads, n_layers, ffn_d, &mut rng));
        }
        let looped = looped_cfg.map(|lc| LoopedMesMoeCore::new(lc, dim, &mut rng));
        let norm_f = MoeParam::new(Buf::from_slice(&vec![1.0; dim]), 0.0, 1.0);
        let head_w = MoeParam::new(rng.normal_buf(dim * out_vocab, std_d), 1.0, 1.0);
        Self { in_vocab, out_vocab, dim, n_heads, emb, blocks, looped, norm_f, head_w }
    }

    pub fn param_count(&self) -> usize {
        let mut ps = Vec::new();
        ps.push(&self.emb);
        for b in &self.blocks { b.collect_params(&mut ps); }
        if let Some(ref lp) = self.looped { lp.collect_params(&mut ps); }
        ps.push(&self.norm_f);
        ps.push(&self.head_w);
        ps.into_iter().map(|p| p.w.len()).sum()
    }

    pub fn o1_state_bytes_bf16(&self) -> usize {
        let d = self.dim;
        let mut bytes = 0usize;
        for b in &self.blocks {
            match b.spec {
                MoeLayerSpec::Swa { window } => {
                    bytes += 2 * window * d * 2;
                }
                MoeLayerSpec::MesMoe { chunk_kv, cap_kv, cap_tpr, use_tpr_bank, half_tpr, .. } => {
                    let d_kv = d;
                    let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 { 64 } else { 32 };
                    let h_kv = d_kv / hd_kv;
                    let d_tpr = if half_tpr { d / 2 } else { d };
                    let h_tpr = d_tpr / 16;
                    let kv_b = (2 * chunk_kv * d_kv + 2 * cap_kv * d_kv) * 2 + 2 * h_kv * cap_kv * 4;
                    let tpr_bank_b = if use_tpr_bank { h_tpr * cap_tpr * 48 } else { 0 };
                    let tpr_b = (h_tpr * 4096 + tpr_bank_b) * 2;
                    bytes += kv_b + tpr_b;
                }
            }
        }
        if let Some(ref lp) = self.looped {
            let d_kv = d / 2;
            let d_fw = d / 2;
            bytes += (2 * lp.cfg.chunk_kv * d_kv + 2 * lp.cfg.cap_kv * d_kv) * 2 + (d_fw / 32) * 32 * 32 * 2;
        }
        bytes
    }

    /// Post-hoc zero-retraining elastic capacity expansion across all 4 experts!
    pub fn set_elastic_caps(&mut self, cap_kv: usize, cap_tpr: usize) {
        for b in &mut self.blocks {
            if let MoeLayerSpec::MesMoe { cap_kv: ref mut ck, cap_tpr: ref mut ct, .. } = b.spec {
                *ck = cap_kv;
                *ct = cap_tpr;
            }
        }
        if let Some(ref mut lp) = self.looped {
            lp.cfg.cap_kv = cap_kv;
        }
    }

    pub fn avg_expert_gates(&self) -> [f32; 4] {
        let mut sum = [0.0f32; 4];
        let mut cnt = 0usize;
        for b in &self.blocks {
            if matches!(b.spec, MoeLayerSpec::MesMoe { .. }) {
                let g = b.last_gates.get();
                for i in 0..4 { sum[i] += g[i]; }
                cnt += 1;
            }
        }
        if cnt == 0 {
            return [0.25; 4];
        }
        let inv = 1.0 / cnt as f32;
        [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv]
    }

    pub fn zero_grad(&mut self) {
        let mut ps = Vec::new();
        ps.push(&mut self.emb);
        for b in &mut self.blocks { b.collect_params_mut(&mut ps); }
        if let Some(ref mut lp) = self.looped { lp.collect_params_mut(&mut ps); }
        ps.push(&mut self.norm_f);
        ps.push(&mut self.head_w);
        for p in ps { p.zero_grad(); }
    }

    pub fn forward_mode(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        z_override: Option<usize>,
        keep_tape: bool,
        update_balance: bool,
    ) -> (Buf, Option<MesMoeModelTape>) {
        let rows = batch * seq_len;
        let d = self.dim;
        let mut x = backend::embed_lookup(&self.emb.w, tokens, d);
        let mut block_tapes = if keep_tape { Vec::with_capacity(self.blocks.len()) } else { Vec::new() };
        for blk in &self.blocks {
            let (xn, tp) = blk.forward(&x, batch, seq_len, d, self.n_heads, keep_tape, update_balance);
            x = xn;
            if let Some(t) = tp { block_tapes.push(t); }
        }
        let looped_tape = if let Some(ref lp) = self.looped {
            let (xl, lt) = lp.forward(&x, batch, seq_len, d, z_override, keep_tape);
            x = xl;
            lt
        } else {
            None
        };
        let x_f = backend::rmsnorm(&x, &self.norm_f.w, rows, d, 1e-6);
        let logits = backend::linear(&x_f, &self.head_w.w, rows, d, self.out_vocab);
        let tape = if keep_tape {
            Some(MesMoeModelTape { block_tapes, looped_tape, x_pre_nf: x, x_f })
        } else {
            None
        };
        (logits, tape)
    }

    pub fn forward_eval(&self, tokens: &[usize], batch: usize, seq_len: usize) -> Buf {
        self.forward_mode(tokens, batch, seq_len, None, false, false).0
    }

    pub fn backward(&mut self, tokens: &[usize], batch: usize, seq_len: usize, dlogits: &Buf, tp: &MesMoeModelTape) {
        let rows = batch * seq_len;
        let d = self.dim;
        let dx_f = backend::linear_backward(dlogits, &tp.x_f, &self.head_w.w, &mut self.head_w.g, rows, d, self.out_vocab);
        let mut dx = backend::rmsnorm_backward(&tp.x_pre_nf, &self.norm_f.w, &dx_f, &mut self.norm_f.g, rows, d, 1e-6);
        if let (Some(ref mut lp), Some(ref lt)) = (&mut self.looped, &tp.looped_tape) {
            dx = lp.backward(&dx, lt, d);
        }
        for (idx, blk) in self.blocks.iter_mut().enumerate().rev() {
            dx = blk.backward(&dx, &tp.block_tapes[idx], d, self.n_heads);
        }
        backend::embed_backward(&dx, tokens, &mut self.emb.g, d);
    }

    pub fn step(&mut self, lr: f32, wd: f32, step: usize) -> f32 {
        let mut grefs: Vec<&Buf> = Vec::new();
        grefs.push(&self.emb.g);
        let mut bps = Vec::new();
        for b in &self.blocks { b.collect_params(&mut bps); }
        if let Some(ref lp) = self.looped { lp.collect_params(&mut bps); }
        for p in &bps { grefs.push(&p.g); }
        grefs.push(&self.norm_f.g);
        grefs.push(&self.head_w.g);
        let gnorm = backend::global_grad_norm(&grefs, 1.0);
        let gscale = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 };
        drop(bps);

        let mut mps = Vec::new();
        mps.push(&mut self.emb);
        for b in &mut self.blocks { b.collect_params_mut(&mut mps); }
        if let Some(ref mut lp) = self.looped { lp.collect_params_mut(&mut mps); }
        mps.push(&mut self.norm_f);
        mps.push(&mut self.head_w);
        for p in mps { p.step(lr, wd, step, gscale); }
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
    ) -> (f32, f32) {
        self.zero_grad();
        let (logits, tape_opt) = self.forward_mode(tokens, batch, seq_len, z_override, true, true);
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
                    dlogits[i * v + c] = (row[c] - log_z).exp() - if c == tgt { 1.0 } else { 0.0 };
                }
            }
        }
        let inv = 1.0 / (count.max(1) as f32);
        for val in &mut dlogits { *val *= inv; }
        self.backward(tokens, batch, seq_len, &Buf::from_slice(&dlogits), tape_opt.as_ref().unwrap());
        self.step(lr, 0.01, step);
        (loss * inv, correct as f32 / count.max(1) as f32)
    }

    pub fn eval_masked_z(
        &self,
        tokens: &[usize],
        targets: &[Option<usize>],
        batch: usize,
        seq_len: usize,
        z_override: Option<usize>,
    ) -> f32 {
        let logits = self.forward_mode(tokens, batch, seq_len, z_override, false, false).0;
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
        correct as f32 / count.max(1) as f32
    }
}

pub fn make_mes_moe_full_ex(
    n_layers: usize,
    d: usize,
    n_heads: usize,
    chunk_kv: usize,
    cap_kv: usize,
    tau_kv: f32,
    cap_tpr: usize,
    topk_tpr: u8,
    use_kv_qaks: bool,
    use_tpr_bank: bool,
    half_tpr: bool,
) -> Vec<(MoeLayerSpec, usize)> {
    let spec = MoeLayerSpec::MesMoe {
        chunk_kv,
        cap_kv,
        tau_kv,
        cap_tpr,
        topk_tpr,
        use_kv_qaks,
        use_tpr_bank,
        half_tpr,
        use_balance: true,
    };
    let fd = moe_iso_ffn_d(spec, d, n_heads, 4);
    (0..n_layers).map(|_| (spec, fd)).collect()
}

pub fn make_mes_moe_full(n_layers: usize, d: usize, n_heads: usize, chunk_kv: usize, cap_kv: usize, tau_kv: f32, cap_tpr: usize) -> Vec<(MoeLayerSpec, usize)> {
    make_mes_moe_full_ex(n_layers, d, n_heads, chunk_kv, cap_kv, tau_kv, cap_tpr, 4, false, true, false)
}

/// Early-placed SWA + MesMoe Hybrid: places a 4-Expert `MesMoe` layer at `l == 0` (so dense burst KV writes
/// enter `MESKV #0, #1` directly before local SWA smoothing!) and every 6th layer thereafter (`l % 6 == 0` or `l == n_layers/2`).
pub fn make_swa_mes_moe_hybrid_ex(
    n_layers: usize,
    d: usize,
    n_heads: usize,
    swa_win: usize,
    chunk_kv: usize,
    cap_kv: usize,
    tau_kv: f32,
    cap_tpr: usize,
    topk_tpr: u8,
    use_kv_qaks: bool,
    use_tpr_bank: bool,
    half_tpr: bool,
    two_moe_in_6l: bool,
) -> Vec<(MoeLayerSpec, usize)> {
    let swa = MoeLayerSpec::Swa { window: swa_win };
    let moe = MoeLayerSpec::MesMoe {
        chunk_kv,
        cap_kv,
        tau_kv,
        cap_tpr,
        topk_tpr,
        use_kv_qaks,
        use_tpr_bank,
        half_tpr,
        use_balance: true,
    };
    let fd_swa = moe_iso_ffn_d(swa, d, n_heads, 4);
    let fd_moe = moe_iso_ffn_d(moe, d, n_heads, 4);
    (0..n_layers)
        .map(|l| {
            let is_m = if two_moe_in_6l {
                l == 0 || l == n_layers / 2
            } else {
                l % 6 == 0
            };
            if is_m { (moe, fd_moe) } else { (swa, fd_swa) }
        })
        .collect()
}

pub fn make_swa_mes_moe_hybrid(
    n_layers: usize,
    d: usize,
    n_heads: usize,
    swa_win: usize,
    chunk_kv: usize,
    cap_kv: usize,
    tau_kv: f32,
    cap_tpr: usize,
    two_moe_in_6l: bool,
) -> Vec<(MoeLayerSpec, usize)> {
    make_swa_mes_moe_hybrid_ex(n_layers, d, n_heads, swa_win, chunk_kv, cap_kv, tau_kv, cap_tpr, 4, false, true, false, two_moe_in_6l)
}

// =============================================================================
// Suite 1: Causality & Analytical Router/Expert Gradcheck (`verify`)
// =============================================================================

pub fn run_verify() {
    println!("==========================================================================================================");
    println!("  GALOIS 4-EXPERT MEMORY MoE (`Router -> [MESKV x2, MESTPR x2]` + LOOPED) VERIFICATION SUITE");
    println!("==========================================================================================================");
    backend::set_tf32(false);

    let (b, t, d, h) = (1usize, 48usize, 128usize, 4usize);
    let v = 64usize;
    let t_pert = 20usize;
    let x1: Vec<usize> = (0..t).map(|i| (i * 17 + 5) % v).collect();
    let mut x2 = x1.clone();
    for pos in t_pert..t {
        x2[pos] = (x2[pos] + 23) % v;
    }

    // 1. Causality of Full 4-Expert MesMoe & SWA+MesMoe Hybrid
    let m_full = MesMoeLM::new(v, v, d, h, &make_mes_moe_full(3, d, h, 16, 32, 0.75, 32), None, 42);
    let y1 = m_full.forward_eval(&x1, b, t).to_vec();
    let y2 = m_full.forward_eval(&x2, b, t).to_vec();
    let leak_full = y1[..t_pert * v].iter().zip(&y2[..t_pert * v]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("  [Causality] Full 4-Expert MesMoe (2xMESKV + 2xMESTPR) | future_leak (t < {}) = {:.4e}", t_pert, leak_full);

    // 1b. Causality of Fast Pure-DTPR-H 4-Expert MesMoe (`[MESKV x2, Pure DTPR-H x2]`, zero 3D bank)
    let m_dtprh = MesMoeLM::new(v, v, d, h, &make_mes_moe_full_ex(3, d, h, 16, 32, 0.75, 0, 0, true, false, true), None, 42);
    let yd1 = m_dtprh.forward_eval(&x1, b, t).to_vec();
    let yd2 = m_dtprh.forward_eval(&x2, b, t).to_vec();
    let leak_dtprh = yd1[..t_pert * v].iter().zip(&yd2[..t_pert * v]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("  [Causality] Fast 4-Exp MesMoe (2xMESKV + 2xPureDTPR-H) | future_leak (t < {}) = {:.4e}", t_pert, leak_dtprh);

    // 2. Causality of Tied-Key Shared-Bank Looped MesMoe (Z = 4 hops)
    let lp_cfg = LoopedMoeConfig { z_steps: 4, chunk_kv: 16, cap_kv: 32, tau_kv: 0.75 };
    let m_loop = MesMoeLM::new(v, v, d, h, &make_swa_mes_moe_hybrid(2, d, h, 16, 16, 32, 0.75, 32, false), Some(lp_cfg), 42);
    let yl1 = m_loop.forward_eval(&x1, b, t).to_vec();
    let yl2 = m_loop.forward_eval(&x2, b, t).to_vec();
    let leak_loop = yl1[..t_pert * v].iter().zip(&yl2[..t_pert * v]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("  [Causality] Tied-Key Shared-Bank Looped MesMoe (Z=4)  | future_leak (t < {}) = {:.4e}", t_pert, leak_loop);
    assert!(leak_full < 1e-6 && leak_dtprh < 1e-6 && leak_loop < 1e-6);

    // 3. Central-Difference Gradcheck on 4-Expert Router (`w_fam`, `w_kv_sh`, `w_tpr_sh`)
    let spec_nb = MoeLayerSpec::MesMoe {
        chunk_kv: 8,
        cap_kv: 16,
        tau_kv: 0.75,
        cap_tpr: 16,
        topk_tpr: 4,
        use_kv_qaks: true,
        use_tpr_bank: true,
        half_tpr: false,
        use_balance: false,
    };
    let mut m_g = MesMoeLM::new(16, 16, 64, 2, &[(spec_nb, 128)], None, 123);
    let g_toks = vec![2usize, 7, 4, 11, 3, 9, 2, 7, 5, 13, 4, 11, 6, 1, 8, 10];
    let g_tgts = vec![7usize, 4, 11, 3, 9, 2, 7, 5, 13, 4, 11, 6, 1, 8, 10, 2];
    m_g.zero_grad();
    let (lg, tg) = m_g.forward_mode(&g_toks, 1, 16, None, true, false);
    let (_loss, dlg) = backend::cross_entropy(&lg, &g_tgts, 16, 16);
    m_g.backward(&g_toks, 1, 16, &dlg, tg.as_ref().unwrap());

    let cos_sim = |a: &[f32], b: &[f32]| -> (f32, f32) {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let c = dot / (na.sqrt() * nb.sqrt() + 1e-12);
        let ratio = na.sqrt() / (nb.sqrt() + 1e-12);
        (c, ratio)
    };

    // Note: MES-KV stores BF16 bank tensors (`u16`, step ~7.8e-3), so use eps_bf16 = 2.5e-2 for paths touching MES-KV
    // and eps_fp32 = 1e-3 for pure FP32 MES-TPR shard router (`w_tpr_sh`).
    let eps_bf16 = 2.5e-2f32;
    let eps_fp32 = 1.0e-3f32;

    let ana_wf = m_g.blocks[0].r_wfam.as_ref().unwrap().g.to_vec();
    let ana_wks = m_g.blocks[0].r_wkv_sh.as_ref().unwrap().g.to_vec();
    let ana_wts = m_g.blocks[0].r_wtpr_sh.as_ref().unwrap().g.to_vec();

    let mut num_wf = Vec::with_capacity(8);
    let mut wf_v = m_g.blocks[0].r_wfam.as_ref().unwrap().w.to_vec();
    for idx in 0..8 {
        let orig = wf_v[idx];
        wf_v[idx] = orig + eps_bf16;
        m_g.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_v);
        let lp = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wf_v[idx] = orig - eps_bf16;
        m_g.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_v);
        let lm = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wf_v[idx] = orig;
        m_g.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_v);
        num_wf.push((lp - lm) / (2.0 * eps_bf16));
    }

    let mut num_wks = Vec::with_capacity(8);
    let mut wks_v = m_g.blocks[0].r_wkv_sh.as_ref().unwrap().w.to_vec();
    for idx in 0..8 {
        let orig_k = wks_v[idx];
        wks_v[idx] = orig_k + eps_bf16;
        m_g.blocks[0].r_wkv_sh.as_mut().unwrap().w = Buf::from_slice(&wks_v);
        let lpk = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wks_v[idx] = orig_k - eps_bf16;
        m_g.blocks[0].r_wkv_sh.as_mut().unwrap().w = Buf::from_slice(&wks_v);
        let lmk = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wks_v[idx] = orig_k;
        m_g.blocks[0].r_wkv_sh.as_mut().unwrap().w = Buf::from_slice(&wks_v);
        num_wks.push((lpk - lmk) / (2.0 * eps_bf16));
    }

    let mut wts_v = m_g.blocks[0].r_wtpr_sh.as_ref().unwrap().w.to_vec();
    let orig_t = wts_v[0];
    wts_v[0] = orig_t + eps_fp32;
    m_g.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_v);
    let lpt = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
    wts_v[0] = orig_t - eps_fp32;
    m_g.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_v);
    let lmt = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
    wts_v[0] = orig_t;
    m_g.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_v);
    let num_wts0 = (lpt - lmt) / (2.0 * eps_fp32);
    let err_wts = (ana_wts[0] - num_wts0).abs();

    let (cos_wf, rat_wf) = cos_sim(&ana_wf[..8], &num_wf);
    let (cos_wks, rat_wks) = cos_sim(&ana_wks[..8], &num_wks);
    println!(
        "  [Router Grad]    w_fam cos={:.5} (norm_ratio={:.3}) | w_kv_shard cos={:.5} (ratio={:.3}) | w_tpr_shard[0] FP32 err={:.3e}",
        cos_wf, rat_wf, cos_wks, rat_wks, err_wts
    );
    assert!(
        cos_wf > 0.97 && cos_wks > 0.97 && err_wts < 1e-3,
        "Router gradcheck mismatch! wf_ana={:?} wf_num={:?} wks_ana={:?} wks_num={:?}",
        &ana_wf[..8], num_wf, &ana_wks[..8], num_wks
    );

    // 3b. Central-Difference Gradcheck on Fast Pure-DTPR-H 4-Expert Router (`[MESKV x2, Pure DTPR-H x2]`, zero 3D bank)
    let spec_dtprh = MoeLayerSpec::MesMoe {
        chunk_kv: 8,
        cap_kv: 16,
        tau_kv: 0.75,
        cap_tpr: 0,
        topk_tpr: 0,
        use_kv_qaks: true,
        use_tpr_bank: false,
        half_tpr: true,
        use_balance: false,
    };
    let mut m_gd = MesMoeLM::new(16, 16, 64, 2, &[(spec_dtprh, 128)], None, 456);
    m_gd.zero_grad();
    let (lgd, tgd) = m_gd.forward_mode(&g_toks, 1, 16, None, true, false);
    let (_loss_d, dlgd) = backend::cross_entropy(&lgd, &g_tgts, 16, 16);
    m_gd.backward(&g_toks, 1, 16, &dlgd, tgd.as_ref().unwrap());
    let ana_wf_d = m_gd.blocks[0].r_wfam.as_ref().unwrap().g.to_vec();
    let ana_wts_d = m_gd.blocks[0].r_wtpr_sh.as_ref().unwrap().g.to_vec();
    let mut num_wf_d = Vec::with_capacity(8);
    let mut wf_vd = m_gd.blocks[0].r_wfam.as_ref().unwrap().w.to_vec();
    for idx in 0..8 {
        let orig = wf_vd[idx];
        wf_vd[idx] = orig + eps_bf16;
        m_gd.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_vd);
        let lp = backend::cross_entropy(&m_gd.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wf_vd[idx] = orig - eps_bf16;
        m_gd.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_vd);
        let lm = backend::cross_entropy(&m_gd.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wf_vd[idx] = orig;
        m_gd.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_vd);
        num_wf_d.push((lp - lm) / (2.0 * eps_bf16));
    }
    let mut wts_vd = m_gd.blocks[0].r_wtpr_sh.as_ref().unwrap().w.to_vec();
    let orig_td = wts_vd[0];
    wts_vd[0] = orig_td + eps_fp32;
    m_gd.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_vd);
    let lptd = backend::cross_entropy(&m_gd.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
    wts_vd[0] = orig_td - eps_fp32;
    m_gd.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_vd);
    let lmtd = backend::cross_entropy(&m_gd.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
    wts_vd[0] = orig_td;
    m_gd.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_vd);
    let err_wtsd = (ana_wts_d[0] - (lptd - lmtd) / (2.0 * eps_fp32)).abs();
    let (cos_wfd, rat_wfd) = cos_sim(&ana_wf_d[..8], &num_wf_d);
    println!(
        "  [PureDTPR-H Grad] w_fam cos={:.5} (norm_ratio={:.3}) | w_tpr_shard[0] FP32 err={:.3e}",
        cos_wfd, rat_wfd, err_wtsd
    );
    assert!(cos_wfd > 0.97 && err_wtsd < 1e-3, "PureDTPR-H gradcheck mismatch!");

    // 4. LoopedMesMoeCore Tied-Key W_q_kv[0..8] Gradcheck (Z = 2)
    let mut m_lg = MesMoeLM::new(
        16, 16, 64, 2, &[(MoeLayerSpec::Swa { window: 8 }, 128)],
        Some(LoopedMoeConfig { z_steps: 2, chunk_kv: 8, cap_kv: 16, tau_kv: 0.75 }), 321,
    );
    m_lg.zero_grad();
    let (llg, tlg) = m_lg.forward_mode(&g_toks, 1, 16, None, true, false);
    let (_ll, dllg) = backend::cross_entropy(&llg, &g_tgts, 16, 16);
    m_lg.backward(&g_toks, 1, 16, &dllg, tlg.as_ref().unwrap());
    let ana_lwq_all = m_lg.looped.as_ref().unwrap().w_q_kv.g.to_vec();
    let mut lwq_v = m_lg.looped.as_ref().unwrap().w_q_kv.w.to_vec();
    let mut num_lwq = Vec::with_capacity(8);
    for idx in 0..8 {
        let orig_lq = lwq_v[idx];
        lwq_v[idx] = orig_lq + eps_bf16;
        m_lg.looped.as_mut().unwrap().w_q_kv.w = Buf::from_slice(&lwq_v);
        let lpl = backend::cross_entropy(&m_lg.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        lwq_v[idx] = orig_lq - eps_bf16;
        m_lg.looped.as_mut().unwrap().w_q_kv.w = Buf::from_slice(&lwq_v);
        let lml = backend::cross_entropy(&m_lg.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        lwq_v[idx] = orig_lq;
        m_lg.looped.as_mut().unwrap().w_q_kv.w = Buf::from_slice(&lwq_v);
        num_lwq.push((lpl - lml) / (2.0 * eps_bf16));
    }
    let (cos_lwq, rat_lwq) = cos_sim(&ana_lwq_all[..8], &num_lwq);
    println!(
        "  [Looped Grad]    Shared-Bank Looped Z=2 Tied w_q_kv[0..8]: cos={:.5}, norm_ratio={:.3}",
        cos_lwq, rat_lwq
    );
    assert!(cos_lwq > 0.96, "Looped gradcheck mismatch: ana={:?} vs num={:?}", &ana_lwq_all[..8], num_lwq);

    backend::set_tf32(true);
    println!("  => ALL 4-EXPERT MEMORY MoE + LOOPED VERIFICATION CHECKS PASSED.\n");
}

// =============================================================================
// Unified Contender Wrapper (ArenaLM vs DeltaStreamV11 vs MesMoeLM)
// =============================================================================

enum AnyModel {
    Arena(ArenaLM),
    Ds11(DeltaStreamV11Model),
    Moe(MesMoeLM),
}

impl AnyModel {
    fn param_count(&self) -> usize {
        match self {
            Self::Arena(m) => m.param_count(),
            Self::Ds11(m) => m.param_count(),
            Self::Moe(m) => m.param_count(),
        }
    }
    fn forward_eval(&self, toks: &[usize], b: usize, t: usize) -> Buf {
        match self {
            Self::Arena(m) => m.forward_logits_eval(toks, b, t).0,
            Self::Ds11(m) => m.forward_eval(toks, b, t),
            Self::Moe(m) => m.forward_eval(toks, b, t),
        }
    }
    fn train_masked(&mut self, toks: &[usize], tgts: &[Option<usize>], b: usize, t: usize, lr: f32, step: usize) {
        match self {
            Self::Arena(m) => { let _ = m.train_step_masked(toks, tgts, b, t, lr, step); }
            Self::Ds11(m) => { let _ = m.train_step_masked(toks, tgts, b, t, lr, step, None, None); }
            Self::Moe(m) => { let _ = m.train_step_masked(toks, tgts, b, t, lr, step, None); }
        }
    }
    fn eval_masked(&self, toks: &[usize], tgts: &[Option<usize>], b: usize, t: usize) -> f32 {
        match self {
            Self::Arena(m) => m.eval_masked(toks, tgts, b, t).0,
            Self::Ds11(m) => m.eval_masked_z(toks, tgts, b, t, None, None),
            Self::Moe(m) => m.eval_masked_z(toks, tgts, b, t, None),
        }
    }
    fn train_lm(&mut self, in_t: &[usize], tg_t: &[usize], b: usize, t: usize, lr: f32, step: usize) {
        match self {
            Self::Arena(m) => {
                m.zero_grad();
                let (logits, xp, xf, tapes, _) = m.forward_logits(in_t, b, t);
                let (_l, dl) = backend::cross_entropy(&logits, tg_t, b * t, 256);
                m.backward(in_t, b, t, &dl, &xp, &xf, &tapes);
                m.step(lr, 0.01, step);
            }
            Self::Ds11(m) => {
                m.zero_grad();
                let (logits, tp) = m.forward_mode(in_t, b, t, None, None, true);
                let (_l, dl) = backend::cross_entropy(&logits, tg_t, b * t, 256);
                m.backward(in_t, b, t, &dl, tp.as_ref().unwrap());
                m.step(lr, 0.01, step);
            }
            Self::Moe(m) => {
                m.zero_grad();
                let (logits, tp) = m.forward_mode(in_t, b, t, None, true, true);
                let (_l, dl) = backend::cross_entropy(&logits, tg_t, b * t, 256);
                m.backward(in_t, b, t, &dl, tp.as_ref().unwrap());
                m.step(lr, 0.01, step);
            }
        }
    }
}

// =============================================================================
// Suite 2: MQAR Showdown (2-Token Induction + Hard-MQAR + Expert Routing Stats)
// =============================================================================

fn gen_2tok_mqar(rng: &mut Rng, batch: usize, seq_len: usize, n_kv: usize, n_q: usize) -> (Vec<usize>, Vec<Option<usize>>) {
    let mut toks = vec![128usize; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            toks[base + t] = 128 + ((rng.next_u64() as usize) % 34);
        }
        let mut keys: Vec<usize> = (0..64).collect();
        for i in 0..n_kv {
            let j = i + (rng.next_u64() as usize % (64 - i));
            keys.swap(i, j);
        }
        let mut vals = Vec::with_capacity(n_kv);
        for i in 0..n_kv {
            let v = (rng.next_u64() as usize) % 64;
            vals.push(v);
            toks[base + 2 * i] = keys[i];
            toks[base + 2 * i + 1] = 64 + v;
        }
        let mut q_ord: Vec<usize> = (0..n_kv).collect();
        for i in 0..n_q {
            let j = i + (rng.next_u64() as usize % (n_kv - i));
            q_ord.swap(i, j);
        }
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

pub fn run_mqar_showdown(steps_2tok: usize, steps_hard: usize, seed: u64) {
    let (dim, n_heads, l4, l6) = (128usize, 4usize, 4usize, 6usize);
    let mes_tpr = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2, merge_tau: -20.0 };
    let mes_kv32 = LayerKind::MesKv { chunk: 32, cap: 64, tau: 0.75 };
    let mes_kv64 = LayerKind::MesKv { chunk: 64, cap: 64, tau: 0.85 };
    let fd_mes = iso_ffn_d(mes_tpr, dim, n_heads, 4);
    let fd_mkv32 = iso_ffn_d(mes_kv32, dim, n_heads, 4);
    let fd_mkv64 = iso_ffn_d(mes_kv64, dim, n_heads, 4);

    println!("==================================================================================================================");
    println!(
        "  4-EXPERT MEMORY MoE SHOWDOWN A: ZOOLOGY 2-TOKEN INDUCTION MQAR (d=128, H=4, L=4, {} steps)",
        steps_2tok
    );
    println!("==================================================================================================================");
    println!(
        "{:<30} | {:>6} | {:>6} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Architecture", "Params", "Time", "KV=8", "KV=16(ID)", "KV=32(2x)", "KV=48*(3x)"
    );
    println!("{}", "-".repeat(94));

    type B2 = Box<dyn Fn() -> (AnyModel, u8)>;
    let list_a: Vec<(&str, B2)> = vec![
        ("DeltaStream v1.1 (3-Tier)", Box::new(move || (AnyModel::Ds11(DeltaStreamV11Model::new(162, 64, dim, n_heads, &make_ds11_3tier_schedule(l4, dim, n_heads, 1), false, None, seed)), 0))),
        ("Single MES-KV (c=64)", Box::new(move || {
            let c: Vec<_> = (0..l4).map(|_| (mes_kv32, true, fd_mkv32)).collect();
            (AnyModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)), 1)
        })),
        ("Single MES-TPR (c=64)", Box::new(move || {
            let c: Vec<_> = (0..l4).map(|_| (mes_tpr, false, fd_mes)).collect();
            (AnyModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)), 2)
        })),
        ("4-Exp [MESKV + MESTPR] (c=64)", Box::new(move || (AnyModel::Moe(MesMoeLM::new(162, 64, dim, n_heads, &make_mes_moe_full(l4, dim, n_heads, 32, 64, 0.75, 64), None, seed)), 3))),
        ("4-Exp [MESKV + PureDTPR] (noB)", Box::new(move || (AnyModel::Moe(MesMoeLM::new(162, 64, dim, n_heads, &make_mes_moe_full_ex(l4, dim, n_heads, 32, 64, 0.75, 0, 0, false, false, false), None, seed)), 3))),
        ("4-Exp [MESKV + PureDTPR-H]", Box::new(move || (AnyModel::Moe(MesMoeLM::new(162, 64, dim, n_heads, &make_mes_moe_full_ex(l4, dim, n_heads, 32, 64, 0.75, 0, 0, false, false, true), None, seed)), 3))),
        ("4-Exp [MESKV+QAKS + DTPR-H]", Box::new(move || (AnyModel::Moe(MesMoeLM::new(162, 64, dim, n_heads, &make_mes_moe_full_ex(l4, dim, n_heads, 32, 64, 0.75, 0, 0, true, false, true), None, seed)), 3))),
    ];

    for (label, build) in list_a {
        backend::clear_pool();
        let (mut m, ek) = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20262511 ^ seed);
        let warmup = (steps_2tok / 10).clamp(20, 80);
        let t0 = Instant::now();
        for step in 1..=steps_2tok {
            let (toks, tgts) = gen_2tok_mqar(&mut rng, 32, 96, 16, 16);
            let lr = if step <= warmup {
                2.5e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps_2tok - warmup).max(1) as f32;
                2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_masked(&toks, &tgts, 32, 96, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let ev = |mdl: &AnyModel, nkv: usize, sl: usize| -> f32 {
            let mut erng = Rng::new(91000 + nkv as u64);
            let mut sum = 0.0f32;
            for _ in 0..4 {
                let (et, eg) = gen_2tok_mqar(&mut erng, 32, sl, nkv, nkv.min(16));
                sum += mdl.eval_masked(&et, &eg, 32, sl);
            }
            sum * 25.0
        };
        println!(
            "{:<30} | {:>5.2}M | {:>5.1}s | {:>8.2}% | {:>8.2}% | {:>8.2}% | {:>8.2}%",
            label, pm, secs, ev(&m, 8, 96), ev(&m, 16, 96), ev(&m, 32, 160), ev(&m, 48, 224)
        );
        if let AnyModel::Moe(ref mm) = m {
            let g = mm.avg_expert_gates();
            println!(
                "    [Router Gates] MESKV#0={:4.1}% | MESKV#1={:4.1}% | MESTPR#0={:4.1}% | MESTPR#1={:4.1}%",
                g[0] * 100.0, g[1] * 100.0, g[2] * 100.0, g[3] * 100.0
            );
        }
        if ek > 0 {
            match m {
                AnyModel::Arena(ref mut am) if ek == 1 => am.set_mes_kv_knobs(256, 0.75),
                AnyModel::Arena(ref mut am) => am.set_mes_tpr_knobs(-20.0, 256),
                AnyModel::Moe(ref mut mm) => mm.set_elastic_caps(256, 256),
                _ => {}
            }
            println!(
                "{:<30} | {:>5.2}M | {:>5}  | {:>8.2}% | {:>8.2}% | {:>8.2}% | {:>8.2}%",
                "  -> Post-Hoc Elastic c=256", pm, "0.0s", ev(&m, 8, 96), ev(&m, 16, 96), ev(&m, 32, 160), ev(&m, 48, 224)
            );
        }
        drop(m);
        backend::clear_pool();
    }

    println!("\n==================================================================================================================");
    println!(
        "  4-EXPERT MEMORY MoE SHOWDOWN B: GALOIS HARD-MQAR ATOMIC RECALL (d=128, H=4, L=6, train 512/64, {} steps)",
        steps_hard
    );
    println!("==================================================================================================================");
    println!(
        "{:<30} | {:>6} | {:>6} | {:>11} | {:>11} | {:>11}",
        "Architecture", "Params", "Time", "ID 512/64", "OOD 2K/128", "OOD 4K/192"
    );
    println!("{}", "-".repeat(88));

    let list_b: Vec<(&str, B2)> = vec![
        ("DeltaStream v1.1 (3-Tier)", Box::new(move || (AnyModel::Ds11(DeltaStreamV11Model::new(2320, 8, dim, n_heads, &make_ds11_3tier_schedule(l6, dim, n_heads, 2), false, None, seed)), 0))),
        ("Single MES-KV (NoPE, c=64)", Box::new(move || {
            let c: Vec<_> = (0..l6).map(|_| (mes_kv64, false, fd_mkv64)).collect();
            (AnyModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)), 1)
        })),
        ("Single MES-TPR (Dyn, c=64)", Box::new(move || {
            let c: Vec<_> = (0..l6).map(|_| (mes_tpr, false, fd_mes)).collect();
            (AnyModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)), 2)
        })),
        ("4-Exp [MESKV + MESTPR] (Full)", Box::new(move || (AnyModel::Moe(MesMoeLM::new(2320, 8, dim, n_heads, &make_mes_moe_full(l6, dim, n_heads, 64, 64, 0.85, 64), None, seed)), 3))),
        ("4-Exp [MESKV + PureDTPR-H] F", Box::new(move || (AnyModel::Moe(MesMoeLM::new(2320, 8, dim, n_heads, &make_mes_moe_full_ex(l6, dim, n_heads, 64, 64, 0.85, 0, 0, false, false, true), None, seed)), 3))),
        ("4-Exp [MESKV+QAKS + DTPR-H] F", Box::new(move || (AnyModel::Moe(MesMoeLM::new(2320, 8, dim, n_heads, &make_mes_moe_full_ex(l6, dim, n_heads, 64, 64, 0.85, 0, 0, true, false, true), None, seed)), 3))),
        ("SWA256+[MESKV + MESTPR] L0,L3", Box::new(move || (AnyModel::Moe(MesMoeLM::new(2320, 8, dim, n_heads, &make_swa_mes_moe_hybrid(l6, dim, n_heads, 256, 64, 64, 0.85, 64, true), None, seed)), 3))),
        ("SWA256+[MESKV + DTPR-H] L0,L3", Box::new(move || (AnyModel::Moe(MesMoeLM::new(2320, 8, dim, n_heads, &make_swa_mes_moe_hybrid_ex(l6, dim, n_heads, 256, 64, 64, 0.85, 0, 0, false, false, true, true), None, seed)), 3))),
        ("SWA256+[KV+QAKS+DTPR-H] L0,L3", Box::new(move || (AnyModel::Moe(MesMoeLM::new(2320, 8, dim, n_heads, &make_swa_mes_moe_hybrid_ex(l6, dim, n_heads, 256, 64, 64, 0.85, 0, 0, true, false, true, true), None, seed)), 3))),
    ];

    for (label, build) in list_b {
        backend::clear_pool();
        let (mut m, ek) = build();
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
            m.train_masked(&toks, &tgts, 16, 512, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let ev = |mdl: &AnyModel, elen: usize, nkv: usize, eb: usize, nb: usize, sc: bool| -> f32 {
            backend::clear_pool();
            let mut erng = Rng::new(77700 + elen as u64 + nkv as u64);
            let mut sum = 0.0f32;
            for _ in 0..nb {
                let (et, eg) = gen_hard_mqar_batch(&mut erng, eb, elen, nkv, 32, sc);
                sum += mdl.eval_masked(&et, &eg, eb, elen);
            }
            (sum / nb as f32) * 100.0
        };
        println!(
            "{:<30} | {:>5.2}M | {:>5.1}s | {:>10.2}% | {:>10.2}% | {:>10.2}%",
            label, pm, secs, ev(&m, 512, 64, 16, 2, true), ev(&m, 2048, 128, 4, 4, false), ev(&m, 4096, 192, 2, 4, false)
        );
        if let AnyModel::Moe(ref mm) = m {
            let g = mm.avg_expert_gates();
            println!(
                "    [Router Gates] MESKV#0={:4.1}% | MESKV#1={:4.1}% | MESTPR#0={:4.1}% | MESTPR#1={:4.1}%",
                g[0] * 100.0, g[1] * 100.0, g[2] * 100.0, g[3] * 100.0
            );
        }
        if ek > 0 {
            match m {
                AnyModel::Arena(ref mut am) if ek == 1 => am.set_mes_kv_knobs(256, 0.85),
                AnyModel::Arena(ref mut am) => am.set_mes_tpr_knobs(-20.0, 256),
                AnyModel::Moe(ref mut mm) => mm.set_elastic_caps(256, 256),
                _ => {}
            }
            println!(
                "{:<30} | {:>5.2}M | {:>5}  | {:>10.2}% | {:>10.2}% | {:>10.2}%",
                "  -> Post-Hoc Elastic c=256", pm, "0.0s", ev(&m, 512, 64, 16, 2, true), ev(&m, 2048, 128, 4, 4, false), ev(&m, 4096, 192, 2, 4, false)
            );
        }
        drop(m);
        backend::clear_pool();
    }
    println!();
}

// =============================================================================
// Suite 3: S_3 Non-Abelian Group Tracking & Z-Axis 8-Cycle Looped Extrapolation
// =============================================================================

fn gen_cycle_batch(rng: &mut Rng, batch: usize, n_nodes: usize, z_hops: usize) -> (Vec<usize>, Vec<Option<usize>>, usize) {
    let delim = n_nodes;
    let seq_len = 3 * n_nodes + 1;
    let mut toks = vec![delim; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let base = b * seq_len;
        let mut cycle: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            cycle.swap(i, j);
        }
        let mut next_of = vec![0usize; n_nodes];
        for i in 0..n_nodes { next_of[cycle[i]] = cycle[(i + 1) % n_nodes]; }
        let mut ord: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            ord.swap(i, j);
        }
        for (slot, &u) in ord.iter().enumerate() {
            toks[base + 3 * slot] = u;
            toks[base + 3 * slot + 1] = next_of[u];
            toks[base + 3 * slot + 2] = delim;
        }
        let x0 = (rng.next_u64() as usize) % n_nodes;
        toks[base + 3 * n_nodes] = x0;
        let mut cur = x0;
        for _ in 0..z_hops { cur = next_of[cur]; }
        tgts[base + 3 * n_nodes] = Some(cur);
    }
    (toks, tgts, seq_len)
}

pub fn run_s3_and_zloop_showdown(s3_steps: usize, z_steps_train: usize, seed: u64) {
    let (dim, n_heads, n_layers) = (128usize, 4usize, 3usize);
    let mes_kv = LayerKind::MesKv { chunk: 32, cap: 64, tau: 0.75 };
    let mes_tpr = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2, merge_tau: -20.0 };
    let fd_mkv = iso_ffn_d(mes_kv, dim, n_heads, 4);
    let fd_mtpr = iso_ffn_d(mes_tpr, dim, n_heads, 4);

    println!("==================================================================================================================");
    println!(
        "  S_3 NON-ABELIAN GROUP STATE TRACKING ({} steps, d=128, L=3, train L=32 -> OOD L=128, 256 | Chance = 16.67%)",
        s3_steps
    );
    println!("==================================================================================================================");
    println!(
        "{:<30} | {:>6} | {:>6} | {:>10} | {:>11} | {:>11}",
        "Architecture", "Params", "Time", "ID L=32", "OOD L=128", "OOD L=256"
    );
    println!("{}", "-".repeat(88));

    type BS3 = Box<dyn Fn() -> AnyModel>;
    let s3_list: Vec<(&str, BS3)> = vec![
        ("Single MES-KV (Full, c=64)", Box::new(move || {
            let c: Vec<_> = (0..n_layers).map(|_| (mes_kv, true, fd_mkv)).collect();
            AnyModel::Arena(ArenaLM::new(6, 6, dim, n_heads, &c, seed))
        })),
        ("Single MES-TPR (Full, c=64)", Box::new(move || {
            let c: Vec<_> = (0..n_layers).map(|_| (mes_tpr, false, fd_mtpr)).collect();
            AnyModel::Arena(ArenaLM::new(6, 6, dim, n_heads, &c, seed))
        })),
        ("DeltaStream v1.1 (3-Tier)", Box::new(move || AnyModel::Ds11(DeltaStreamV11Model::new(6, 6, dim, n_heads, &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1), false, None, seed)))),
        ("4-Exp [MESKV + MESTPR] (3D-B)", Box::new(move || AnyModel::Moe(MesMoeLM::new(6, 6, dim, n_heads, &make_mes_moe_full(n_layers, dim, n_heads, 32, 64, 0.75, 64), None, seed)))),
        ("4-Exp [MESKV + PureDTPR] (noB)", Box::new(move || AnyModel::Moe(MesMoeLM::new(6, 6, dim, n_heads, &make_mes_moe_full_ex(n_layers, dim, n_heads, 32, 64, 0.75, 0, 0, false, false, false), None, seed)))),
        ("4-Exp [MESKV + PureDTPR-H]", Box::new(move || AnyModel::Moe(MesMoeLM::new(6, 6, dim, n_heads, &make_mes_moe_full_ex(n_layers, dim, n_heads, 32, 64, 0.75, 0, 0, false, false, true), None, seed)))),
        ("4-Exp [MESKV+QAKS + DTPR-H]", Box::new(move || AnyModel::Moe(MesMoeLM::new(6, 6, dim, n_heads, &make_mes_moe_full_ex(n_layers, dim, n_heads, 32, 64, 0.75, 0, 0, true, false, true), None, seed)))),
    ];

    for (label, build) in s3_list {
        backend::clear_pool();
        let mut m = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20002 ^ seed);
        let t0 = Instant::now();
        for step in 1..=s3_steps {
            let (toks, tgts, sl) = gen_s3_batch(&mut rng, 32, 32);
            let lr = 3.0e-3 * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / s3_steps as f32).cos())).max(0.1);
            m.train_masked(&toks, &tgts, 32, sl, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let mut erng = Rng::new(90002);
        let (t32, g32, _) = gen_s3_batch(&mut erng, 128, 32);
        let (t128, g128, _) = gen_s3_batch(&mut erng, 128, 128);
        let (t256, g256, _) = gen_s3_batch(&mut erng, 64, 256);
        println!(
            "{:<30} | {:>5.2}M | {:>5.1}s | {:>9.2}% | {:>10.2}% | {:>10.2}%",
            label, pm, secs,
            m.eval_masked(&t32, &g32, 128, 32) * 100.0,
            m.eval_masked(&t128, &g128, 128, 128) * 100.0,
            m.eval_masked(&t256, &g256, 64, 256) * 100.0,
        );
        if let AnyModel::Moe(ref mm) = m {
            let g = mm.avg_expert_gates();
            println!(
                "    [Router Gates] MESKV#0={:4.1}% | MESKV#1={:4.1}% | MESTPR#0={:4.1}% | MESTPR#1={:4.1}%",
                g[0] * 100.0, g[1] * 100.0, g[2] * 100.0, g[3] * 100.0
            );
        }
        drop(m);
        backend::clear_pool();
    }

    // Z-Axis: Non-Looped 4L MesMoe vs Tied-Key Shared-Bank Looped MesMoe (Train Z=1..4 -> Zero-Shot Z=5..8)
    println!("\n==================================================================================================================");
    println!(
        "  Z-AXIS 8-CYCLE MULTI-HOP EXTRAPOLATION: NON-LOOPED vs. TIED-KEY SHARED-BANK LOOPED MesMoe ({} steps)",
        z_steps_train
    );
    println!("==================================================================================================================");
    println!(
        "{:<34} | {:>6} | {:>6} | {:>8} | {:>8} | {:>8} | {:>8}",
        "Architecture", "Params", "Time", "Z=4(ID)", "Z=5(OOD)", "Z=7(OOD)", "Z=8(Wrap)"
    );
    println!("{}", "-".repeat(94));

    // 1. Non-Looped Fixed-4L 4-Expert MesMoe
    {
        backend::clear_pool();
        let mut m = MesMoeLM::new(10, 8, dim, n_heads, &make_mes_moe_full(4, dim, n_heads, 32, 32, 0.75, 32), None, seed);
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(50505 ^ seed);
        let warmup = (z_steps_train / 10).clamp(20, 60);
        let t0 = Instant::now();
        for step in 1..=z_steps_train {
            let max_z = if step <= z_steps_train / 3 { 2 } else { 4 };
            let z_cur = 1 + (step % max_z);
            let (toks, tgts, sl) = gen_cycle_batch(&mut rng, 32, 8, z_cur);
            let lr = if step <= warmup {
                2.0e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (z_steps_train - warmup).max(1) as f32;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step, None);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let ev_z = |zh: usize| -> f32 {
            let mut erng = Rng::new(88000 + zh as u64);
            let mut sum = 0.0f32;
            for _ in 0..8 {
                let (et, eg, sl) = gen_cycle_batch(&mut erng, 128, 8, zh);
                sum += m.eval_masked_z(&et, &eg, 128, sl, None);
            }
            (sum / 8.0) * 100.0
        };
        println!(
            "{:<34} | {:>5.2}M | {:>5.1}s | {:>7.2}% | {:>7.2}% | {:>7.2}% | {:>7.2}%",
            "Fixed-4L MesMoe (Non-Looped)", pm, secs, ev_z(4), ev_z(5), ev_z(7), ev_z(8)
        );
        drop(m);
        backend::clear_pool();
    }

    // 2. Pure Tied-Key Shared-Bank Looped 4-Expert MesMoe (Train Z=1..4 -> Zero-Shot Z=5..8)
    {
        backend::clear_pool();
        let lp_cfg = LoopedMoeConfig { z_steps: 4, chunk_kv: 16, cap_kv: 32, tau_kv: 0.75 };
        let mut m = MesMoeLM::new(10, 8, dim, n_heads, &[], Some(lp_cfg), seed);
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(50505 ^ seed);
        let warmup = (z_steps_train / 10).clamp(20, 60);
        let t0 = Instant::now();
        for step in 1..=z_steps_train {
            let max_z = if step <= z_steps_train / 3 { 2 } else { 4 };
            let z_cur = 1 + (step % max_z);
            let (toks, tgts, sl) = gen_cycle_batch(&mut rng, 32, 8, z_cur);
            let lr = if step <= warmup {
                2.5e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (z_steps_train - warmup).max(1) as f32;
                2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step, Some(z_cur));
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let ev_z = |zh: usize| -> f32 {
            let mut erng = Rng::new(88000 + zh as u64);
            let mut sum = 0.0f32;
            for _ in 0..8 {
                let (et, eg, sl) = gen_cycle_batch(&mut erng, 128, 8, zh);
                sum += m.eval_masked_z(&et, &eg, 128, sl, Some(zh));
            }
            (sum / 8.0) * 100.0
        };
        println!(
            "{:<34} | {:>5.2}M | {:>5.1}s | {:>7.2}% | {:>7.2}% | {:>7.2}% | {:>7.2}%",
            "Tied-Key Shared-Bank Looped MesMoe", pm, secs, ev_z(4), ev_z(5), ev_z(7), ev_z(8)
        );
        drop(m);
        backend::clear_pool();
    }
    println!();
}

// =============================================================================
// Suite 4: LM & 64x Extrapolation + 50M 32K Prefill Throughput (`lm`, `profile`)
// =============================================================================

pub fn run_lm_and_profile(
    train_path: &str,
    val_path: &str,
    seconds: f64,
    fixed_steps: Option<usize>,
    eval_lens: &[usize],
    run_prof: bool,
    seed: u64,
) {
    let (dim, n_heads, n_layers, seq_len, batch, lr_max) = (256usize, 4usize, 6usize, 512usize, 8usize, 2.0e-3f32);
    let mut train_shard = TokenShard::open_u8(train_path).expect("open train.bin");
    let mut val_shard = TokenShard::open_u8(val_path).expect("open val.bin");

    let n_val_batches = 8usize;
    let mut val_batches = Vec::with_capacity(n_val_batches);
    let mut vrng = Rng::new(77777);
    for _ in 0..n_val_batches {
        let mut in_t = Vec::with_capacity(batch * seq_len);
        let mut tg_t = Vec::with_capacity(batch * seq_len);
        for _ in 0..batch {
            let off = vrng.next_u64() % (val_shard.num_tokens - (seq_len as u64 + 1));
            let (s, g) = val_shard.read_window(off, seq_len).unwrap();
            in_t.extend_from_slice(&s);
            tg_t.extend_from_slice(&g);
        }
        val_batches.push((in_t, tg_t));
    }

    let swa256 = LayerKind::Swa { window: 256 };
    let dtpr_dyn = LayerKind::MesTpr { topk: 0, tau: -20.0, cap: 0, attn_mode: 512 | 256 | 64 | 32 | 2, merge_tau: -20.0 };
    let mes_kv = LayerKind::MesKv { chunk: 64, cap: 64, tau: 0.70 };
    let mes_tpr = LayerKind::MesTpr { topk: 4, tau: -20.0, cap: 64, attn_mode: 64 | 32 | 2, merge_tau: -20.0 };

    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
    let fd_swa = iso_ffn_d(swa256, dim, n_heads, 4);
    let fd_dtpr = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);
    let fd_mkv = iso_ffn_d(mes_kv, dim, n_heads, 4);
    let fd_mtpr = iso_ffn_d(mes_tpr, dim, n_heads, 4);

    type BLM = Box<dyn Fn() -> (AnyModel, f64)>;
    let builders: Vec<(&str, BLM)> = vec![
        ("Baseline (RoPE + FA2)", Box::new(move || {
            let c: Vec<_> = (0..n_layers).map(|_| (LayerKind::Baseline, true, fd_base)).collect();
            (AnyModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)), (n_layers * 2 * 32768 * dim * 2) as f64 / 1024.0)
        })),
        ("DeltaStream v1.1 (3-Tier)", Box::new(move || {
            let m = DeltaStreamV11Model::new(256, 256, dim, n_heads, &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1), false, None, seed);
            let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
            (AnyModel::Ds11(m), skb)
        })),
        ("SWA256 + MES-KV (5:1)", Box::new(move || {
            let c: Vec<_> = (0..n_layers).map(|l| if l == 0 { (mes_kv, false, fd_mkv) } else { (swa256, true, fd_swa) }).collect();
            let skb = (5 * 2 * 256 * dim * 2 + (2 * 64 * dim + 2 * 64 * dim) * 2) as f64 / 1024.0;
            (AnyModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)), skb)
        })),
        ("SWA256 + MES-TPR (5:1)", Box::new(move || {
            let c: Vec<_> = (0..n_layers).map(|l| if l == 0 { (mes_tpr, false, fd_mtpr) } else { (swa256, true, fd_swa) }).collect();
            let skb = (5 * 2 * 256 * dim * 2 + ((dim / 16) * 4096 + (dim / 16) * 64 * 48) * 2) as f64 / 1024.0;
            (AnyModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)), skb)
        })),
        ("SWA256 + DTPR-H (5:1 Dyn)", Box::new(move || {
            let c: Vec<_> = (0..n_layers).map(|l| if l == 2 { (dtpr_dyn, false, fd_dtpr) } else { (swa256, true, fd_swa) }).collect();
            let skb = (5 * 2 * 256 * dim * 2 + (dim / 2 / 16) * 4096 * 2) as f64 / 1024.0;
            (AnyModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)), skb)
        })),
        ("4-Exp [MESKV + MESTPR] Full", Box::new(move || {
            let m = MesMoeLM::new(256, 256, dim, n_heads, &make_mes_moe_full(n_layers, dim, n_heads, 64, 64, 0.70, 64), None, seed);
            let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
            (AnyModel::Moe(m), skb)
        })),
        ("4-Exp [MESKV + PureDTPR-H] F", Box::new(move || {
            let m = MesMoeLM::new(256, 256, dim, n_heads, &make_mes_moe_full_ex(n_layers, dim, n_heads, 64, 64, 0.70, 0, 0, false, false, true), None, seed);
            let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
            (AnyModel::Moe(m), skb)
        })),
        ("4-Exp [KV+QAKS + DTPR-H] F", Box::new(move || {
            let m = MesMoeLM::new(256, 256, dim, n_heads, &make_mes_moe_full_ex(n_layers, dim, n_heads, 64, 64, 0.70, 0, 0, true, false, true), None, seed);
            let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
            (AnyModel::Moe(m), skb)
        })),
        ("SWA+[MESKV + MESTPR] (5:1)", Box::new(move || {
            let m = MesMoeLM::new(256, 256, dim, n_heads, &make_swa_mes_moe_hybrid(n_layers, dim, n_heads, 256, 64, 64, 0.70, 64, false), None, seed);
            let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
            (AnyModel::Moe(m), skb)
        })),
        ("SWA+[MESKV + PureDTPR-H] 5:1", Box::new(move || {
            let m = MesMoeLM::new(256, 256, dim, n_heads, &make_swa_mes_moe_hybrid_ex(n_layers, dim, n_heads, 256, 64, 64, 0.70, 0, 0, false, false, true, false), None, seed);
            let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
            (AnyModel::Moe(m), skb)
        })),
        ("SWA+[KV+QAKS + DTPR-H] (5:1)", Box::new(move || {
            let m = MesMoeLM::new(256, 256, dim, n_heads, &make_swa_mes_moe_hybrid_ex(n_layers, dim, n_heads, 256, 64, 64, 0.70, 0, 0, true, false, true, false), None, seed);
            let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
            (AnyModel::Moe(m), skb)
        })),
    ];

    println!("==================================================================================================================");
    if let Some(st) = fixed_steps {
        println!("  4-EXPERT MEMORY MoE LM & 64x EXTRAPOLATION — EQUAL-STEP ({} steps, d=256, H=4, L=6, T=512, B=8)", st);
    } else {
        println!("  4-EXPERT MEMORY MoE LM & 64x EXTRAPOLATION — EQUAL WALL-CLOCK ({:.0}s/model, d=256, H=4, L=6, T=512, B=8)", seconds);
    }
    println!("==================================================================================================================");
    println!("{:<28} | {:>6} | {:>10} | {:>6} | {:>9} | {:>8} | {:>8}", "Architecture", "Params", "State@32K", "Steps", "Bytes/s", "Val BPB", "Delta");
    println!("{}", "-".repeat(94));

    let mut base_bpb = 0.0f32;
    for (idx, (label, build)) in builders.into_iter().enumerate() {
        backend::clear_pool();
        let (mut m, skb) = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut trng = Rng::new(12345 ^ seed);
        let mut secs = 0.0f64;
        let mut step = 0usize;
        while if let Some(ms) = fixed_steps { step < ms } else { secs < seconds } {
            let t0 = Instant::now();
            step += 1;
            let frac = if let Some(ms) = fixed_steps { (step as f32 / ms as f32).min(1.0) } else { (secs / seconds).min(1.0) as f32 };
            let lr = if frac < 0.05 {
                lr_max * (frac / 0.05).max(0.05)
            } else {
                let p = (frac - 0.05) / 0.95;
                lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let mut in_t = Vec::with_capacity(batch * seq_len);
            let mut tg_t = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = trng.next_u64() % (train_shard.num_tokens - (seq_len as u64 + 1));
                let (s, g) = train_shard.read_window(off, seq_len).unwrap();
                in_t.extend_from_slice(&s);
                tg_t.extend_from_slice(&g);
            }
            m.train_lm(&in_t, &tg_t, batch, seq_len, lr, step);
            backend::sync();
            secs += t0.elapsed().as_secs_f64();
        }
        let mut vloss = 0.0f32;
        for (in_t, tg_t) in &val_batches {
            let logits = m.forward_eval(in_t, batch, seq_len);
            vloss += backend::cross_entropy(&logits, tg_t, batch * seq_len, 256).0;
        }
        let vbpb = (vloss / val_batches.len() as f32) / std::f32::consts::LN_2;
        if idx == 0 { base_bpb = vbpb; }
        let delta = vbpb - base_bpb;
        let bps = (step * batch * seq_len) as f64 / secs.max(1e-6);
        let st_str = if skb >= 1024.0 { format!("{:>7.2} MB", skb / 1024.0) } else { format!("{:>7.1} KB", skb) };
        println!("{:<28} | {:>5.2}M | {:>10} | {:>6} | {:>9.0} | {:>8.4} | {:>+8.4}", label, pm, st_str, step, bps, vbpb, delta);
        if let AnyModel::Moe(ref mm) = m {
            let g = mm.avg_expert_gates();
            println!(
                "    [Router Gates] MESKV#0={:4.1}% | MESKV#1={:4.1}% | MESTPR#0={:4.1}% | MESTPR#1={:4.1}%",
                g[0] * 100.0, g[1] * 100.0, g[2] * 100.0, g[3] * 100.0
            );
        }
        if !eval_lens.is_empty() {
            let mut parts = Vec::with_capacity(eval_lens.len());
            for &elen in eval_lens {
                backend::clear_pool();
                let n_win = ((val_shard.num_tokens as usize).saturating_sub(1) / elen).clamp(1, 4);
                let mut erng = Rng::new(88888 ^ (elen as u64));
                let mut sum = 0.0f32;
                for _ in 0..n_win {
                    let off = erng.next_u64() % (val_shard.num_tokens - (elen as u64 + 1));
                    let (s, g) = val_shard.read_window(off, elen).unwrap();
                    let logits = m.forward_eval(&s, 1, elen);
                    sum += backend::cross_entropy(&logits, &g, elen, 256).0 / std::f32::consts::LN_2;
                }
                backend::sync();
                parts.push(format!("L={}: {:.4}", elen, sum / n_win as f32));
            }
            println!("    [Zero-Shot Extrap] {}", parts.join(" | "));
        }
        drop(m);
        backend::clear_pool();
    }
    println!();

    if run_prof {
        let (pd, ph, pl) = (512usize, 8usize, 16usize);
        let lens = [512usize, 2048, 8192, 16384, 32768];
        println!("==================================================================================================================");
        println!("  50M-SCALE O(1) STATE FOOTPRINT & 32K PREFILL THROUGHPUT (`d=512, H=8, L=16, B=1`)");
        println!("==================================================================================================================");
        println!("{:<28} | {:>6} | {:>10} | {:>9} | {:>9} | {:>9} | {:>11}", "Architecture", "Params", "State@128K", "T=2048", "T=8192", "T=32768", "32K tok/s");
        println!("{}", "-".repeat(98));

        let toks_all: Vec<usize> = (0..32768).map(|i| (i * 31 + 7) % 256).collect();
        type BP = Box<dyn Fn() -> (AnyModel, f64)>;
        let prof_list: Vec<(&str, BP)> = vec![
            ("DeltaStream v1.1 (3-Tier)", Box::new(move || {
                let m = DeltaStreamV11Model::new(256, 256, pd, ph, &make_ds11_3tier_schedule(pl, pd, ph, 1), false, None, 42);
                let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                (AnyModel::Ds11(m), mb)
            })),
            ("4-Exp [MESKV + MESTPR] Full", Box::new(move || {
                let m = MesMoeLM::new(256, 256, pd, ph, &make_mes_moe_full(pl, pd, ph, 64, 64, 0.70, 64), None, 42);
                let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                (AnyModel::Moe(m), mb)
            })),
            ("4-Exp [MESKV + PureDTPR-H] F", Box::new(move || {
                let m = MesMoeLM::new(256, 256, pd, ph, &make_mes_moe_full_ex(pl, pd, ph, 64, 64, 0.70, 0, 0, false, false, true), None, 42);
                let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                (AnyModel::Moe(m), mb)
            })),
            ("4-Exp [KV+QAKS + DTPR-H] F", Box::new(move || {
                let m = MesMoeLM::new(256, 256, pd, ph, &make_mes_moe_full_ex(pl, pd, ph, 64, 64, 0.70, 0, 0, true, false, true), None, 42);
                let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                (AnyModel::Moe(m), mb)
            })),
            ("SWA+[MESKV + MESTPR] (5:1)", Box::new(move || {
                let m = MesMoeLM::new(256, 256, pd, ph, &make_swa_mes_moe_hybrid(pl, pd, ph, 256, 64, 64, 0.70, 64, false), None, 42);
                let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                (AnyModel::Moe(m), mb)
            })),
            ("SWA+[MESKV + PureDTPR-H] 5:1", Box::new(move || {
                let m = MesMoeLM::new(256, 256, pd, ph, &make_swa_mes_moe_hybrid_ex(pl, pd, ph, 256, 64, 64, 0.70, 0, 0, false, false, true, false), None, 42);
                let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                (AnyModel::Moe(m), mb)
            })),
            ("SWA+[KV+QAKS + DTPR-H] (5:1)", Box::new(move || {
                let m = MesMoeLM::new(256, 256, pd, ph, &make_swa_mes_moe_hybrid_ex(pl, pd, ph, 256, 64, 64, 0.70, 0, 0, true, false, true, false), None, 42);
                let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                (AnyModel::Moe(m), mb)
            })),
        ];

        for (label, build) in prof_list {
            backend::clear_pool();
            let (m, mb) = build();
            let pm = m.param_count() as f64 / 1e6;
            let mut ms_map = Vec::new();
            for &l in &[2048usize, 8192, 32768] {
                let sl = &toks_all[..l];
                let _ = m.forward_eval(sl, 1, l);
                backend::sync();
                let mut ts = Vec::with_capacity(3);
                for _ in 0..3 {
                    let t0 = Instant::now();
                    let _ = m.forward_eval(sl, 1, l);
                    backend::sync();
                    ts.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
                ms_map.push(ts[1]);
            }
            let _ = lens;
            let tok_s = 32768.0 / (ms_map[2] / 1000.0);
            println!(
                "{:<28} | {:>5.1}M | {:>7.2} MB | {:>7.1}ms | {:>7.1}ms | {:>7.1}ms | {:>11.0}",
                label, pm, mb, ms_map[0], ms_map[1], ms_map[2], tok_s
            );
            drop(m);
            backend::clear_pool();
        }
        println!();
    }
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("all");
    let mut seconds = 15.0f64;
    let mut steps_opt: Option<usize> = None;
    let mut seed = 42u64;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => { seconds = args[i + 1].parse().unwrap(); i += 2; }
            "--steps" if i + 1 < args.len() => { steps_opt = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--seed" if i + 1 < args.len() => { seed = args[i + 1].parse().unwrap(); i += 2; }
            _ => { i += 1; }
        }
    }
    let train_p = "/home/nixos/.hyph/data/train.bin";
    let val_p = "/home/nixos/.hyph/data/val.bin";
    let _ = fs::create_dir_all("experiments/mes_moe_comparison");
    let _ = (make_deltaflow_schedule, RtcConfig::v11_default);

    match sub {
        "verify" => run_verify(),
        "mqar" => run_mqar_showdown(steps_opt.map(|s| s.min(600)).unwrap_or(600), steps_opt.unwrap_or(1000), seed),
        "s3-z" => run_s3_and_zloop_showdown(steps_opt.unwrap_or(900), 750, seed),
        "lm" => run_lm_and_profile(train_p, val_p, seconds, steps_opt, &[512, 2048, 8192, 32768], false, seed),
        "profile" => run_lm_and_profile(train_p, val_p, 1.0, Some(1), &[], true, seed),
        "all" => {
            run_verify();
            run_mqar_showdown(600, 1000, seed);
            run_s3_and_zloop_showdown(900, 750, seed);
            run_lm_and_profile(train_p, val_p, seconds, None, &[512, 2048, 8192, 32768], true, seed);
            run_lm_and_profile(train_p, val_p, seconds, Some(400), &[512, 2048, 8192, 32768], false, seed);
        }
        _ => println!("Usage: mes_moe_runner <verify|mqar|s3-z|lm|profile|all> [--seconds F] [--steps N]"),
    }
}
