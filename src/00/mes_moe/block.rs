#[allow(unused_imports)]
use super::*;

pub(crate) fn clone_buf(b: &Buf) -> Buf {
    let mut out = Buf::uninit(b.len());
    out.copy_range_from(0, b, 0, b.len());
    out
}

pub(crate) fn unit_l2_gamma(hd: usize) -> Buf {
    let g = 1.0f32 / (hd as f32).sqrt();
    Buf::from_slice(&vec![g; hd])
}

pub(crate) struct MoeParam {
    pub(crate) w: Buf,
    pub(crate) g: Buf,
    pub(crate) m: Buf,
    pub(crate) v: Buf,
    pub(crate) wd_mult: f32,
    pub(crate) lr_mult: f32,
}

impl MoeParam {
    pub(crate) fn new(w: Buf, wd_mult: f32, lr_mult: f32) -> Self {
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
    pub(crate) fn zero_grad(&mut self) {
        self.g.zero_fill();
    }
    pub(crate) fn step(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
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

pub(crate) fn make_dyn_qaks_w(dim: usize, n_heads: usize, std_d: f32, rng: &mut Rng) -> Buf {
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
        MoeLayerSpec::MesMoe {
            use_kv_qaks,
            use_tpr_bank,
            half_tpr,
            ..
        } => {
            let d_kv = d;
            let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 {
                64
            } else {
                32
            };
            let h_kv = d_kv / hd_kv;
            let d_tpr = if half_tpr { d / 2 } else { d };
            let h_tpr = d_tpr / 16;
            let qaks_kv_p = if use_kv_qaks { d * 2 * h_kv } else { 0 };
            let kv_p = d * 3 * d_kv + 2 * hd_kv + qaks_kv_p + 3 * d * h_kv;
            let tpr_bank_p = if use_tpr_bank {
                d * h_tpr + 2 * h_tpr
            } else {
                0
            };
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

pub(crate) struct RouterOut {
    pub(crate) probs4: Buf, // [rows * 4] on GPU: (p_kv, s_kv0_w, s_kv0_r, s_tpr0_r)
    pub(crate) beta_kv_routed: Buf, // [rows * h_kv] on GPU
}

pub(crate) const GAMMA_SHARD_KV: f32 = 2.0;

// =============================================================================
// Block Implementation (`SWA` or `MesMoe` 4-Expert Heterogeneous Memory MoE)
// =============================================================================

pub(crate) struct MesMoeBlock {
    pub(crate) spec: MoeLayerSpec,
    pub(crate) ffn_d: usize,
    pub(crate) norm1: MoeParam,
    pub(crate) post_norm1: MoeParam,
    pub(crate) norm2: MoeParam,
    pub(crate) post_norm2: MoeParam,

    // For SWA
    pub(crate) swa_qkv: Option<MoeParam>,
    pub(crate) swa_qn: Option<MoeParam>,
    pub(crate) swa_kn: Option<MoeParam>,

    // For MesMoe: Expert 0 & 1 (`MESKV #0`, `MESKV #1`)
    pub(crate) kv_qkv: Option<MoeParam>,
    pub(crate) kv_qn: Option<MoeParam>,
    pub(crate) kv_kn: Option<MoeParam>,
    pub(crate) kv_qaks: Option<MoeParam>,
    pub(crate) kv_beta: Option<MoeParam>,
    pub(crate) kv_gloc: Option<MoeParam>,
    pub(crate) kv_gglb: Option<MoeParam>,

    // For MesMoe: Expert 2 & 3 (`MESTPR #0`, `MESTPR #1`)
    pub(crate) tpr_main: Option<MoeParam>,
    pub(crate) tpr_gates: Option<MoeParam>,
    pub(crate) tpr_qaks: Option<MoeParam>,
    pub(crate) tpr_alpha: Option<MoeParam>,
    pub(crate) tpr_tau_surp: Option<MoeParam>,
    pub(crate) tpr_tau_merge: Option<MoeParam>,

    // 4-Expert Key-Query Aligned Router + Aux-Loss-Free Running Biases
    pub(crate) r_wfam: Option<MoeParam>,
    pub(crate) r_bfam: Option<MoeParam>,
    pub(crate) r_wkv_sh: Option<MoeParam>,
    pub(crate) r_wtpr_sh: Option<MoeParam>,
    pub(crate) bal_fam: Cell<f32>,
    pub(crate) bal_kv: Cell<f32>,
    pub(crate) bal_tpr: Cell<f32>,
    pub(crate) fwd_tick: Cell<usize>,
    pub(crate) last_gates: Cell<[f32; 4]>,

    pub(crate) o_w: MoeParam,
    pub(crate) ffn_w1: MoeParam,
    pub(crate) ffn_w2: MoeParam,
}

pub(crate) enum MoeMixerTape {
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

pub(crate) struct MoeBlockTape {
    pub(crate) rows: usize,
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
    pub(crate) x_in: Buf,
    pub(crate) h1: Buf,
    pub(crate) mixer_tape: MoeMixerTape,
    pub(crate) y_comb: Buf,
    pub(crate) o_proj: Buf,
    pub(crate) x_mid: Buf,
    pub(crate) h2: Buf,
    pub(crate) f1: Buf,
    pub(crate) f_act: Buf,
    pub(crate) f2: Buf,
}

impl MesMoeBlock {
    pub(crate) fn new(
        spec: MoeLayerSpec,
        d: usize,
        n_heads: usize,
        n_layers: usize,
        ffn_d: usize,
        rng: &mut Rng,
    ) -> Self {
        let hd = d / n_heads;
        let std_d = 1.0 / (d as f32).sqrt();
        let std_out = 1.0 / ((2.0 * n_layers as f32) * d as f32).sqrt();

        let (
            swa_qkv,
            swa_qn,
            swa_kn,
            kv_qkv,
            kv_qn,
            kv_kn,
            kv_qaks,
            kv_beta,
            kv_gloc,
            kv_gglb,
            tpr_main,
            tpr_gates,
            tpr_qaks,
            tpr_alpha,
            tpr_tau_surp,
            tpr_tau_merge,
            r_wfam,
            r_bfam,
            r_wkv_sh,
            r_wtpr_sh,
        ) = match spec {
            MoeLayerSpec::Swa { .. } => (
                Some(MoeParam::new(rng.normal_buf(d * 3 * d, std_d), 1.0, 1.0)),
                Some(MoeParam::new(Buf::from_slice(&vec![1.0f32; hd]), 0.0, 1.0)),
                Some(MoeParam::new(Buf::from_slice(&vec![1.0f32; hd]), 0.0, 1.0)),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ),
            MoeLayerSpec::MesMoe {
                use_kv_qaks,
                use_tpr_bank,
                half_tpr,
                ..
            } => {
                let d_kv = d;
                let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 {
                    64
                } else {
                    32
                };
                let h_kv = d_kv / hd_kv;
                let d_tpr = if half_tpr { d / 2 } else { d };
                let h_tpr = d_tpr / 16;

                let (tpr_alpha, tpr_tau_surp, tpr_tau_merge) = if use_tpr_bank {
                    let ts_init: Vec<f32> = (0..h_tpr)
                        .map(|hi| {
                            let u = if h_tpr > 1 {
                                hi as f32 / (h_tpr - 1) as f32
                            } else {
                                0.5
                            };
                            let ts = 0.25 + 0.50 * u;
                            (ts.exp() - 1.0).max(1e-4).ln()
                        })
                        .collect();
                    let tm_init: Vec<f32> = (0..h_tpr)
                        .map(|hi| {
                            let perm = (hi * 3 + 1) % h_tpr.max(1);
                            let u = if h_tpr > 1 {
                                perm as f32 / (h_tpr - 1) as f32
                            } else {
                                0.5
                            };
                            let tm = 0.45 + 0.45 * u;
                            (tm / (1.0 - tm)).ln()
                        })
                        .collect();
                    (
                        Some(MoeParam::new(
                            rng.normal_buf(d * h_tpr, 0.1 * std_d),
                            1.0,
                            1.0,
                        )),
                        Some(MoeParam::new(Buf::from_slice(&ts_init), 0.0, 10.0)),
                        Some(MoeParam::new(Buf::from_slice(&tm_init), 0.0, 10.0)),
                    )
                } else {
                    (None, None, None)
                };

                let qaks_kv = if use_kv_qaks {
                    Some(MoeParam::new(
                        make_dyn_qaks_w(d, h_kv, std_d, rng),
                        1.0,
                        1.0,
                    ))
                } else {
                    None
                };

                let std_ke = 1.0 / ((d_kv / 2) as f32).sqrt();
                let std_te = 1.0 / ((d_tpr / 2) as f32).sqrt();

                (
                    None,
                    None,
                    None,
                    Some(MoeParam::new(rng.normal_buf(d * 3 * d_kv, std_d), 1.0, 1.0)),
                    Some(MoeParam::new(
                        Buf::from_slice(&vec![1.0f32; hd_kv]),
                        0.0,
                        1.0,
                    )),
                    Some(MoeParam::new(
                        Buf::from_slice(&vec![1.0f32; hd_kv]),
                        0.0,
                        1.0,
                    )),
                    qaks_kv,
                    Some(MoeParam::new(
                        rng.normal_buf(d * h_kv, 0.1 * std_d),
                        1.0,
                        1.0,
                    )),
                    Some(MoeParam::new(
                        rng.normal_buf(d * h_kv, 0.1 * std_d),
                        1.0,
                        1.0,
                    )),
                    Some(MoeParam::new(
                        rng.normal_buf(d * h_kv, 0.1 * std_d),
                        1.0,
                        1.0,
                    )),
                    Some(MoeParam::new(
                        rng.normal_buf(d * 5 * d_tpr, std_d),
                        1.0,
                        1.0,
                    )),
                    Some(MoeParam::new(
                        rng.normal_buf(d * 2 * h_tpr, 0.1 * std_d),
                        1.0,
                        1.0,
                    )),
                    Some(MoeParam::new(
                        make_dyn_qaks_w(d, h_tpr, std_d, rng),
                        1.0,
                        1.0,
                    )),
                    tpr_alpha,
                    tpr_tau_surp,
                    tpr_tau_merge,
                    Some(MoeParam::new(rng.normal_buf(d, 0.2 * std_d), 0.0, 4.0)),
                    Some(MoeParam::new(Buf::from_slice(&[0.0f32]), 0.0, 4.0)),
                    Some(MoeParam::new(
                        rng.normal_buf(d_kv / 2, 0.5 * std_ke),
                        0.0,
                        2.0,
                    )),
                    Some(MoeParam::new(
                        rng.normal_buf(d_tpr / 2, 0.5 * std_te),
                        0.0,
                        2.0,
                    )),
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
            swa_qkv,
            swa_qn,
            swa_kn,
            kv_qkv,
            kv_qn,
            kv_kn,
            kv_qaks,
            kv_beta,
            kv_gloc,
            kv_gglb,
            tpr_main,
            tpr_gates,
            tpr_qaks,
            tpr_alpha,
            tpr_tau_surp,
            tpr_tau_merge,
            r_wfam,
            r_bfam,
            r_wkv_sh,
            r_wtpr_sh,
            bal_fam: Cell::new(0.0),
            bal_kv: Cell::new(0.0),
            bal_tpr: Cell::new(0.0),
            fwd_tick: Cell::new(0),
            last_gates: Cell::new([0.25; 4]),
            o_w: MoeParam::new(rng.normal_buf(o_in_d * d, std_o), 1.0, 1.0),
            ffn_w1: MoeParam::new(rng.normal_buf(d * ffn_d, std_d), 1.0, 1.0),
            ffn_w2: MoeParam::new(
                rng.normal_buf(
                    ffn_d * d,
                    1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt(),
                ),
                1.0,
                1.0,
            ),
        }
    }

    pub(crate) fn collect_params<'a>(&'a self, out: &mut Vec<&'a MoeParam>) {
        out.push(&self.norm1);
        out.push(&self.post_norm1);
        out.push(&self.norm2);
        out.push(&self.post_norm2);
        for opt in [
            &self.swa_qkv,
            &self.swa_qn,
            &self.swa_kn,
            &self.kv_qkv,
            &self.kv_qn,
            &self.kv_kn,
            &self.kv_qaks,
            &self.kv_beta,
            &self.kv_gloc,
            &self.kv_gglb,
            &self.tpr_main,
            &self.tpr_gates,
            &self.tpr_qaks,
            &self.tpr_alpha,
            &self.tpr_tau_surp,
            &self.tpr_tau_merge,
            &self.r_wfam,
            &self.r_bfam,
            &self.r_wkv_sh,
            &self.r_wtpr_sh,
        ] {
            if let Some(ref p) = opt {
                out.push(p);
            }
        }
        out.push(&self.o_w);
        out.push(&self.ffn_w1);
        out.push(&self.ffn_w2);
    }

    pub(crate) fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut MoeParam>) {
        out.push(&mut self.norm1);
        out.push(&mut self.post_norm1);
        out.push(&mut self.norm2);
        out.push(&mut self.post_norm2);
        for opt in [
            &mut self.swa_qkv,
            &mut self.swa_qn,
            &mut self.swa_kn,
            &mut self.kv_qkv,
            &mut self.kv_qn,
            &mut self.kv_kn,
            &mut self.kv_qaks,
            &mut self.kv_beta,
            &mut self.kv_gloc,
            &mut self.kv_gglb,
            &mut self.tpr_main,
            &mut self.tpr_gates,
            &mut self.tpr_qaks,
            &mut self.tpr_alpha,
            &mut self.tpr_tau_surp,
            &mut self.tpr_tau_merge,
            &mut self.r_wfam,
            &mut self.r_bfam,
            &mut self.r_wkv_sh,
            &mut self.r_wtpr_sh,
        ] {
            if let Some(ref mut p) = opt {
                out.push(p);
            }
        }
        out.push(&mut self.o_w);
        out.push(&mut self.ffn_w1);
        out.push(&mut self.ffn_w2);
    }

    pub(crate) fn forward(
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
                let mut q_attn = backend::rmsnorm(
                    &q_pre,
                    &self.swa_qn.as_ref().unwrap().w,
                    rows * n_heads,
                    hd,
                    1e-6,
                );
                let mut k_attn = backend::rmsnorm(
                    &k_pre,
                    &self.swa_kn.as_ref().unwrap().w,
                    rows * n_heads,
                    hd,
                    1e-6,
                );
                backend::rope_qk_inplace_batched(
                    &mut q_attn,
                    &mut k_attn,
                    batch,
                    seq_len,
                    n_heads,
                    hd,
                    0,
                    10000.0,
                );
                let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
                    &q_attn,
                    &k_attn,
                    &v_pre,
                    batch,
                    seq_len,
                    n_heads,
                    hd,
                    Some(window),
                );
                let yc = clone_buf(&o_attn);
                (
                    yc,
                    MoeMixerTape::Swa {
                        q_pre,
                        k_pre,
                        v_pre,
                        q_attn,
                        k_attn,
                        o_attn,
                        lse,
                    },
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
                let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 {
                    64
                } else {
                    32
                };
                let h_kv = d_kv / hd_kv;
                let d_tpr = if half_tpr { d / 2 } else { d };
                let h_tpr = d_tpr / 16;

                // 1. Prep MESKV #0 & #1 projections (Pure NoPE or +QAKS Exact Episodic KV Banks)
                let qkv_kv =
                    backend::linear(&h1, &self.kv_qkv.as_ref().unwrap().w, rows, d, 3 * d_kv);
                let (q_pre_kv, k_pre_kv, v_pre_kv) = backend::qkv_split(&qkv_kv, rows, d_kv);
                let q_norm_kv = backend::rmsnorm(
                    &q_pre_kv,
                    &self.kv_qn.as_ref().unwrap().w,
                    rows * h_kv,
                    hd_kv,
                    1e-6,
                );
                let k_norm_kv = backend::rmsnorm(
                    &k_pre_kv,
                    &self.kv_kn.as_ref().unwrap().w,
                    rows * h_kv,
                    hd_kv,
                    1e-6,
                );

                let (k_eff_kv_opt, k_inv_kv_opt, gv_kv_opt) = if use_kv_qaks {
                    let gv =
                        backend::linear(&h1, &self.kv_qaks.as_ref().unwrap().w, rows, d, 2 * h_kv);
                    let (ke, ki) = backend::ds11_qaks_swiglu_fwd(
                        &k_norm_kv, &q_norm_kv, &gv, batch, seq_len, h_kv, hd_kv,
                    );
                    (Some(ke), Some(ki), Some(gv))
                } else {
                    (None, None, None)
                };
                let k_kv_ref = k_eff_kv_opt.as_ref().unwrap_or(&k_norm_kv);
                let beta_kv_raw =
                    backend::linear(&h1, &self.kv_beta.as_ref().unwrap().w, rows, d, h_kv);
                let gloc_kv =
                    backend::linear(&h1, &self.kv_gloc.as_ref().unwrap().w, rows, d, h_kv);
                let gglb_kv =
                    backend::linear(&h1, &self.kv_gglb.as_ref().unwrap().w, rows, d, h_kv);

                // 2. Prep MESTPR / Pure DTPR-H #0 & #1 projections + Dyn-SwiGLU QAKS-R1Only
                let proj_tpr =
                    backend::linear(&h1, &self.tpr_main.as_ref().unwrap().w, rows, d, 5 * d_tpr);
                let gates_tpr =
                    backend::linear(&h1, &self.tpr_gates.as_ref().unwrap().w, rows, d, 2 * h_tpr);
                let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta_tpr_raw) =
                    backend::tpr_prep_fwd(&proj_tpr, &gates_tpr, rows, h_tpr, 1, topk_tpr);
                let gv_tpr =
                    backend::linear(&h1, &self.tpr_qaks.as_ref().unwrap().w, rows, d, 2 * h_tpr);
                let (r1_sh, r1_sh_inv) =
                    backend::qaks_swiglu_fwd(&r1, &q1, &gv_tpr, None, batch, seq_len, h_tpr);
                let alpha_tpr_opt = if use_tpr_bank {
                    Some(backend::linear(
                        &h1,
                        &self.tpr_alpha.as_ref().unwrap().w,
                        rows,
                        d,
                        h_tpr,
                    ))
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
                let ro = RouterOut {
                    probs4,
                    beta_kv_routed,
                };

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
                            self.bal_kv.set(
                                (self.bal_kv.get() + 0.12 * (0.5 - kv0_frac)).clamp(-2.0, 2.0),
                            );
                        }
                        if pt_mean > 0.04 {
                            self.bal_tpr.set(
                                (self.bal_tpr.get() + 0.12 * (0.5 - tpr0_frac)).clamp(-2.0, 2.0),
                            );
                        }
                    }
                }

                // 4. Batched Fused Execution of MESKV #0 + #1
                let (o_swa_kv, lse_swa_kv) = backend::online_sdpa_fwd_lse_batched(
                    &q_norm_kv,
                    k_kv_ref,
                    &v_pre_kv,
                    batch,
                    seq_len,
                    h_kv,
                    hd_kv,
                    Some(chunk_kv),
                );
                let (mes_tape, o_lm_kv, lse_lm_kv) = backend::mes_kv_fwd(
                    &q_norm_kv,
                    k_kv_ref,
                    &v_pre_kv,
                    &ro.beta_kv_routed,
                    batch,
                    seq_len,
                    h_kv,
                    hd_kv,
                    chunk_kv,
                    cap_kv,
                    tau_kv,
                );
                let y_kv = backend::mes_lse_merge_fwd(
                    &o_swa_kv,
                    &lse_swa_kv,
                    &o_lm_kv,
                    &lse_lm_kv,
                    &gloc_kv,
                    &gglb_kv,
                    batch,
                    seq_len,
                    h_kv,
                    hd_kv,
                );

                // 5. Batched Fused Execution of MESTPR (3D Bank) OR Pure DTPR-H (Zero Bank!) #0 + #1
                let (y_tpr, s_ckpt_tpr, surp_tpr_opt, bank_tape_tpr_opt) = if use_tpr_bank {
                    let (y_base_tpr, s_ckpt, surp) = backend::tri_delta_tpr_fwd_surp(
                        &r1_sh,
                        &r2,
                        &q1,
                        &q2,
                        &f,
                        &gamma,
                        &beta_tpr_raw,
                        batch,
                        seq_len,
                        h_tpr,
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
                        &r1_sh,
                        &r2,
                        &q1,
                        &q2,
                        &f,
                        &gamma,
                        &beta_tpr_raw,
                        batch,
                        seq_len,
                        h_tpr,
                    );
                    (y_pure, s_ckpt, None, None)
                };

                // 6. Router-Weighted Readout Combination across the 4 Experts on GPU -> [rows, d_kv + d_tpr]
                let y_comb =
                    backend::moe4_combine_fwd(&y_kv, &y_tpr, &ro.probs4, rows, d_kv, h_kv, d_tpr);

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

    pub(crate) fn backward(
        &mut self,
        dx_out: &Buf,
        tp: &MoeBlockTape,
        d: usize,
        n_heads: usize,
    ) -> Buf {
        let rows = tp.rows;
        let batch = tp.batch;
        let seq_len = tp.seq_len;
        let hd = d / n_heads;

        let df2 = backend::rmsnorm_backward(
            &tp.f2,
            &self.post_norm2.w,
            dx_out,
            &mut self.post_norm2.g,
            rows,
            d,
            1e-6,
        );
        let df_act = backend::linear_backward(
            &df2,
            &tp.f_act,
            &self.ffn_w2.w,
            &mut self.ffn_w2.g,
            rows,
            self.ffn_d,
            d,
        );
        let df1 = backend::relu2_backward(&tp.f1, &df_act);
        let dh2 = backend::linear_backward(
            &df1,
            &tp.h2,
            &self.ffn_w1.w,
            &mut self.ffn_w1.g,
            rows,
            d,
            self.ffn_d,
        );
        let dx_mid_n = backend::rmsnorm_backward(
            &tp.x_mid,
            &self.norm2.w,
            &dh2,
            &mut self.norm2.g,
            rows,
            d,
            1e-6,
        );
        let dx_mid = backend::axpy(dx_out, &dx_mid_n, 1.0);

        let o_in_d = match self.spec {
            MoeLayerSpec::Swa { .. } => d,
            MoeLayerSpec::MesMoe { half_tpr, .. } => d + if half_tpr { d / 2 } else { d },
        };
        let do_proj = backend::rmsnorm_backward(
            &tp.o_proj,
            &self.post_norm1.w,
            &dx_mid,
            &mut self.post_norm1.g,
            rows,
            d,
            1e-6,
        );
        let dy_comb = backend::linear_backward(
            &do_proj,
            &tp.y_comb,
            &self.o_w.w,
            &mut self.o_w.g,
            rows,
            o_in_d,
            d,
        );

        let dh1 = match (&self.spec, &tp.mixer_tape) {
            (
                MoeLayerSpec::Swa { window },
                MoeMixerTape::Swa {
                    q_pre,
                    k_pre,
                    v_pre,
                    q_attn,
                    k_attn,
                    o_attn,
                    lse,
                },
            ) => {
                let (mut dq, mut dk, dv) = backend::online_sdpa_backward_batched(
                    q_attn,
                    k_attn,
                    v_pre,
                    o_attn,
                    &dy_comb,
                    lse,
                    batch,
                    seq_len,
                    n_heads,
                    hd,
                    Some(*window),
                );
                backend::rope_qk_backward_inplace_batched(
                    &mut dq, &mut dk, batch, seq_len, n_heads, hd, 0, 10000.0,
                );
                let qn = self.swa_qn.as_mut().unwrap();
                let kn = self.swa_kn.as_mut().unwrap();
                let dq_pre = backend::rmsnorm_backward(
                    q_pre,
                    &qn.w,
                    &dq,
                    &mut qn.g,
                    rows * n_heads,
                    hd,
                    1e-6,
                );
                let dk_pre = backend::rmsnorm_backward(
                    k_pre,
                    &kn.w,
                    &dk,
                    &mut kn.g,
                    rows * n_heads,
                    hd,
                    1e-6,
                );
                let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv, rows, d);
                let sw = self.swa_qkv.as_mut().unwrap();
                backend::linear_backward(&dqkv, &tp.h1, &sw.w, &mut sw.g, rows, d, 3 * d)
            }
            (
                MoeLayerSpec::MesMoe {
                    chunk_kv,
                    topk_tpr,
                    use_kv_qaks,
                    use_tpr_bank,
                    ..
                },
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
                    k_eff_kv,
                    k_inv_kv,
                    gv_kv,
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
                    surp_tpr,
                    alpha_tpr,
                    bank_tape_tpr,
                    y_tpr,
                    ro,
                },
            ) => {
                // First split dy_comb into (dy_kv, dy_tpr) on GPU using forward router gates
                let (dy_kv_buf, dy_tpr_buf) =
                    backend::moe4_split_dy(&dy_comb, &ro.probs4, rows, *d_kv, *h_kv, *d_tpr);

                // Backward through MESKV #0 + #1
                let k_kv_ref = k_eff_kv.as_ref().unwrap_or(k_norm_kv);
                let (o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                    o_swa_kv, lse_swa_kv, o_lm_kv, lse_lm_kv, gloc_kv, gglb_kv, &dy_kv_buf, batch,
                    seq_len, *h_kv, *hd_kv,
                );
                let (dq_swa, mut dk_eff_kv_g, mut dv_kv_g) = backend::online_sdpa_backward_batched(
                    q_norm_kv,
                    k_kv_ref,
                    v_pre_kv,
                    &o_union,
                    &do_swa,
                    lse_swa_kv,
                    batch,
                    seq_len,
                    *h_kv,
                    *hd_kv,
                    Some(*chunk_kv),
                );
                let (dq_mes, dbeta_kv_routed) = backend::mes_kv_bwd(
                    q_norm_kv,
                    k_kv_ref,
                    v_pre_kv,
                    &ro.beta_kv_routed,
                    mes_tape,
                    &o_union,
                    &do_lm,
                    lse_lm_kv,
                    &mut dk_eff_kv_g,
                    &mut dv_kv_g,
                    batch,
                    seq_len,
                    *h_kv,
                    *hd_kv,
                );
                let mut dq_norm_kv_g = backend::axpy(&dq_swa, &dq_mes, 1.0);

                // Backward through MESTPR (3D Bank) OR Pure DTPR-H #0 + #1
                let (
                    mut dr1_eff_g,
                    mut dr2_g,
                    mut dq1_g,
                    mut dq2_g,
                    mut df_g,
                    dgam_g,
                    dbeta_tpr_raw,
                ) = backend::tri_delta_tpr_bwd(
                    r1_sh,
                    r2,
                    q1,
                    q2,
                    f,
                    gamma,
                    beta_tpr_raw,
                    s_ckpt_tpr,
                    &dy_tpr_buf,
                    batch,
                    seq_len,
                    *h_tpr,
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
                let dh1_router =
                    backend::linear_backward(&dz_fam, &tp.h1, &r_wfam.w, &mut r_wfam.g, rows, d, 1);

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
                    dh1_kv_qaks = Some(backend::linear_backward(
                        &dgv,
                        &tp.h1,
                        &wq.w,
                        &mut wq.g,
                        rows,
                        d,
                        2 * *h_kv,
                    ));
                    dkn
                } else {
                    dk_eff_kv_g
                };
                let qn_kv = self.kv_qn.as_mut().unwrap();
                let kn_kv = self.kv_kn.as_mut().unwrap();
                let dq_pre_kv_g = backend::rmsnorm_backward(
                    q_pre_kv,
                    &qn_kv.w,
                    &dq_norm_kv_g,
                    &mut qn_kv.g,
                    rows * *h_kv,
                    *hd_kv,
                    1e-6,
                );
                let dk_pre_kv_g = backend::rmsnorm_backward(
                    k_pre_kv,
                    &kn_kv.w,
                    &dk_norm_kv_g,
                    &mut kn_kv.g,
                    rows * *h_kv,
                    *hd_kv,
                    1e-6,
                );
                let dqkv_kv_g =
                    backend::qkv_merge(&dq_pre_kv_g, &dk_pre_kv_g, &dv_kv_g, rows, *d_kv);
                let wqkv_kv = self.kv_qkv.as_mut().unwrap();
                let mut dh1_acc = backend::linear_backward(
                    &dqkv_kv_g,
                    &tp.h1,
                    &wqkv_kv.w,
                    &mut wqkv_kv.g,
                    rows,
                    d,
                    3 * *d_kv,
                );

                let wb_kv = self.kv_beta.as_mut().unwrap();
                let dh1_bkv = backend::linear_backward(
                    &dbeta_kv_routed,
                    &tp.h1,
                    &wb_kv.w,
                    &mut wb_kv.g,
                    rows,
                    d,
                    *h_kv,
                );
                let wgl = self.kv_gloc.as_mut().unwrap();
                let dh1_gl =
                    backend::linear_backward(&dgloc, &tp.h1, &wgl.w, &mut wgl.g, rows, d, *h_kv);
                let wgg = self.kv_gglb.as_mut().unwrap();
                let dh1_gg =
                    backend::linear_backward(&dgglb, &tp.h1, &wgg.w, &mut wgg.g, rows, d, *h_kv);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_bkv, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_gl, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_gg, 1.0);
                if let Some(ref dhq) = dh1_kv_qaks {
                    dh1_acc = backend::axpy(&dh1_acc, dhq, 1.0);
                }

                // Finish TPR QAKS + Prep + Linear backward
                let (dr1_n, dgv_tpr) = backend::qaks_swiglu_bwd_accum(
                    r1, q1, r1_sh, r1_sh_inv, gv_tpr, None, &dr1_eff_g, &mut dq1_g, None, batch,
                    seq_len, *h_tpr,
                );
                let (dproj_tpr, dgates_tpr) = backend::tpr_prep_bwd(
                    r1,
                    r1_inv,
                    r2,
                    r2_inv,
                    q1,
                    q1_inv,
                    q2,
                    q2_inv,
                    gamma,
                    beta_tpr_raw,
                    &dr1_n,
                    &dr2_g,
                    &dq1_g,
                    &dq2_g,
                    &df_g,
                    &dgam_g,
                    &dbeta_tpr_raw,
                    rows,
                    *h_tpr,
                    1,
                    *topk_tpr,
                );
                let w_tm = self.tpr_main.as_mut().unwrap();
                let dh1_tm = backend::linear_backward(
                    &dproj_tpr,
                    &tp.h1,
                    &w_tm.w,
                    &mut w_tm.g,
                    rows,
                    d,
                    5 * *d_tpr,
                );
                let w_tg = self.tpr_gates.as_mut().unwrap();
                let dh1_tg = backend::linear_backward(
                    &dgates_tpr,
                    &tp.h1,
                    &w_tg.w,
                    &mut w_tg.g,
                    rows,
                    d,
                    2 * *h_tpr,
                );
                let w_tq = self.tpr_qaks.as_mut().unwrap();
                let dh1_tq = backend::linear_backward(
                    &dgv_tpr,
                    &tp.h1,
                    &w_tq.w,
                    &mut w_tq.g,
                    rows,
                    d,
                    2 * *h_tpr,
                );

                dh1_acc = backend::axpy(&dh1_acc, &dh1_tm, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_tg, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_tq, 1.0);
                if let Some(ref dalpha_tpr) = dalpha_tpr_opt {
                    let w_ta = self.tpr_alpha.as_mut().unwrap();
                    let dh1_ta = backend::linear_backward(
                        dalpha_tpr,
                        &tp.h1,
                        &w_ta.w,
                        &mut w_ta.g,
                        rows,
                        d,
                        *h_tpr,
                    );
                    dh1_acc = backend::axpy(&dh1_acc, &dh1_ta, 1.0);
                }
                backend::axpy(&dh1_acc, &dh1_router, 1.0)
            }
            _ => unreachable!(),
        };

        let dx_in_n = backend::rmsnorm_backward(
            &tp.x_in,
            &self.norm1.w,
            &dh1,
            &mut self.norm1.g,
            rows,
            d,
            1e-6,
        );
        backend::axpy(&dx_mid, &dx_in_n, 1.0)
    }
}
