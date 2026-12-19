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

// =============================================================================
// Optimizer Parameter Wrapper
// =============================================================================

pub(crate) struct DsParam {
    pub(crate) w: Buf,
    pub(crate) g: Buf,
    pub(crate) m: Buf,
    pub(crate) v: Buf,
    pub(crate) wd_mult: f32,
    pub(crate) lr_mult: f32,
}

impl DsParam {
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

pub(crate) struct DsBlock {
    pub(crate) tier: DsTier,
    pub(crate) ffn_d: usize,
    pub(crate) norm1: DsParam,
    pub(crate) post_norm1: DsParam, // Sandwich RMSNorm post-mixer
    pub(crate) w_qkv: DsParam,
    pub(crate) conv4_w: Option<DsParam>,
    pub(crate) qaks_p: Option<DsParam>,
    pub(crate) w_a: Option<DsParam>,
    pub(crate) b_a: Option<DsParam>,
    pub(crate) w_b: Option<DsParam>, // beta (DeltaFlow) or eta (SynapseCore)
    pub(crate) b_b: Option<DsParam>,
    pub(crate) gamma_flow: Option<DsParam>,
    pub(crate) w0_ttt: Option<DsParam>,
    pub(crate) k0_slot: Option<DsParam>,
    pub(crate) v0_slot: Option<DsParam>,
    pub(crate) w_surp: Option<DsParam>,
    pub(crate) b_surp: Option<DsParam>,
    pub(crate) out_norm: DsParam,
    pub(crate) w_gate: DsParam,
    pub(crate) o_w: DsParam,
    pub(crate) norm2: DsParam,
    pub(crate) post_norm2: DsParam, // Sandwich RMSNorm post-FFN
    pub(crate) ffn_w1: DsParam,
    pub(crate) ffn_w2: DsParam,
}

pub(crate) enum DsTierTape {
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

pub(crate) struct DsBlockTape {
    pub(crate) rows: usize,
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
    pub(crate) x_in: Buf,
    pub(crate) h1: Buf,
    pub(crate) tier_tape: DsTierTape,
    pub(crate) o_gated: Buf,
    pub(crate) o_proj: Buf,
    pub(crate) x_mid: Buf,
    pub(crate) h2: Buf,
    pub(crate) f1: Buf,
    pub(crate) f_act: Buf,
    pub(crate) f2: Buf,
}

pub(crate) fn ds_tier_mixer_params(tier: DsTier, d: usize, h: usize) -> usize {
    let hd = d / h;
    let common = 2 * d + 3 * d * d + hd + 2 * d * d; // norm1+post_norm1 + w_qkv + out_norm + w_gate + o_w
    match tier {
        DsTier::DeltaFlow {
            qaks_mode,
            use_stateflow,
        } => {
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

pub(crate) fn init_conv4_identity(dim3: usize, rng: &mut Rng) -> Buf {
    let mut w = rng.normal_buf(4 * dim3, 0.02).to_vec();
    for d in 0..dim3 {
        w[d] = 1.0; // lag 0 = identity pass-through at init
    }
    Buf::from_slice(&w)
}

pub(crate) fn init_l2_slots(h: usize, hd: usize, rng: &mut Rng) -> Buf {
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
    pub(crate) fn new(
        tier: DsTier,
        dim: usize,
        n_heads: usize,
        n_layers: usize,
        ffn_d: usize,
        rng: &mut Rng,
    ) -> Self {
        let hd = dim / n_heads;
        assert!(
            hd == 32 || hd == 64,
            "DeltaStream v1.1 requires head_dim in {{32, 64}}"
        );
        let std_d = 1.0 / (dim as f32).sqrt();
        let std_out = std_d / (2.0 * n_layers as f32).sqrt();

        let norm1 = DsParam::new(Buf::from_slice(&vec![1.0; dim]), 0.0, 1.0);
        let post_norm1 = DsParam::new(Buf::from_slice(&vec![1.0; dim]), 0.0, 1.0);
        let w_qkv = DsParam::new(rng.normal_buf(dim * 3 * dim, std_d), 1.0, 1.0);

        let b_a_init: Vec<f32> = (0..n_heads)
            .map(|hi| 1.5 + 2.5 * (hi as f32) / (n_heads.max(2) - 1) as f32)
            .collect();

        let (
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
        ) = match tier {
            DsTier::DeltaFlow {
                qaks_mode,
                use_stateflow,
            } => {
                let qp = match qaks_mode {
                    // +2.4 -> sigmoid(2.4)*90 = 82.5 deg (Theorem 10 interior rotation optimum!)
                    1 => Some(DsParam::new(
                        Buf::from_slice(&vec![2.4f32; n_heads]),
                        0.0,
                        3.0,
                    )),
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
                    Some(DsParam::new(
                        Buf::from_slice(&vec![0.08f32; n_heads]),
                        0.0,
                        2.0,
                    ))
                } else {
                    None
                };
                (
                    Some(DsParam::new(init_conv4_identity(3 * dim, rng), 0.0, 1.0)),
                    qp,
                    Some(DsParam::new(
                        rng.normal_buf(dim * n_heads, 0.1 * std_d),
                        1.0,
                        1.0,
                    )),
                    Some(DsParam::new(Buf::from_slice(&b_a_init), 0.0, 1.0)),
                    Some(DsParam::new(
                        rng.normal_buf(dim * n_heads, 0.1 * std_d),
                        1.0,
                        1.0,
                    )),
                    Some(DsParam::new(
                        Buf::from_slice(&vec![0.0f32; n_heads]),
                        0.0,
                        1.0,
                    )),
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
                    Some(DsParam::new(
                        rng.normal_buf(dim * n_heads, 0.1 * std_d),
                        1.0,
                        1.0,
                    )),
                    Some(DsParam::new(
                        Buf::from_slice(&vec![1.5f32; n_heads]),
                        0.0,
                        1.0,
                    )),
                    Some(DsParam::new(
                        rng.normal_buf(dim * n_heads, 0.1 * std_d),
                        1.0,
                        1.0,
                    )),
                    Some(DsParam::new(
                        Buf::from_slice(&vec![-0.5f32; n_heads]),
                        0.0,
                        1.0,
                    )),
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
                    Some(DsParam::new(
                        Buf::from_slice(&vec![2.4f32; n_heads]),
                        0.0,
                        3.0,
                    ))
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
                    Some(DsParam::new(
                        rng.normal_buf(n_heads * DS11_SLOTS * hd, 0.04),
                        0.0,
                        2.0,
                    )),
                    Some(DsParam::new(
                        Buf::from_slice(&vec![1.0f32; n_heads]),
                        0.0,
                        2.0,
                    )),
                    Some(DsParam::new(
                        Buf::from_slice(&vec![-0.5f32; n_heads]),
                        0.0,
                        2.0,
                    )),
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
            rng.normal_buf(
                ffn_d * dim,
                1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt(),
            ),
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

    pub(crate) fn collect_params<'a>(&'a self, out: &mut Vec<&'a DsParam>) {
        out.push(&self.norm1);
        out.push(&self.post_norm1);
        out.push(&self.w_qkv);
        if let Some(ref p) = self.conv4_w {
            out.push(p);
        }
        if let Some(ref p) = self.qaks_p {
            out.push(p);
        }
        if let Some(ref p) = self.w_a {
            out.push(p);
        }
        if let Some(ref p) = self.b_a {
            out.push(p);
        }
        if let Some(ref p) = self.w_b {
            out.push(p);
        }
        if let Some(ref p) = self.b_b {
            out.push(p);
        }
        if let Some(ref p) = self.gamma_flow {
            out.push(p);
        }
        if let Some(ref p) = self.w0_ttt {
            out.push(p);
        }
        if let Some(ref p) = self.k0_slot {
            out.push(p);
        }
        if let Some(ref p) = self.v0_slot {
            out.push(p);
        }
        if let Some(ref p) = self.w_surp {
            out.push(p);
        }
        if let Some(ref p) = self.b_surp {
            out.push(p);
        }
        out.push(&self.out_norm);
        out.push(&self.w_gate);
        out.push(&self.o_w);
        out.push(&self.norm2);
        out.push(&self.post_norm2);
        out.push(&self.ffn_w1);
        out.push(&self.ffn_w2);
    }

    pub(crate) fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut DsParam>) {
        out.push(&mut self.norm1);
        out.push(&mut self.post_norm1);
        out.push(&mut self.w_qkv);
        if let Some(ref mut p) = self.conv4_w {
            out.push(p);
        }
        if let Some(ref mut p) = self.qaks_p {
            out.push(p);
        }
        if let Some(ref mut p) = self.w_a {
            out.push(p);
        }
        if let Some(ref mut p) = self.b_a {
            out.push(p);
        }
        if let Some(ref mut p) = self.w_b {
            out.push(p);
        }
        if let Some(ref mut p) = self.b_b {
            out.push(p);
        }
        if let Some(ref mut p) = self.gamma_flow {
            out.push(p);
        }
        if let Some(ref mut p) = self.w0_ttt {
            out.push(p);
        }
        if let Some(ref mut p) = self.k0_slot {
            out.push(p);
        }
        if let Some(ref mut p) = self.v0_slot {
            out.push(p);
        }
        if let Some(ref mut p) = self.w_surp {
            out.push(p);
        }
        if let Some(ref mut p) = self.b_surp {
            out.push(p);
        }
        out.push(&mut self.out_norm);
        out.push(&mut self.w_gate);
        out.push(&mut self.o_w);
        out.push(&mut self.norm2);
        out.push(&mut self.post_norm2);
        out.push(&mut self.ffn_w1);
        out.push(&mut self.ffn_w2);
    }

    pub(crate) fn forward(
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
            DsTier::DeltaFlow {
                qaks_mode,
                use_stateflow,
            } => {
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
                        let (ko, inv) = backend::ds11_qaks_shift_fwd(
                            &k_normed, &q_normed, th, batch, seq_len, h, hd,
                        );
                        (Some(ko), Some(inv), None)
                    }
                    2 => {
                        let w_gv = &self.qaks_p.as_ref().unwrap().w;
                        let gv_buf = backend::linear(&h1, w_gv, rows, d, 2 * h);
                        let (ko, inv) = backend::ds11_qaks_swiglu_fwd(
                            &k_normed, &q_normed, &gv_buf, batch, seq_len, h, hd,
                        );
                        (Some(ko), Some(inv), Some(gv_buf))
                    }
                    _ => (None, None, None),
                };

                let a_lin = backend::linear(&h1, &self.w_a.as_ref().unwrap().w, rows, d, h);
                let alpha = backend::sigmoid_bias(&a_lin, &self.b_a.as_ref().unwrap().w, rows, h);
                let b_lin = backend::linear(&h1, &self.w_b.as_ref().unwrap().w, rows, d, h);
                let beta_sig =
                    backend::sigmoid_bias(&b_lin, &self.b_b.as_ref().unwrap().w, rows, h);

                let flow_prev = if use_stateflow { prev_df_ckpt } else { None };
                let flow_gamma = if use_stateflow {
                    self.gamma_flow.as_ref().map(|p| &p.w)
                } else {
                    None
                };

                let k_for_df = k_eff.as_ref().unwrap_or(&k_normed);
                let df_out = backend::ds11_deltaflow_fwd(
                    &q_normed, k_for_df, &v_pre, &alpha, &beta_sig, flow_prev, flow_gamma, batch,
                    seq_len, h, hd,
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
                    let (ko, inv) = backend::ds11_qaks_shift_fwd(
                        &k_normed, &q_normed, th, batch, seq_len, h, hd,
                    );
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
}
