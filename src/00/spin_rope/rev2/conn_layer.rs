#[allow(unused_imports)]
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rev2Mode {
    StandardRope,
    VoRopeFixed, // VO-RoPE / RoVE (fixed commutative U(1) on Q, K, V -> O; 0 extra params)
    NoPe,
    Alibi,
    ProperTimeAbelianU1, // omega = 0 on QK only (Abelian data-dependent clock)
    ProperTimeVoRope,    // omega = 0 on Q, K, V -> O (Abelian data-dependent VO-RoPE)
    SpinNopeSo4,         // Delta-tau = 0 (pure non-Abelian Spin(4), no base clock)
    SpinRopeQkOnly,      // Proper-time + Spin(4) on QK only (no V/O pullback)
    SpinVoRopeCoupled,   // Standard Fixed RoPE on QK + Coupled Non-Abelian Spin(4) ONLY on V -> O
    SpinGaugeDecoupled,  // Paper V code default (clock_mode = 1, QKV/O)
    SpinGaugeCoupled, // Coupled clock (clock_mode = 2: e_{L,R} *= tau_bar so Delta-tau->0 => delta_q->1)
    PathHouseholder, // Yang et al. (NeurIPS 2025) PaTH Attention (1 Householder/token, det in {id,-1})
    Path2Householder, // 2-Householder-per-token PaTH (DeltaProduct-style T_j = H_{j,2} H_{j,1}, det=+1)
}

impl Rev2Mode {
    pub fn label(self) -> &'static str {
        match self {
            Rev2Mode::StandardRope => "Standard RoPE (U(1) Fixed QK)    ",
            Rev2Mode::VoRopeFixed => "VO-RoPE / RoVE (U(1) Fixed QKVO) ",
            Rev2Mode::NoPe => "NoPE (Causal Implicit Position)  ",
            Rev2Mode::Alibi => "ALiBi (Linear Distance Bias)     ",
            Rev2Mode::ProperTimeAbelianU1 => "Proper-Time U(1) (omega=0 QK)    ",
            Rev2Mode::ProperTimeVoRope => "Proper-Time VO-RoPE (omega=0 VO) ",
            Rev2Mode::SpinNopeSo4 => "Spin-NoPE (SO(4) Only, No Clock) ",
            Rev2Mode::SpinRopeQkOnly => "Spin-RoPE (QK Proper+Spin(4))    ",
            Rev2Mode::SpinVoRopeCoupled => "Spin-VO-RoPE (Std QK + Spin VO)  ",
            Rev2Mode::SpinGaugeDecoupled => "Spin-Gauge RoPE (Decoupled QKVO) ",
            Rev2Mode::SpinGaugeCoupled => "Spin-Gauge RoPE (Coupled QKVO)   ",
            Rev2Mode::PathHouseholder => "PaTH Attention (Householder)     ",
            Rev2Mode::Path2Householder => "PaTH-2H (2-Householder/tok)      ",
        }
    }

    pub(crate) fn spin_clock_mode(self) -> i32 {
        match self {
            Rev2Mode::SpinNopeSo4 => 0,
            Rev2Mode::ProperTimeVoRope
            | Rev2Mode::SpinVoRopeCoupled
            | Rev2Mode::SpinGaugeCoupled => 2,
            _ => 1,
        }
    }

    pub(crate) fn na_scale(self) -> f32 {
        if matches!(
            self,
            Rev2Mode::ProperTimeAbelianU1 | Rev2Mode::ProperTimeVoRope
        ) {
            0.0
        } else {
            1.0
        }
    }

    pub(crate) fn transport_v_mode(self) -> i32 {
        match self {
            Rev2Mode::ProperTimeVoRope => 2,
            Rev2Mode::SpinVoRopeCoupled => 3,
            Rev2Mode::SpinNopeSo4 | Rev2Mode::SpinGaugeDecoupled | Rev2Mode::SpinGaugeCoupled => 1,
            _ => 0,
        }
    }

    pub(crate) fn transport_v(self) -> bool {
        self.transport_v_mode() != 0
    }

    pub(crate) fn is_spin_family(self) -> bool {
        matches!(
            self,
            Rev2Mode::ProperTimeAbelianU1
                | Rev2Mode::ProperTimeVoRope
                | Rev2Mode::SpinNopeSo4
                | Rev2Mode::SpinRopeQkOnly
                | Rev2Mode::SpinVoRopeCoupled
                | Rev2Mode::SpinGaugeDecoupled
                | Rev2Mode::SpinGaugeCoupled
        )
    }
}

pub(crate) struct SpinConnRev2 {
    pub(crate) om_heads: usize,
    pub(crate) omega_dim: usize,
    pub(crate) conv_w: Param,
    pub(crate) conv_scale: Param,
    pub(crate) w_omega: Param,
}

impl SpinConnRev2 {
    pub(crate) fn new(dim: usize, head_dim: usize, mode: Rev2Mode, rng: &mut Rng) -> Self {
        let om_heads = 1usize;
        let b4 = head_dim / 4;
        let omega_dim = om_heads * b4 * 8;
        let conv_w = Param::new(rng.normal_buf(dim * 5, (1.0 / 5.0f32).sqrt()));
        let conv_scale = Param::new(Buf::from_slice(&vec![0.25f32; dim]));
        let std_om = if matches!(
            mode,
            Rev2Mode::ProperTimeAbelianU1 | Rev2Mode::ProperTimeVoRope
        ) {
            0.0
        } else {
            0.01 / (dim as f32).sqrt()
        };
        let w_buf = if std_om == 0.0 {
            Buf::zeros(dim * omega_dim)
        } else {
            let mut raw = rng.normal_buf(dim * omega_dim, std_om).to_vec();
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

    pub(crate) fn frob_norm(&self) -> f32 {
        let v = self.w_omega.w.to_vec();
        v.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    pub(crate) fn grad_frob_norm(&self) -> f32 {
        let v = self.w_omega.g.to_vec();
        v.iter().map(|x| x * x).sum::<f32>().sqrt()
    }
}

pub(crate) struct PathConnRev2 {
    pub(crate) w_heads: usize,
    pub(crate) n_hh: usize,
    pub(crate) n_factors: usize,
    pub(crate) w_dim: usize,
    pub(crate) conv_w: Param,
    pub(crate) conv_scale: Param,
    pub(crate) w_proj: Param,    // [n_factors * head_dim, dim]
    pub(crate) beta_proj: Param, // [n_factors, dim]
    pub(crate) beta_bias: Param, // [n_factors]
}

impl PathConnRev2 {
    pub(crate) fn new(
        dim: usize,
        n_heads: usize,
        head_dim: usize,
        n_hh: usize,
        rng: &mut Rng,
    ) -> Self {
        let w_heads = if n_heads >= 2 && n_heads % 2 == 0 {
            2
        } else {
            1
        };
        let n_factors = w_heads * n_hh;
        let w_dim = n_factors * head_dim;
        let conv_w = Param::new(rng.normal_buf(dim * 5, (1.0 / 5.0f32).sqrt()));
        let conv_scale = Param::new(Buf::from_slice(&vec![0.25f32; dim]));
        let w_proj = Param::new(rng.normal_buf(dim * w_dim, (0.5 / dim as f32).sqrt()));
        let beta_proj = Param::new(Buf::zeros(dim * n_factors));
        // Initial beta = 2 * sigmoid(-2.2) ~= 0.20 (near-identity Householder H_t = I - beta w w^T)
        let beta_bias = Param::new(Buf::from_slice(&vec![-2.2f32; n_factors]));
        Self {
            w_heads,
            n_hh,
            n_factors,
            w_dim,
            conv_w,
            conv_scale,
            w_proj,
            beta_proj,
            beta_bias,
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        self.conv_w.len()
            + self.conv_scale.len()
            + self.w_proj.len()
            + self.beta_proj.len()
            + self.beta_bias.len()
    }

    pub(crate) fn zero_grad(&mut self) {
        self.conv_w.zero_grad();
        self.conv_scale.zero_grad();
        self.w_proj.zero_grad();
        self.beta_proj.zero_grad();
        self.beta_bias.zero_grad();
    }

    pub(crate) fn step(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.conv_w.step(lr, 0.0, step, gscale);
        self.conv_scale.step(lr, 0.0, step, gscale);
        self.w_proj.step(lr, wd, step, gscale);
        self.beta_proj.step(lr, wd, step, gscale);
        self.beta_bias.step(lr, 0.0, step, gscale);
    }
}

pub(crate) enum ExtraTape {
    None,
    LseOnly(Buf),
    Spin {
        h_conv: Buf,
        omega_raw: Buf,
        spin_tape: SpinRopeTape,
        lse: Buf,
    },
    Path {
        h_conv: Buf,
        beta_raw: Buf,
        path_tape: PathAttnTape,
    },
}

pub(crate) struct Rev2LayerTape {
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
    pub(crate) extra: ExtraTape,
    pub(crate) x_mid: Buf,
    pub(crate) h2: Buf,
    pub(crate) ffn_ab: Buf,
    pub(crate) ffn_act: Buf,
}

pub(crate) struct BosSinkParam {
    pub(crate) q_bias: Param,  // [n_heads]
    pub(crate) k0_bias: Param, // [n_heads]
}

impl BosSinkParam {
    pub(crate) fn new(n_heads: usize, init_logit: f32) -> Self {
        let mut qb = vec![0.0f32; n_heads];
        let mut kb = vec![0.0f32; n_heads];
        if init_logit > 0.0 && n_heads > 0 {
            let v = init_logit.sqrt();
            qb[0] = v;
            kb[0] = v;
        }
        Self {
            q_bias: Param::new(Buf::from_slice(&qb)),
            k0_bias: Param::new(Buf::from_slice(&kb)),
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        self.q_bias.len() + self.k0_bias.len()
    }

    pub(crate) fn zero_grad(&mut self) {
        self.q_bias.zero_grad();
        self.k0_bias.zero_grad();
    }

    pub(crate) fn step(&mut self, lr: f32, step: usize, gscale: f32) {
        self.q_bias.step(lr, 0.0, step, gscale);
        self.k0_bias.step(lr, 0.0, step, gscale);
    }
}

pub(crate) fn apply_bos_sink_fwd(
    qr: &mut Buf,
    kr: &mut Buf,
    bs: &BosSinkParam,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let c = (head_dim as f32).powf(0.25);
    let d_star = head_dim.saturating_sub(2);
    let qb = bs.q_bias.w.to_vec();
    let kb = bs.k0_bias.w.to_vec();
    let mut qv = qr.to_vec();
    let mut kv = kr.to_vec();
    for b in 0..batch {
        for h in 0..n_heads {
            let dq = qb[h] * c;
            if dq != 0.0 {
                for t in 0..seq_len {
                    qv[((b * seq_len + t) * n_heads + h) * head_dim + d_star] += dq;
                }
            }
            let dk = kb[h] * c;
            if dk != 0.0 {
                kv[((b * seq_len) * n_heads + h) * head_dim + d_star] += dk;
            }
        }
    }
    *qr = Buf::from_slice(&qv);
    *kr = Buf::from_slice(&kv);
}

pub(crate) fn accum_bos_sink_bwd(
    dqr: &Buf,
    dkr: &Buf,
    bs: &mut BosSinkParam,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let c = (head_dim as f32).powf(0.25);
    let d_star = head_dim.saturating_sub(2);
    let dqv = dqr.to_vec();
    let dkv = dkr.to_vec();
    let mut gq = bs.q_bias.g.to_vec();
    let mut gk = bs.k0_bias.g.to_vec();
    for b in 0..batch {
        for h in 0..n_heads {
            let mut acc_q = 0.0f32;
            for t in 0..seq_len {
                acc_q += dqv[((b * seq_len + t) * n_heads + h) * head_dim + d_star];
            }
            gq[h] += acc_q * c;
            gk[h] += dkv[((b * seq_len) * n_heads + h) * head_dim + d_star] * c;
        }
    }
    bs.q_bias.g = Buf::from_slice(&gq);
    bs.k0_bias.g = Buf::from_slice(&gk);
}

pub(crate) fn rope_partial_planes_host(
    buf: &mut Buf,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rope_base: f32,
    k_cut: usize,
    inverse: bool,
) {
    crate::backend::rope_partial_planes_inplace(
        buf, batch, seq_len, n_heads, head_dim, rope_base, k_cut, inverse,
    );
}

pub(crate) struct Rev2Layer {
    pub(crate) mode: Rev2Mode,
    pub(crate) dim: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) ffn_d: usize,
    pub(crate) rope_base: f32,
    pub(crate) yarn_eval: Option<(f32, usize)>,
    pub(crate) vo_slow_freeze_k: Option<usize>,
    pub(crate) vo_train_freeze_k: Option<usize>,
    pub(crate) bos_sink: Option<BosSinkParam>,
    pub(crate) norm1: Param,
    pub(crate) wqkv: Param,
    pub(crate) q_norm: Param,
    pub(crate) k_norm: Param,
    pub(crate) wo: Param,
    pub(crate) spin_conn: Option<SpinConnRev2>,
    pub(crate) path_conn: Option<PathConnRev2>,
    pub(crate) norm2: Param,
    pub(crate) w_up: Param,
    pub(crate) w_down: Param,
}

impl Rev2Layer {
    pub(crate) fn new(
        mode: Rev2Mode,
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

        let spin_conn = if mode.is_spin_family() {
            Some(SpinConnRev2::new(dim, head_dim, mode, rng))
        } else {
            None
        };
        let path_conn = if mode == Rev2Mode::PathHouseholder {
            Some(PathConnRev2::new(dim, n_heads, head_dim, 1, rng))
        } else if mode == Rev2Mode::Path2Householder {
            Some(PathConnRev2::new(dim, n_heads, head_dim, 2, rng))
        } else {
            None
        };

        Self {
            mode,
            dim,
            n_heads,
            head_dim,
            ffn_d,
            rope_base,
            yarn_eval: None,
            vo_slow_freeze_k: None,
            vo_train_freeze_k: None,
            bos_sink: None,
            norm1: Param::new(clone_buf(&ones_d)),
            wqkv: Param::new(rng.normal_buf(dim * 3 * dim, std_in)),
            q_norm: Param::new(clone_buf(&ones_hd)),
            k_norm: Param::new(ones_hd),
            wo: Param::new(rng.normal_buf(dim * dim, std_out)),
            spin_conn,
            path_conn,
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
            + self.bos_sink.as_ref().map(|b| b.param_count()).unwrap_or(0)
            + self
                .spin_conn
                .as_ref()
                .map(|c| c.param_count())
                .unwrap_or(0)
            + self
                .path_conn
                .as_ref()
                .map(|c| c.param_count())
                .unwrap_or(0)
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
        if let Some(ref mut b) = self.bos_sink {
            b.zero_grad();
        }
        if let Some(ref mut c) = self.spin_conn {
            c.zero_grad();
        }
        if let Some(ref mut c) = self.path_conn {
            c.zero_grad();
        }
        self.norm2.zero_grad();
        self.w_up.zero_grad();
        self.w_down.zero_grad();
    }

    pub(crate) fn forward(
        &self,
        x_in: Buf,
        batch: usize,
        seq_len: usize,
        keep_tape: bool,
    ) -> (Buf, Option<Rev2LayerTape>) {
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

        let (q_rot, k_rot, v_rot, o_attn, o_post, extra) = match self.mode {
            Rev2Mode::StandardRope => {
                let mut qr = clone_buf(&q_n);
                let mut kr = clone_buf(&k_n);
                let vr = clone_buf(&v_raw);
                if let Some((scale, orig_max)) = self.yarn_eval {
                    if scale > 1.001 {
                        backend::rope_qk_yarn_inplace_batched(
                            &mut qr,
                            &mut kr,
                            batch,
                            seq_len,
                            self.n_heads,
                            self.head_dim,
                            0,
                            self.rope_base,
                            scale,
                            orig_max,
                        );
                    } else {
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
                    }
                } else {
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
                }
                if let Some(ref bs) = self.bos_sink {
                    apply_bos_sink_fwd(
                        &mut qr,
                        &mut kr,
                        bs,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                    );
                }
                let (oa, lse) = backend::online_sdpa_fwd_lse_batched(
                    &qr,
                    &kr,
                    &vr,
                    batch,
                    seq_len,
                    self.n_heads,
                    self.head_dim,
                    None,
                );
                let op = clone_buf(&oa);
                (qr, kr, vr, oa, op, ExtraTape::LseOnly(lse))
            }
            Rev2Mode::VoRopeFixed => {
                let mut qr = clone_buf(&q_n);
                let mut kr = clone_buf(&k_n);
                let mut vr = clone_buf(&v_raw);
                let mut dummy = Buf::uninit(vr.len());
                let mut vo_yarn: Option<(f32, usize)> = None;
                if let Some((scale, orig_max)) = self.yarn_eval {
                    if scale > 1.001 {
                        // Full VO-RoPE + YaRN: apply YaRN frequencies to both (Q, K) and unitary (V -> O)
                        backend::rope_qk_yarn_inplace_batched(
                            &mut qr,
                            &mut kr,
                            batch,
                            seq_len,
                            self.n_heads,
                            self.head_dim,
                            0,
                            self.rope_base,
                            scale,
                            orig_max,
                        );
                        vo_yarn = Some((scale, orig_max));
                    } else if scale < -1.001 {
                        // Ablation: QK-only YaRN on VO-RoPE (V -> O left on unscaled RoPE)
                        backend::rope_qk_yarn_inplace_batched(
                            &mut qr,
                            &mut kr,
                            batch,
                            seq_len,
                            self.n_heads,
                            self.head_dim,
                            0,
                            self.rope_base,
                            -scale,
                            orig_max,
                        );
                    } else {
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
                    }
                } else {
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
                }
                if let Some((scale, orig_max)) = vo_yarn {
                    backend::rope_qk_yarn_inplace_batched(
                        &mut vr,
                        &mut dummy,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                        0,
                        self.rope_base,
                        scale,
                        orig_max,
                    );
                } else if self.vo_train_freeze_k.is_some()
                    || (!keep_tape && self.vo_slow_freeze_k.is_some())
                {
                    let k_cut = self.vo_train_freeze_k.or(self.vo_slow_freeze_k).unwrap();
                    rope_partial_planes_host(
                        &mut vr,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                        self.rope_base,
                        k_cut,
                        false,
                    );
                } else {
                    backend::rope_qk_inplace_batched(
                        &mut vr,
                        &mut dummy,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                        0,
                        self.rope_base,
                    );
                }
                if let Some(ref bs) = self.bos_sink {
                    apply_bos_sink_fwd(
                        &mut qr,
                        &mut kr,
                        bs,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                    );
                }
                let (oa, lse) = backend::online_sdpa_fwd_lse_batched(
                    &qr,
                    &kr,
                    &vr,
                    batch,
                    seq_len,
                    self.n_heads,
                    self.head_dim,
                    None,
                );
                let mut op = clone_buf(&oa);
                if let Some((scale, orig_max)) = vo_yarn {
                    backend::rope_qk_yarn_backward_inplace_batched(
                        &mut op,
                        &mut dummy,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                        0,
                        self.rope_base,
                        scale,
                        orig_max,
                    );
                    let m_sc = 0.1f32 * scale.ln() + 1.0f32;
                    op = backend::axpy(&Buf::zeros(op.len()), &op, 1.0f32 / (m_sc * m_sc));
                } else if self.vo_train_freeze_k.is_some()
                    || (!keep_tape && self.vo_slow_freeze_k.is_some())
                {
                    let k_cut = self.vo_train_freeze_k.or(self.vo_slow_freeze_k).unwrap();
                    rope_partial_planes_host(
                        &mut op,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                        self.rope_base,
                        k_cut,
                        true,
                    );
                } else {
                    backend::rope_qk_backward_inplace_batched(
                        &mut op,
                        &mut dummy,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                        0,
                        self.rope_base,
                    );
                }
                (qr, kr, vr, oa, op, ExtraTape::LseOnly(lse))
            }
            Rev2Mode::NoPe => {
                let qr = clone_buf(&q_n);
                let kr = clone_buf(&k_n);
                let vr = clone_buf(&v_raw);
                let (oa, lse) = backend::online_sdpa_fwd_lse_batched(
                    &qr,
                    &kr,
                    &vr,
                    batch,
                    seq_len,
                    self.n_heads,
                    self.head_dim,
                    None,
                );
                let op = clone_buf(&oa);
                (qr, kr, vr, oa, op, ExtraTape::LseOnly(lse))
            }
            Rev2Mode::Alibi => {
                let qr = clone_buf(&q_n);
                let kr = clone_buf(&k_n);
                let vr = clone_buf(&v_raw);
                let (oa, lse) = backend::alibi_sdpa_fwd(
                    &qr,
                    &kr,
                    &vr,
                    batch,
                    seq_len,
                    self.n_heads,
                    self.head_dim,
                );
                let op = clone_buf(&oa);
                (qr, kr, vr, oa, op, ExtraTape::LseOnly(lse))
            }
            mode if mode.is_spin_family() => {
                let cn = self.spin_conn.as_ref().unwrap();
                let h_conv = backend::causal_conv5_prefill_batched(
                    &h1,
                    &cn.conv_w.w,
                    &cn.conv_scale.w,
                    None,
                    batch,
                    seq_len,
                    self.dim,
                );
                let omega_raw =
                    backend::linear(&h_conv, &cn.w_omega.w, rows, self.dim, cn.omega_dim);
                let (mut qr, mut kr, vr, spin_tape) = backend::spin_qkv_fwd_mode(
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
                    mode.spin_clock_mode(),
                    mode.na_scale(),
                    mode.transport_v_mode(),
                );
                if !keep_tape && mode == Rev2Mode::SpinVoRopeCoupled {
                    if let Some((scale, orig_max)) = self.yarn_eval {
                        if scale > 1.001 {
                            qr = clone_buf(&q_n);
                            kr = clone_buf(&k_n);
                            backend::rope_qk_yarn_inplace_batched(
                                &mut qr,
                                &mut kr,
                                batch,
                                seq_len,
                                self.n_heads,
                                self.head_dim,
                                0,
                                self.rope_base,
                                scale,
                                orig_max,
                            );
                        }
                    }
                }
                if let Some(ref bs) = self.bos_sink {
                    apply_bos_sink_fwd(
                        &mut qr,
                        &mut kr,
                        bs,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                    );
                }
                let (oa, lse) = backend::online_sdpa_fwd_lse_batched(
                    &qr,
                    &kr,
                    &vr,
                    batch,
                    seq_len,
                    self.n_heads,
                    self.head_dim,
                    None,
                );
                let op = if mode.transport_v() {
                    backend::spin_o_pullback_fwd(
                        &oa,
                        &spin_tape,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                    )
                } else {
                    clone_buf(&oa)
                };
                (
                    qr,
                    kr,
                    vr,
                    oa,
                    op,
                    ExtraTape::Spin {
                        h_conv,
                        omega_raw,
                        spin_tape,
                        lse,
                    },
                )
            }
            Rev2Mode::PathHouseholder | Rev2Mode::Path2Householder => {
                let pc = self.path_conn.as_ref().unwrap();
                let h_conv = backend::causal_conv5_prefill_batched(
                    &h1,
                    &pc.conv_w.w,
                    &pc.conv_scale.w,
                    None,
                    batch,
                    seq_len,
                    self.dim,
                );
                let w_raw = backend::linear(&h_conv, &pc.w_proj.w, rows, self.dim, pc.w_dim);
                let beta_lin =
                    backend::linear(&h_conv, &pc.beta_proj.w, rows, self.dim, pc.n_factors);
                // Broadcast-add small [n_factors] bias on host/GPU
                let mut beta_vec = beta_lin.to_vec();
                let b_bias = pc.beta_bias.w.to_vec();
                for r in 0..rows {
                    for wf in 0..pc.n_factors {
                        beta_vec[r * pc.n_factors + wf] += b_bias[wf];
                    }
                }
                let beta_raw = Buf::from_slice(&beta_vec);
                let (oa, pt_opt) = if pc.n_hh == 2 {
                    backend::path2h_sdpa_fwd(
                        &q_n,
                        &k_n,
                        &v_raw,
                        &w_raw,
                        &beta_raw,
                        batch,
                        seq_len,
                        self.n_heads,
                        pc.w_heads,
                        self.head_dim,
                        0.0,
                        keep_tape,
                    )
                } else {
                    backend::path_sdpa_fwd(
                        &q_n,
                        &k_n,
                        &v_raw,
                        &w_raw,
                        &beta_raw,
                        batch,
                        seq_len,
                        self.n_heads,
                        pc.w_heads,
                        self.head_dim,
                        0.0,
                        keep_tape,
                    )
                };
                let op = clone_buf(&oa);
                let ext = if let Some(path_tape) = pt_opt {
                    ExtraTape::Path {
                        h_conv,
                        beta_raw,
                        path_tape,
                    }
                } else {
                    ExtraTape::None
                };
                (
                    clone_buf(&q_n),
                    clone_buf(&k_n),
                    clone_buf(&v_raw),
                    oa,
                    op,
                    ext,
                )
            }
            _ => unreachable!(),
        };

        let proj = backend::linear(&o_post, &self.wo.w, rows, self.dim, self.dim);
        let x_mid = backend::axpy(&x_in, &proj, 1.0);
        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, self.dim, 1e-5);
        let ffn_ab = backend::linear(&h2, &self.w_up.w, rows, self.dim, 2 * self.ffn_d);
        let ffn_act = backend::swiglu(&ffn_ab, rows, self.ffn_d);
        let ffn_out = backend::linear(&ffn_act, &self.w_down.w, rows, self.ffn_d, self.dim);
        let x_out = backend::axpy(&x_mid, &ffn_out, 1.0);

        if !keep_tape {
            return (x_out, None);
        }
        (
            x_out,
            Some(Rev2LayerTape {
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
                extra,
                x_mid,
                h2,
                ffn_ab,
                ffn_act,
            }),
        )
    }

    pub(crate) fn backward(
        &mut self,
        dout: Buf,
        tape: Rev2LayerTape,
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

        let mut dh1_extra: Option<Buf> = None;
        let (dq_n, dk_n, dv_raw) = match (self.mode, tape.extra) {
            (Rev2Mode::StandardRope, ExtraTape::LseOnly(lse)) => {
                let (mut dqr, mut dkr, dvr) = backend::online_sdpa_backward_batched(
                    &tape.q_rot,
                    &tape.k_rot,
                    &tape.v_rot,
                    &tape.o_attn,
                    &do_post,
                    &lse,
                    batch,
                    seq_len,
                    self.n_heads,
                    self.head_dim,
                    None,
                );
                if let Some(ref mut bs) = self.bos_sink {
                    accum_bos_sink_bwd(&dqr, &dkr, bs, batch, seq_len, self.n_heads, self.head_dim);
                }
                backend::rope_qk_backward_inplace_batched(
                    &mut dqr,
                    &mut dkr,
                    batch,
                    seq_len,
                    self.n_heads,
                    self.head_dim,
                    0,
                    self.rope_base,
                );
                (dqr, dkr, dvr)
            }
            (Rev2Mode::VoRopeFixed, ExtraTape::LseOnly(lse)) => {
                let mut do_attn = clone_buf(&do_post);
                let mut dummy = Buf::uninit(do_attn.len());
                if let Some(k_cut) = self.vo_train_freeze_k {
                    rope_partial_planes_host(
                        &mut do_attn,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                        self.rope_base,
                        k_cut,
                        false,
                    );
                } else {
                    backend::rope_qk_inplace_batched(
                        &mut do_attn,
                        &mut dummy,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                        0,
                        self.rope_base,
                    );
                }
                let (mut dqr, mut dkr, mut dvr) = backend::online_sdpa_backward_batched(
                    &tape.q_rot,
                    &tape.k_rot,
                    &tape.v_rot,
                    &tape.o_attn,
                    &do_attn,
                    &lse,
                    batch,
                    seq_len,
                    self.n_heads,
                    self.head_dim,
                    None,
                );
                if let Some(ref mut bs) = self.bos_sink {
                    accum_bos_sink_bwd(&dqr, &dkr, bs, batch, seq_len, self.n_heads, self.head_dim);
                }
                backend::rope_qk_backward_inplace_batched(
                    &mut dqr,
                    &mut dkr,
                    batch,
                    seq_len,
                    self.n_heads,
                    self.head_dim,
                    0,
                    self.rope_base,
                );
                if let Some(k_cut) = self.vo_train_freeze_k {
                    rope_partial_planes_host(
                        &mut dvr,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                        self.rope_base,
                        k_cut,
                        true,
                    );
                } else {
                    backend::rope_qk_backward_inplace_batched(
                        &mut dvr,
                        &mut dummy,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                        0,
                        self.rope_base,
                    );
                }
                (dqr, dkr, dvr)
            }
            (Rev2Mode::NoPe, ExtraTape::LseOnly(lse)) => backend::online_sdpa_backward_batched(
                &tape.q_rot,
                &tape.k_rot,
                &tape.v_rot,
                &tape.o_attn,
                &do_post,
                &lse,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
                None,
            ),
            (Rev2Mode::Alibi, ExtraTape::LseOnly(lse)) => backend::alibi_sdpa_bwd(
                &tape.q_rot,
                &tape.k_rot,
                &tape.v_rot,
                &tape.o_attn,
                &do_post,
                &lse,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
            ),
            (
                mode,
                ExtraTape::Spin {
                    h_conv,
                    omega_raw,
                    spin_tape,
                    lse,
                },
            ) if mode.is_spin_family() => {
                let do_attn = if mode.transport_v() {
                    backend::spin_o_pullback_bwd_pre(
                        &do_post,
                        &spin_tape,
                        batch,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                    )
                } else {
                    clone_buf(&do_post)
                };
                let (dqr, dkr, dvr) = backend::online_sdpa_backward_batched(
                    &tape.q_rot,
                    &tape.k_rot,
                    &tape.v_rot,
                    &tape.o_attn,
                    &do_attn,
                    &lse,
                    batch,
                    seq_len,
                    self.n_heads,
                    self.head_dim,
                    None,
                );
                if let Some(ref mut bs) = self.bos_sink {
                    accum_bos_sink_bwd(&dqr, &dkr, bs, batch, seq_len, self.n_heads, self.head_dim);
                }
                let cn = self.spin_conn.as_mut().unwrap();
                let (oa_opt, do_opt) = if mode.transport_v() {
                    (Some(&tape.o_attn), Some(&do_post))
                } else {
                    (None, None)
                };
                let (dqn, dkn, dvr_in, domega) = backend::spin_qkv_bwd_mode(
                    &tape.q_n,
                    &tape.k_n,
                    &tape.v_raw,
                    oa_opt,
                    do_opt,
                    &omega_raw,
                    None,
                    &spin_tape,
                    &dqr,
                    &dkr,
                    &dvr,
                    batch,
                    seq_len,
                    self.n_heads,
                    cn.om_heads,
                    self.head_dim,
                    self.rope_base,
                    mode.spin_clock_mode(),
                    mode.na_scale(),
                    mode.transport_v_mode(),
                );
                let dh_conv = backend::linear_backward(
                    &domega,
                    &h_conv,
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
                (dqn, dkn, dvr_in)
            }
            (
                Rev2Mode::PathHouseholder | Rev2Mode::Path2Householder,
                ExtraTape::Path {
                    h_conv,
                    beta_raw,
                    path_tape,
                },
            ) => {
                let pc = self.path_conn.as_mut().unwrap();
                let (dqn, dkn, dvr_in, dw_raw, dbeta_raw) = if pc.n_hh == 2 {
                    backend::path2h_sdpa_bwd(
                        &tape.k_n,
                        &tape.v_raw,
                        &beta_raw,
                        &tape.o_attn,
                        &do_post,
                        &path_tape,
                        batch,
                        seq_len,
                        self.n_heads,
                        pc.w_heads,
                        self.head_dim,
                        0.0,
                    )
                } else {
                    backend::path_sdpa_bwd(
                        &tape.k_n,
                        &tape.v_raw,
                        &beta_raw,
                        &tape.o_attn,
                        &do_post,
                        &path_tape,
                        batch,
                        seq_len,
                        self.n_heads,
                        pc.w_heads,
                        self.head_dim,
                        0.0,
                    )
                };
                let db_vec = dbeta_raw.to_vec();
                let mut db_bias = vec![0.0f32; pc.n_factors];
                for r in 0..rows {
                    for wf in 0..pc.n_factors {
                        db_bias[wf] += db_vec[r * pc.n_factors + wf];
                    }
                }
                let prev_bg = pc.beta_bias.g.to_vec();
                for wf in 0..pc.n_factors {
                    db_bias[wf] += prev_bg[wf];
                }
                pc.beta_bias.g = Buf::from_slice(&db_bias);

                let dhc_w = backend::linear_backward(
                    &dw_raw,
                    &h_conv,
                    &pc.w_proj.w,
                    &mut pc.w_proj.g,
                    rows,
                    self.dim,
                    pc.w_dim,
                );
                let dhc_b = backend::linear_backward(
                    &dbeta_raw,
                    &h_conv,
                    &pc.beta_proj.w,
                    &mut pc.beta_proj.g,
                    rows,
                    self.dim,
                    pc.n_factors,
                );
                let dh_conv = backend::axpy(&dhc_w, &dhc_b, 1.0);
                let dh1_p = backend::causal_conv5_backward_batched(
                    &tape.h1,
                    &pc.conv_w.w,
                    &pc.conv_scale.w,
                    &dh_conv,
                    &mut pc.conv_w.g,
                    &mut pc.conv_scale.g,
                    batch,
                    seq_len,
                    self.dim,
                );
                dh1_extra = Some(dh1_p);
                (dqn, dkn, dvr_in)
            }
            _ => unreachable!(),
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
