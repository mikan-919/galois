//! Iso-Parameter Sequence-Mixer Arena (`ArenaLM`) and Synthetic Benchmarks (`S_3`, `Hard-MQAR`)
//! backing Paper II (`MES-MoE`) and `DeltaStream v1.1` baselines.

use crate::backend::{self, Buf};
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

#[derive(Clone, Copy, PartialEq)]
#[allow(dead_code)]
pub(crate) enum LayerKind {
    Baseline,
    Swa {
        window: usize,
    },
    MesKv {
        chunk: usize,
        cap: usize,
        tau: f32,
    },
    MesTpr {
        topk: u8,
        tau: f32,
        cap: usize,
        attn_mode: u16,
        merge_tau: f32,
    },
    /// DeltaStream (2D Gated DeltaNet hd=64, WY-Chunked BF16 Tensor Core)
    /// qaks_mode: 0 = No-QAKS, 1 = Static QAKS, 2 = Dyn-SwiGLU QAKS
    DeltaStream {
        qaks_mode: u8,
        full_gdn: bool,
    },
}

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

#[allow(dead_code)]
enum MixerTape {
    Baseline {
        q_pre: Buf,
        k_pre: Buf,
        v_pre: Buf,
        q_attn: Buf,
        k_attn: Buf,
        o_attn: Buf,
        lse: Buf,
    },
    MesKv {
        q_pre: Buf,
        k_pre: Buf,
        v_pre: Buf,
        q_attn: Buf,
        k_attn: Buf,
        beta_logit: Buf,
        gloc: Buf,
        gglb: Buf,
        o_swa: Buf,
        lse_swa: Buf,
        o_lm: Buf,
        lse_lm: Buf,
        mes_tape: backend::MesKvTape,
    },
    MesTpr {
        r1: Buf,
        r1_inv: Buf,
        r2: Buf,
        r2_inv: Buf,
        r1_sh: Option<Buf>,
        r1_sh_inv: Option<Buf>,
        r2_sh: Option<Buf>,
        r2_sh_inv: Option<Buf>,
        gv1: Option<Buf>,
        gv2: Option<Buf>,
        q1: Buf,
        q1_inv: Buf,
        q2: Buf,
        q2_inv: Buf,
        f: Buf,
        gamma: Buf,
        beta: Buf,
        s_ckpt: Buf,
        surp: Option<Buf>,
        alpha_raw: Option<Buf>,
        bank_tape: Option<backend::KronBankV2Tape>,
    },
    DeltaStream {
        qkv_lin: Option<Buf>,
        qkv_conv: Option<Buf>,
        q_pre: Buf,
        k_pre: Buf,
        v_pre: Buf,
        q_normed: Buf,
        k_normed: Buf,
        k_eff: Option<Buf>,
        k_inv: Option<Buf>,
        gv: Option<Buf>,
        alpha: Buf,
        beta_sig: Option<Buf>,
        beta: Buf,
        s_ckpt: Buf,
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
        LayerKind::MesKv { .. } => 3 * d * d + 2 * hd + 3 * d * h + d * d,
        LayerKind::MesTpr { attn_mode, .. } => {
            let d_tpr = if (attn_mode & 512) != 0 { d / 2 } else { d };
            let h_tpr = d_tpr / 16;
            let no_bank = (attn_mode & 256) != 0;
            5 * d * d_tpr + d * (2 * h_tpr) + if no_bank { 0 } else { d * h_tpr } + d_tpr * d
        }
        LayerKind::DeltaStream {
            qaks_mode,
            full_gdn,
        } => {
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
        in_vocab: usize,
        out_vocab: usize,
        dim: usize,
        n_heads: usize,
        layers: &[(LayerKind, bool, usize)],
        seed: u64,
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
                    None,
                    None,
                    None,
                    None,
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
                LayerKind::MesTpr {
                    tau,
                    merge_tau,
                    attn_mode,
                    ..
                } => {
                    let d_tpr = if (attn_mode & 512) != 0 { dim / 2 } else { dim };
                    let h_tpr = d_tpr / 16;
                    let use_qaks = (attn_mode & 8) != 0;
                    let qaks_zero_init = (attn_mode & 16) != 0;
                    let qaks_r1_only = (attn_mode & 32) != 0;
                    let use_dyn_qaks = (attn_mode & 64) != 0;
                    let use_hybrid_qaks = (attn_mode & 128) != 0;
                    let init_raw = if qaks_zero_init { -4.0f32 } else { -1.5f32 };
                    let make_dyn_w = |rng: &mut Rng| -> Param {
                        let mut w = rng.normal_buf(dim * 2 * h_tpr, 0.25 * std_d).to_vec();
                        for row in 0..dim {
                            for hi in 0..h_tpr {
                                w[row * (2 * h_tpr) + hi * 2] *= 0.2;
                            }
                        }
                        Param::new(Buf::from_slice(&w))
                    };
                    let qaks_th1 = if use_hybrid_qaks || use_dyn_qaks {
                        Some(make_dyn_w(&mut rng))
                    } else if use_qaks {
                        Some(Param::new(Buf::from_slice(&vec![init_raw; h_tpr])))
                    } else {
                        None
                    };
                    let qaks_th2 = if use_hybrid_qaks {
                        let base_init = if qaks_zero_init { 0.0f32 } else { 0.1843f32 };
                        Some(Param::new(Buf::from_slice(&vec![base_init; h_tpr])))
                    } else if use_dyn_qaks && !qaks_r1_only {
                        Some(make_dyn_w(&mut rng))
                    } else if use_qaks && !qaks_r1_only {
                        Some(Param::new(Buf::from_slice(&vec![init_raw; h_tpr])))
                    } else {
                        None
                    };
                    let no_bank = (attn_mode & 256) != 0;
                    let tau_surp_p = if no_bank {
                        None
                    } else if tau <= -15.0 {
                        let init: Vec<f32> = (0..h_tpr)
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
                        Some(Param::new(Buf::from_slice(&init)))
                    } else if tau < -5.0 {
                        Some(Param::new(Buf::from_slice(&vec![-0.433f32; h_tpr])))
                    } else {
                        None
                    };
                    let tau_merge_p = if no_bank {
                        None
                    } else if merge_tau <= -15.0 {
                        let init: Vec<f32> = (0..h_tpr)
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
                        Some(Param::new(Buf::from_slice(&init)))
                    } else if merge_tau < -5.0 {
                        Some(Param::new(Buf::from_slice(&vec![0.8473f32; h_tpr])))
                    } else {
                        None
                    };
                    let alpha_p = if no_bank {
                        None
                    } else {
                        Some(Param::new(rng.normal_buf(dim * h_tpr, 0.1 * std_d)))
                    };
                    (
                        Param::new(rng.normal_buf(dim * 5 * d_tpr, std_d)),
                        qaks_th1,
                        qaks_th2,
                        Some(Param::new(rng.normal_buf(dim * 2 * h_tpr, 0.1 * std_d))),
                        alpha_p,
                        tau_surp_p,
                        tau_merge_p,
                    )
                }
                LayerKind::DeltaStream {
                    qaks_mode,
                    full_gdn,
                } => {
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
                        Some(Param::new(Buf::from_slice(&vec![1.0f32; norm_del_len]))),
                        k_aux,
                        Some(Param::new(rng.normal_buf(dim * h_ds, 0.1 * std_d))),
                        Some(Param::new(Buf::from_slice(&b_a_init))),
                        Some(Param::new(rng.normal_buf(dim * h_ds, 0.1 * std_d))),
                        Some(Param::new(Buf::from_slice(&vec![0.0f32; h_ds]))),
                    )
                }
            };
            let (extra5, extra6, extra7) = match kind {
                LayerKind::DeltaStream { full_gdn: true, .. } => (
                    Some(Param::new(rng.normal_buf(3 * dim * 5, 0.05))),
                    Some(Param::new(Buf::from_slice(&vec![0.1f32; 3 * dim]))),
                    Some(Param::new(rng.normal_buf(dim * dim, std_d))),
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
            let ffn_w2 = Param::new(rng.normal_buf(
                ffn_d * dim,
                1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt(),
            ));
            blocks.push(ArenaBlock {
                kind,
                use_rope,
                ffn_d,
                norm1,
                w_main,
                q_norm,
                k_norm,
                extra1,
                extra2,
                extra3,
                extra4,
                extra5,
                extra6,
                extra7,
                o_w,
                norm2,
                ffn_w1,
                ffn_w2,
            });
        }
        let norm_f = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
        let head_w = Param::new(rng.normal_buf(dim * out_vocab, std_d));
        Self {
            out_vocab,
            dim,
            n_heads,
            head_dim,
            emb,
            blocks,
            norm_f,
            head_w,
        }
    }

    pub fn set_mes_kv_knobs(&mut self, cap_new: usize, tau_new: f32) {
        for b in &mut self.blocks {
            if let LayerKind::MesKv { cap, tau, .. } = &mut b.kind {
                *cap = cap_new;
                *tau = tau_new;
            }
        }
    }

    pub fn set_mes_tpr_knobs(&mut self, tau_new: f32, cap_new: usize) {
        for b in &mut self.blocks {
            if let LayerKind::MesTpr { tau, cap, .. } = &mut b.kind {
                *tau = tau_new;
                *cap = cap_new;
            }
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        let mut n = self.emb.w.len() + self.norm_f.w.len() + self.head_w.w.len();
        for b in &self.blocks {
            n += b.norm1.w.len()
                + b.w_main.w.len()
                + b.o_w.w.len()
                + b.norm2.w.len()
                + b.ffn_w1.w.len()
                + b.ffn_w2.w.len();
            if let Some(ref p) = b.q_norm {
                n += p.w.len();
            }
            if let Some(ref p) = b.k_norm {
                n += p.w.len();
            }
            if let Some(ref p) = b.extra1 {
                n += p.w.len();
            }
            if let Some(ref p) = b.extra2 {
                n += p.w.len();
            }
            if let Some(ref p) = b.extra3 {
                n += p.w.len();
            }
            if let Some(ref p) = b.extra4 {
                n += p.w.len();
            }
            if let Some(ref p) = b.extra5 {
                n += p.w.len();
            }
            if let Some(ref p) = b.extra6 {
                n += p.w.len();
            }
            if let Some(ref p) = b.extra7 {
                n += p.w.len();
            }
        }
        n
    }

    pub(crate) fn zero_grad(&mut self) {
        self.emb.zero_grad();
        for b in &mut self.blocks {
            b.norm1.zero_grad();
            b.w_main.zero_grad();
            if let Some(ref mut p) = b.q_norm {
                p.zero_grad();
            }
            if let Some(ref mut p) = b.k_norm {
                p.zero_grad();
            }
            if let Some(ref mut p) = b.extra1 {
                p.zero_grad();
            }
            if let Some(ref mut p) = b.extra2 {
                p.zero_grad();
            }
            if let Some(ref mut p) = b.extra3 {
                p.zero_grad();
            }
            if let Some(ref mut p) = b.extra4 {
                p.zero_grad();
            }
            if let Some(ref mut p) = b.extra5 {
                p.zero_grad();
            }
            if let Some(ref mut p) = b.extra6 {
                p.zero_grad();
            }
            if let Some(ref mut p) = b.extra7 {
                p.zero_grad();
            }
            b.o_w.zero_grad();
            b.norm2.zero_grad();
            b.ffn_w1.zero_grad();
            b.ffn_w2.zero_grad();
        }
        self.norm_f.zero_grad();
        self.head_w.zero_grad();
    }

    pub(crate) fn forward_logits(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> (Buf, Buf, Buf, Vec<ArenaTape>, f32) {
        self.forward_logits_mode(tokens, batch, seq_len, true)
    }

    pub(crate) fn forward_logits_eval(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> (Buf, f32) {
        let (logits, _, _, _, avg_d) = self.forward_logits_mode(tokens, batch, seq_len, false);
        (logits, avg_d)
    }

    fn forward_logits_mode(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        keep_tape: bool,
    ) -> (Buf, Buf, Buf, Vec<ArenaTape>, f32) {
        let rows = batch * seq_len;
        let d = self.dim;
        let h = self.n_heads;
        let hd = self.head_dim;
        let mut x = backend::embed_lookup(&self.emb.w, tokens, d);
        let mut tapes = if keep_tape {
            Vec::with_capacity(self.blocks.len())
        } else {
            Vec::new()
        };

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
                    let mut q_attn = backend::rmsnorm(
                        &q_pre,
                        &blk.q_norm.as_ref().unwrap().w,
                        rows * h,
                        hd,
                        1e-6,
                    );
                    let mut k_attn = backend::rmsnorm(
                        &k_pre,
                        &blk.k_norm.as_ref().unwrap().w,
                        rows * h,
                        hd,
                        1e-6,
                    );
                    if blk.use_rope {
                        backend::rope_qk_inplace_batched(
                            &mut q_attn,
                            &mut k_attn,
                            batch,
                            seq_len,
                            h,
                            hd,
                            0,
                            10000.0,
                        );
                    }
                    let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
                        &q_attn, &k_attn, &v_pre, batch, seq_len, h, hd, win,
                    );
                    let o_post = clone_buf(&o_attn);
                    (
                        o_post,
                        MixerTape::Baseline {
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
                LayerKind::MesKv { chunk, cap, tau } => {
                    let qkv = backend::linear(&h1, &blk.w_main.w, rows, d, 3 * d);
                    let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
                    let mut q_attn = backend::rmsnorm(
                        &q_pre,
                        &blk.q_norm.as_ref().unwrap().w,
                        rows * h,
                        hd,
                        1e-6,
                    );
                    let mut k_attn = backend::rmsnorm(
                        &k_pre,
                        &blk.k_norm.as_ref().unwrap().w,
                        rows * h,
                        hd,
                        1e-6,
                    );
                    if blk.use_rope {
                        backend::rope_qk_inplace_batched(
                            &mut q_attn,
                            &mut k_attn,
                            batch,
                            seq_len,
                            h,
                            hd,
                            0,
                            10000.0,
                        );
                    }
                    let beta_logit =
                        backend::linear(&h1, &blk.extra1.as_ref().unwrap().w, rows, d, h);
                    let gloc = backend::linear(&h1, &blk.extra2.as_ref().unwrap().w, rows, d, h);
                    let gglb = backend::linear(&h1, &blk.extra3.as_ref().unwrap().w, rows, d, h);
                    let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(
                        &q_attn,
                        &k_attn,
                        &v_pre,
                        batch,
                        seq_len,
                        h,
                        hd,
                        Some(chunk),
                    );
                    let (mes_tape, o_lm, lse_lm) = backend::mes_kv_fwd(
                        &q_attn,
                        &k_attn,
                        &v_pre,
                        &beta_logit,
                        batch,
                        seq_len,
                        h,
                        hd,
                        chunk,
                        cap,
                        tau,
                    );
                    let o_post = backend::mes_lse_merge_fwd(
                        &o_swa, &lse_swa, &o_lm, &lse_lm, &gloc, &gglb, batch, seq_len, h, hd,
                    );
                    (
                        o_post,
                        MixerTape::MesKv {
                            q_pre,
                            k_pre,
                            v_pre,
                            q_attn,
                            k_attn,
                            beta_logit,
                            gloc,
                            gglb,
                            o_swa,
                            lse_swa,
                            o_lm,
                            lse_lm,
                            mes_tape,
                        },
                    )
                }
                LayerKind::MesTpr {
                    topk,
                    tau,
                    cap,
                    attn_mode,
                    merge_tau,
                } => {
                    let d_tpr = if (attn_mode & 512) != 0 { d / 2 } else { d };
                    let h_tpr = d_tpr / 16;
                    let use_qaks = (attn_mode & 8) != 0;
                    let use_dyn_qaks = (attn_mode & 64) != 0;
                    let use_hybrid_qaks = (attn_mode & 128) != 0;
                    let no_bank = (attn_mode & 256) != 0;
                    let base_mode = (attn_mode & 7) as u8;
                    let proj = backend::linear(&h1, &blk.w_main.w, rows, d, 5 * d_tpr);
                    let gates_raw =
                        backend::linear(&h1, &blk.extra1.as_ref().unwrap().w, rows, d, 2 * h_tpr);
                    let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta) =
                        backend::tpr_prep_fwd(&proj, &gates_raw, rows, h_tpr, 1, topk);
                    let (r1_sh, r1_sh_inv, r2_sh, r2_sh_inv, gv1, gv2) = if use_hybrid_qaks {
                        let g1 = backend::linear(
                            &h1,
                            &blk.q_norm.as_ref().unwrap().w,
                            rows,
                            d,
                            2 * h_tpr,
                        );
                        let b1 = &blk.k_norm.as_ref().unwrap().w;
                        let (k1s, k1i) = backend::qaks_swiglu_fwd(
                            &r1,
                            &q1,
                            &g1,
                            Some(b1),
                            batch,
                            seq_len,
                            h_tpr,
                        );
                        (Some(k1s), Some(k1i), None, None, Some(g1), None)
                    } else if use_dyn_qaks {
                        let g1 = backend::linear(
                            &h1,
                            &blk.q_norm.as_ref().unwrap().w,
                            rows,
                            d,
                            2 * h_tpr,
                        );
                        let (k1s, k1i) =
                            backend::qaks_swiglu_fwd(&r1, &q1, &g1, None, batch, seq_len, h_tpr);
                        let (k2s_opt, k2i_opt, g2_opt) = if let Some(w2) = blk.k_norm.as_ref() {
                            let g2 = backend::linear(&h1, &w2.w, rows, d, 2 * h_tpr);
                            let (k2s, k2i) = backend::qaks_swiglu_fwd(
                                &r2, &q2, &g2, None, batch, seq_len, h_tpr,
                            );
                            (Some(k2s), Some(k2i), Some(g2))
                        } else {
                            (None, None, None)
                        };
                        (Some(k1s), Some(k1i), k2s_opt, k2i_opt, Some(g1), g2_opt)
                    } else if use_qaks {
                        let (k1s, k1i) = backend::qaks_shift_fwd(
                            &r1,
                            &q1,
                            &blk.q_norm.as_ref().unwrap().w,
                            batch,
                            seq_len,
                            h_tpr,
                        );
                        let (k2s_opt, k2i_opt) = if let Some(th2) = blk.k_norm.as_ref() {
                            let (k2s, k2i) =
                                backend::qaks_shift_fwd(&r2, &q2, &th2.w, batch, seq_len, h_tpr);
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
                        let (y_base, s_ckpt) = backend::tri_delta_tpr_fwd(
                            r1_eff, r2_eff, &q1, &q2, &f, &gamma, &beta, batch, seq_len, h_tpr,
                        );
                        (y_base, s_ckpt, None, None, None)
                    } else {
                        let alpha_raw =
                            backend::linear(&h1, &blk.extra2.as_ref().unwrap().w, rows, d, h_tpr);
                        let (y_base, s_ckpt, surp) = backend::tri_delta_tpr_fwd_surp(
                            r1_eff, r2_eff, &q1, &q2, &f, &gamma, &beta, batch, seq_len, h_tpr,
                        );
                        let ts_opt = blk.extra3.as_ref().map(|p| &p.w);
                        let tm_opt = blk.extra4.as_ref().map(|p| &p.w);
                        let (y_out, bank_tape) = backend::kron_overflow_v2_fwd(
                            r1_eff, r2_eff, &q1, &q2, &f, &y_base, &alpha_raw, &surp, ts_opt,
                            tm_opt, tau, merge_tau, -2.0, cap, base_mode, batch, seq_len, h_tpr,
                        );
                        (y_out, s_ckpt, Some(surp), Some(alpha_raw), Some(bank_tape))
                    };
                    (
                        y_out,
                        MixerTape::MesTpr {
                            r1,
                            r1_inv,
                            r2,
                            r2_inv,
                            r1_sh,
                            r1_sh_inv,
                            r2_sh,
                            r2_sh_inv,
                            gv1,
                            gv2,
                            q1,
                            q1_inv,
                            q2,
                            q2_inv,
                            f,
                            gamma,
                            beta,
                            s_ckpt,
                            surp: surp_opt,
                            alpha_raw: alpha_raw_opt,
                            bank_tape: bank_tape_opt,
                        },
                    )
                }
                LayerKind::DeltaStream {
                    qaks_mode,
                    full_gdn,
                } => {
                    let h_ds = d / 64;
                    let qkv = backend::linear(&h1, &blk.w_main.w, rows, d, 3 * d);
                    let (qkv_lin, qkv_conv, q_pre, k_pre, v_pre) = if full_gdn {
                        let cw = &blk.extra5.as_ref().unwrap().w;
                        let cs = &blk.extra6.as_ref().unwrap().w;
                        let qc = backend::causal_conv5_prefill_batched(
                            &qkv,
                            cw,
                            cs,
                            None,
                            batch,
                            seq_len,
                            3 * d,
                        );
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
                            let (ko, inv) = backend::qaks_shift_hd64_fwd(
                                &k_normed, &q_normed, theta_raw, batch, seq_len, h_ds,
                            );
                            (Some(ko), Some(inv), None)
                        }
                        2 => {
                            let w_gv = &blk.k_norm.as_ref().unwrap().w;
                            let gv_buf = backend::linear(&h1, w_gv, rows, d, 2 * h_ds);
                            let (ko, inv) = backend::qaks_swiglu_hd64_fwd(
                                &k_normed, &q_normed, &gv_buf, batch, seq_len, h_ds,
                            );
                            (Some(ko), Some(inv), Some(gv_buf))
                        }
                        _ => (None, None, None),
                    };
                    let a_lin =
                        backend::linear(&h1, &blk.extra1.as_ref().unwrap().w, rows, d, h_ds);
                    let alpha =
                        backend::sigmoid_bias(&a_lin, &blk.extra2.as_ref().unwrap().w, rows, h_ds);
                    let b_lin =
                        backend::linear(&h1, &blk.extra3.as_ref().unwrap().w, rows, d, h_ds);
                    let beta_raw =
                        backend::sigmoid_bias(&b_lin, &blk.extra4.as_ref().unwrap().w, rows, h_ds);
                    let (beta_sig, beta) = if full_gdn {
                        let b2 = backend::axpy(&beta_raw, &beta_raw, 1.0);
                        (Some(beta_raw), b2)
                    } else {
                        (None, beta_raw)
                    };
                    let k_for_delta = k_eff.as_ref().unwrap_or(&k_normed);
                    let (o_del_raw, s_ckpt) = backend::delta_fwp_fwd(
                        &q_normed,
                        k_for_delta,
                        &v_pre,
                        &alpha,
                        &beta,
                        batch,
                        seq_len,
                        h_ds,
                    );
                    let (o_post, o_norm, g_out) = if full_gdn {
                        let on = backend::rmsnorm(
                            &o_del_raw,
                            &blk.q_norm.as_ref().unwrap().w,
                            rows * h_ds,
                            64,
                            1e-6,
                        );
                        let go = backend::linear(&h1, &blk.extra7.as_ref().unwrap().w, rows, d, d);
                        let op = backend::mul_silu_fwd(&on, &go);
                        (op, Some(on), Some(go))
                    } else {
                        let op = backend::rmsnorm(
                            &o_del_raw,
                            &blk.q_norm.as_ref().unwrap().w,
                            rows,
                            d,
                            1e-6,
                        );
                        (op, None, None)
                    };
                    (
                        o_post,
                        MixerTape::DeltaStream {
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
                            beta,
                            s_ckpt,
                            o_del_raw,
                            o_norm,
                            g_out,
                        },
                    )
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
                tapes.push(ArenaTape {
                    x_in,
                    h1,
                    mixer,
                    o_post,
                    x_mid,
                    h2,
                    f1,
                    f_act,
                });
            }
            x = x_out;
        }

        let x_f = backend::rmsnorm(&x, &self.norm_f.w, rows, d, 1e-6);
        let logits = backend::linear(&x_f, &self.head_w.w, rows, d, self.out_vocab);
        (logits, x, x_f, tapes, 1.0)
    }

    pub(crate) fn backward(
        &mut self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        dlogits: &Buf,
        x_pre_nf: &Buf,
        x_f: &Buf,
        tapes: &[ArenaTape],
    ) {
        let rows = batch * seq_len;
        let d = self.dim;
        let h = self.n_heads;
        let hd = self.head_dim;

        let dx_f = backend::linear_backward(
            dlogits,
            x_f,
            &self.head_w.w,
            &mut self.head_w.g,
            rows,
            d,
            self.out_vocab,
        );
        let mut dx = backend::rmsnorm_backward(
            x_pre_nf,
            &self.norm_f.w,
            &dx_f,
            &mut self.norm_f.g,
            rows,
            d,
            1e-6,
        );

        for l in (0..self.blocks.len()).rev() {
            let blk = &mut self.blocks[l];
            let tp = &tapes[l];

            let df_act = backend::linear_backward(
                &dx,
                &tp.f_act,
                &blk.ffn_w2.w,
                &mut blk.ffn_w2.g,
                rows,
                blk.ffn_d,
                d,
            );
            let df1 = backend::relu2_backward(&tp.f1, &df_act);
            let dh2 = backend::linear_backward(
                &df1,
                &tp.h2,
                &blk.ffn_w1.w,
                &mut blk.ffn_w1.g,
                rows,
                d,
                blk.ffn_d,
            );
            let dx_mid_norm = backend::rmsnorm_backward(
                &tp.x_mid,
                &blk.norm2.w,
                &dh2,
                &mut blk.norm2.g,
                rows,
                d,
                1e-6,
            );
            let dx_mid = backend::axpy(&dx, &dx_mid_norm, 1.0);

            let o_in_dim = match blk.kind {
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 512) != 0 => d / 2,
                _ => d,
            };
            let do_post = backend::linear_backward(
                &dx_mid,
                &tp.o_post,
                &blk.o_w.w,
                &mut blk.o_w.g,
                rows,
                o_in_dim,
                d,
            );

            let dh1 = match (&blk.kind, &tp.mixer) {
                (
                    LayerKind::Baseline | LayerKind::Swa { .. },
                    MixerTape::Baseline {
                        q_pre,
                        k_pre,
                        v_pre,
                        q_attn,
                        k_attn,
                        o_attn,
                        lse,
                    },
                ) => {
                    let win = match blk.kind {
                        LayerKind::Swa { window } => Some(window),
                        _ => None,
                    };
                    let (mut dq, mut dk, dv) = backend::online_sdpa_backward_batched(
                        q_attn, k_attn, v_pre, o_attn, &do_post, lse, batch, seq_len, h, hd, win,
                    );
                    if blk.use_rope {
                        backend::rope_qk_backward_inplace_batched(
                            &mut dq, &mut dk, batch, seq_len, h, hd, 0, 10000.0,
                        );
                    }
                    let qn = blk.q_norm.as_mut().unwrap();
                    let kn = blk.k_norm.as_mut().unwrap();
                    let dq_pre =
                        backend::rmsnorm_backward(q_pre, &qn.w, &dq, &mut qn.g, rows * h, hd, 1e-6);
                    let dk_pre =
                        backend::rmsnorm_backward(k_pre, &kn.w, &dk, &mut kn.g, rows * h, hd, 1e-6);
                    let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv, rows, d);
                    backend::linear_backward(
                        &dqkv,
                        &tp.h1,
                        &blk.w_main.w,
                        &mut blk.w_main.g,
                        rows,
                        d,
                        3 * d,
                    )
                }
                (
                    LayerKind::MesKv { chunk, .. },
                    MixerTape::MesKv {
                        q_pre,
                        k_pre,
                        v_pre,
                        q_attn,
                        k_attn,
                        beta_logit,
                        gloc,
                        gglb,
                        o_swa,
                        lse_swa,
                        o_lm,
                        lse_lm,
                        mes_tape,
                    },
                ) => {
                    let (o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                        o_swa, lse_swa, o_lm, lse_lm, gloc, gglb, &do_post, batch, seq_len, h, hd,
                    );
                    let (dq_swa, mut dk, mut dv) = backend::online_sdpa_backward_batched(
                        q_attn,
                        k_attn,
                        v_pre,
                        &o_union,
                        &do_swa,
                        lse_swa,
                        batch,
                        seq_len,
                        h,
                        hd,
                        Some(*chunk),
                    );
                    let (dq_mes, dbl) = backend::mes_kv_bwd(
                        q_attn, k_attn, v_pre, beta_logit, mes_tape, &o_union, &do_lm, lse_lm,
                        &mut dk, &mut dv, batch, seq_len, h, hd,
                    );
                    let mut dq = backend::axpy(&dq_swa, &dq_mes, 1.0);
                    if blk.use_rope {
                        backend::rope_qk_backward_inplace_batched(
                            &mut dq, &mut dk, batch, seq_len, h, hd, 0, 10000.0,
                        );
                    }
                    let qn = blk.q_norm.as_mut().unwrap();
                    let kn = blk.k_norm.as_mut().unwrap();
                    let dq_pre =
                        backend::rmsnorm_backward(q_pre, &qn.w, &dq, &mut qn.g, rows * h, hd, 1e-6);
                    let dk_pre =
                        backend::rmsnorm_backward(k_pre, &kn.w, &dk, &mut kn.g, rows * h, hd, 1e-6);
                    let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv, rows, d);
                    let mut dh1 = backend::linear_backward(
                        &dqkv,
                        &tp.h1,
                        &blk.w_main.w,
                        &mut blk.w_main.g,
                        rows,
                        d,
                        3 * d,
                    );
                    let bw = blk.extra1.as_mut().unwrap();
                    let dh1_b =
                        backend::linear_backward(&dbl, &tp.h1, &bw.w, &mut bw.g, rows, d, h);
                    let glw = blk.extra2.as_mut().unwrap();
                    let dh1_gl =
                        backend::linear_backward(&dgloc, &tp.h1, &glw.w, &mut glw.g, rows, d, h);
                    let ggw = blk.extra3.as_mut().unwrap();
                    let dh1_gg =
                        backend::linear_backward(&dgglb, &tp.h1, &ggw.w, &mut ggw.g, rows, d, h);
                    dh1 = backend::axpy(&dh1, &dh1_b, 1.0);
                    dh1 = backend::axpy(&dh1, &dh1_gl, 1.0);
                    backend::axpy(&dh1, &dh1_gg, 1.0)
                }
                (
                    LayerKind::MesTpr {
                        topk,
                        tau,
                        attn_mode,
                        merge_tau,
                        ..
                    },
                    MixerTape::MesTpr {
                        r1,
                        r1_inv,
                        r2,
                        r2_inv,
                        r1_sh,
                        r1_sh_inv,
                        r2_sh,
                        r2_sh_inv,
                        gv1,
                        gv2,
                        q1,
                        q1_inv,
                        q2,
                        q2_inv,
                        f,
                        gamma,
                        beta,
                        s_ckpt,
                        surp,
                        alpha_raw,
                        bank_tape,
                    },
                ) => {
                    let d_tpr = if (*attn_mode & 512) != 0 { d / 2 } else { d };
                    let h_tpr = d_tpr / 16;
                    let base_mode = (*attn_mode & 7) as u8;
                    let use_dyn_qaks = (*attn_mode & 64) != 0;
                    let use_hybrid_qaks = (*attn_mode & 128) != 0;
                    let r1_eff = r1_sh.as_ref().unwrap_or(r1);
                    let r2_eff = r2_sh.as_ref().unwrap_or(r2);
                    let (mut dr1_eff, mut dr2_eff, mut dq1_n, mut dq2_n, mut df, dgam, dbet) =
                        backend::tri_delta_tpr_bwd(
                            r1_eff, r2_eff, q1, q2, f, gamma, beta, s_ckpt, &do_post, batch,
                            seq_len, h_tpr,
                        );
                    let dalpha_raw_opt = if let (Some(bt), Some(sp), Some(ar)) =
                        (bank_tape.as_ref(), surp.as_ref(), alpha_raw.as_ref())
                    {
                        let (ts_w, dts_g) = match blk.extra3.as_mut() {
                            Some(p) => (Some(&p.w), Some(&mut p.g)),
                            None => (None, None),
                        };
                        let (tm_w, dtm_g) = match blk.extra4.as_mut() {
                            Some(p) => (Some(&p.w), Some(&mut p.g)),
                            None => (None, None),
                        };
                        Some(backend::kron_overflow_v2_bwd_accum(
                            bt,
                            r1_eff,
                            r2_eff,
                            f,
                            sp,
                            ts_w,
                            tm_w,
                            q1,
                            q2,
                            ar,
                            &do_post,
                            &mut dr1_eff,
                            &mut dr2_eff,
                            &mut dq1_n,
                            &mut dq2_n,
                            &mut df,
                            dts_g,
                            dtm_g,
                            *tau,
                            *merge_tau,
                            -2.0,
                            base_mode,
                            batch,
                            seq_len,
                            h_tpr,
                        ))
                    } else {
                        None
                    };
                    let (dr1_n, dgv1_opt) =
                        if let (Some(r1s), Some(r1si)) = (r1_sh.as_ref(), r1_sh_inv.as_ref()) {
                            if use_hybrid_qaks {
                                let b1 = blk.k_norm.as_mut().unwrap();
                                let (dk, dgv) = backend::qaks_swiglu_bwd_accum(
                                    r1,
                                    q1,
                                    r1s,
                                    r1si,
                                    gv1.as_ref().unwrap(),
                                    Some(&b1.w),
                                    &dr1_eff,
                                    &mut dq1_n,
                                    Some(&mut b1.g),
                                    batch,
                                    seq_len,
                                    h_tpr,
                                );
                                (dk, Some(dgv))
                            } else if use_dyn_qaks {
                                let (dk, dgv) = backend::qaks_swiglu_bwd_accum(
                                    r1,
                                    q1,
                                    r1s,
                                    r1si,
                                    gv1.as_ref().unwrap(),
                                    None,
                                    &dr1_eff,
                                    &mut dq1_n,
                                    None,
                                    batch,
                                    seq_len,
                                    h_tpr,
                                );
                                (dk, Some(dgv))
                            } else {
                                let th1 = blk.q_norm.as_mut().unwrap();
                                let dk = backend::qaks_shift_bwd_accum(
                                    r1, q1, r1s, r1si, &th1.w, &dr1_eff, &mut dq1_n, &mut th1.g,
                                    batch, seq_len, h_tpr,
                                );
                                (dk, None)
                            }
                        } else {
                            (dr1_eff, None)
                        };
                    let (dr2_n, dgv2_opt) =
                        if let (Some(r2s), Some(r2si)) = (r2_sh.as_ref(), r2_sh_inv.as_ref()) {
                            if use_dyn_qaks {
                                let (dk, dgv) = backend::qaks_swiglu_bwd_accum(
                                    r2,
                                    q2,
                                    r2s,
                                    r2si,
                                    gv2.as_ref().unwrap(),
                                    None,
                                    &dr2_eff,
                                    &mut dq2_n,
                                    None,
                                    batch,
                                    seq_len,
                                    h_tpr,
                                );
                                (dk, Some(dgv))
                            } else {
                                let th2 = blk.k_norm.as_mut().unwrap();
                                let dk = backend::qaks_shift_bwd_accum(
                                    r2, q2, r2s, r2si, &th2.w, &dr2_eff, &mut dq2_n, &mut th2.g,
                                    batch, seq_len, h_tpr,
                                );
                                (dk, None)
                            }
                        } else {
                            (dr2_eff, None)
                        };
                    let (dproj, dgates) = backend::tpr_prep_bwd(
                        r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, gamma, beta, &dr1_n,
                        &dr2_n, &dq1_n, &dq2_n, &df, &dgam, &dbet, rows, h_tpr, 1, *topk,
                    );
                    let dh_proj = backend::linear_backward(
                        &dproj,
                        &tp.h1,
                        &blk.w_main.w,
                        &mut blk.w_main.g,
                        rows,
                        d,
                        5 * d_tpr,
                    );
                    let gw = blk.extra1.as_mut().unwrap();
                    let dh_g = backend::linear_backward(
                        &dgates,
                        &tp.h1,
                        &gw.w,
                        &mut gw.g,
                        rows,
                        d,
                        2 * h_tpr,
                    );
                    let mut dh_total = backend::axpy(&dh_proj, &dh_g, 1.0);
                    if let Some(ref dalpha_raw) = dalpha_raw_opt {
                        let aw = blk.extra2.as_mut().unwrap();
                        let dh_a = backend::linear_backward(
                            dalpha_raw, &tp.h1, &aw.w, &mut aw.g, rows, d, h_tpr,
                        );
                        dh_total = backend::axpy(&dh_total, &dh_a, 1.0);
                    }
                    if let Some(ref dgv1) = dgv1_opt {
                        let w1 = blk.q_norm.as_mut().unwrap();
                        let dh_q1 = backend::linear_backward(
                            dgv1,
                            &tp.h1,
                            &w1.w,
                            &mut w1.g,
                            rows,
                            d,
                            2 * h_tpr,
                        );
                        dh_total = backend::axpy(&dh_total, &dh_q1, 1.0);
                    }
                    if let Some(ref dgv2) = dgv2_opt {
                        let w2 = blk.k_norm.as_mut().unwrap();
                        let dh_q2 = backend::linear_backward(
                            dgv2,
                            &tp.h1,
                            &w2.w,
                            &mut w2.g,
                            rows,
                            d,
                            2 * h_tpr,
                        );
                        dh_total = backend::axpy(&dh_total, &dh_q2, 1.0);
                    }
                    dh_total
                }
                (
                    LayerKind::DeltaStream {
                        qaks_mode,
                        full_gdn,
                    },
                    MixerTape::DeltaStream {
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
                        beta,
                        s_ckpt,
                        o_del_raw,
                        o_norm,
                        g_out,
                    },
                ) => {
                    let h_ds = d / 64;
                    let (do_del_raw, dh1_g) = if *full_gdn {
                        let (do_norm, dg_out) = backend::mul_silu_bwd(
                            o_norm.as_ref().unwrap(),
                            g_out.as_ref().unwrap(),
                            &do_post,
                        );
                        let wg = blk.extra7.as_mut().unwrap();
                        let dh1_g_buf =
                            backend::linear_backward(&dg_out, &tp.h1, &wg.w, &mut wg.g, rows, d, d);
                        let nd = blk.q_norm.as_mut().unwrap();
                        let do_raw = backend::rmsnorm_backward(
                            o_del_raw,
                            &nd.w,
                            &do_norm,
                            &mut nd.g,
                            rows * h_ds,
                            64,
                            1e-6,
                        );
                        (do_raw, Some(dh1_g_buf))
                    } else {
                        let nd = blk.q_norm.as_mut().unwrap();
                        let do_raw = backend::rmsnorm_backward(
                            o_del_raw, &nd.w, &do_post, &mut nd.g, rows, d, 1e-6,
                        );
                        (do_raw, None)
                    };
                    let k_for_delta = k_eff.as_ref().unwrap_or(k_normed);
                    let (mut dq_normed, dk_eff, dv_pre, dalpha, dbeta) = backend::delta_fwp_bwd(
                        q_normed,
                        k_for_delta,
                        v_pre,
                        alpha,
                        beta,
                        &do_del_raw,
                        s_ckpt,
                        batch,
                        seq_len,
                        h_ds,
                    );
                    let mut dh1_extra = None;
                    let dk_normed = match *qaks_mode {
                        1 => {
                            let th = blk.k_norm.as_mut().unwrap();
                            backend::qaks_shift_hd64_bwd_accum(
                                k_normed,
                                q_normed,
                                k_eff.as_ref().unwrap(),
                                k_inv.as_ref().unwrap(),
                                &th.w,
                                &dk_eff,
                                &mut dq_normed,
                                &mut th.g,
                                batch,
                                seq_len,
                                h_ds,
                            )
                        }
                        2 => {
                            let w_gv = blk.k_norm.as_mut().unwrap();
                            let (dk, dgv) = backend::qaks_swiglu_hd64_bwd_accum(
                                k_normed,
                                q_normed,
                                k_eff.as_ref().unwrap(),
                                k_inv.as_ref().unwrap(),
                                gv.as_ref().unwrap(),
                                &dk_eff,
                                &mut dq_normed,
                                batch,
                                seq_len,
                                h_ds,
                            );
                            dh1_extra = Some(backend::linear_backward(
                                &dgv,
                                &tp.h1,
                                &w_gv.w,
                                &mut w_gv.g,
                                rows,
                                d,
                                2 * h_ds,
                            ));
                            dk
                        }
                        _ => dk_eff,
                    };
                    let da_log = backend::sigmoid_bias_bwd(
                        alpha,
                        &dalpha,
                        &mut blk.extra2.as_mut().unwrap().g,
                        rows,
                        h_ds,
                    );
                    let wa = blk.extra1.as_mut().unwrap();
                    let dh1_a =
                        backend::linear_backward(&da_log, &tp.h1, &wa.w, &mut wa.g, rows, d, h_ds);
                    let db_log = if *full_gdn {
                        let dbeta_sig = backend::axpy(&dbeta, &dbeta, 1.0);
                        backend::sigmoid_bias_bwd(
                            beta_sig.as_ref().unwrap(),
                            &dbeta_sig,
                            &mut blk.extra4.as_mut().unwrap().g,
                            rows,
                            h_ds,
                        )
                    } else {
                        backend::sigmoid_bias_bwd(
                            beta,
                            &dbeta,
                            &mut blk.extra4.as_mut().unwrap().g,
                            rows,
                            h_ds,
                        )
                    };
                    let wb = blk.extra3.as_mut().unwrap();
                    let dh1_b =
                        backend::linear_backward(&db_log, &tp.h1, &wb.w, &mut wb.g, rows, d, h_ds);
                    let unit_gamma = Buf::from_slice(&vec![0.125f32; 64]);
                    let mut dummy_g = Buf::zeros(64);
                    let dq_pre = backend::rmsnorm_backward(
                        q_pre,
                        &unit_gamma,
                        &dq_normed,
                        &mut dummy_g,
                        rows * h_ds,
                        64,
                        1e-6,
                    );
                    let dk_pre = backend::rmsnorm_backward(
                        k_pre,
                        &unit_gamma,
                        &dk_normed,
                        &mut dummy_g,
                        rows * h_ds,
                        64,
                        1e-6,
                    );
                    let dqkv_act = backend::qkv_merge(&dq_pre, &dk_pre, &dv_pre, rows, d);
                    let dqkv = if *full_gdn {
                        let dqkv_conv =
                            backend::silu_backward(qkv_conv.as_ref().unwrap(), &dqkv_act);
                        let cw = blk.extra5.as_mut().unwrap();
                        let cs = blk.extra6.as_mut().unwrap();
                        backend::causal_conv5_backward_batched(
                            qkv_lin.as_ref().unwrap(),
                            &cw.w,
                            &cs.w,
                            &dqkv_conv,
                            &mut cw.g,
                            &mut cs.g,
                            batch,
                            seq_len,
                            3 * d,
                        )
                    } else {
                        dqkv_act
                    };
                    let mut dh1 = backend::linear_backward(
                        &dqkv,
                        &tp.h1,
                        &blk.w_main.w,
                        &mut blk.w_main.g,
                        rows,
                        d,
                        3 * d,
                    );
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

            let dx_in_norm = backend::rmsnorm_backward(
                &tp.x_in,
                &blk.norm1.w,
                &dh1,
                &mut blk.norm1.g,
                rows,
                d,
                1e-6,
            );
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
            if let Some(ref p) = b.q_norm {
                grad_refs.push(&p.g);
            }
            if let Some(ref p) = b.k_norm {
                grad_refs.push(&p.g);
            }
            if let Some(ref p) = b.extra1 {
                grad_refs.push(&p.g);
            }
            if let Some(ref p) = b.extra2 {
                grad_refs.push(&p.g);
            }
            if let Some(ref p) = b.extra3 {
                grad_refs.push(&p.g);
            }
            if let Some(ref p) = b.extra4 {
                grad_refs.push(&p.g);
            }
            if let Some(ref p) = b.extra5 {
                grad_refs.push(&p.g);
            }
            if let Some(ref p) = b.extra6 {
                grad_refs.push(&p.g);
            }
            if let Some(ref p) = b.extra7 {
                grad_refs.push(&p.g);
            }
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
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 128) != 0 => {
                    (lr, wd, lr * 5.0, 0.0)
                }
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 64) != 0 => (lr, wd, lr, wd),
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 16) != 0 => {
                    (lr * 10.0, 0.0, lr * 10.0, 0.0)
                }
                LayerKind::MesTpr { attn_mode, .. } if (attn_mode & 8) != 0 => {
                    (lr * 5.0, 0.0, lr * 5.0, 0.0)
                }
                LayerKind::DeltaStream { qaks_mode: 1, .. } => (lr, 0.0, lr * 5.0, 0.0),
                LayerKind::DeltaStream { qaks_mode: 2, .. } => (lr, 0.0, lr, wd),
                _ => (lr, 0.0, lr, 0.0),
            };
            if let Some(ref mut p) = b.q_norm {
                p.step(q_lr, q_wd, step, gscale);
            }
            if let Some(ref mut p) = b.k_norm {
                p.step(k_lr, k_wd, step, gscale);
            }
            if let Some(ref mut p) = b.extra1 {
                p.step(lr, wd, step, gscale);
            }
            let e2_wd = if matches!(b.kind, LayerKind::DeltaStream { .. }) {
                0.0
            } else {
                wd
            };
            if let Some(ref mut p) = b.extra2 {
                p.step(lr, e2_wd, step, gscale);
            }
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
            if let Some(ref mut p) = b.extra3 {
                p.step(e3_lr, e3_wd, step, gscale);
            }
            if let Some(ref mut p) = b.extra4 {
                p.step(e4_lr, e4_wd, step, gscale);
            }
            if let Some(ref mut p) = b.extra5 {
                p.step(lr, wd, step, gscale);
            }
            if let Some(ref mut p) = b.extra6 {
                p.step(lr, 0.0, step, gscale);
            }
            if let Some(ref mut p) = b.extra7 {
                p.step(lr, wd, step, gscale);
            }
            b.o_w.step(lr, wd, step, gscale);
            b.norm2.step(lr, 0.0, step, gscale);
            b.ffn_w1.step(lr, wd, step, gscale);
            b.ffn_w2.step(lr, wd, step, gscale);
        }
        self.norm_f.step(lr, 0.0, step, gscale);
        self.head_w.step(lr, wd, step, gscale);
        gnorm
    }

    pub(crate) fn train_step_masked(
        &mut self,
        tokens: &[usize],
        targets: &[Option<usize>],
        batch: usize,
        seq_len: usize,
        lr: f32,
        step: usize,
    ) -> (f32, f32, f32) {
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
        self.backward(tokens, batch, seq_len, &dlogits_buf, &x_pre, &x_f, &tapes);
        let _gnorm = self.step(lr, 0.01, step);
        (loss * inv, correct as f32 / count.max(1) as f32, avg_depth)
    }

    pub(crate) fn eval_masked(
        &self,
        tokens: &[usize],
        targets: &[Option<usize>],
        batch: usize,
        seq_len: usize,
    ) -> (f32, f32) {
        let (acc, depth, _) = self.eval_masked_with_bank(tokens, targets, batch, seq_len);
        (acc, depth)
    }

    pub(crate) fn eval_masked_with_bank(
        &self,
        tokens: &[usize],
        targets: &[Option<usize>],
        batch: usize,
        seq_len: usize,
    ) -> (f32, f32, f32) {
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
        let mut bank_frac_sum = 0.0f64;
        let mut bank_layers = 0usize;
        for (blk, tp) in self.blocks.iter().zip(tapes.iter()) {
            if let (
                LayerKind::MesTpr { cap, .. },
                MixerTape::MesTpr {
                    bank_tape: Some(bank_tape),
                    ..
                },
            ) = (blk.kind, &tp.mixer)
            {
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
        let avg_bank_frac = if bank_layers > 0 {
            (bank_frac_sum / bank_layers as f64) as f32
        } else {
            0.0
        };
        (
            correct as f32 / count.max(1) as f32,
            avg_depth,
            avg_bank_frac,
        )
    }
}

pub(crate) fn gen_s3_batch(
    rng: &mut Rng,
    batch: usize,
    seq_len: usize,
) -> (Vec<usize>, Vec<Option<usize>>, usize) {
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
    const DIST_BASE: usize = N_KEYS * N_VALS;
    const Q_BASE: usize = DIST_BASE + 16;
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
