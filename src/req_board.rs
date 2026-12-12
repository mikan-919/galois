//! Causal Request-Board v2 (`ReqBoardTrainer`).
//!
//! Architecture:
//!   - Every layer runs fast `SWA(64) + Global Key-Shift (KS)` + `4d ReLU^2 FFN`
//!     (exact match to the `BPE-SWA(64)+KS` baseline).
//!   - Selected upper semantic layers (`has_rb = true`, e.g. Layers 3, 5, 7 or Layers 4, 6)
//!     attach a **decoupled compact Causal Request-Board sidecar** (`H_rb=4, d_rb=256, S=16` slots):
//!       - Independent `rb_qkv` (`[3*d_rb, d]`) + `rb_wo` (`[d, d_rb]`) so SWA's Fact-Keys and
//!         ReqBoard's Open-Request Keys NEVER fight over the same `qkv` gradients.
//!       - Residual sidecar fusion via `ctx_gate_add_fwd(x1_swa, h1, rb_y, fuse_gate)` initialized
//!         at `fuse_gate = 0.05` so early training matches `SWA(64)+KS` cleanly with zero noise.

use crate::backend::{self, Buf};
use crate::model::{ModelConfig, Rng};

fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

struct Opt2D { m: Buf, v: Buf, rows: usize, cols: usize, use_normuon: bool }
impl Opt2D {
    fn new(rows: usize, cols: usize, use_normuon: bool) -> Self {
        Self { m: Buf::zeros(rows * cols), v: Buf::zeros(if use_normuon { rows } else { rows * cols }), rows, cols, use_normuon }
    }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        if self.use_normuon {
            backend::normuon_step(p, g, &mut self.m, &mut self.v, self.rows, self.cols, lr * 6.0, wd, s, eff);
        } else {
            backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, s, eff);
        }
    }
}

struct Opt1D { m: Buf, v: Buf }
impl Opt1D {
    fn new(len: usize) -> Self { Self { m: Buf::zeros(len), v: Buf::zeros(len) } }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, s, eff);
    }
}

struct RbSidecar {
    h_rb: usize,
    d_rb: usize,
    rb_qkv: Buf,      // [3*d_rb, d]
    rb_ak_norm: Buf,  // [64]
    rb_rk_norm: Buf,  // [64]
    post_proj: Buf,   // [h_rb, d]
    post_bias: Buf,   // [h_rb]
    res_proj: Buf,    // [h_rb, d]
    res_bias: Buf,    // [h_rb]
    rb_wo: Buf,       // [d, d_rb]
    fuse_gate: Buf,   // [d]
}

impl RbSidecar {
    fn new(dim: usize, h_rb: usize, rng: &mut Rng) -> Self {
        let d_rb = h_rb * 64;
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let s_rb = (2.0 / d_rb as f32).sqrt() * 0.25;
        Self {
            h_rb, d_rb,
            rb_qkv: rng.normal_buf(3 * d_rb * dim, s),
            rb_ak_norm: Buf::from_slice(&vec![1.0; 64]),
            rb_rk_norm: Buf::from_slice(&vec![1.0; 64]),
            post_proj: rng.normal_buf(h_rb * dim, s * 0.25),
            post_bias: Buf::from_slice(&vec![-1.0; h_rb]),
            res_proj: rng.normal_buf(h_rb * dim, s * 0.25),
            res_bias: Buf::from_slice(&vec![0.0; h_rb]),
            rb_wo: rng.normal_buf(dim * d_rb, s_rb),
            fuse_gate: Buf::from_slice(&vec![0.05; dim]),
        }
    }
    fn num_params(&self) -> usize {
        self.rb_qkv.len() + self.rb_ak_norm.len() + self.rb_rk_norm.len()
            + self.post_proj.len() + self.post_bias.len()
            + self.res_proj.len() + self.res_bias.len()
            + self.rb_wo.len() + self.fuse_gate.len()
    }
}

struct RbSidecarGrads {
    rb_qkv: Buf, rb_ak_norm: Buf, rb_rk_norm: Buf,
    post_proj: Buf, post_bias: Buf, res_proj: Buf, res_bias: Buf,
    rb_wo: Buf, fuse_gate: Buf,
}

impl RbSidecarGrads {
    fn new(r: &RbSidecar) -> Self {
        Self {
            rb_qkv: Buf::zeros(r.rb_qkv.len()),
            rb_ak_norm: Buf::zeros(r.rb_ak_norm.len()),
            rb_rk_norm: Buf::zeros(r.rb_rk_norm.len()),
            post_proj: Buf::zeros(r.post_proj.len()),
            post_bias: Buf::zeros(r.post_bias.len()),
            res_proj: Buf::zeros(r.res_proj.len()),
            res_bias: Buf::zeros(r.res_bias.len()),
            rb_wo: Buf::zeros(r.rb_wo.len()),
            fuse_gate: Buf::zeros(r.fuse_gate.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.rb_qkv.zero_fill(); self.rb_ak_norm.zero_fill(); self.rb_rk_norm.zero_fill();
        self.post_proj.zero_fill(); self.post_bias.zero_fill();
        self.res_proj.zero_fill(); self.res_bias.zero_fill();
        self.rb_wo.zero_fill(); self.fuse_gate.zero_fill();
    }
}

struct RbSidecarOpt {
    rb_qkv: Opt2D, rb_ak_norm: Opt1D, rb_rk_norm: Opt1D,
    post_proj: Opt2D, post_bias: Opt1D, res_proj: Opt2D, res_bias: Opt1D,
    rb_wo: Opt2D, fuse_gate: Opt1D,
}

impl RbSidecarOpt {
    fn new(dim: usize, r: &RbSidecar, use_nm: bool) -> Self {
        Self {
            rb_qkv: Opt2D::new(3 * r.d_rb, dim, use_nm),
            rb_ak_norm: Opt1D::new(64),
            rb_rk_norm: Opt1D::new(64),
            post_proj: Opt2D::new(r.h_rb, dim, false),
            post_bias: Opt1D::new(r.h_rb),
            res_proj: Opt2D::new(r.h_rb, dim, false),
            res_bias: Opt1D::new(r.h_rb),
            rb_wo: Opt2D::new(dim, r.d_rb, use_nm),
            fuse_gate: Opt1D::new(dim),
        }
    }
    fn step(&mut self, r: &mut RbSidecar, g: &RbSidecarGrads, lr: f32, wd: f32, s: usize, eff: f32) {
        self.rb_qkv.step(&mut r.rb_qkv, &g.rb_qkv, lr, wd, s, eff);
        self.rb_ak_norm.step(&mut r.rb_ak_norm, &g.rb_ak_norm, lr, 0.0, s, eff);
        self.rb_rk_norm.step(&mut r.rb_rk_norm, &g.rb_rk_norm, lr, 0.0, s, eff);
        self.post_proj.step(&mut r.post_proj, &g.post_proj, lr, wd, s, eff);
        self.post_bias.step(&mut r.post_bias, &g.post_bias, lr, 0.0, s, eff);
        self.res_proj.step(&mut r.res_proj, &g.res_proj, lr, wd, s, eff);
        self.res_bias.step(&mut r.res_bias, &g.res_bias, lr, 0.0, s, eff);
        self.rb_wo.step(&mut r.rb_wo, &g.rb_wo, lr, wd, s, eff);
        self.fuse_gate.step(&mut r.fuse_gate, &g.fuse_gate, lr, 0.0, s, eff);
    }
}

struct RbSidecarTape {
    ak_raw: Buf,
    rk_raw: Buf,
    rv_raw: Buf,
    ak: Buf,
    rk: Buf,
    post_logit: Buf,
    res_logit: Buf,
    rb_out: Buf,
    ckpt_k: Buf,
    ckpt_v: Buf,
    ckpt_o: Buf,
    rb_y: Buf,
}

struct ReqBoardBlock {
    dim: usize,
    n_heads: usize,
    hd: usize,
    swa_window: Option<usize>,

    // Standard SWA(64) + Key-Shift
    norm1: Buf,       // [d]
    qkv: Buf,         // [3*d, d]
    q_norm: Buf,      // [hd]
    k_norm: Buf,      // [hd]
    ks_w: Buf,        // [H, d]
    wo: Buf,          // [d, d]
    // Optional decoupled Request-Board sidecar
    rb: Option<RbSidecar>,
    // Standard 4d ReLU^2 FFN
    norm2: Buf,       // [d]
    w1: Buf,          // [4*d, d]
    w2: Buf,          // [d, 4*d]
}

impl ReqBoardBlock {
    fn new(dim: usize, n_heads: usize, swa_window: Option<usize>, h_rb: Option<usize>, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let rb = h_rb.map(|hr| RbSidecar::new(dim, hr, rng));
        Self {
            dim, n_heads, hd, swa_window,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv: rng.normal_buf(3 * dim * dim, s),
            q_norm: Buf::from_slice(&vec![1.0; hd]),
            k_norm: Buf::from_slice(&vec![1.0; hd]),
            ks_w: rng.normal_buf(n_heads * dim, 0.02),
            wo: rng.normal_buf(dim * dim, s * 0.5),
            rb,
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(4 * dim * dim, s),
            w2: rng.normal_buf(dim * 4 * dim, s * 0.5),
        }
    }

    fn num_params(&self) -> usize {
        self.norm1.len() + self.qkv.len() + self.q_norm.len() + self.k_norm.len()
            + self.ks_w.len() + self.wo.len()
            + self.rb.as_ref().map_or(0, |r| r.num_params())
            + self.norm2.len() + self.w1.len() + self.w2.len()
    }
}

struct ReqBoardGrads {
    norm1: Buf, qkv: Buf, q_norm: Buf, k_norm: Buf, ks_w: Buf, wo: Buf,
    rb: Option<RbSidecarGrads>,
    norm2: Buf, w1: Buf, w2: Buf,
}

impl ReqBoardGrads {
    fn new(b: &ReqBoardBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            qkv: Buf::zeros(b.qkv.len()),
            q_norm: Buf::zeros(b.q_norm.len()),
            k_norm: Buf::zeros(b.k_norm.len()),
            ks_w: Buf::zeros(b.ks_w.len()),
            wo: Buf::zeros(b.wo.len()),
            rb: b.rb.as_ref().map(RbSidecarGrads::new),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv.zero_fill();
        self.q_norm.zero_fill(); self.k_norm.zero_fill(); self.ks_w.zero_fill(); self.wo.zero_fill();
        if let Some(r) = &mut self.rb { r.zero_fill(); }
        self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
    }
}

struct ReqBoardOpt {
    norm1: Opt1D, qkv: Opt2D, q_norm: Opt1D, k_norm: Opt1D, ks_w: Opt2D, wo: Opt2D,
    rb: Option<RbSidecarOpt>,
    norm2: Opt1D, w1: Opt2D, w2: Opt2D,
}

impl ReqBoardOpt {
    fn new(b: &ReqBoardBlock, use_nm: bool) -> Self {
        let d = b.dim;
        let h = b.n_heads;
        let hd = b.hd;
        Self {
            norm1: Opt1D::new(d),
            qkv: Opt2D::new(3 * d, d, use_nm),
            q_norm: Opt1D::new(hd),
            k_norm: Opt1D::new(hd),
            ks_w: Opt2D::new(h, d, false),
            wo: Opt2D::new(d, d, use_nm),
            rb: b.rb.as_ref().map(|r| RbSidecarOpt::new(d, r, use_nm)),
            norm2: Opt1D::new(d),
            w1: Opt2D::new(4 * d, d, use_nm),
            w2: Opt2D::new(d, 4 * d, use_nm),
        }
    }
    fn step(&mut self, b: &mut ReqBoardBlock, g: &ReqBoardGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_batched_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if !(skip_batched_nm && self.qkv.use_normuon) { self.qkv.step(&mut b.qkv, &g.qkv, lr, wd, s, eff); }
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.ks_w.step(&mut b.ks_w, &g.ks_w, lr, wd, s, eff);
        if !(skip_batched_nm && self.wo.use_normuon) { self.wo.step(&mut b.wo, &g.wo, lr, wd, s, eff); }
        if let (Some(ro), Some(rb), Some(rg)) = (&mut self.rb, &mut b.rb, &g.rb) {
            ro.step(rb, rg, lr, wd, s, eff);
        }
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !(skip_batched_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
        if !(skip_batched_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
    }
}

struct ReqBoardTape {
    x_in: Buf,
    h1: Buf,
    q_raw: Buf,
    k_raw: Buf,
    v_raw: Buf,
    q_pre: Buf,
    k_pre: Buf,
    ks_sl: Buf,
    q_rot: Buf,
    k_rot: Buf,
    swa_out: Buf,
    lse: Buf,
    rb_tape: Option<RbSidecarTape>,
    x1: Buf,
    h2: Buf,
    ffn_u: Buf,
    ffn_a: Option<Buf>,
    ffn_bf16: bool,
    batch: usize,
    seq_len: usize,
}

pub struct ReqBoardTrainer {
    pub cfg: ModelConfig,
    pub tok_emb: Buf,
    blocks: Vec<ReqBoardBlock>,
    final_norm: Buf,

    g_tok_emb: Buf,
    g_blocks: Vec<ReqBoardGrads>,
    g_final_norm: Buf,

    o_tok_emb: Opt1D,
    o_blocks: Vec<ReqBoardOpt>,
    o_final_norm: Opt1D,
    pub step_count: usize,
}

impl ReqBoardTrainer {
    /// Creates an 8L `SWA(64)+KS` backbone with decoupled `ReqBoard` sidecars (`h_rb` heads)
    /// attached only to the layer indices listed in `rb_layers`.
    pub fn new(cfg: ModelConfig, seed: u64, swa_window: Option<usize>, rb_layers: &[usize], h_rb: usize) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.dim;
        let use_nm = backend::is_fast_gemm();
        let tok_emb = rng.normal_buf(cfg.vocab_size * d, 0.02);
        let blocks: Vec<ReqBoardBlock> = (0..cfg.n_layers)
            .map(|l| {
                let hr = if rb_layers.contains(&l) { Some(h_rb) } else { None };
                ReqBoardBlock::new(d, cfg.n_heads, swa_window, hr, &mut rng)
            })
            .collect();
        let final_norm = Buf::from_slice(&vec![1.0; d]);

        let g_tok_emb = Buf::zeros(cfg.vocab_size * d);
        let g_blocks: Vec<ReqBoardGrads> = blocks.iter().map(ReqBoardGrads::new).collect();
        let g_final_norm = Buf::zeros(d);

        let o_tok_emb = Opt1D::new(cfg.vocab_size * d);
        let o_blocks: Vec<ReqBoardOpt> = blocks.iter().map(|b| ReqBoardOpt::new(b, use_nm)).collect();
        let o_final_norm = Opt1D::new(d);

        Self {
            cfg, tok_emb, blocks, final_norm,
            g_tok_emb, g_blocks, g_final_norm,
            o_tok_emb, o_blocks, o_final_norm,
            step_count: 0,
        }
    }

    pub fn num_params(&self) -> usize {
        self.tok_emb.len() + self.final_norm.len() + self.blocks.iter().map(|b| b.num_params()).sum::<usize>()
    }

    pub fn zero_grad(&mut self) {
        self.g_tok_emb.zero_fill();
        for g in &mut self.g_blocks { g.zero_fill(); }
        self.g_final_norm.zero_fill();
    }

    fn fwd_block(b: &ReqBoardBlock, x: &Buf, batch: usize, seq_len: usize) -> (Buf, ReqBoardTape) {
        let rows = batch * seq_len;
        let d = b.dim;
        let h = b.n_heads;
        let hd = b.hd;

        // 1. SWA(64) + Global Key-Shift
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let qkv = backend::linear(&h1, &b.qkv, rows, d, 3 * d);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, d);
        let q_pre = backend::rmsnorm(&q_raw, &b.q_norm, rows * h, hd, 1e-6);
        let k_pre = backend::rmsnorm(&k_raw, &b.k_norm, rows * h, hd, 1e-6);
        let ks_sl = backend::linear(&h1, &b.ks_w, rows, d, h);
        let mut q_rot = clone_buf(&q_pre);
        let mut k_rot = backend::mes_key_shift_fwd(&k_pre, &q_pre, &ks_sl, batch, seq_len, h, hd);
        backend::rope_qk_inplace_batched(&mut q_rot, &mut k_rot, batch, seq_len, h, hd, 0, 10000.0);
        let (swa_out, lse) = backend::online_sdpa_fwd_lse_batched(
            &q_rot, &k_rot, &v_raw, batch, seq_len, h, hd, b.swa_window,
        );
        let y_swa = backend::linear(&swa_out, &b.wo, rows, d, d);
        let x1_swa = backend::axpy(x, &y_swa, 1.0);

        // 2. Optional Decoupled Causal Request-Board Sidecar
        let (x1, rb_tape) = if let Some(rb) = &b.rb {
            let rb_qkv_out = backend::linear(&h1, &rb.rb_qkv, rows, d, 3 * rb.d_rb);
            let (ak_raw, rk_raw, rv_raw) = backend::qkv_split(&rb_qkv_out, rows, rb.d_rb);
            let ak = backend::rmsnorm(&ak_raw, &rb.rb_ak_norm, rows * rb.h_rb, 64, 1e-6);
            let rk = backend::rmsnorm(&rk_raw, &rb.rb_rk_norm, rows * rb.h_rb, 64, 1e-6);
            let post_pre = backend::linear(&h1, &rb.post_proj, rows, d, rb.h_rb);
            let post_logit = backend::add_row_vec_fwd(&post_pre, &rb.post_bias, rows, rb.h_rb);
            let res_pre = backend::linear(&h1, &rb.res_proj, rows, d, rb.h_rb);
            let res_logit = backend::add_row_vec_fwd(&res_pre, &rb.res_bias, rows, rb.h_rb);
            let (rb_out, ckpt_k, ckpt_v, ckpt_o) = backend::reqboard_fwd(
                &rk, &rv_raw, &ak, &post_logit, &res_logit, batch, seq_len, rb.h_rb,
            );
            let rb_y = backend::linear(&rb_out, &rb.rb_wo, rows, rb.d_rb, d);
            let x1_fused = backend::ctx_gate_add_fwd(&x1_swa, &h1, &rb_y, &rb.fuse_gate, rows, d);
            (
                x1_fused,
                Some(RbSidecarTape {
                    ak_raw, rk_raw, rv_raw, ak, rk, post_logit, res_logit,
                    rb_out, ckpt_k, ckpt_v, ckpt_o, rb_y,
                }),
            )
        } else {
            (x1_swa, None)
        };

        // 3. Standard 4d ReLU^2 FFN
        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let (x_out, ffn_u, ffn_a, ffn_bf16) = if backend::is_fast_gemm() {
            let mut xo = clone_buf(&x1);
            let u = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut xo, rows, d, 4 * d);
            (xo, u, None, true)
        } else {
            let u = backend::linear(&h2, &b.w1, rows, d, 4 * d);
            let act = backend::relu2(&u);
            let fo = backend::linear(&act, &b.w2, rows, 4 * d, d);
            (backend::axpy(&x1, &fo, 1.0), u, Some(act), false)
        };

        let tape = ReqBoardTape {
            x_in: clone_buf(x), h1, q_raw, k_raw, v_raw, q_pre, k_pre, ks_sl,
            q_rot, k_rot, swa_out, lse, rb_tape,
            x1, h2, ffn_u, ffn_a, ffn_bf16, batch, seq_len,
        };
        (x_out, tape)
    }

    fn bwd_block(b: &ReqBoardBlock, t: &ReqBoardTape, dout: &Buf, g: &mut ReqBoardGrads) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let h = b.n_heads;
        let hd = b.hd;

        // 3. FFN backward
        let dh2 = if t.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(dout, &t.h2, &t.ffn_u, &b.w1, &b.w2, &mut g.w1, &mut g.w2, rows, d, 4 * d)
        } else {
            let da_f = backend::linear_backward(dout, t.ffn_a.as_ref().unwrap(), &b.w2, &mut g.w2, rows, 4 * d, d);
            let du_f = backend::relu2_backward(&t.ffn_u, &da_f);
            backend::linear_backward(&du_f, &t.h2, &b.w1, &mut g.w1, rows, d, 4 * d)
        };
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        // 2. Optional Decoupled Request-Board Sidecar backward
        let mut dh1_rb_opt: Option<Buf> = None;
        if let (Some(rb), Some(rt), Some(rg)) = (&b.rb, &t.rb_tape, &mut g.rb) {
            let (dh1_gate, drb_y) = backend::ctx_gate_bwd(&t.h1, &rt.rb_y, &rb.fuse_gate, &dx1, &mut rg.fuse_gate, rows, d);
            let drb_out = backend::linear_backward(&drb_y, &rt.rb_out, &rb.rb_wo, &mut rg.rb_wo, rows, rb.d_rb, d);
            let (drk, drv, dak, dpost_logit, dres_logit) = backend::reqboard_bwd(
                &drb_out, &rt.rk, &rt.rv_raw, &rt.ak, &rt.post_logit, &rt.res_logit,
                &rt.ckpt_k, &rt.ckpt_v, &rt.ckpt_o, t.batch, t.seq_len, rb.h_rb,
            );
            backend::add_row_vec_bwd(&dpost_logit, &mut rg.post_bias, rows, rb.h_rb);
            let dh1_post = backend::linear_backward(&dpost_logit, &t.h1, &rb.post_proj, &mut rg.post_proj, rows, d, rb.h_rb);
            backend::add_row_vec_bwd(&dres_logit, &mut rg.res_bias, rows, rb.h_rb);
            let dh1_res = backend::linear_backward(&dres_logit, &t.h1, &rb.res_proj, &mut rg.res_proj, rows, d, rb.h_rb);

            let dak_raw = backend::rmsnorm_backward(&rt.ak_raw, &rb.rb_ak_norm, &dak, &mut rg.rb_ak_norm, rows * rb.h_rb, 64, 1e-6);
            let drk_raw = backend::rmsnorm_backward(&rt.rk_raw, &rb.rb_rk_norm, &drk, &mut rg.rb_rk_norm, rows * rb.h_rb, 64, 1e-6);
            let drb_qkv = backend::qkv_merge(&dak_raw, &drk_raw, &drv, rows, rb.d_rb);
            let dh1_qkv_rb = backend::linear_backward(&drb_qkv, &t.h1, &rb.rb_qkv, &mut rg.rb_qkv, rows, d, 3 * rb.d_rb);

            let mut acc = backend::axpy(&dh1_gate, &dh1_post, 1.0);
            acc = backend::axpy(&acc, &dh1_res, 1.0);
            acc = backend::axpy(&acc, &dh1_qkv_rb, 1.0);
            dh1_rb_opt = Some(acc);
        }

        // 1. SWA(64) + Key-Shift backward
        let d_swa_out = backend::linear_backward(&dx1, &t.swa_out, &b.wo, &mut g.wo, rows, d, d);
        let (mut dq_rot, mut dk_rot, dv_raw) = backend::online_sdpa_backward_batched(
            &t.q_rot, &t.k_rot, &t.v_raw, &t.swa_out, &d_swa_out, &t.lse,
            t.batch, t.seq_len, h, hd, b.swa_window,
        );
        backend::rope_qk_backward_inplace_batched(&mut dq_rot, &mut dk_rot, t.batch, t.seq_len, h, hd, 0, 10000.0);

        let mut dk_orig = Buf::zeros(t.k_pre.len());
        let dshift_logit = backend::mes_key_shift_bwd(
            &t.k_pre, &t.q_pre, &t.ks_sl, &dk_rot, &mut dk_orig, &mut dq_rot,
            t.batch, t.seq_len, h, hd,
        );
        let dh1_ks = backend::linear_backward(&dshift_logit, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, h);

        let dq_raw = backend::rmsnorm_backward(&t.q_raw, &b.q_norm, &dq_rot, &mut g.q_norm, rows * h, hd, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&t.k_raw, &b.k_norm, &dk_orig, &mut g.k_norm, rows * h, hd, 1e-6);
        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
        let dh1_qkv = backend::linear_backward(&dqkv, &t.h1, &b.qkv, &mut g.qkv, rows, d, 3 * d);

        let mut dh1 = backend::axpy(&dh1_qkv, &dh1_ks, 1.0);
        if let Some(dh1_rb) = dh1_rb_opt {
            dh1 = backend::axpy(&dh1, &dh1_rb, 1.0);
        }
        let dx_in = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_in, 1.0)
    }

    pub fn forward_backward_batched_accum(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;

        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        let mut tapes = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let (nx, tape) = Self::fwd_block(blk, &x, batch, seq_len);
            tapes.push(tape);
            x = nx;
        }
        let h_fin = backend::rmsnorm(&x, &self.final_norm, rows, d, 1e-6);
        let logits = backend::linear(&h_fin, &self.tok_emb, rows, d, v);
        let (loss, mut dlogits) = backend::cross_entropy(&logits, targets, rows, v);
        if (scale - 1.0).abs() > 1e-6 {
            let z0 = Buf::zeros(dlogits.len());
            dlogits = backend::axpy(&z0, &dlogits, scale);
        }
        let dh_fin = backend::linear_backward(&dlogits, &h_fin, &self.tok_emb, &mut self.g_tok_emb, rows, d, v);
        let mut dx = backend::rmsnorm_backward(&x, &self.final_norm, &dh_fin, &mut self.g_final_norm, rows, d, 1e-6);
        for l in (0..self.blocks.len()).rev() {
            dx = Self::bwd_block(&self.blocks[l], &tapes[l], &dx, &mut self.g_blocks[l]);
        }
        backend::embed_backward(&dx, tokens, &mut self.g_tok_emb, d);
        loss
    }

    pub fn eval_loss_sum(&self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize) -> f64 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        for blk in &self.blocks {
            let (nx, _tape) = Self::fwd_block(blk, &x, batch, seq_len);
            x = nx;
        }
        let h_fin = backend::rmsnorm(&x, &self.final_norm, rows, d, 1e-6);
        let logits = backend::linear(&h_fin, &self.tok_emb, rows, d, v);
        let (mean_loss, _) = backend::cross_entropy(&logits, targets, rows, v);
        (mean_loss as f64) * (rows as f64)
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step_count += 1;
        let s = self.step_count;
        let mut all_g: Vec<&Buf> = Vec::with_capacity(180);
        all_g.push(&self.g_tok_emb);
        for g in &self.g_blocks {
            all_g.extend([
                &g.norm1, &g.qkv, &g.q_norm, &g.k_norm, &g.ks_w, &g.wo,
                &g.norm2, &g.w1, &g.w2,
            ]);
            if let Some(rg) = &g.rb {
                all_g.extend([
                    &rg.rb_qkv, &rg.rb_ak_norm, &rg.rb_rk_norm,
                    &rg.post_proj, &rg.post_bias, &rg.res_proj, &rg.res_bias,
                    &rg.rb_wo, &rg.fuse_gate,
                ]);
            }
        }
        all_g.push(&self.g_final_norm);

        let gnorm = backend::global_grad_norm(&all_g, grad_scale);
        let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm { max_grad_norm / gnorm } else { 1.0 };
        let eff = grad_scale * clip;

        self.o_tok_emb.step(&mut self.tok_emb, &self.g_tok_emb, lr * 2.0, 0.0, s, eff);
        let use_batched_nm = self.cfg.use_normuon && backend::is_fast_gemm() && self.blocks.len() > 1;
        for l in 0..self.blocks.len() {
            self.o_blocks[l].step(&mut self.blocks[l], &self.g_blocks[l], lr, wd, s, eff, use_batched_nm);
        }
        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let n = self.blocks.len();
            macro_rules! batch_nm {
                ($field:ident) => {{
                    let (mut pp, mut gp, mut mp, mut vp) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
                    let mut sh = (0usize, 0usize);
                    for ((o, b), g) in self.o_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
                        if o.$field.use_normuon {
                            sh = (o.$field.rows, o.$field.cols);
                            pp.push(b.$field.as_mut_ptr()); gp.push(g.$field.as_ptr());
                            mp.push(o.$field.m.as_mut_ptr()); vp.push(o.$field.v.as_mut_ptr());
                        }
                    }
                    if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }
                }};
            }
            batch_nm!(qkv);
            batch_nm!(wo);
            batch_nm!(w1);
            batch_nm!(w2);
        }
        self.o_final_norm.step(&mut self.final_norm, &self.g_final_norm, lr, 0.0, s, eff);
        gnorm
    }

    pub fn verify_kernels_and_causality() {
        let cfg = crate::mes_paper_bench::make_cfg(256, 128, 2, 4, 64);
        let tr = ReqBoardTrainer::new(cfg, 42, Some(8), &[1, 3], 2);
        let seq = 40usize;
        let tok_a: Vec<usize> = (0..seq).map(|i| (i * 17 + 3) % 256).collect();
        let mut tok_b = tok_a.clone();
        let k_pos = 10usize;
        tok_b[k_pos] = (tok_a[k_pos] + 77) % 256;

        let run_logits = |toks: &[usize]| -> Vec<f32> {
            let mut x = backend::embed_lookup(&tr.tok_emb, toks, 128);
            for blk in &tr.blocks {
                let (nx, _) = Self::fwd_block(blk, &x, 1, seq);
                x = nx;
            }
            let hf = backend::rmsnorm(&x, &tr.final_norm, seq, 128, 1e-6);
            let lg = backend::linear(&hf, &tr.tok_emb, seq, 128, 256);
            backend::sync();
            lg.to_vec()
        };
        let la = run_logits(&tok_a);
        let lb = run_logits(&tok_b);
        let mut max_pre = 0.0f32;
        let mut max_post = 0.0f32;
        let mut max_far = 0.0f32;
        for pos in 0..seq {
            let mut dmax = 0.0f32;
            for v in 0..256 {
                let diff = (la[pos * 256 + v] - lb[pos * 256 + v]).abs();
                if diff > dmax { dmax = diff; }
            }
            if pos < k_pos { if dmax > max_pre { max_pre = dmax; } }
            else {
                if dmax > max_post { max_post = dmax; }
                if pos >= k_pos + 25 && dmax > max_far { max_far = dmax; }
            }
        }
        println!("  [causality SWA+ReqBoard-v2] max_pre={:.3e} post={:.4} far@+25={:.4e}", max_pre, max_post, max_far);
        assert!(max_pre == 0.0, "CAUSALITY LEAK: max_pre={}", max_pre);
        assert!(max_post > 1e-3, "Dead output");
        assert!(max_far > 1e-6, "No long-range propagation beyond SWA(8) at +25: {}", max_far);
        println!("[reqboard_check] v2 causality & long-range propagation PASSED!");
    }
}
