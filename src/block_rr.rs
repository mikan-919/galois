//! Block-TopK Request-Response (`BlockRRTrainer`).
//!
//! True Pull-Based "Future Requests -> Past Dynamically Responds via Nonlinear MLP"
//! without O(N^2 d^2) throughput collapse:
//!   - Every layer runs fast `SWA(64) + Global Key-Shift (KS)` + `4d ReLU^2 FFN`.
//!   - Selected upper layers attach a `BlockRR` sidecar (`P=16`, `K=4`, `d_s=128`):
//!     1. Pool each 16-token block -> `(H, R_src)` (`M = ceil(T/16) = 28` blocks).
//!     2. Strictly causal Top-4 routing: target block `m` sends Request `R_q[m-1]` to
//!        past blocks `a in 0..m-1` (100% causal for all tokens in block `m`).
//!     3. Dynamic Responder MLP on only `M*K = 112` pairs in ONE batched Tensor Core GEMM:
//!        `Ans[m, k] = W_down * ReLU^2(W_up * [H[a] ; R_src[m-1]])`.
//!     4. Token-level attention read: each token `t` in block `m` attends over the `K=4`
//!        custom-tailored answers `Ans[m, 0..3]` weighted by `w_route[m, k]`, and fuses
//!        via residual sidecar `ctx_gate_add_fwd(x1_swa, h1, rr_y, fuse_gate)`.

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

struct BlockRRSidecar {
    block_p: usize,
    ds: usize,
    pool_w: Buf,     // [P, d]
    enc_h: Buf,      // [ds, d]
    enc_r: Buf,      // [ds, d]
    k_norm: Buf,     // [ds]
    r_norm: Buf,     // [ds]
    resp_w1: Buf,    // [2*ds, 2*ds]
    resp_w2: Buf,    // [ds, 2*ds]
    tok_q: Buf,      // [ds, d]
    dec_o: Buf,      // [d, ds]
    fuse_gate: Buf,  // [d]
}

impl BlockRRSidecar {
    fn new(dim: usize, block_p: usize, ds: usize, rng: &mut Rng) -> Self {
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let ss = (2.0 / (2 * ds) as f32).sqrt() * 0.5;
        let sd = (2.0 / ds as f32).sqrt() * 0.25;
        Self {
            block_p, ds,
            pool_w: Buf::from_slice(&vec![1.0 / (block_p as f32); block_p * dim]),
            enc_h: rng.normal_buf(ds * dim, s),
            enc_r: rng.normal_buf(ds * dim, s),
            k_norm: Buf::from_slice(&vec![1.0; ds]),
            r_norm: Buf::from_slice(&vec![1.0; ds]),
            resp_w1: rng.normal_buf(2 * ds * 2 * ds, ss),
            resp_w2: rng.normal_buf(ds * 2 * ds, ss * 0.5),
            tok_q: rng.normal_buf(ds * dim, s),
            dec_o: rng.normal_buf(dim * ds, sd),
            fuse_gate: Buf::from_slice(&vec![0.1; dim]),
        }
    }
    fn num_params(&self) -> usize {
        self.pool_w.len() + self.enc_h.len() + self.enc_r.len()
            + self.k_norm.len() + self.r_norm.len()
            + self.resp_w1.len() + self.resp_w2.len()
            + self.tok_q.len() + self.dec_o.len() + self.fuse_gate.len()
    }
}

struct BlockRRGrads {
    pool_w: Buf, enc_h: Buf, enc_r: Buf, k_norm: Buf, r_norm: Buf,
    resp_w1: Buf, resp_w2: Buf, tok_q: Buf, dec_o: Buf, fuse_gate: Buf,
}

impl BlockRRGrads {
    fn new(r: &BlockRRSidecar) -> Self {
        Self {
            pool_w: Buf::zeros(r.pool_w.len()),
            enc_h: Buf::zeros(r.enc_h.len()),
            enc_r: Buf::zeros(r.enc_r.len()),
            k_norm: Buf::zeros(r.k_norm.len()),
            r_norm: Buf::zeros(r.r_norm.len()),
            resp_w1: Buf::zeros(r.resp_w1.len()),
            resp_w2: Buf::zeros(r.resp_w2.len()),
            tok_q: Buf::zeros(r.tok_q.len()),
            dec_o: Buf::zeros(r.dec_o.len()),
            fuse_gate: Buf::zeros(r.fuse_gate.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.pool_w.zero_fill(); self.enc_h.zero_fill(); self.enc_r.zero_fill();
        self.k_norm.zero_fill(); self.r_norm.zero_fill();
        self.resp_w1.zero_fill(); self.resp_w2.zero_fill();
        self.tok_q.zero_fill(); self.dec_o.zero_fill(); self.fuse_gate.zero_fill();
    }
}

struct BlockRROpt {
    pool_w: Opt1D, enc_h: Opt2D, enc_r: Opt2D, k_norm: Opt1D, r_norm: Opt1D,
    resp_w1: Opt2D, resp_w2: Opt2D, tok_q: Opt2D, dec_o: Opt2D, fuse_gate: Opt1D,
}

impl BlockRROpt {
    fn new(dim: usize, r: &BlockRRSidecar, use_nm: bool) -> Self {
        let ds = r.ds;
        Self {
            pool_w: Opt1D::new(r.pool_w.len()),
            enc_h: Opt2D::new(ds, dim, use_nm),
            enc_r: Opt2D::new(ds, dim, use_nm),
            k_norm: Opt1D::new(ds),
            r_norm: Opt1D::new(ds),
            resp_w1: Opt2D::new(2 * ds, 2 * ds, use_nm),
            resp_w2: Opt2D::new(ds, 2 * ds, use_nm),
            tok_q: Opt2D::new(ds, dim, use_nm),
            dec_o: Opt2D::new(dim, ds, use_nm),
            fuse_gate: Opt1D::new(dim),
        }
    }
    fn step(&mut self, r: &mut BlockRRSidecar, g: &BlockRRGrads, lr: f32, wd: f32, s: usize, eff: f32) {
        self.pool_w.step(&mut r.pool_w, &g.pool_w, lr, 0.0, s, eff);
        self.enc_h.step(&mut r.enc_h, &g.enc_h, lr, wd, s, eff);
        self.enc_r.step(&mut r.enc_r, &g.enc_r, lr, wd, s, eff);
        self.k_norm.step(&mut r.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.r_norm.step(&mut r.r_norm, &g.r_norm, lr, 0.0, s, eff);
        self.resp_w1.step(&mut r.resp_w1, &g.resp_w1, lr, wd, s, eff);
        self.resp_w2.step(&mut r.resp_w2, &g.resp_w2, lr, wd, s, eff);
        self.tok_q.step(&mut r.tok_q, &g.tok_q, lr, wd, s, eff);
        self.dec_o.step(&mut r.dec_o, &g.dec_o, lr, wd, s, eff);
        self.fuse_gate.step(&mut r.fuse_gate, &g.fuse_gate, lr, 0.0, s, eff);
    }
}

struct BlockRRSidecarTape {
    m: usize,
    blk_raw: Buf,
    h_blk: Buf,
    r_src: Buf,
    h_k: Buf,
    r_q: Buf,
    idx_buf: Buf,
    w_route: Buf,
    pair_in: Buf,
    u_resp: Buf,
    a_resp: Buf,
    ans: Buf,
    tq: Buf,
    rr_out: Buf,
    alpha: Buf,
    rr_y: Buf,
}

struct BlockRRBlock {
    dim: usize,
    n_heads: usize,
    hd: usize,
    swa_window: Option<usize>,

    norm1: Buf,
    qkv: Buf,
    q_norm: Buf,
    k_norm: Buf,
    ks_w: Buf,
    wo: Buf,
    rr: Option<BlockRRSidecar>,
    norm2: Buf,
    w1: Buf,
    w2: Buf,
}

impl BlockRRBlock {
    fn new(dim: usize, n_heads: usize, swa_window: Option<usize>, rr_cfg: Option<(usize, usize)>, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let rr = rr_cfg.map(|(p, ds)| BlockRRSidecar::new(dim, p, ds, rng));
        Self {
            dim, n_heads, hd, swa_window,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv: rng.normal_buf(3 * dim * dim, s),
            q_norm: Buf::from_slice(&vec![1.0; hd]),
            k_norm: Buf::from_slice(&vec![1.0; hd]),
            ks_w: rng.normal_buf(n_heads * dim, 0.02),
            wo: rng.normal_buf(dim * dim, s * 0.5),
            rr,
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(4 * dim * dim, s),
            w2: rng.normal_buf(dim * 4 * dim, s * 0.5),
        }
    }
    fn num_params(&self) -> usize {
        self.norm1.len() + self.qkv.len() + self.q_norm.len() + self.k_norm.len()
            + self.ks_w.len() + self.wo.len()
            + self.rr.as_ref().map_or(0, |r| r.num_params())
            + self.norm2.len() + self.w1.len() + self.w2.len()
    }
}

struct BlockRRBlockGrads {
    norm1: Buf, qkv: Buf, q_norm: Buf, k_norm: Buf, ks_w: Buf, wo: Buf,
    rr: Option<BlockRRGrads>,
    norm2: Buf, w1: Buf, w2: Buf,
}

impl BlockRRBlockGrads {
    fn new(b: &BlockRRBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv: Buf::zeros(b.qkv.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            ks_w: Buf::zeros(b.ks_w.len()), wo: Buf::zeros(b.wo.len()),
            rr: b.rr.as_ref().map(BlockRRGrads::new),
            norm2: Buf::zeros(b.norm2.len()), w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv.zero_fill();
        self.q_norm.zero_fill(); self.k_norm.zero_fill(); self.ks_w.zero_fill(); self.wo.zero_fill();
        if let Some(r) = &mut self.rr { r.zero_fill(); }
        self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
    }
}

struct BlockRRBlockOpt {
    norm1: Opt1D, qkv: Opt2D, q_norm: Opt1D, k_norm: Opt1D, ks_w: Opt2D, wo: Opt2D,
    rr: Option<BlockRROpt>,
    norm2: Opt1D, w1: Opt2D, w2: Opt2D,
}

impl BlockRRBlockOpt {
    fn new(b: &BlockRRBlock, use_nm: bool) -> Self {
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
            rr: b.rr.as_ref().map(|r| BlockRROpt::new(d, r, use_nm)),
            norm2: Opt1D::new(d),
            w1: Opt2D::new(4 * d, d, use_nm),
            w2: Opt2D::new(d, 4 * d, use_nm),
        }
    }
    fn step(&mut self, b: &mut BlockRRBlock, g: &BlockRRBlockGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_batched_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if !(skip_batched_nm && self.qkv.use_normuon) { self.qkv.step(&mut b.qkv, &g.qkv, lr, wd, s, eff); }
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.ks_w.step(&mut b.ks_w, &g.ks_w, lr, wd, s, eff);
        if !(skip_batched_nm && self.wo.use_normuon) { self.wo.step(&mut b.wo, &g.wo, lr, wd, s, eff); }
        if let (Some(ro), Some(rb), Some(rg)) = (&mut self.rr, &mut b.rr, &g.rr) {
            ro.step(rb, rg, lr, wd, s, eff);
        }
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !(skip_batched_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
        if !(skip_batched_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
    }
}

struct BlockRRTape {
    x_in: Buf, h1: Buf,
    q_raw: Buf, k_raw: Buf, v_raw: Buf,
    q_pre: Buf, k_pre: Buf, ks_sl: Buf,
    q_rot: Buf, k_rot: Buf, swa_out: Buf, lse: Buf,
    rr_tape: Option<BlockRRSidecarTape>,
    x1: Buf, h2: Buf, ffn_u: Buf, ffn_a: Option<Buf>, ffn_bf16: bool,
    batch: usize, seq_len: usize,
}

pub struct BlockRRTrainer {
    pub cfg: ModelConfig,
    pub tok_emb: Buf,
    blocks: Vec<BlockRRBlock>,
    final_norm: Buf,

    g_tok_emb: Buf,
    g_blocks: Vec<BlockRRBlockGrads>,
    g_final_norm: Buf,

    o_tok_emb: Opt1D,
    o_blocks: Vec<BlockRRBlockOpt>,
    o_final_norm: Opt1D,
    pub step_count: usize,
}

impl BlockRRTrainer {
    pub fn new(cfg: ModelConfig, seed: u64, swa_window: Option<usize>, rr_layers: &[usize], block_p: usize, ds: usize) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.dim;
        let use_nm = backend::is_fast_gemm();
        let tok_emb = rng.normal_buf(cfg.vocab_size * d, 0.02);
        let blocks: Vec<BlockRRBlock> = (0..cfg.n_layers)
            .map(|l| {
                let rc = if rr_layers.contains(&l) { Some((block_p, ds)) } else { None };
                BlockRRBlock::new(d, cfg.n_heads, swa_window, rc, &mut rng)
            })
            .collect();
        let final_norm = Buf::from_slice(&vec![1.0; d]);

        let g_tok_emb = Buf::zeros(cfg.vocab_size * d);
        let g_blocks: Vec<BlockRRBlockGrads> = blocks.iter().map(BlockRRBlockGrads::new).collect();
        let g_final_norm = Buf::zeros(d);

        let o_tok_emb = Opt1D::new(cfg.vocab_size * d);
        let o_blocks: Vec<BlockRRBlockOpt> = blocks.iter().map(|b| BlockRRBlockOpt::new(b, use_nm)).collect();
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

    fn fwd_block(b: &BlockRRBlock, x: &Buf, batch: usize, seq_len: usize) -> (Buf, BlockRRTape) {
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

        // 2. Optional Block-TopK Request-Response Sidecar
        let (x1, rr_tape) = if let Some(rr) = &b.rr {
            let p = rr.block_p;
            let m = (seq_len + p - 1) / p;
            let bm = batch * m;
            let bmk = bm * 4;
            let ds = rr.ds;

            let blk_raw = backend::comm_pool_fwd(&h1, &rr.pool_w, batch, seq_len, m, p, d);
            let h_blk = backend::linear(&blk_raw, &rr.enc_h, bm, d, ds);
            let r_src = backend::linear(&blk_raw, &rr.enc_r, bm, d, ds);
            let h_k = backend::rmsnorm(&h_blk, &rr.k_norm, bm, ds, 1e-6);
            let r_q = backend::rmsnorm(&r_src, &rr.r_norm, bm, ds, 1e-6);

            let (idx_buf, w_route, pair_in) = backend::block_rr_route_gather_fwd(
                &h_blk, &h_k, &r_src, &r_q, batch, m, ds,
            );
            // Nonlinear Responder MLP on all B*M*4 selected (past_block, future_request) pairs
            let u_resp = backend::linear(&pair_in, &rr.resp_w1, bmk, 2 * ds, 2 * ds);
            let a_resp = backend::relu2(&u_resp);
            let ans = backend::linear(&a_resp, &rr.resp_w2, bmk, 2 * ds, ds);

            // Token-level read over the 4 custom answers
            let tq = backend::linear(&h1, &rr.tok_q, rows, d, ds);
            let (rr_out, alpha) = backend::block_rr_read_fwd(
                &tq, &ans, &w_route, &idx_buf, batch, seq_len, m, p, ds,
            );
            let rr_y = backend::linear(&rr_out, &rr.dec_o, rows, ds, d);
            let x1_fused = backend::ctx_gate_add_fwd(&x1_swa, &h1, &rr_y, &rr.fuse_gate, rows, d);

            (
                x1_fused,
                Some(BlockRRSidecarTape {
                    m, blk_raw, h_blk, r_src, h_k, r_q,
                    idx_buf, w_route, pair_in, u_resp, a_resp, ans,
                    tq, rr_out, alpha, rr_y,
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

        let tape = BlockRRTape {
            x_in: clone_buf(x), h1, q_raw, k_raw, v_raw, q_pre, k_pre, ks_sl,
            q_rot, k_rot, swa_out, lse, rr_tape,
            x1, h2, ffn_u, ffn_a, ffn_bf16, batch, seq_len,
        };
        (x_out, tape)
    }

    fn bwd_block(b: &BlockRRBlock, t: &BlockRRTape, dout: &Buf, g: &mut BlockRRBlockGrads) -> Buf {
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

        // 2. Optional Block-TopK Request-Response Sidecar backward
        let mut dh1_rr_opt: Option<Buf> = None;
        if let (Some(rr), Some(rt), Some(rg)) = (&b.rr, &t.rr_tape, &mut g.rr) {
            let m = rt.m;
            let bm = t.batch * m;
            let bmk = bm * 4;
            let ds = rr.ds;

            let (dh1_gate, drr_y) = backend::ctx_gate_bwd(&t.h1, &rt.rr_y, &rr.fuse_gate, &dx1, &mut rg.fuse_gate, rows, d);
            let drr_out = backend::linear_backward(&drr_y, &rt.rr_out, &rr.dec_o, &mut rg.dec_o, rows, ds, d);
            let (dtq, dans, dw_route) = backend::block_rr_read_bwd(
                &drr_out, &rt.tq, &rt.ans, &rt.w_route, &rt.alpha, &rt.idx_buf,
                t.batch, t.seq_len, m, rr.block_p, ds,
            );
            let dh1_tq = backend::linear_backward(&dtq, &t.h1, &rr.tok_q, &mut rg.tok_q, rows, d, ds);

            // Responder MLP backward
            let da_resp = backend::linear_backward(&dans, &rt.a_resp, &rr.resp_w2, &mut rg.resp_w2, bmk, 2 * ds, ds);
            let du_resp = backend::relu2_backward(&rt.u_resp, &da_resp);
            let d_pair_in = backend::linear_backward(&du_resp, &rt.pair_in, &rr.resp_w1, &mut rg.resp_w1, bmk, 2 * ds, 2 * ds);

            // Route + gather backward
            let (dh_g, dh_k, dr_src_g, dr_q) = backend::block_rr_route_gather_bwd(
                &d_pair_in, &dw_route, &rt.idx_buf, &rt.w_route, &rt.h_k, &rt.r_q,
                t.batch, m, ds,
            );
            let dh_norm = backend::rmsnorm_backward(&rt.h_blk, &rr.k_norm, &dh_k, &mut rg.k_norm, bm, ds, 1e-6);
            let dr_norm = backend::rmsnorm_backward(&rt.r_src, &rr.r_norm, &dr_q, &mut rg.r_norm, bm, ds, 1e-6);
            let dh_tot = backend::axpy(&dh_g, &dh_norm, 1.0);
            let dr_tot = backend::axpy(&dr_src_g, &dr_norm, 1.0);

            let d_blk_h = backend::linear_backward(&dh_tot, &rt.blk_raw, &rr.enc_h, &mut rg.enc_h, bm, d, ds);
            let d_blk_r = backend::linear_backward(&dr_tot, &rt.blk_raw, &rr.enc_r, &mut rg.enc_r, bm, d, ds);
            let d_blk = backend::axpy(&d_blk_h, &d_blk_r, 1.0);
            let dh1_pool = backend::comm_pool_bwd(&d_blk, &t.h1, &rr.pool_w, &mut rg.pool_w, t.batch, t.seq_len, m, rr.block_p, d);

            let acc = backend::axpy(&dh1_gate, &dh1_tq, 1.0);
            dh1_rr_opt = Some(backend::axpy(&acc, &dh1_pool, 1.0));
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
        if let Some(dh1_rr) = dh1_rr_opt {
            dh1 = backend::axpy(&dh1, &dh1_rr, 1.0);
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
            if let Some(rg) = &g.rr {
                all_g.extend([
                    &rg.pool_w, &rg.enc_h, &rg.enc_r, &rg.k_norm, &rg.r_norm,
                    &rg.resp_w1, &rg.resp_w2, &rg.tok_q, &rg.dec_o, &rg.fuse_gate,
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
        println!("[block_rr_check] Finite-diff gradcheck on block_rr_route_gather & block_rr_read...");
        let mut rng = Rng::new(20269);
        let (b, m, ds) = (2usize, 7usize, 32usize);
        let (p, t) = (4usize, 26usize); // non-multiple of P=4!
        let eps = 2e-3f32;

        // 1. Gradcheck block_rr_route_gather
        let h_v = rng.normal_buf(b * m * ds, 0.5).to_vec();
        let hk_v = rng.normal_buf(b * m * ds, 0.5).to_vec();
        let rs_v = rng.normal_buf(b * m * ds, 0.5).to_vec();
        let rq_v = rng.normal_buf(b * m * ds, 0.5).to_vec();
        let dp_v = rng.normal_buf(b * m * 4 * 2 * ds, 0.4).to_vec();
        let dw_v = rng.normal_buf(b * m * 4, 0.4).to_vec();

        let (idx, w_r, _pi) = backend::block_rr_route_gather_fwd(
            &Buf::from_slice(&h_v), &Buf::from_slice(&hk_v),
            &Buf::from_slice(&rs_v), &Buf::from_slice(&rq_v), b, m, ds,
        );
        let (dh, dhk, drs, drq) = backend::block_rr_route_gather_bwd(
            &Buf::from_slice(&dp_v), &Buf::from_slice(&dw_v), &idx, &w_r,
            &Buf::from_slice(&hk_v), &Buf::from_slice(&rq_v), b, m, ds,
        );
        backend::sync();
        let (dh_h, dhk_h, drs_h, drq_h) = (dh.to_vec(), dhk.to_vec(), drs.to_vec(), drq.to_vec());

        let eval_rg = |hv: &[f32], hkv: &[f32], rsv: &[f32], rqv: &[f32]| -> f64 {
            let (_, wr, pi) = backend::block_rr_route_gather_fwd(
                &Buf::from_slice(hv), &Buf::from_slice(hkv),
                &Buf::from_slice(rsv), &Buf::from_slice(rqv), b, m, ds,
            );
            backend::sync();
            let s1: f64 = pi.to_vec().iter().zip(dp_v.iter()).map(|(&a, &g)| a as f64 * g as f64).sum();
            let s2: f64 = wr.to_vec().iter().zip(dw_v.iter()).map(|(&a, &g)| a as f64 * g as f64).sum();
            s1 + s2
        };
        let idxs = [0, 11, 35, 70, 120, b * m * ds - 17];
        for (name, base, ana, which) in [
            ("dH", &h_v, &dh_h, 0usize),
            ("dH_k", &hk_v, &dhk_h, 1),
            ("dR_src", &rs_v, &drs_h, 2),
            ("dR_q", &rq_v, &drq_h, 3),
        ] {
            let mut max_abs = 0.0f64;
            for &i in &idxs {
                let mut vp = base.clone(); vp[i] += eps;
                let mut vm = base.clone(); vm[i] -= eps;
                let (lp, lm) = match which {
                    0 => (eval_rg(&vp, &hk_v, &rs_v, &rq_v), eval_rg(&vm, &hk_v, &rs_v, &rq_v)),
                    1 => (eval_rg(&h_v, &vp, &rs_v, &rq_v), eval_rg(&h_v, &vm, &rs_v, &rq_v)),
                    2 => (eval_rg(&h_v, &hk_v, &vp, &rq_v), eval_rg(&h_v, &hk_v, &vm, &rq_v)),
                    _ => (eval_rg(&h_v, &hk_v, &rs_v, &vp), eval_rg(&h_v, &hk_v, &rs_v, &vm)),
                };
                let num = (lp - lm) / (2.0 * eps as f64);
                let e = (num - ana[i] as f64).abs();
                if e > max_abs { max_abs = e; }
            }
            println!("  route_gather {:<8}: max_abs={:.3e}", name, max_abs);
            assert!(max_abs < 5e-3, "route_gather gradcheck failed for {}: {:.3e}", name, max_abs);
        }

        // 2. Gradcheck block_rr_read
        let tq_v = rng.normal_buf(b * t * ds, 0.5).to_vec();
        let ans_v = rng.normal_buf(b * m * 4 * ds, 0.5).to_vec();
        let wr_v = w_r.to_vec();
        let do_v = rng.normal_buf(b * t * ds, 0.5).to_vec();

        let (_out0, alpha) = backend::block_rr_read_fwd(
            &Buf::from_slice(&tq_v), &Buf::from_slice(&ans_v), &Buf::from_slice(&wr_v), &idx,
            b, t, m, p, ds,
        );
        let (dtq, dans, dwr) = backend::block_rr_read_bwd(
            &Buf::from_slice(&do_v), &Buf::from_slice(&tq_v), &Buf::from_slice(&ans_v),
            &Buf::from_slice(&wr_v), &alpha, &idx, b, t, m, p, ds,
        );
        backend::sync();
        let (dtq_h, dans_h, dwr_h) = (dtq.to_vec(), dans.to_vec(), dwr.to_vec());

        let eval_rd = |tqv: &[f32], ansv: &[f32], wrv: &[f32]| -> f64 {
            let (o, _) = backend::block_rr_read_fwd(
                &Buf::from_slice(tqv), &Buf::from_slice(ansv), &Buf::from_slice(wrv), &idx,
                b, t, m, p, ds,
            );
            backend::sync();
            o.to_vec().iter().zip(do_v.iter()).map(|(&a, &g)| a as f64 * g as f64).sum()
        };
        for (name, base, ana, chk_idxs, which) in [
            ("dtq", &tq_v, &dtq_h, vec![0, 4 * ds + 5, 11 * ds + 19, b * t * ds - 7], 0usize),
            ("dans", &ans_v, &dans_h, vec![4 * ds + 3, 9 * ds + 17, 25 * ds + 11, b * m * 4 * ds - 9], 1),
            ("dw_route", &wr_v, &dwr_h, vec![4, 5, 12, 23, b * m * 4 - 2], 2),
        ] {
            let mut max_abs = 0.0f64;
            for i in chk_idxs {
                let mut vp = base.clone(); vp[i] += eps;
                let mut vm = base.clone(); vm[i] -= eps;
                let (lp, lm) = match which {
                    0 => (eval_rd(&vp, &ans_v, &wr_v), eval_rd(&vm, &ans_v, &wr_v)),
                    1 => (eval_rd(&tq_v, &vp, &wr_v), eval_rd(&tq_v, &vm, &wr_v)),
                    _ => (eval_rd(&tq_v, &ans_v, &vp), eval_rd(&tq_v, &ans_v, &vm)),
                };
                let num = (lp - lm) / (2.0 * eps as f64);
                let e = (num - ana[i] as f64).abs();
                if e > max_abs { max_abs = e; }
            }
            println!("  read         {:<8}: max_abs={:.3e}", name, max_abs);
            assert!(max_abs < 5e-3, "read gradcheck failed for {}: {:.3e}", name, max_abs);
        }

        // 3. End-to-end strict causality + long-range propagation beyond SWA(8)
        let cfg = crate::mes_paper_bench::make_cfg(256, 128, 2, 4, 64);
        let tr = BlockRRTrainer::new(cfg, 42, Some(8), &[1, 3], 8, 64);
        let seq = 48usize;
        let tok_a: Vec<usize> = (0..seq).map(|i| (i * 19 + 5) % 256).collect();
        let mut tok_b = tok_a.clone();
        let k_pos = 4usize; // inside block 0
        tok_b[k_pos] = (tok_a[k_pos] + 83) % 256;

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
        println!("  [causality SWA+BlockRR] max_pre={:.3e} post={:.4} far@+25={:.4e}", max_pre, max_post, max_far);
        assert!(max_pre == 0.0, "CAUSALITY LEAK: max_pre={}", max_pre);
        assert!(max_post > 1e-3, "Dead output");
        assert!(max_far > 1e-6, "No long-range propagation beyond SWA(8) at +25: {}", max_far);
        println!("[block_rr_check] ALL CHECKS PASSED!");
    }
}
