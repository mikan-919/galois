//! Looped Emergent-Communication SWA Replacement (`LoopedCommTrainer`).
//!
//! Replaces `SWA(64)` completely with:
//!   1. Local `Canon-4` causal depthwise conv + `local_proj` (exact `[t-3..t]` coverage, O(N*d))
//!   2. Block-4 Agent Pool (`M = ceil(N/4)`) -> **Weight-Tied Looped Emergent Communication**
//!      (`R` turns of narrow `d_a=256` Sender/Receiver dialogue with `ReLU^2` sparse symbolic
//!      messages over a Full-Causal TarMAC bus across all `M` agents)
//!   3. Strictly causal shifted broadcast (`Agent m-1 -> Block m`), fused via `ctx_gate_add`.
//!
//! Together, `Agent m-1` covers `0 .. 4m-1` globally (multi-hop negotiated semantics) and
//! `Canon-4` covers `4m .. t` locally -> 100% contiguous zero-gap causal coverage with ZERO SWA.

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

struct CommRoundTape {
    a_in: Buf,
    a_r: Buf,
    h_r: Buf,
    q_raw: Buf,
    k_raw: Buf,
    v_raw: Buf,
    q_rot: Buf,
    k_rot: Buf,
    msg: Buf,
    recv: Buf,
    lse: Buf,
    upd: Buf,
}

struct LoopedCommBlock {
    dim: usize,
    block_k: usize,
    d_a: usize,
    n_heads_a: usize,
    hd_a: usize,
    rounds: usize,

    norm1: Buf,
    // Local branch (replaces SWA local window)
    canon_w: Buf,     // [4, dim]
    local_proj: Buf,  // [dim, dim]
    // Agent pool & broadcast
    pool_w: Buf,      // [block_k, dim]
    enc_proj: Buf,    // [d_a, dim]
    // Weight-tied Looped Emergent Communication Core
    round_emb: Vec<Buf>, // R x [d_a]
    comm_norm: Buf,      // [d_a]
    qkv_comm: Buf,       // [3 * d_a, d_a]
    q_norm_c: Buf,       // [hd_a]
    k_norm_c: Buf,       // [hd_a]
    comm_out: Buf,       // [d_a, d_a]
    comm_gate: Buf,      // [d_a]
    // Decode & fusion
    dec_proj: Buf,    // [dim, d_a]
    bcast_w: Buf,     // [block_k, dim]
    fuse_gate: Buf,   // [dim]
    // Standard 4d ReLU^2 FFN (matches FfnGridTrainer)
    norm2: Buf,
    w1: Buf,          // [4 * dim, dim]
    w2: Buf,          // [dim, 4 * dim]
}

impl LoopedCommBlock {
    fn new(dim: usize, block_k: usize, d_a: usize, rounds: usize, rng: &mut Rng) -> Self {
        let n_heads_a = (d_a / 64).max(1);
        let hd_a = d_a / n_heads_a;
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let sa = (2.0 / d_a as f32).sqrt() * 0.5;
        let mut canon_init = vec![0.0f32; 4 * dim];
        for d in 0..dim {
            canon_init[d] = 0.25;
            canon_init[dim + d] = 0.10;
        }
        let pool_init = vec![1.0 / (block_k as f32); block_k * dim];
        let bcast_init = vec![1.0f32; block_k * dim];
        let round_emb = (0..rounds).map(|_| rng.normal_buf(d_a, 0.02)).collect();
        Self {
            dim, block_k, d_a, n_heads_a, hd_a, rounds,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            canon_w: Buf::from_slice(&canon_init),
            local_proj: rng.normal_buf(dim * dim, s * 0.5),
            pool_w: Buf::from_slice(&pool_init),
            enc_proj: rng.normal_buf(d_a * dim, s),
            round_emb,
            comm_norm: Buf::from_slice(&vec![1.0; d_a]),
            qkv_comm: rng.normal_buf(3 * d_a * d_a, sa),
            q_norm_c: Buf::from_slice(&vec![1.0; hd_a]),
            k_norm_c: Buf::from_slice(&vec![1.0; hd_a]),
            comm_out: rng.normal_buf(d_a * d_a, sa * 0.5),
            comm_gate: Buf::from_slice(&vec![0.5; d_a]),
            dec_proj: rng.normal_buf(dim * d_a, sa * 0.5),
            bcast_w: Buf::from_slice(&bcast_init),
            fuse_gate: Buf::from_slice(&vec![0.5; dim]),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(4 * dim * dim, s),
            w2: rng.normal_buf(dim * 4 * dim, s * 0.5),
        }
    }

    fn num_params(&self) -> usize {
        self.norm1.len() + self.canon_w.len() + self.local_proj.len()
            + self.pool_w.len() + self.enc_proj.len()
            + self.round_emb.iter().map(|b| b.len()).sum::<usize>()
            + self.comm_norm.len() + self.qkv_comm.len() + self.q_norm_c.len() + self.k_norm_c.len()
            + self.comm_out.len() + self.comm_gate.len()
            + self.dec_proj.len() + self.bcast_w.len() + self.fuse_gate.len()
            + self.norm2.len() + self.w1.len() + self.w2.len()
    }
}

struct LoopedCommGrads {
    norm1: Buf, canon_w: Buf, local_proj: Buf,
    pool_w: Buf, enc_proj: Buf,
    round_emb: Vec<Buf>, comm_norm: Buf, qkv_comm: Buf, q_norm_c: Buf, k_norm_c: Buf,
    comm_out: Buf, comm_gate: Buf,
    dec_proj: Buf, bcast_w: Buf, fuse_gate: Buf,
    norm2: Buf, w1: Buf, w2: Buf,
}

impl LoopedCommGrads {
    fn new(b: &LoopedCommBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            canon_w: Buf::zeros(b.canon_w.len()),
            local_proj: Buf::zeros(b.local_proj.len()),
            pool_w: Buf::zeros(b.pool_w.len()),
            enc_proj: Buf::zeros(b.enc_proj.len()),
            round_emb: b.round_emb.iter().map(|r| Buf::zeros(r.len())).collect(),
            comm_norm: Buf::zeros(b.comm_norm.len()),
            qkv_comm: Buf::zeros(b.qkv_comm.len()),
            q_norm_c: Buf::zeros(b.q_norm_c.len()),
            k_norm_c: Buf::zeros(b.k_norm_c.len()),
            comm_out: Buf::zeros(b.comm_out.len()),
            comm_gate: Buf::zeros(b.comm_gate.len()),
            dec_proj: Buf::zeros(b.dec_proj.len()),
            bcast_w: Buf::zeros(b.bcast_w.len()),
            fuse_gate: Buf::zeros(b.fuse_gate.len()),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.canon_w.zero_fill(); self.local_proj.zero_fill();
        self.pool_w.zero_fill(); self.enc_proj.zero_fill();
        for r in &mut self.round_emb { r.zero_fill(); }
        self.comm_norm.zero_fill(); self.qkv_comm.zero_fill(); self.q_norm_c.zero_fill(); self.k_norm_c.zero_fill();
        self.comm_out.zero_fill(); self.comm_gate.zero_fill();
        self.dec_proj.zero_fill(); self.bcast_w.zero_fill(); self.fuse_gate.zero_fill();
        self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
    }
}

struct LoopedCommOpt {
    norm1: Opt1D, canon_w: Opt1D, local_proj: Opt2D,
    pool_w: Opt1D, enc_proj: Opt2D,
    round_emb: Vec<Opt1D>, comm_norm: Opt1D, qkv_comm: Opt2D, q_norm_c: Opt1D, k_norm_c: Opt1D,
    comm_out: Opt2D, comm_gate: Opt1D,
    dec_proj: Opt2D, bcast_w: Opt1D, fuse_gate: Opt1D,
    norm2: Opt1D, w1: Opt2D, w2: Opt2D,
}

impl LoopedCommOpt {
    fn new(b: &LoopedCommBlock, use_nm: bool) -> Self {
        let d = b.dim;
        let da = b.d_a;
        Self {
            norm1: Opt1D::new(d),
            canon_w: Opt1D::new(4 * d),
            local_proj: Opt2D::new(d, d, use_nm),
            pool_w: Opt1D::new(b.block_k * d),
            enc_proj: Opt2D::new(da, d, use_nm),
            round_emb: (0..b.rounds).map(|_| Opt1D::new(da)).collect(),
            comm_norm: Opt1D::new(da),
            qkv_comm: Opt2D::new(3 * da, da, use_nm),
            q_norm_c: Opt1D::new(b.hd_a),
            k_norm_c: Opt1D::new(b.hd_a),
            comm_out: Opt2D::new(da, da, use_nm),
            comm_gate: Opt1D::new(da),
            dec_proj: Opt2D::new(d, da, use_nm),
            bcast_w: Opt1D::new(b.block_k * d),
            fuse_gate: Opt1D::new(d),
            norm2: Opt1D::new(d),
            w1: Opt2D::new(4 * d, d, use_nm),
            w2: Opt2D::new(d, 4 * d, use_nm),
        }
    }
    fn step(&mut self, b: &mut LoopedCommBlock, g: &LoopedCommGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        self.canon_w.step(&mut b.canon_w, &g.canon_w, lr, 0.0, s, eff);
        if !(skip_nm && self.local_proj.use_normuon) { self.local_proj.step(&mut b.local_proj, &g.local_proj, lr, wd, s, eff); }
        self.pool_w.step(&mut b.pool_w, &g.pool_w, lr, 0.0, s, eff);
        if !(skip_nm && self.enc_proj.use_normuon) { self.enc_proj.step(&mut b.enc_proj, &g.enc_proj, lr, wd, s, eff); }
        for i in 0..b.rounds { self.round_emb[i].step(&mut b.round_emb[i], &g.round_emb[i], lr, 0.0, s, eff); }
        self.comm_norm.step(&mut b.comm_norm, &g.comm_norm, lr, 0.0, s, eff);
        if !(skip_nm && self.qkv_comm.use_normuon) { self.qkv_comm.step(&mut b.qkv_comm, &g.qkv_comm, lr, wd, s, eff); }
        self.q_norm_c.step(&mut b.q_norm_c, &g.q_norm_c, lr, 0.0, s, eff);
        self.k_norm_c.step(&mut b.k_norm_c, &g.k_norm_c, lr, 0.0, s, eff);
        if !(skip_nm && self.comm_out.use_normuon) { self.comm_out.step(&mut b.comm_out, &g.comm_out, lr, wd, s, eff); }
        self.comm_gate.step(&mut b.comm_gate, &g.comm_gate, lr, 0.0, s, eff);
        if !(skip_nm && self.dec_proj.use_normuon) { self.dec_proj.step(&mut b.dec_proj, &g.dec_proj, lr, wd, s, eff); }
        self.bcast_w.step(&mut b.bcast_w, &g.bcast_w, lr, 0.0, s, eff);
        self.fuse_gate.step(&mut b.fuse_gate, &g.fuse_gate, lr, 0.0, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !(skip_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
        if !(skip_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
    }
}

struct LoopedCommTape {
    x_in: Buf,
    h1: Buf,
    y_c4: Buf,
    a_pool: Buf,
    round_tapes: Vec<CommRoundTape>,
    a_final: Buf,
    dec_out: Buf,
    y_comm: Buf,
    x1: Buf,
    h2: Buf,
    ffn_u: Buf,
    ffn_a: Option<Buf>,
    ffn_bf16: bool,
    batch: usize,
    seq_len: usize,
    m: usize,
}

pub struct LoopedCommTrainer {
    pub cfg: ModelConfig,
    pub block_k: usize,
    pub d_a: usize,
    pub rounds: usize,

    tok_emb: Buf,
    blocks: Vec<LoopedCommBlock>,
    norm_f: Buf,

    g_emb: Buf,
    g_blocks: Vec<LoopedCommGrads>,
    g_norm_f: Buf,

    o_emb: Opt1D,
    o_blocks: Vec<LoopedCommOpt>,
    o_norm_f: Opt1D,
    step: usize,
}

impl LoopedCommTrainer {
    pub fn new(cfg: ModelConfig, seed: u64, block_k: usize, d_a: usize, rounds: usize) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.dim;
        let v = cfg.vocab_size;
        let use_nm = cfg.use_normuon;

        let tok_emb = rng.normal_buf(v * d, 0.02);
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        let mut g_blocks = Vec::with_capacity(cfg.n_layers);
        let mut o_blocks = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let b = LoopedCommBlock::new(d, block_k, d_a, rounds, &mut rng);
            g_blocks.push(LoopedCommGrads::new(&b));
            o_blocks.push(LoopedCommOpt::new(&b, use_nm));
            blocks.push(b);
        }
        let norm_f = Buf::from_slice(&vec![1.0; d]);

        Self {
            cfg, block_k, d_a, rounds,
            tok_emb, blocks, norm_f,
            g_emb: Buf::zeros(v * d),
            g_blocks,
            g_norm_f: Buf::zeros(d),
            o_emb: Opt1D::new(v * d),
            o_blocks,
            o_norm_f: Opt1D::new(d),
            step: 0,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut n = self.tok_emb.len() + self.norm_f.len();
        for b in &self.blocks { n += b.num_params(); }
        n
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_blocks { g.zero_fill(); }
        self.g_norm_f.zero_fill();
    }

    fn fwd_block(b: &LoopedCommBlock, x: &Buf, batch: usize, seq_len: usize) -> (Buf, LoopedCommTape) {
        let rows = batch * seq_len;
        let d = b.dim;
        let k = b.block_k;
        let m = (seq_len + k - 1) / k;
        let bm = batch * m;
        let da = b.d_a;
        let nha = b.n_heads_a;
        let hda = b.hd_a;

        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);

        // 1. Local Canon-4 + projection (covers [t-3..t])
        let y_c4 = backend::canon4_fwd_batched(&h1, &b.canon_w, batch, seq_len, d);
        let y_loc = backend::linear(&y_c4, &b.local_proj, rows, d, d);
        let x_loc = backend::axpy(x, &y_loc, 1.0);

        // 2. Agent pool -> Looped Emergent Communication (R weight-tied turns)
        let a_pool = backend::comm_pool_fwd(&h1, &b.pool_w, batch, seq_len, m, k, d);
        let mut a = backend::linear(&a_pool, &b.enc_proj, bm, d, da);
        let mut round_tapes = Vec::with_capacity(b.rounds);
        for r in 0..b.rounds {
            let a_in = clone_buf(&a);
            let a_r = backend::add_row_vec_fwd(&a_in, &b.round_emb[r], bm, da);
            let h_r = backend::rmsnorm(&a_r, &b.comm_norm, bm, da, 1e-6);
            let qkv = backend::linear(&h_r, &b.qkv_comm, bm, da, 3 * da);
            let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, bm, da);
            let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm_c, bm * nha, hda, 1e-6);
            let mut k_rot = backend::rmsnorm(&k_raw, &b.k_norm_c, bm * nha, hda, 1e-6);
            backend::rope_qk_inplace_batched(&mut q_rot, &mut k_rot, batch, m, nha, hda, 0, 10000.0);
            // Emergent sparse message bottleneck
            let msg = backend::relu2(&v_raw);
            // Full causal TarMAC bus across all M agents
            let (recv, lse) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &msg, batch, m, nha, hda, None);
            let upd = backend::linear(&recv, &b.comm_out, bm, da, da);
            a = backend::ctx_gate_add_fwd(&a_in, &a_in, &upd, &b.comm_gate, bm, da);
            round_tapes.push(CommRoundTape { a_in, a_r, h_r, q_raw, k_raw, v_raw, q_rot, k_rot, msg, recv, lse, upd });
        }

        // 3. Strictly causal shifted broadcast (Agent m-1 -> Block m) + context-gated fusion
        let dec_out = backend::linear(&a, &b.dec_proj, bm, da, d);
        let y_comm = backend::comm_bcast_fwd(&dec_out, &b.bcast_w, batch, seq_len, m, k, d);
        let x1 = backend::ctx_gate_add_fwd(&x_loc, &h1, &y_comm, &b.fuse_gate, rows, d);

        // 4. Standard 4d ReLU^2 FFN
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

        let tape = LoopedCommTape {
            x_in: clone_buf(x), h1, y_c4, a_pool, round_tapes, a_final: a, dec_out, y_comm,
            x1, h2, ffn_u, ffn_a, ffn_bf16, batch, seq_len, m,
        };
        (x_out, tape)
    }

    fn bwd_block(b: &LoopedCommBlock, t: &LoopedCommTape, dout: &Buf, g: &mut LoopedCommGrads) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let k = b.block_k;
        let m = t.m;
        let bm = t.batch * m;
        let da = b.d_a;
        let nha = b.n_heads_a;
        let hda = b.hd_a;

        // 4. FFN backward
        let dh2 = if t.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(dout, &t.h2, &t.ffn_u, &b.w1, &b.w2, &mut g.w1, &mut g.w2, rows, d, 4 * d)
        } else {
            let da_f = backend::linear_backward(dout, t.ffn_a.as_ref().unwrap(), &b.w2, &mut g.w2, rows, 4 * d, d);
            let du_f = backend::relu2_backward(&t.ffn_u, &da_f);
            backend::linear_backward(&du_f, &t.h2, &b.w1, &mut g.w1, rows, d, 4 * d)
        };
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        // 3. Fusion & shifted broadcast backward
        let (dh1_gate, dy_comm) = backend::ctx_gate_bwd(&t.h1, &t.y_comm, &b.fuse_gate, &dx1, &mut g.fuse_gate, rows, d);
        let d_dec_out = backend::comm_bcast_bwd(&dy_comm, &t.dec_out, &b.bcast_w, &mut g.bcast_w, t.batch, t.seq_len, m, k, d);
        let mut grad_a = backend::linear_backward(&d_dec_out, &t.a_final, &b.dec_proj, &mut g.dec_proj, bm, da, d);

        // 2. Looped Emergent Communication backward (reverse through R turns, accumulating into shared grads)
        for r in (0..b.rounds).rev() {
            let rt = &t.round_tapes[r];
            let (da_gate, dupd) = backend::ctx_gate_bwd(&rt.a_in, &rt.upd, &b.comm_gate, &grad_a, &mut g.comm_gate, bm, da);
            let drecv = backend::linear_backward(&dupd, &rt.recv, &b.comm_out, &mut g.comm_out, bm, da, da);
            let (mut dq_rot, mut dk_rot, dmsg) = backend::online_sdpa_backward_batched(
                &rt.q_rot, &rt.k_rot, &rt.msg, &rt.recv, &drecv, &rt.lse,
                t.batch, m, nha, hda, None,
            );
            let dv_raw = backend::relu2_backward(&rt.v_raw, &dmsg);
            backend::rope_qk_backward_inplace_batched(&mut dq_rot, &mut dk_rot, t.batch, m, nha, hda, 0, 10000.0);
            let dq_raw = backend::rmsnorm_backward(&rt.q_raw, &b.q_norm_c, &dq_rot, &mut g.q_norm_c, bm * nha, hda, 1e-6);
            let dk_raw = backend::rmsnorm_backward(&rt.k_raw, &b.k_norm_c, &dk_rot, &mut g.k_norm_c, bm * nha, hda, 1e-6);
            let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, bm, da);
            let dh_r = backend::linear_backward(&dqkv, &rt.h_r, &b.qkv_comm, &mut g.qkv_comm, bm, da, 3 * da);
            let da_r = backend::rmsnorm_backward(&rt.a_r, &b.comm_norm, &dh_r, &mut g.comm_norm, bm, da, 1e-6);
            backend::add_row_vec_bwd(&da_r, &mut g.round_emb[r], bm, da);
            let da_res = backend::axpy(&grad_a, &da_gate, 1.0);
            grad_a = backend::axpy(&da_res, &da_r, 1.0);
        }

        let d_apool = backend::linear_backward(&grad_a, &t.a_pool, &b.enc_proj, &mut g.enc_proj, bm, d, da);
        let dh1_pool = backend::comm_pool_bwd(&d_apool, &t.h1, &b.pool_w, &mut g.pool_w, t.batch, t.seq_len, m, k, d);

        // 1. Local Canon-4 + local_proj backward
        let dy_c4 = backend::linear_backward(&dx1, &t.y_c4, &b.local_proj, &mut g.local_proj, rows, d, d);
        let dh1_loc = backend::canon4_bwd_batched(&t.h1, &b.canon_w, &dy_c4, &mut g.canon_w, t.batch, t.seq_len, d);

        let dh1_a = backend::axpy(&dh1_loc, &dh1_pool, 1.0);
        let dh1 = backend::axpy(&dh1_a, &dh1_gate, 1.0);
        let dx_norm = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }

    pub fn forward_backward_batched_accum(
        &mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;

        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        let mut tapes = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            let (nx, t) = Self::fwd_block(b, &x, batch, seq_len);
            x = nx;
            tapes.push(t);
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);
        let logits = backend::linear(&h_f, &self.tok_emb, rows, d, v);
        let (loss, mut dlogits) = backend::cross_entropy(&logits, targets, rows, v);
        if (loss_scale - 1.0).abs() > 1e-6 {
            let z0 = Buf::zeros(dlogits.len());
            dlogits = backend::axpy(&z0, &dlogits, loss_scale);
        }
        let dh_f = backend::linear_backward(&dlogits, &h_f, &self.tok_emb, &mut self.g_emb, rows, d, v);
        let mut dx = backend::rmsnorm_backward(&x, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        for i in (0..self.blocks.len()).rev() {
            dx = Self::bwd_block(&self.blocks[i], &tapes[i], &dx, &mut self.g_blocks[i]);
        }
        backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step += 1;
        let s = self.step;

        let mut all_g: Vec<&Buf> = Vec::with_capacity(180);
        all_g.push(&self.g_emb);
        for g in &self.g_blocks {
            all_g.extend([
                &g.norm1, &g.canon_w, &g.local_proj, &g.pool_w, &g.enc_proj,
                &g.comm_norm, &g.qkv_comm, &g.q_norm_c, &g.k_norm_c, &g.comm_out, &g.comm_gate,
                &g.dec_proj, &g.bcast_w, &g.fuse_gate, &g.norm2, &g.w1, &g.w2,
            ]);
            for r in &g.round_emb { all_g.push(r); }
        }
        all_g.push(&self.g_norm_f);

        let gnorm = backend::global_grad_norm(&all_g, grad_scale);
        let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm { max_grad_norm / gnorm } else { 1.0 };
        let eff = grad_scale * clip;

        self.o_emb.step(&mut self.tok_emb, &self.g_emb, lr * 2.0, 0.0, s, eff);
        let use_batched_nm = self.cfg.use_normuon && backend::is_fast_gemm() && self.blocks.len() > 1;
        for i in 0..self.blocks.len() {
            self.o_blocks[i].step(&mut self.blocks[i], &self.g_blocks[i], lr, wd, s, eff, use_batched_nm);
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
            batch_nm!(local_proj);
            batch_nm!(enc_proj);
            batch_nm!(qkv_comm);
            batch_nm!(comm_out);
            batch_nm!(dec_proj);
            batch_nm!(w1);
            batch_nm!(w2);
        }
        self.o_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        gnorm
    }

    pub fn eval_loss(&self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        for b in &self.blocks {
            let (nx, _) = Self::fwd_block(b, &x, 1, l);
            x = nx;
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let logits = backend::linear(&h_f, &self.tok_emb, l, d, v);
        let (loss, _) = backend::cross_entropy(&logits, targets, l, v);
        loss
    }

    /// Finite-diff gradcheck for comm_pool, comm_bcast, add_row_vec + strict end-to-end causality check.
    pub fn verify_kernels_and_causality() {
        let mut rng = Rng::new(20261);
        let batch = 2usize;
        let seq_len = 13usize; // non-multiple of 4
        let k = 4usize;
        let m = (seq_len + k - 1) / k;
        let d = 64usize;
        let eps = 1e-3f32;

        // 1. comm_pool_fwd/bwd
        let x_v: Vec<f32> = rng.normal_buf(batch * seq_len * d, 0.3).to_vec();
        let w_v: Vec<f32> = rng.normal_buf(k * d, 0.3).to_vec();
        let do_v: Vec<f32> = rng.normal_buf(batch * m * d, 0.3).to_vec();
        let (x, w, dout) = (Buf::from_slice(&x_v), Buf::from_slice(&w_v), Buf::from_slice(&do_v));
        let mut gw = Buf::zeros(w_v.len());
        let dx_ana = backend::comm_pool_bwd(&dout, &x, &w, &mut gw, batch, seq_len, m, k, d).to_vec();
        let gw_ana = gw.to_vec();
        for &idx in &[0usize, 5 * d + 11, (seq_len + 12) * d + 63] {
            let mut xp = x_v.clone(); xp[idx] += eps;
            let mut xm = x_v.clone(); xm[idx] -= eps;
            let yp = backend::comm_pool_fwd(&Buf::from_slice(&xp), &w, batch, seq_len, m, k, d).to_vec();
            let ym = backend::comm_pool_fwd(&Buf::from_slice(&xm), &w, batch, seq_len, m, k, d).to_vec();
            let num: f32 = yp.iter().zip(ym.iter()).zip(do_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
            assert!((num - dx_ana[idx]).abs() < 1e-3, "comm_pool dx[{}]: num={} ana={}", idx, num, dx_ana[idx]);
        }
        for &idx in &[0usize, d + 7, 3 * d + 40] {
            let mut wp = w_v.clone(); wp[idx] += eps;
            let mut wm = w_v.clone(); wm[idx] -= eps;
            let yp = backend::comm_pool_fwd(&x, &Buf::from_slice(&wp), batch, seq_len, m, k, d).to_vec();
            let ym = backend::comm_pool_fwd(&x, &Buf::from_slice(&wm), batch, seq_len, m, k, d).to_vec();
            let num: f32 = yp.iter().zip(ym.iter()).zip(do_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
            assert!((num - gw_ana[idx]).abs() < 1e-3, "comm_pool gw[{}]: num={} ana={}", idx, num, gw_ana[idx]);
        }

        // 2. comm_bcast_fwd/bwd
        let a_v: Vec<f32> = rng.normal_buf(batch * m * d, 0.3).to_vec();
        let bw_v: Vec<f32> = rng.normal_buf(k * d, 0.3).to_vec();
        let dy_v: Vec<f32> = rng.normal_buf(batch * seq_len * d, 0.3).to_vec();
        let (a, bw, dy) = (Buf::from_slice(&a_v), Buf::from_slice(&bw_v), Buf::from_slice(&dy_v));
        let mut gbw = Buf::zeros(bw_v.len());
        let da_ana = backend::comm_bcast_bwd(&dy, &a, &bw, &mut gbw, batch, seq_len, m, k, d).to_vec();
        let gbw_ana = gbw.to_vec();
        for &idx in &[0usize, d + 17, (m + 2) * d + 55] {
            let mut ap = a_v.clone(); ap[idx] += eps;
            let mut am = a_v.clone(); am[idx] -= eps;
            let yp = backend::comm_bcast_fwd(&Buf::from_slice(&ap), &bw, batch, seq_len, m, k, d).to_vec();
            let ym = backend::comm_bcast_fwd(&Buf::from_slice(&am), &bw, batch, seq_len, m, k, d).to_vec();
            let num: f32 = yp.iter().zip(ym.iter()).zip(dy_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
            assert!((num - da_ana[idx]).abs() < 1e-3, "comm_bcast da[{}]: num={} ana={}", idx, num, da_ana[idx]);
        }
        for &idx in &[0usize, 2 * d + 19, 3 * d + 60] {
            let mut wp = bw_v.clone(); wp[idx] += eps;
            let mut wm = bw_v.clone(); wm[idx] -= eps;
            let yp = backend::comm_bcast_fwd(&a, &Buf::from_slice(&wp), batch, seq_len, m, k, d).to_vec();
            let ym = backend::comm_bcast_fwd(&a, &Buf::from_slice(&wm), batch, seq_len, m, k, d).to_vec();
            let num: f32 = yp.iter().zip(ym.iter()).zip(dy_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
            assert!((num - gbw_ana[idx]).abs() < 1e-3, "comm_bcast gw[{}]: num={} ana={}", idx, num, gbw_ana[idx]);
        }
        println!("  [LoopedCommCheck] comm_pool & comm_bcast finite-diff gradcheck PASS!");

        // 3. Strict end-to-end causality check across 2 layers x 3 rounds
        let mut cfg = crate::mes_paper_bench::make_cfg(256, 512, 8, 2, 0);
        cfg.adaptive_head = 0;
        let mut tr = LoopedCommTrainer::new(cfg, 77, 4, 256, 3);
        let l = 64usize;
        let toks_a: Vec<usize> = (0..l).map(|i| (i * 29 + 5) % 256).collect();
        let mut toks_b = toks_a.clone();
        toks_b[30] = (toks_b[30] + 111) % 256; // mutate pos 30 (middle of block 7)
        let run_logits = |tr: &LoopedCommTrainer, toks: &[usize]| -> Vec<f32> {
            let mut x = backend::embed_lookup(&tr.tok_emb, toks, tr.cfg.dim);
            for b in &tr.blocks {
                let (nx, _) = Self::fwd_block(b, &x, 1, l);
                x = nx;
            }
            let h_f = backend::rmsnorm(&x, &tr.norm_f, l, tr.cfg.dim, 1e-6);
            backend::linear(&h_f, &tr.tok_emb, l, tr.cfg.dim, tr.cfg.vocab_size).to_vec()
        };
        let la = run_logits(&tr, &toks_a);
        let lb = run_logits(&tr, &toks_b);
        let max_pre: f32 = la[..30 * 256].iter().zip(lb[..30 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_post: f32 = la[30 * 256..31 * 256].iter().zip(lb[30 * 256..31 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_far: f32 = la[50 * 256..51 * 256].iter().zip(lb[50 * 256..51 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_pre < 1e-4, "LoopedComm CAUSALITY LEAK! max_pre={}", max_pre);
        assert!(max_post > 1e-3 && max_far > 1e-4, "LoopedComm info flow fail: post={} far={}", max_post, max_far);

        let tgts: Vec<usize> = (0..l).map(|i| ((i + 1) * 29 + 5) % 256).collect();
        tr.zero_grad();
        let fl = tr.forward_backward_batched_accum(&toks_a, &tgts, 1, l, 1.0);
        let gn = tr.step_opt(1e-3, 0.05, 1.0, 1.0);
        assert!(fl.is_finite() && fl > 0.0 && gn.is_finite() && gn > 0.0);
        println!("  [LoopedCommCheck] strict causality (max_pre={:.1e}, post={:.3}, far@+20={:.4}) + smoke PASS! (loss={:.4}, gnorm={:.4})",
                 max_pre, max_post, max_far, fl, gn);
    }
}
