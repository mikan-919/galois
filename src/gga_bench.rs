//! Galois-Gauge Attention (GGA) Synthetic Benchmark & Microbenchmark Suite.
//!
//! Benchmarks:
//!   1. S_5 Group Word Problem + Zero-Shot Length Extrapolation (TC^0 vs NC^1 separation)
//!   2. Permutation-Tracked MQAR (State-Transition Associative Recall)
//!   3. RTX 5060 Ti Throughput Microbenchmark: GGA + FA2 vs bare FA2

use std::time::Instant;

use crate::backend::{self, Buf};
use crate::data::TokenShard;
use crate::model::Rng;

// =============================================================================
// S_5 Group Utilities (120 permutations of {0,1,2,3,4})
// =============================================================================

struct S5Group {
    perms: Vec<[u8; 5]>,
    mul: Vec<u8>,       // [120 * 120] -> (a * b)[i] = a[b[i]]
    gens: Vec<usize>,   // 11 generators: id + 10 transpositions
}

impl S5Group {
    fn new() -> Self {
        let mut perms = Vec::with_capacity(120);
        let mut cur = [0u8, 1, 2, 3, 4];
        loop {
            perms.push(cur);
            if !next_perm(&mut cur) {
                break;
            }
        }
        assert_eq!(perms.len(), 120);
        let mut mul = vec![0u8; 120 * 120];
        for a in 0..120 {
            for b in 0..120 {
                let mut c = [0u8; 5];
                for i in 0..5 {
                    c[i] = perms[a][perms[b][i] as usize];
                }
                let idx = perms.iter().position(|p| *p == c).unwrap();
                mul[a * 120 + b] = idx as u8;
            }
        }
        let mut gens = vec![0usize]; // identity
        for i in 0..5 {
            for j in (i + 1)..5 {
                let mut p = [0u8, 1, 2, 3, 4];
                p.swap(i, j);
                let idx = perms.iter().position(|q| *q == p).unwrap();
                gens.push(idx);
            }
        }
        assert_eq!(gens.len(), 11);
        Self { perms, mul, gens }
    }

    #[inline]
    fn compose(&self, a: usize, b: usize) -> usize {
        self.mul[a * 120 + b] as usize
    }
}

fn next_perm(a: &mut [u8; 5]) -> bool {
    let mut i = 4;
    while i > 0 && a[i - 1] >= a[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = 4;
    while a[j] <= a[i - 1] {
        j -= 1;
    }
    a.swap(i - 1, j);
    a[i..].reverse();
    true
}

// =============================================================================
// Minimal Apples-to-Apples Transformer (Baseline RoPE+FA2 vs GGA+FA2)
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
        backend::adamw_step(&mut self.w, &self.g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, step, gscale);
    }
}

struct Block {
    use_rope: bool,
    ffn_d: usize,
    mes_chunk: usize,
    mes_cap: usize,
    mes_tau: f32,
    norm1: Param,
    qkv_w: Param,
    q_norm: Param,
    k_norm: Param,
    u_w: Option<Param>,    // [dim, 2 * dim] for GGA
    beta_w: Option<Param>, // [dim, n_heads] for MES-KV
    gloc_w: Option<Param>, // [dim, n_heads] for SWA+MES LSE merge
    gglb_w: Option<Param>, // [dim, n_heads] for SWA+MES LSE merge
    o_w: Param,
    norm2: Param,
    ffn_w1: Param,
    ffn_w2: Param,
}

struct BlockTape {
    x_in: Buf,
    h1: Buf,
    q_pre: Buf,
    k_pre: Buf,
    v_pre: Buf,
    q_normed: Buf,
    k_normed: Buf,
    u_raw: Option<Buf>,
    u_all: Option<Buf>,
    beta_logit: Option<Buf>,
    gloc: Option<Buf>,
    gglb: Option<Buf>,
    o_swa: Option<Buf>,
    lse_swa: Option<Buf>,
    o_lm: Option<Buf>,
    lse_lm: Option<Buf>,
    mes_tape: Option<backend::MesKvTape>,
    q_attn: Buf,
    k_attn: Buf,
    v_attn: Buf,
    o_attn: Buf,
    lse: Buf,
    o_post: Buf,
    x_mid: Buf,
    h2: Buf,
    f1: Buf,
    f_act: Buf,
}

struct MiniLM {
    out_vocab: usize,
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    emb: Param,
    blocks: Vec<Block>,
    norm_f: Param,
    head_w: Param,
}

impl MiniLM {
    fn new(in_vocab: usize, out_vocab: usize, dim: usize, ffn_d: usize, n_heads: usize, n_layers: usize, use_gga: bool, use_rope: bool, seed: u64) -> Self {
        let layer_cfg: Vec<(bool, bool, usize)> = (0..n_layers).map(|_| (use_gga, use_rope, ffn_d)).collect();
        Self::new_custom(in_vocab, out_vocab, dim, n_heads, &layer_cfg, seed)
    }

    fn new_custom(in_vocab: usize, out_vocab: usize, dim: usize, n_heads: usize, layer_cfg: &[(bool, bool, usize)], seed: u64) -> Self {
        Self::new_custom_mes(in_vocab, out_vocab, dim, n_heads, layer_cfg, false, 64, 64, 0.85, seed)
    }

    fn new_custom_mes(
        in_vocab: usize, out_vocab: usize, dim: usize, n_heads: usize,
        layer_cfg: &[(bool, bool, usize)],
        use_mes: bool, mes_chunk: usize, mes_cap: usize, mes_tau: f32, seed: u64,
    ) -> Self {
        let n_layers = layer_cfg.len();
        assert_eq!(dim % n_heads, 0);
        let head_dim = dim / n_heads;
        assert_eq!(dim % 8, 0);
        let mut rng = Rng::new(seed);
        let std_d = 1.0 / (dim as f32).sqrt();

        let emb = Param::new(rng.normal_buf(in_vocab * dim, 0.05));
        let mut blocks = Vec::with_capacity(n_layers);
        for &(use_gga, use_rope, ffn_d) in layer_cfg {
            let norm1 = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
            let qkv_w = Param::new(rng.normal_buf(dim * 3 * dim, std_d));
            let q_norm = Param::new(Buf::from_slice(&vec![1.0f32; head_dim]));
            let k_norm = Param::new(Buf::from_slice(&vec![1.0f32; head_dim]));
            let u_w = if use_gga {
                // Near-identity initialization: small u_raw => G_t ≈ I_8 at step 0
                Some(Param::new(rng.normal_buf(dim * 2 * dim, 0.05 * std_d)))
            } else {
                None
            };
            let beta_w = if use_mes { Some(Param::new(rng.normal_buf(dim * n_heads, 0.05 * std_d))) } else { None };
            let gloc_w = if use_mes { Some(Param::new(rng.normal_buf(dim * n_heads, 0.05 * std_d))) } else { None };
            let gglb_w = if use_mes { Some(Param::new(rng.normal_buf(dim * n_heads, 0.05 * std_d))) } else { None };
            let o_w = Param::new(rng.normal_buf(dim * dim, std_d / (2.0 * n_layers as f32).sqrt()));
            let norm2 = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
            let ffn_w1 = Param::new(rng.normal_buf(dim * ffn_d, std_d));
            let ffn_w2 = Param::new(rng.normal_buf(ffn_d * dim, 1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt()));
            blocks.push(Block { use_rope, ffn_d, mes_chunk, mes_cap, mes_tau, norm1, qkv_w, q_norm, k_norm, u_w, beta_w, gloc_w, gglb_w, o_w, norm2, ffn_w1, ffn_w2 });
        }
        let norm_f = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
        let head_w = Param::new(rng.normal_buf(dim * out_vocab, std_d));

        Self { out_vocab, dim, n_heads, head_dim, emb, blocks, norm_f, head_w }
    }

    fn param_count(&self) -> usize {
        let mut n = self.emb.w.len() + self.norm_f.w.len() + self.head_w.w.len();
        for b in &self.blocks {
            n += b.norm1.w.len() + b.qkv_w.w.len() + b.q_norm.w.len() + b.k_norm.w.len()
                + b.o_w.w.len() + b.norm2.w.len() + b.ffn_w1.w.len() + b.ffn_w2.w.len();
            if let Some(ref u) = b.u_w { n += u.w.len(); }
            if let Some(ref bw) = b.beta_w { n += bw.w.len(); }
            if let Some(ref gw) = b.gloc_w { n += gw.w.len(); }
            if let Some(ref gw) = b.gglb_w { n += gw.w.len(); }
        }
        n
    }

    fn zero_grad(&mut self) {
        self.emb.zero_grad();
        for b in &mut self.blocks {
            b.norm1.zero_grad();
            b.qkv_w.zero_grad();
            b.q_norm.zero_grad();
            b.k_norm.zero_grad();
            if let Some(ref mut u) = b.u_w { u.zero_grad(); }
            if let Some(ref mut bw) = b.beta_w { bw.zero_grad(); }
            if let Some(ref mut gw) = b.gloc_w { gw.zero_grad(); }
            if let Some(ref mut gw) = b.gglb_w { gw.zero_grad(); }
            b.o_w.zero_grad();
            b.norm2.zero_grad();
            b.ffn_w1.zero_grad();
            b.ffn_w2.zero_grad();
        }
        self.norm_f.zero_grad();
        self.head_w.zero_grad();
    }

    fn forward_logits(&self, tokens: &[usize], batch: usize, seq_len: usize) -> (Buf, Buf, Buf, Vec<BlockTape>) {
        let rows = batch * seq_len;
        let d = self.dim;
        let mut x = backend::embed_lookup(&self.emb.w, tokens, d);
        let mut tapes = Vec::with_capacity(self.blocks.len());

        for blk in &self.blocks {
            let ffn_d = blk.ffn_d;
            let mut x_in = Buf::uninit(x.len());
            x_in.copy_range_from(0, &x, 0, x.len());

            let h1 = backend::rmsnorm(&x, &blk.norm1.w, rows, d, 1e-6);
            let qkv = backend::linear(&h1, &blk.qkv_w.w, rows, d, 3 * d);
            let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);

            let q_normed = backend::rmsnorm(&q_pre, &blk.q_norm.w, rows * self.n_heads, self.head_dim, 1e-6);
            let k_normed = backend::rmsnorm(&k_pre, &blk.k_norm.w, rows * self.n_heads, self.head_dim, 1e-6);

            let (u_raw, u_all, mut q_attn, mut k_attn, v_attn) = if let Some(ref uw) = blk.u_w {
                let ur = backend::linear(&h1, &uw.w, rows, d, 2 * d);
                let (qt, kt, vt, ua) = backend::gga_fwd(&q_normed, &k_normed, &v_pre, &ur, batch, seq_len, d);
                (Some(ur), Some(ua), qt, kt, vt)
            } else {
                let mut qr = Buf::uninit(q_normed.len());
                qr.copy_range_from(0, &q_normed, 0, q_normed.len());
                let mut kr = Buf::uninit(k_normed.len());
                kr.copy_range_from(0, &k_normed, 0, k_normed.len());
                let mut vr = Buf::uninit(v_pre.len());
                vr.copy_range_from(0, &v_pre, 0, v_pre.len());
                (None, None, qr, kr, vr)
            };
            if blk.use_rope {
                backend::rope_qk_inplace_batched(&mut q_attn, &mut k_attn, batch, seq_len, self.n_heads, self.head_dim, 0, 10000.0);
            }

            let (beta_logit, gloc, gglb, o_swa, lse_swa, o_lm, lse_lm, mes_tape, o_attn, lse) = if let (Some(ref bw), Some(ref glw), Some(ref ggw)) = (&blk.beta_w, &blk.gloc_w, &blk.gglb_w) {
                let bl = backend::linear(&h1, &bw.w, rows, d, self.n_heads);
                let gl = backend::linear(&h1, &glw.w, rows, d, self.n_heads);
                let gg = backend::linear(&h1, &ggw.w, rows, d, self.n_heads);
                let (os, ls) = backend::online_sdpa_fwd_lse_batched(
                    &q_attn, &k_attn, &v_attn, batch, seq_len, self.n_heads, self.head_dim, Some(blk.mes_chunk),
                );
                let (mt, om, lm) = backend::mes_kv_fwd(
                    &q_attn, &k_attn, &v_attn, &bl,
                    batch, seq_len, self.n_heads, self.head_dim,
                    blk.mes_chunk, blk.mes_cap, blk.mes_tau,
                );
                let merged = backend::mes_lse_merge_fwd(
                    &os, &ls, &om, &lm, &gl, &gg,
                    batch, seq_len, self.n_heads, self.head_dim,
                );
                (Some(bl), Some(gl), Some(gg), Some(os), Some(ls), Some(om), Some(lm), Some(mt), merged, Buf::zeros(1))
            } else {
                let (o_a, lse_a) = backend::online_sdpa_fwd_lse_batched(
                    &q_attn, &k_attn, &v_attn, batch, seq_len, self.n_heads, self.head_dim, None,
                );
                (None, None, None, None, None, None, None, None, o_a, lse_a)
            };

            let o_post = if let (Some(ref ur), Some(ref ua)) = (&u_raw, &u_all) {
                backend::gga_push_fwd(ur, ua, &o_attn, batch, seq_len, d)
            } else {
                let mut op = Buf::uninit(o_attn.len());
                op.copy_range_from(0, &o_attn, 0, o_attn.len());
                op
            };

            let proj = backend::linear(&o_post, &blk.o_w.w, rows, d, d);
            let x_mid = backend::axpy(&x, &proj, 1.0);

            let h2 = backend::rmsnorm(&x_mid, &blk.norm2.w, rows, d, 1e-6);
            let f1 = backend::linear(&h2, &blk.ffn_w1.w, rows, d, ffn_d);
            let f_act = backend::relu2(&f1);
            let f2 = backend::linear(&f_act, &blk.ffn_w2.w, rows, ffn_d, d);
            x = backend::axpy(&x_mid, &f2, 1.0);

            tapes.push(BlockTape {
                x_in, h1, q_pre, k_pre, v_pre, q_normed, k_normed,
                u_raw, u_all, beta_logit, gloc, gglb, o_swa, lse_swa, o_lm, lse_lm, mes_tape,
                q_attn, k_attn, v_attn, o_attn, lse, o_post,
                x_mid, h2, f1, f_act,
            });
        }

        let h_f = backend::rmsnorm(&x, &self.norm_f.w, rows, d, 1e-6);
        let logits = backend::linear(&h_f, &self.head_w.w, rows, d, self.out_vocab);
        (logits, x, h_f, tapes)
    }

    fn train_step(
        &mut self, tokens: &[usize], targets: &[usize], mask: Option<&[f32]>,
        batch: usize, seq_len: usize, lr: f32, wd: f32, step: usize,
    ) -> f32 {
        let rows = batch * seq_len;
        let d = self.dim;

        self.zero_grad();
        let (logits, x_last, h_f, tapes) = self.forward_logits(tokens, batch, seq_len);

        // Compute cross-entropy loss & dlogits (optionally masked to specific positions)
        let (loss, dlogits) = if let Some(m) = mask {
            let l_host = logits.to_vec();
            let mut dl = vec![0.0f32; rows * self.out_vocab];
            let mut loss_sum = 0.0f64;
            let mut w_sum = 0.0f64;
            for r in 0..rows {
                let w = m[r];
                if w <= 0.0 { continue; }
                w_sum += w as f64;
                let row = &l_host[r * self.out_vocab..(r + 1) * self.out_vocab];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut exps = vec![0.0f32; self.out_vocab];
                let mut s = 0.0f32;
                for c in 0..self.out_vocab {
                    let e = (row[c] - mx).exp();
                    exps[c] = e;
                    s += e;
                }
                let tgt = targets[r];
                loss_sum += -(exps[tgt] / s).max(1e-12).ln() as f64 * (w as f64);
                for c in 0..self.out_vocab {
                    let mut p = exps[c] / s;
                    if c == tgt { p -= 1.0; }
                    dl[r * self.out_vocab + c] = p * w;
                }
            }
            let inv_w = if w_sum > 0.0 { (1.0 / w_sum) as f32 } else { 0.0 };
            for v in &mut dl { *v *= inv_w; }
            ((loss_sum / w_sum.max(1.0)) as f32, Buf::from_slice(&dl))
        } else {
            backend::cross_entropy(&logits, targets, rows, self.out_vocab)
        };

        let dh_f = backend::linear_backward(&dlogits, &h_f, &self.head_w.w, &mut self.head_w.g, rows, d, self.out_vocab);
        let mut dx = backend::rmsnorm_backward(&x_last, &self.norm_f.w, &dh_f, &mut self.norm_f.g, rows, d, 1e-6);

        for (blk, tape) in self.blocks.iter_mut().zip(tapes.iter()).rev() {
            let ffn_d = blk.ffn_d;
            let df_act = backend::linear_backward(&dx, &tape.f_act, &blk.ffn_w2.w, &mut blk.ffn_w2.g, rows, ffn_d, d);
            let df1 = backend::relu2_backward(&tape.f1, &df_act);
            let dh2 = backend::linear_backward(&df1, &tape.h2, &blk.ffn_w1.w, &mut blk.ffn_w1.g, rows, d, ffn_d);
            let dx_ffn = backend::rmsnorm_backward(&tape.x_mid, &blk.norm2.w, &dh2, &mut blk.norm2.g, rows, d, 1e-6);
            let dx_mid = backend::axpy(&dx, &dx_ffn, 1.0);

            let do_post = backend::linear_backward(&dx_mid, &tape.o_post, &blk.o_w.w, &mut blk.o_w.g, rows, d, d);

            let do_attn = if let (Some(ref ur), Some(ref ua)) = (&tape.u_raw, &tape.u_all) {
                backend::gga_push_bwd(ur, ua, &do_post, batch, seq_len, d)
            } else {
                let mut d_a = Buf::uninit(do_post.len());
                d_a.copy_range_from(0, &do_post, 0, do_post.len());
                d_a
            };

            let (mut dq_attn, mut dk_attn, dv_attn, dh1_beta) = if let (Some(ref mut bw), Some(ref mut glw), Some(ref mut ggw), Some(ref bl), Some(ref gl), Some(ref gg), Some(ref os), Some(ref ls), Some(ref om), Some(ref lm), Some(ref mt)) = (
                &mut blk.beta_w, &mut blk.gloc_w, &mut blk.gglb_w,
                &tape.beta_logit, &tape.gloc, &tape.gglb,
                &tape.o_swa, &tape.lse_swa, &tape.o_lm, &tape.lse_lm, &tape.mes_tape,
            ) {
                let (o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                    os, ls, om, lm, gl, gg, &do_attn,
                    batch, seq_len, self.n_heads, self.head_dim,
                );
                let (dq_swa, mut dka, mut dva) = backend::online_sdpa_backward_batched(
                    &tape.q_attn, &tape.k_attn, &tape.v_attn, &o_union, &do_swa, ls,
                    batch, seq_len, self.n_heads, self.head_dim, Some(blk.mes_chunk),
                );
                let (dq_mes, dbl) = backend::mes_kv_bwd(
                    &tape.q_attn, &tape.k_attn, &tape.v_attn, bl, mt,
                    &o_union, &do_lm, lm, &mut dka, &mut dva,
                    batch, seq_len, self.n_heads, self.head_dim,
                );
                let dqa = backend::axpy(&dq_swa, &dq_mes, 1.0);
                let mut dh1_m = backend::linear_backward(&dbl, &tape.h1, &bw.w, &mut bw.g, rows, d, self.n_heads);
                let dh1_gl = backend::linear_backward(&dgloc, &tape.h1, &glw.w, &mut glw.g, rows, d, self.n_heads);
                let dh1_gg = backend::linear_backward(&dgglb, &tape.h1, &ggw.w, &mut ggw.g, rows, d, self.n_heads);
                dh1_m = backend::axpy(&dh1_m, &dh1_gl, 1.0);
                dh1_m = backend::axpy(&dh1_m, &dh1_gg, 1.0);
                (dqa, dka, dva, Some(dh1_m))
            } else {
                let (dqa, dka, dva) = backend::online_sdpa_backward_batched(
                    &tape.q_attn, &tape.k_attn, &tape.v_attn, &tape.o_attn, &do_attn, &tape.lse,
                    batch, seq_len, self.n_heads, self.head_dim, None,
                );
                (dqa, dka, dva, None)
            };
            if blk.use_rope {
                backend::rope_qk_backward_inplace_batched(&mut dq_attn, &mut dk_attn, batch, seq_len, self.n_heads, self.head_dim, 0, 10000.0);
            }

            let (dq_normed, dk_normed, dv_pre, dh1_u) = if let (Some(ref ur), Some(ref ua), Some(ref mut uw)) = (&tape.u_raw, &tape.u_all, &mut blk.u_w) {
                let (dqn, dkn, dvp, dur) = backend::gga_bwd(
                    &tape.q_normed, &tape.k_normed, &tape.v_pre, &tape.o_attn, ur, ua,
                    &do_post, &dq_attn, &dk_attn, &dv_attn, batch, seq_len, d,
                );
                let dh1_from_u = backend::linear_backward(&dur, &tape.h1, &uw.w, &mut uw.g, rows, d, 2 * d);
                (dqn, dkn, dvp, Some(dh1_from_u))
            } else {
                (dq_attn, dk_attn, dv_attn, None)
            };

            let dq_pre = backend::rmsnorm_backward(&tape.q_pre, &blk.q_norm.w, &dq_normed, &mut blk.q_norm.g, rows * self.n_heads, self.head_dim, 1e-6);
            let dk_pre = backend::rmsnorm_backward(&tape.k_pre, &blk.k_norm.w, &dk_normed, &mut blk.k_norm.g, rows * self.n_heads, self.head_dim, 1e-6);
            let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv_pre, rows, d);
            let mut dh1 = backend::linear_backward(&dqkv, &tape.h1, &blk.qkv_w.w, &mut blk.qkv_w.g, rows, d, 3 * d);
            if let Some(dhu) = dh1_u {
                dh1 = backend::axpy(&dh1, &dhu, 1.0);
            }
            if let Some(dhb) = dh1_beta {
                dh1 = backend::axpy(&dh1, &dhb, 1.0);
            }
            let dx_attn = backend::rmsnorm_backward(&tape.x_in, &blk.norm1.w, &dh1, &mut blk.norm1.g, rows, d, 1e-6);
            dx = backend::axpy(&dx_mid, &dx_attn, 1.0);
        }

        backend::embed_backward(&dx, tokens, &mut self.emb.g, d);

        // Global grad norm clip at 1.0
        let mut grad_refs: Vec<&Buf> = Vec::new();
        grad_refs.push(&self.emb.g);
        for b in &self.blocks {
            grad_refs.push(&b.norm1.g);
            grad_refs.push(&b.qkv_w.g);
            grad_refs.push(&b.q_norm.g);
            grad_refs.push(&b.k_norm.g);
            if let Some(ref u) = b.u_w { grad_refs.push(&u.g); }
            if let Some(ref bw) = b.beta_w { grad_refs.push(&bw.g); }
            if let Some(ref gw) = b.gloc_w { grad_refs.push(&gw.g); }
            if let Some(ref gw) = b.gglb_w { grad_refs.push(&gw.g); }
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
            b.qkv_w.step(lr, wd, step, gscale);
            b.q_norm.step(lr, 0.0, step, gscale);
            b.k_norm.step(lr, 0.0, step, gscale);
            if let Some(ref mut u) = b.u_w { u.step(lr, wd, step, gscale); }
            if let Some(ref mut bw) = b.beta_w { bw.step(lr, wd, step, gscale); }
            if let Some(ref mut gw) = b.gloc_w { gw.step(lr, wd, step, gscale); }
            if let Some(ref mut gw) = b.gglb_w { gw.step(lr, wd, step, gscale); }
            b.o_w.step(lr, wd, step, gscale);
            b.norm2.step(lr, 0.0, step, gscale);
            b.ffn_w1.step(lr, wd, step, gscale);
            b.ffn_w2.step(lr, wd, step, gscale);
        }
        self.norm_f.step(lr, 0.0, step, gscale);
        self.head_w.step(lr, wd, step, gscale);
        loss
    }
}

// =============================================================================
// Benchmark 1: S_5 Group Word Problem + Zero-Shot Length Extrapolation
// =============================================================================

fn gen_s5_batch(grp: &S5Group, rng: &mut Rng, batch: usize, seq_len: usize) -> (Vec<usize>, Vec<usize>) {
    let mut toks = vec![0usize; batch * seq_len];
    let mut tgts = vec![0usize; batch * seq_len];
    for b in 0..batch {
        let off = b * seq_len;
        toks[off] = 0; // BOS
        tgts[off] = 0; // identity
        let mut state = 0usize;
        for t in 1..seq_len {
            let g_idx = (rng.next_u64() as usize) % grp.gens.len();
            toks[off + t] = 1 + g_idx; // 1..11
            state = grp.compose(grp.gens[g_idx], state);
            tgts[off + t] = state;
        }
    }
    (toks, tgts)
}

fn eval_s5_tail_acc(model: &MiniLM, grp: &S5Group, seq_len: usize, n_batches: usize, batch: usize) -> f64 {
    let mut rng = Rng::new(99991 + seq_len as u64);
    let mut correct = 0usize;
    let mut total = 0usize;
    let tail_start = (seq_len * 3) / 4;
    for _ in 0..n_batches {
        let (toks, tgts) = gen_s5_batch(grp, &mut rng, batch, seq_len);
        let (logits, _, _, _) = model.forward_logits(&toks, batch, seq_len);
        let l_host = logits.to_vec();
        for b in 0..batch {
            for t in tail_start..seq_len {
                let r = b * seq_len + t;
                let row = &l_host[r * 120..(r + 1) * 120];
                let mut best_c = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (c, &v) in row.iter().enumerate() {
                    if v > best_v { best_v = v; best_c = c; }
                }
                if best_c == tgts[r] { correct += 1; }
                total += 1;
            }
        }
    }
    100.0 * (correct as f64) / (total.max(1) as f64)
}

fn run_s5_benchmark(steps: usize, n_layers: usize, dim: usize, n_heads: usize) {
    let grp = S5Group::new();
    let train_len = 32usize;
    let batch = 32usize;
    println!("\n=== Benchmark 1: S_5 Group Word Problem (120 classes, chance = 0.83%) ===");
    println!("Config: L={}, d={}, H={}, train_len={}, steps={}, B={}", n_layers, dim, n_heads, train_len, steps, batch);
    println!("Eval metric: exact accuracy on final 25% of sequence (zero-shot length extrapolation)\n");

    for &(label, use_gga) in &[("Baseline (RoPE + FA2)", false), ("GGA (SO(8) + FA2)    ", true)] {
        let mut model = MiniLM::new(12, 120, dim, 4 * dim, n_heads, n_layers, use_gga, !use_gga, 2026);
        let mut rng = Rng::new(202601);
        let t0 = Instant::now();
        let mut last_loss = 0.0f32;
        for step in 1..=steps {
            let (toks, tgts) = gen_s5_batch(&grp, &mut rng, batch, train_len);
            // Cosine LR schedule with short warmup
            let base_lr = 3e-3f32;
            let lr = if step <= 30 {
                base_lr * (step as f32 / 30.0)
            } else {
                let p = (step - 30) as f32 / (steps.saturating_sub(30).max(1)) as f32;
                base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            last_loss = model.train_step(&toks, &tgts, None, batch, train_len, lr, 0.01, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let acc32  = eval_s5_tail_acc(&model, &grp, 32,  4, 16);
        let acc64  = eval_s5_tail_acc(&model, &grp, 64,  4, 16);
        let acc128 = eval_s5_tail_acc(&model, &grp, 128, 4, 16);
        let acc256 = eval_s5_tail_acc(&model, &grp, 256, 2, 16);
        let acc512 = eval_s5_tail_acc(&model, &grp, 512, 2, 8);
        println!(
            "{} | {:5.1}s | loss={:.4} | T=32: {:5.1}% | T=64: {:5.1}% | T=128: {:5.1}% | T=256: {:5.1}% | T=512: {:5.1}%",
            label, secs, last_loss, acc32, acc64, acc128, acc256, acc512
        );
    }
}

// =============================================================================
// Benchmark 2: Permutation-Tracked MQAR (5 slots x 16 values + K swaps)
// =============================================================================
// Tokens:
//   0..16   : VALUE_0..VALUE_15
//   16..21  : SLOT_0..SLOT_4 (initial bindings)
//   21..32  : SWAP_0..SWAP_10 (id + 10 transpositions of S_5)
//   32..37  : QUERY_0..QUERY_4 (query slot 0..4 -> predict current value 0..15)

fn gen_perm_mqar_batch(grp: &S5Group, rng: &mut Rng, batch: usize, n_swaps: usize) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    // Sequence: [SLOT_0, v0, ..., SLOT_4, v4] (10) + [SWAP x n_swaps] + [QUERY_0..4] (5)
    let seq_len = 10 + n_swaps + 5;
    let mut toks = vec![0usize; batch * seq_len];
    let mut tgts = vec![0usize; batch * seq_len];
    let mut mask = vec![0.0f32; batch * seq_len];

    for b in 0..batch {
        let off = b * seq_len;
        let mut slots = [0usize; 5];
        for s in 0..5 {
            let v = (rng.next_u64() as usize) % 16;
            slots[s] = v;
            toks[off + 2 * s] = 16 + s;
            toks[off + 2 * s + 1] = v;
        }
        for k in 0..n_swaps {
            let g_idx = (rng.next_u64() as usize) % grp.gens.len();
            toks[off + 10 + k] = 21 + g_idx;
            let p = grp.perms[grp.gens[g_idx]];
            let old = slots;
            for s in 0..5 {
                slots[s] = old[p[s] as usize];
            }
        }
        // Query all 5 slots in random order at the end
        let mut order = [0usize, 1, 2, 3, 4];
        for i in (1..5).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        for q_i in 0..5 {
            let slot = order[q_i];
            let pos = off + 10 + n_swaps + q_i;
            toks[pos] = 32 + slot;
            tgts[pos] = slots[slot];
            mask[pos] = 1.0;
        }
    }
    (toks, tgts, mask)
}

fn eval_perm_mqar(model: &MiniLM, grp: &S5Group, n_swaps: usize, n_batches: usize, batch: usize) -> f64 {
    let mut rng = Rng::new(77777 + n_swaps as u64);
    let seq_len = 10 + n_swaps + 5;
    let mut correct = 0usize;
    let mut total = 0usize;
    for _ in 0..n_batches {
        let (toks, tgts, mask) = gen_perm_mqar_batch(grp, &mut rng, batch, n_swaps);
        let (logits, _, _, _) = model.forward_logits(&toks, batch, seq_len);
        let l_host = logits.to_vec();
        for r in 0..(batch * seq_len) {
            if mask[r] <= 0.0 { continue; }
            let row = &l_host[r * 16..(r + 1) * 16];
            let mut best_c = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (c, &v) in row.iter().enumerate() {
                if v > best_v { best_v = v; best_c = c; }
            }
            if best_c == tgts[r] { correct += 1; }
            total += 1;
        }
    }
    100.0 * (correct as f64) / (total.max(1) as f64)
}

fn run_perm_mqar_benchmark(steps: usize, n_layers: usize, dim: usize, n_heads: usize) {
    let grp = S5Group::new();
    let max_train_swaps = 16usize;
    let batch = 32usize;
    println!("\n=== Benchmark 2: Permutation-Tracked MQAR (16 values, chance = 6.25%) ===");
    println!("Config: L={}, d={}, H={}, train_swaps=0..={}, steps={}, B={}", n_layers, dim, n_heads, max_train_swaps, steps, batch);

    for &(label, use_gga) in &[("Baseline (RoPE + FA2)", false), ("GGA (SO(8) + FA2)    ", true)] {
        let mut model = MiniLM::new(37, 16, dim, 4 * dim, n_heads, n_layers, use_gga, !use_gga, 3030);
        let mut rng = Rng::new(303001);
        let t0 = Instant::now();
        let mut last_loss = 0.0f32;
        for step in 1..=steps {
            let k_tr = (rng.next_u64() as usize) % (max_train_swaps + 1);
            let tr_len = 10 + k_tr + 5;
            let (toks, tgts, mask) = gen_perm_mqar_batch(&grp, &mut rng, batch, k_tr);
            let base_lr = 3e-3f32;
            let lr = if step <= 40 {
                base_lr * (step as f32 / 40.0)
            } else {
                let p = (step - 40) as f32 / (steps.saturating_sub(40).max(1)) as f32;
                base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            last_loss = model.train_step(&toks, &tgts, Some(&mask), batch, tr_len, lr, 0.01, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let a4   = eval_perm_mqar(&model, &grp, 4,   4, 16);
        let a16  = eval_perm_mqar(&model, &grp, 16,  4, 16);
        let a32  = eval_perm_mqar(&model, &grp, 32,  4, 16);
        let a64  = eval_perm_mqar(&model, &grp, 64,  4, 16);
        let a128 = eval_perm_mqar(&model, &grp, 128, 4, 16);
        println!(
            "{} | {:5.1}s | loss={:.4} | K=4: {:5.1}% | K=16: {:5.1}% | K=32: {:5.1}% | K=64: {:5.1}% | K=128: {:5.1}%",
            label, secs, last_loss, a4, a16, a32, a64, a128
        );
    }
}

// =============================================================================
// Benchmark 3: RTX 5060 Ti Throughput Microbenchmark (GGA + FA2 vs bare FA2)
// =============================================================================

fn run_throughput_bench() {
    println!("\n=== Benchmark 3: RTX 5060 Ti Kernel Overhead (d=512, H=8, hd=64, B=4) ===");
    let b = 4usize;
    let d = 512usize;
    let h = 8usize;
    let hd = 64usize;
    let mut rng = Rng::new(77);
    for &t in &[512usize, 1024, 2048] {
        let q = rng.normal_buf(b * t * d, 1.0);
        let k = rng.normal_buf(b * t * d, 1.0);
        let v = rng.normal_buf(b * t * d, 1.0);
        let do_buf = rng.normal_buf(b * t * d, 1.0);
        let u_raw = rng.normal_buf(b * t * 2 * d, 0.1);

        // Warmup
        for _ in 0..3 {
            let (o, lse) = backend::online_sdpa_fwd_lse_batched(&q, &k, &v, b, t, h, hd, None);
            let _ = backend::online_sdpa_backward_batched(&q, &k, &v, &o, &do_buf, &lse, b, t, h, hd, None);
        }
        backend::sync();

        let reps = 15;
        let t0 = Instant::now();
        for _ in 0..reps {
            let (o, lse) = backend::online_sdpa_fwd_lse_batched(&q, &k, &v, b, t, h, hd, None);
            let _ = backend::online_sdpa_backward_batched(&q, &k, &v, &o, &do_buf, &lse, b, t, h, hd, None);
        }
        backend::sync();
        let fa2_ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;

        // Warmup GGA + FA2
        for _ in 0..3 {
            let (qt, kt, vt, ua) = backend::gga_fwd(&q, &k, &v, &u_raw, b, t, d);
            let (ot, lse) = backend::online_sdpa_fwd_lse_batched(&qt, &kt, &vt, b, t, h, hd, None);
            let _o = backend::gga_push_fwd(&u_raw, &ua, &ot, b, t, d);
            let dot = backend::gga_push_bwd(&u_raw, &ua, &do_buf, b, t, d);
            let (dqt, dkt, dvt) = backend::online_sdpa_backward_batched(&qt, &kt, &vt, &ot, &dot, &lse, b, t, h, hd, None);
            let _ = backend::gga_bwd(&q, &k, &v, &ot, &u_raw, &ua, &do_buf, &dqt, &dkt, &dvt, b, t, d);
        }
        backend::sync();

        let t1 = Instant::now();
        for _ in 0..reps {
            let (qt, kt, vt, ua) = backend::gga_fwd(&q, &k, &v, &u_raw, b, t, d);
            let (ot, lse) = backend::online_sdpa_fwd_lse_batched(&qt, &kt, &vt, b, t, h, hd, None);
            let _o = backend::gga_push_fwd(&u_raw, &ua, &ot, b, t, d);
            let dot = backend::gga_push_bwd(&u_raw, &ua, &do_buf, b, t, d);
            let (dqt, dkt, dvt) = backend::online_sdpa_backward_batched(&qt, &kt, &vt, &ot, &dot, &lse, b, t, h, hd, None);
            let _ = backend::gga_bwd(&q, &k, &v, &ot, &u_raw, &ua, &do_buf, &dqt, &dkt, &dvt, b, t, d);
        }
        backend::sync();
        let gga_ms = t1.elapsed().as_secs_f64() * 1000.0 / reps as f64;

        println!(
            "T={:4} | FA2 Fwd+Bwd: {:6.2} ms | GGA+FA2 Fwd+Bwd: {:6.2} ms | Overhead: {:+5.1}%",
            t, fa2_ms, gga_ms, 100.0 * (gga_ms - fa2_ms) / fa2_ms
        );
    }
}

pub fn run_gga_bench_cli(args: &[String]) {
    let mut steps = 600usize;
    let mut n_layers = 1usize;
    let mut dim = 128usize;
    let mut n_heads = 2usize;
    let mut only_throughput = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" if i + 1 < args.len() => { steps = args[i + 1].parse().unwrap(); i += 2; }
            "--layers" if i + 1 < args.len() => { n_layers = args[i + 1].parse().unwrap(); i += 2; }
            "--dim" if i + 1 < args.len() => { dim = args[i + 1].parse().unwrap(); i += 2; }
            "--heads" if i + 1 < args.len() => { n_heads = args[i + 1].parse().unwrap(); i += 2; }
            "--only-throughput" => { only_throughput = true; i += 1; }
            _ => { i += 1; }
        }
    }
    println!("Project Galois — Galois-Gauge Attention (GGA: Non-Abelian SO(8)) Benchmark");
    println!("Backend: {}", backend::backend_name());
    if !only_throughput {
        run_s5_benchmark(steps, n_layers, dim, n_heads);
        run_perm_mqar_benchmark(steps, n_layers, dim, n_heads);
    }
    run_throughput_bench();
}

// =============================================================================
// Benchmark 4: Natural Language Byte-Level BPB Showdown (Strictly Iso-Param)
// =============================================================================

fn eval_lm_bpb(model: &MiniLM, val_wins: &[(Vec<usize>, Vec<usize>)], seq_len: usize, eval_batch: usize) -> (f64, f64) {
    let batch = eval_batch.max(1).min(val_wins.len());
    let mut total_loss = 0.0f64;
    let mut n_chunks = 0usize;
    let mut idx = 0usize;
    while idx + batch <= val_wins.len() {
        let mut toks = Vec::with_capacity(batch * seq_len);
        let mut tgts = Vec::with_capacity(batch * seq_len);
        for b in 0..batch {
            toks.extend_from_slice(&val_wins[idx + b].0);
            tgts.extend_from_slice(&val_wins[idx + b].1);
        }
        let (logits, _, _, _) = model.forward_logits(&toks, batch, seq_len);
        let (loss, _) = backend::cross_entropy(&logits, &tgts, batch * seq_len, 256);
        total_loss += loss as f64;
        n_chunks += 1;
        idx += batch;
    }
    let avg_loss = total_loss / (n_chunks.max(1) as f64);
    (avg_loss, avg_loss / std::f64::consts::LN_2)
}

pub fn run_gga_lm_cli(args: &[String]) {
    let mut steps = 1000usize;
    let mut seconds = 0.0f64;
    let mut dim = 256usize;
    let mut n_heads = 4usize;
    let mut n_layers = 6usize;
    let mut seq_len = 512usize;
    let mut batch = 8usize;
    let mut lr_max = 3e-3f32;
    let mut skip_rope_gga = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" if i + 1 < args.len() => { steps = args[i + 1].parse().unwrap(); i += 2; }
            "--seconds" if i + 1 < args.len() => { seconds = args[i + 1].parse().unwrap(); i += 2; }
            "--dim" if i + 1 < args.len() => { dim = args[i + 1].parse().unwrap(); i += 2; }
            "--heads" if i + 1 < args.len() => { n_heads = args[i + 1].parse().unwrap(); i += 2; }
            "--layers" if i + 1 < args.len() => { n_layers = args[i + 1].parse().unwrap(); i += 2; }
            "--seq" if i + 1 < args.len() => { seq_len = args[i + 1].parse().unwrap(); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap(); i += 2; }
            "--lr" if i + 1 < args.len() => { lr_max = args[i + 1].parse().unwrap(); i += 2; }
            "--skip-rope-gga" => { skip_rope_gga = true; i += 1; }
            _ => { i += 1; }
        }
    }

    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");

    // 32 fixed validation windows
    let mut val_wins = Vec::with_capacity(32);
    let val_stride = (val_shard.num_tokens.saturating_sub(seq_len as u64 + 2)) / 32;
    for w in 0..32 {
        val_wins.push(val_shard.read_window(w as u64 * val_stride, seq_len).expect("read val window"));
    }

    let wall_clock = seconds > 0.0;
    println!("===================================================================================================");
    if wall_clock {
        println!("GGA Natural Language Byte-Level BPB Showdown — EQUAL WALL-CLOCK ({:.1}s, Strictly Iso-Param: 12*d^2/layer)", seconds);
        println!("  Config: d={}, H={}, L={}, seq={}, B={}, lr={:.1e}, budget={:.1}s",
            dim, n_heads, n_layers, seq_len, batch, lr_max, seconds);
    } else {
        println!("GGA Natural Language Byte-Level BPB Showdown (Strictly Iso-Param: 12*d^2 / layer)");
        println!("  Config: d={}, H={}, L={}, seq={}, B={}, steps={} ({:.2}M fresh UTF-8 bytes)",
            dim, n_heads, n_layers, seq_len, batch, steps, (steps * batch * seq_len) as f64 / 1e6);
    }
    println!("  Corpus: /home/nixos/.hyph/data/train.bin & val.bin (32 val windows = {} bytes)", 32 * seq_len);
    println!("===================================================================================================");

    let mut specs: Vec<(&str, Vec<(bool, bool, usize)>)> = vec![
        ("Baseline (RoPE + 4d FFN)    ", (0..n_layers).map(|_| (false, true, 4 * dim)).collect()),
        ("Hybrid GGA-25% (1/4 SO8)    ", (0..n_layers).map(|l| if l % 4 == 0 { (true, false, 3 * dim) } else { (false, true, 4 * dim) }).collect()),
        ("Hybrid GGA-50% (1/2 SO8)    ", (0..n_layers).map(|l| if l % 2 == 0 { (true, false, 3 * dim) } else { (false, true, 4 * dim) }).collect()),
        ("Full GGA-NoPE (SO8 + 3d FFN)", (0..n_layers).map(|_| (true, false, 3 * dim)).collect()),
    ];
    if !skip_rope_gga {
        specs.push(("Full GGA+RoPE (SO8+RoPE)    ", (0..n_layers).map(|_| (true, true, 3 * dim)).collect()));
    }

    let max_start = train_shard.num_tokens.saturating_sub(seq_len as u64 + 2);
    let mut base_bpb = 0.0f64;

    for (s_idx, (label, layer_cfg)) in specs.iter().enumerate() {
        let mut model = MiniLM::new_custom(256, 256, dim, n_heads, layer_cfg, 2026);
        let params_m = model.param_count() as f64 / 1e6;
        let mut rng = Rng::new(424242);

        // Warmup 3 steps (not counted in wall clock) so JIT/allocator/cuBLAS are hot
        for _ in 0..3 {
            let mut toks = Vec::with_capacity(batch * seq_len);
            let mut tgts = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let pos = rng.next_u64() % max_start;
                let (x, y) = train_shard.read_window(pos, seq_len).expect("read train window");
                toks.extend_from_slice(&x);
                tgts.extend_from_slice(&y);
            }
            let _ = model.forward_logits(&toks, batch, seq_len);
        }
        backend::sync();

        let mut rng = Rng::new(424242);
        let mut train_secs = 0.0f64;
        let mut t_seg = Instant::now();
        let mut mid_bpb = 0.0f64;
        let mut mid_done = false;
        let mut done_steps = 0usize;

        loop {
            if !wall_clock && done_steps >= steps { break; }
            if wall_clock {
                let elapsed = train_secs + t_seg.elapsed().as_secs_f64();
                if elapsed >= seconds { break; }
            }
            done_steps += 1;

            let mut toks = Vec::with_capacity(batch * seq_len);
            let mut tgts = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let pos = rng.next_u64() % max_start;
                let (x, y) = train_shard.read_window(pos, seq_len).expect("read train window");
                toks.extend_from_slice(&x);
                tgts.extend_from_slice(&y);
            }

            let lr = if wall_clock {
                let elapsed = train_secs + t_seg.elapsed().as_secs_f64();
                let frac = (elapsed / seconds).clamp(0.0, 1.0) as f32;
                if frac < 0.05 {
                    lr_max * (frac / 0.05).max(0.05)
                } else {
                    let p = ((frac - 0.05) / 0.95).clamp(0.0, 1.0);
                    lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                }
            } else if done_steps <= 50 {
                lr_max * (done_steps as f32 / 50.0)
            } else {
                let p = (done_steps - 50) as f32 / (steps.saturating_sub(50).max(1)) as f32;
                lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };

            let _ = model.train_step(&toks, &tgts, None, batch, seq_len, lr, 0.01, done_steps);

            let do_mid = if wall_clock {
                !mid_done && (train_secs + t_seg.elapsed().as_secs_f64()) >= seconds * 0.5
            } else {
                done_steps == steps / 2
            };
            if do_mid {
                backend::sync();
                train_secs += t_seg.elapsed().as_secs_f64();
                let (_, bpb) = eval_lm_bpb(&model, &val_wins, seq_len, batch.min(8));
                mid_bpb = bpb;
                mid_done = true;
                backend::sync();
                t_seg = Instant::now();
            }
        }
        backend::sync();
        train_secs += t_seg.elapsed().as_secs_f64();
        let bytes_m = (done_steps * batch * seq_len) as f64 / 1e6;
        let tok_s = (done_steps * batch * seq_len) as f64 / train_secs;
        let (val_loss, val_bpb) = eval_lm_bpb(&model, &val_wins, seq_len, batch.min(8));
        if s_idx == 0 { base_bpb = val_bpb; }
        println!(
            "{} | {:5.2}M | {:4} steps ({:5.2}MB) | {:5.1}s ({:7.0} B/s) | BPB@50%={:.4} | ValLoss={:.4} | ValBPB={:.4} ({:+.4})",
            label, params_m, done_steps, bytes_m, train_secs, tok_s, mid_bpb, val_loss, val_bpb, val_bpb - base_bpb
        );
    }
}

// =============================================================================
// Benchmark 5: GGA + MES-KV Orthogonality & Long-Context Extrapolation Verification
// =============================================================================

fn eval_lm_bpb_and_slots(
    model: &MiniLM, val_wins: &[(Vec<usize>, Vec<usize>)], seq_len: usize, eval_batch: usize,
) -> (f64, f64) {
    let batch = eval_batch.max(1).min(val_wins.len());
    let mut total_loss = 0.0f64;
    let mut n_chunks = 0usize;
    let mut slot_sum = 0.0f64;
    let mut slot_cnt = 0usize;
    let mut idx = 0usize;
    while idx + batch <= val_wins.len() {
        let mut toks = Vec::with_capacity(batch * seq_len);
        let mut tgts = Vec::with_capacity(batch * seq_len);
        for b in 0..batch {
            toks.extend_from_slice(&val_wins[idx + b].0);
            tgts.extend_from_slice(&val_wins[idx + b].1);
        }
        let (logits, _, _, tapes) = model.forward_logits(&toks, batch, seq_len);
        let (loss, _) = backend::cross_entropy(&logits, &tgts, batch * seq_len, 256);
        total_loss += loss as f64;
        n_chunks += 1;
        // Inspect final chunk active slot counts in MES-KV layers
        for tape in &tapes {
            if let Some(ref mt) = tape.mes_tape {
                let raw = mt.hist_act.to_vec();
                let nc = (seq_len + mt.chunk_sz - 1) / mt.chunk_sz;
                let bh = batch * model.n_heads;
                for h_idx in 0..bh {
                    let bits = raw[h_idx * nc + (nc - 1)].to_bits() as i32;
                    slot_sum += bits as f64;
                    slot_cnt += 1;
                }
            }
        }
        idx += batch;
    }
    let avg_bpb = (total_loss / (n_chunks.max(1) as f64)) / std::f64::consts::LN_2;
    let avg_slots = if slot_cnt > 0 { slot_sum / slot_cnt as f64 } else { seq_len as f64 };
    (avg_bpb, avg_slots)
}

pub fn run_gga_mes_cli(args: &[String]) {
    let mut seconds = 45.0f64;
    let mut dim = 256usize;
    let mut n_heads = 4usize;
    let mut n_layers = 6usize;
    let mut seq_len = 512usize;
    let mut batch = 8usize;
    let mut lr_max = 3e-3f32;
    let mut mes_cap = 64usize;
    let mut mes_tau = 0.85f32;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => { seconds = args[i + 1].parse().unwrap(); i += 2; }
            "--dim" if i + 1 < args.len() => { dim = args[i + 1].parse().unwrap(); i += 2; }
            "--heads" if i + 1 < args.len() => { n_heads = args[i + 1].parse().unwrap(); i += 2; }
            "--layers" if i + 1 < args.len() => { n_layers = args[i + 1].parse().unwrap(); i += 2; }
            "--seq" if i + 1 < args.len() => { seq_len = args[i + 1].parse().unwrap(); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap(); i += 2; }
            "--lr" if i + 1 < args.len() => { lr_max = args[i + 1].parse().unwrap(); i += 2; }
            "--cap" if i + 1 < args.len() => { mes_cap = args[i + 1].parse().unwrap(); i += 2; }
            "--tau" if i + 1 < args.len() => { mes_tau = args[i + 1].parse().unwrap(); i += 2; }
            _ => { i += 1; }
        }
    }

    // -------------------------------------------------------------------------
    // Part A: Perm-MQAR under MES-KV Compression (M=64, tau=0.85)
    // -------------------------------------------------------------------------
    println!("===================================================================================================");
    println!("Part A: Permutation-Tracked MQAR under MES-KV Compression (M={}, tau={:.2}, L=2, d=128, H=2)", mes_cap, mes_tau);
    println!("===================================================================================================");
    let grp = S5Group::new();
    let mqar_steps = 1200usize;
    let mqar_b = 32usize;
    let mqar_specs = [
        ("RoPE + MES-KV   ", false, true,  4 * 128),
        ("GGA-NoPE+MES-KV ", true,  false, 3 * 128),
    ];
    for &(label, use_gga, use_rope, ffn_d) in &mqar_specs {
        let lcfg: Vec<(bool, bool, usize)> = (0..2).map(|_| (use_gga, use_rope, ffn_d)).collect();
        let mut model = MiniLM::new_custom_mes(37, 16, 128, 2, &lcfg, true, 16, mes_cap, mes_tau, 3030);
        let mut rng = Rng::new(303001);
        let t0 = Instant::now();
        let mut last_loss = 0.0f32;
        for step in 1..=mqar_steps {
            let k_swaps = (rng.next_u64() as usize) % 17;
            let slen = 10 + k_swaps + 5;
            let (toks, tgts, mask) = gen_perm_mqar_batch(&grp, &mut rng, mqar_b, k_swaps);
            let lr = if step <= 40 { 3e-3 * (step as f32 / 40.0) } else {
                let p = (step - 40) as f32 / (mqar_steps - 40) as f32;
                3e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            last_loss = model.train_step(&toks, &tgts, Some(&mask), mqar_b, slen, lr, 0.01, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        print!("{} | {:4.1}s | loss={:.4}", label, secs, last_loss);
        for &k_eval in &[4usize, 16, 32, 64, 128] {
            let a = eval_perm_mqar(&model, &grp, k_eval, 2, 32);
            print!(" | K={:3}: {:5.1}%", k_eval, a);
        }
        println!();
    }

    // -------------------------------------------------------------------------
    // Part B: Natural Language Equal Wall-Clock + Zero-Shot Length Extrapolation
    // -------------------------------------------------------------------------
    let mut train_shard = TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard = TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");

    let eval_lens = [512usize, 1024, 2048, 4096];
    let mut val_sets: Vec<(usize, Vec<(Vec<usize>, Vec<usize>)>)> = Vec::new();
    for &elen in &eval_lens {
        let n_win = if elen <= 1024 { 16 } else { 8 };
        let stride = (val_shard.num_tokens.saturating_sub(elen as u64 + 2)) / n_win as u64;
        let mut wins = Vec::with_capacity(n_win);
        for w in 0..n_win {
            wins.push(val_shard.read_window(w as u64 * stride, elen).expect("read val win"));
        }
        val_sets.push((elen, wins));
    }

    println!("\n============================================================================================================");
    println!("Part B: Natural Language Equal Wall-Clock ({:.0}s) + Zero-Shot Length Extrapolation (train T={}, eval 512..4096)", seconds, seq_len);
    println!("  Config: d={}, H={}, L={}, B={}, lr={:.1e}, MES-KV(chunk=64, M={}, tau={:.2})", dim, n_heads, n_layers, batch, lr_max, mes_cap, mes_tau);
    println!("============================================================================================================");

    let specs: Vec<(&str, bool, Vec<(bool, bool, usize)>)> = vec![
        ("Baseline FA2 (RoPE)        ", false, (0..n_layers).map(|_| (false, true, 4 * dim)).collect()),
        ("RoPE + MES-KV (M=64)       ", true,  (0..n_layers).map(|_| (false, true, 4 * dim)).collect()),
        ("Hybrid GGA-50% + MES-KV    ", true,  (0..n_layers).map(|l| if l % 2 == 0 { (true, false, 3 * dim) } else { (false, true, 4 * dim) }).collect()),
        ("Full GGA-NoPE + MES-KV     ", true,  (0..n_layers).map(|_| (true, false, 3 * dim)).collect()),
    ];

    let max_start = train_shard.num_tokens.saturating_sub(seq_len as u64 + 2);
    for (label, use_mes, layer_cfg) in &specs {
        let mut model = MiniLM::new_custom_mes(256, 256, dim, n_heads, layer_cfg, *use_mes, 64, mes_cap, mes_tau, 2026);
        let params_m = model.param_count() as f64 / 1e6;
        let mut rng = Rng::new(424242);
        for _ in 0..3 {
            let mut toks = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let pos = rng.next_u64() % max_start;
                let (x, _) = train_shard.read_window(pos, seq_len).expect("read");
                toks.extend_from_slice(&x);
            }
            let _ = model.forward_logits(&toks, batch, seq_len);
        }
        backend::sync();

        let mut rng = Rng::new(424242);
        let t0 = Instant::now();
        let mut done_steps = 0usize;
        loop {
            let elapsed = t0.elapsed().as_secs_f64();
            if elapsed >= seconds { break; }
            done_steps += 1;
            let mut toks = Vec::with_capacity(batch * seq_len);
            let mut tgts = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let pos = rng.next_u64() % max_start;
                let (x, y) = train_shard.read_window(pos, seq_len).expect("read");
                toks.extend_from_slice(&x);
                tgts.extend_from_slice(&y);
            }
            let frac = (elapsed / seconds).clamp(0.0, 1.0) as f32;
            let lr = if frac < 0.05 {
                lr_max * (frac / 0.05).max(0.05)
            } else {
                let p = ((frac - 0.05) / 0.95).clamp(0.0, 1.0);
                lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let _ = model.train_step(&toks, &tgts, None, batch, seq_len, lr, 0.01, done_steps);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let tok_s = (done_steps * batch * seq_len) as f64 / secs;

        print!("{} | {:5.2}M | {:4} st ({:6.0} B/s)", label, params_m, done_steps, tok_s);
        let mut slots_4k = 0.0f64;
        for (elen, wins) in &val_sets {
            let eb = if *elen <= 1024 { 4 } else { 2 };
            let (bpb, slots) = eval_lm_bpb_and_slots(&model, wins, *elen, eb);
            print!(" | T={:4}:{:.4}", elen, bpb);
            if *elen == 4096 { slots_4k = slots; }
        }
        if *use_mes {
            println!(" | Bank@4K:{:4.1}/{} ({:.0}x)", slots_4k, mes_cap, 4096.0 / slots_4k.max(1.0));
        } else {
            println!(" | Bank@4K: 4096 (1x)");
        }
    }
}
