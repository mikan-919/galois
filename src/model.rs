//! Llama++ Transformer baseline & Project Galois (CausalLiftingLM) in Rust + CUDA.

use crate::backend::{self, Buf};
use crate::cache::{LiftingStageCache, StaticKVCache};

/// Deterministic xorshift64* PRNG for reproducible weight initialization (zero external crates).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E3779B97F4A7C15))
    }

    pub fn state(&self) -> u64 {
        self.0
    }

    pub fn from_state(state: u64) -> Self {
        Self(state)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn uniform_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn normal_buf(&mut self, len: usize, std: f32) -> Buf {
        let mut v = Vec::with_capacity(len);
        while v.len() < len {
            let u1 = self.uniform_f32().max(1e-7);
            let u2 = self.uniform_f32();
            let r = (-2.0 * u1.ln()).sqrt() * std;
            let theta = 2.0 * std::f32::consts::PI * u2;
            v.push(r * theta.cos());
            if v.len() < len {
                v.push(r * theta.sin());
            }
        }
        Buf::from_slice(&v)
    }
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub n_layers: usize,           // For Llama++
    pub n_entry: usize,            // For Galois: entry SWA blocks (1 for v1, 2 for v2)
    pub n_exit: usize,             // For Galois: exit SWA blocks (1 for v1, 2 for v2)
    pub coarse_layers: Vec<usize>, // For Galois: e.g. [2, 2, 6] (v1) or [4, 2, 2] (v2)
    pub coarse_loops: Vec<usize>,  // Weight-tied loops per stage: e.g. [1, 1, 1] or [1, 1, 3]
    pub coarse_scale_init: f32,    // Init for coarse_scale (0.8 prevents L/8 gradient attenuation)
    pub even_gate_init: f32,       // Init for even_gate (0.5)
    pub swa_window: Option<usize>, // For Galois entry/exit SWA
    pub rope_base: f32,
}

// =============================================================================
// Transformer Block (Shared by Llama++ and Project Galois)
// =============================================================================

pub struct TransformerBlock {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
    pub window_size: Option<usize>,
    pub rope_base: f32,

    pub norm1: Buf,
    pub qkv_w: Buf,     // [3*dim, dim]
    pub q_norm: Buf,    // [head_dim]
    pub k_norm: Buf,    // [head_dim]
    pub out_proj_w: Buf, // [dim, dim]

    pub norm2: Buf,
    pub w12: Buf, // [2*hidden, dim]
    pub w3: Buf,  // [dim, hidden]
}

impl TransformerBlock {
    pub fn new(dim: usize, n_heads: usize, mlp_ratio: f32, window_size: Option<usize>, rope_base: f32, rng: &mut Rng) -> Self {
        let head_dim = dim / n_heads;
        let hidden = (((dim as f32 * mlp_ratio) as usize) / 64 * 64).max(64);
        Self {
            dim,
            n_heads,
            head_dim,
            hidden,
            window_size,
            rope_base,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, 0.02),
            q_norm: Buf::from_slice(&vec![1.0; head_dim]),
            k_norm: Buf::from_slice(&vec![1.0; head_dim]),
            out_proj_w: rng.normal_buf(dim * dim, 0.02),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w12: rng.normal_buf(2 * hidden * dim, 0.02),
            w3: rng.normal_buf(dim * hidden, 0.02),
        }
    }

    pub fn num_params(&self) -> usize {
        self.norm1.len()
            + self.qkv_w.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.out_proj_w.len()
            + self.norm2.len()
            + self.w12.len()
            + self.w3.len()
    }

    pub fn forward(&self, x: &Buf, seq_len: usize, kv_cache: Option<&mut StaticKVCache>) -> Buf {
        let h = backend::rmsnorm(x, &self.norm1, seq_len, self.dim, 1e-6);
        let qkv = backend::linear(&h, &self.qkv_w, seq_len, self.dim, 3 * self.dim);
        let (q_raw, k_raw, v) = backend::qkv_split(&qkv, seq_len, self.dim);

        let mut q = backend::rmsnorm(&q_raw, &self.q_norm, seq_len * self.n_heads, self.head_dim, 1e-6);
        let mut k = backend::rmsnorm(&k_raw, &self.k_norm, seq_len * self.n_heads, self.head_dim, 1e-6);

        let offset = kv_cache.as_ref().map(|c| c.total_pos).unwrap_or(0);
        backend::rope_inplace(&mut q, seq_len, self.n_heads, self.head_dim, offset, self.rope_base);
        backend::rope_inplace(&mut k, seq_len, self.n_heads, self.head_dim, offset, self.rope_base);

        let attn_out = match kv_cache {
            Some(cache) => {
                let (lk, k_start_log) = cache.update(&k, &v, seq_len);
                if seq_len > 1 && self.window_size.is_some() && seq_len > self.window_size.unwrap() {
                    // Long prefill with SWA: attend over full (k, v) with sliding window
                    backend::online_sdpa(&q, &k, &v, seq_len, seq_len, self.n_heads, self.head_dim, offset, offset, self.window_size)
                } else {
                    backend::online_sdpa(&q, &cache.k, &cache.v, seq_len, lk, self.n_heads, self.head_dim, offset, k_start_log, self.window_size)
                }
            }
            None => backend::online_sdpa(&q, &k, &v, seq_len, seq_len, self.n_heads, self.head_dim, 0, 0, self.window_size),
        };

        let proj = backend::linear(&attn_out, &self.out_proj_w, seq_len, self.dim, self.dim);
        let x1 = backend::axpy(x, &proj, 1.0);

        let h2 = backend::rmsnorm(&x1, &self.norm2, seq_len, self.dim, 1e-6);
        let ab = backend::linear(&h2, &self.w12, seq_len, self.dim, 2 * self.hidden);
        let sw = backend::swiglu(&ab, seq_len, self.hidden);
        let mlp_out = backend::linear(&sw, &self.w3, seq_len, self.hidden, self.dim);
        backend::axpy(&x1, &mlp_out, 1.0)
    }
}

// =============================================================================
// Baseline: Llama++ Transformer
// =============================================================================

pub struct LlamaModel {
    pub cfg: ModelConfig,
    pub tok_emb: Buf, // [vocab, dim]
    pub blocks: Vec<TransformerBlock>,
    pub norm_f: Buf,
}

impl LlamaModel {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let tok_emb = rng.normal_buf(cfg.vocab_size * cfg.dim, 0.02);
        let blocks = (0..cfg.n_layers)
            .map(|_| TransformerBlock::new(cfg.dim, cfg.n_heads, 2.66, None, cfg.rope_base, &mut rng))
            .collect();
        let norm_f = Buf::from_slice(&vec![1.0; cfg.dim]);
        Self { cfg, tok_emb, blocks, norm_f }
    }

    pub fn num_params(&self) -> usize {
        self.tok_emb.len() + self.norm_f.len() + self.blocks.iter().map(|b| b.num_params()).sum::<usize>()
    }

    pub fn alloc_cache(&self, max_len: usize) -> Vec<StaticKVCache> {
        self.blocks.iter().map(|_| StaticKVCache::new(max_len, self.cfg.dim, None)).collect()
    }

    pub fn cache_active_bytes(cache: &[StaticKVCache]) -> usize {
        cache.iter().map(|c| c.active_bytes()).sum()
    }

    pub fn forward_full(&self, tokens: &[usize]) -> Buf {
        let l = tokens.len();
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, self.cfg.dim);
        for blk in &self.blocks {
            x = blk.forward(&x, l, None);
        }
        let h = backend::rmsnorm(&x, &self.norm_f, l, self.cfg.dim, 1e-6);
        backend::linear(&h, &self.tok_emb, l, self.cfg.dim, self.cfg.vocab_size)
    }

    pub fn forward_prefill(&self, tokens: &[usize], cache: &mut [StaticKVCache]) -> Buf {
        let l = tokens.len();
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, self.cfg.dim);
        for (blk, kv) in self.blocks.iter().zip(cache.iter_mut()) {
            x = blk.forward(&x, l, Some(kv));
        }
        let mut last = Buf::zeros(self.cfg.dim);
        last.copy_range_from(0, &x, (l - 1) * self.cfg.dim, self.cfg.dim);
        let h = backend::rmsnorm(&last, &self.norm_f, 1, self.cfg.dim, 1e-6);
        backend::linear(&h, &self.tok_emb, 1, self.cfg.dim, self.cfg.vocab_size)
    }

    pub fn forward_step(&self, token: usize, cache: &mut [StaticKVCache]) -> Buf {
        let mut x = backend::embed_lookup(&self.tok_emb, &[token], self.cfg.dim);
        for (blk, kv) in self.blocks.iter().zip(cache.iter_mut()) {
            x = blk.forward(&x, 1, Some(kv));
        }
        let h = backend::rmsnorm(&x, &self.norm_f, 1, self.cfg.dim, 1e-6);
        backend::linear(&h, &self.tok_emb, 1, self.cfg.dim, self.cfg.vocab_size)
    }
}

// =============================================================================
// Project Galois: Recursive Strictly-Causal Lossless Lifting Stage & Model
// =============================================================================

pub struct LiftingMLP {
    pub dim: usize,
    pub bottleneck: usize,
    pub norm: Buf,
    pub w1: Buf, // [bottleneck, dim]
    pub w2: Buf, // [dim, bottleneck]
}

impl LiftingMLP {
    pub fn new(dim: usize, rng: &mut Rng) -> Self {
        let bottleneck = (dim / 4).max(64);
        Self {
            dim,
            bottleneck,
            norm: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(bottleneck * dim, 0.02),
            w2: rng.normal_buf(dim * bottleneck, 0.02),
        }
    }

    pub fn num_params(&self) -> usize {
        self.norm.len() + self.w1.len() + self.w2.len()
    }

    pub fn forward(&self, x: &Buf, rows: usize) -> Buf {
        let h = backend::rmsnorm(x, &self.norm, rows, self.dim, 1e-6);
        let mut mid = backend::linear(&h, &self.w1, rows, self.dim, self.bottleneck);
        backend::silu_inplace(&mut mid);
        backend::linear(&mid, &self.w2, rows, self.bottleneck, self.dim)
    }
}

pub struct CausalLiftingStage {
    pub dim: usize,
    pub n_loops: usize,
    pub predict: LiftingMLP,
    pub update: LiftingMLP,
    pub local_conv_w: Buf, // [dim, 5]
    pub local_scale: Buf,  // [dim]
    pub even_bias: Buf,
    pub odd_bias: Buf,
    pub coarse_scale: Buf,
    pub even_gate: Buf,
    pub coarse_blocks: Vec<TransformerBlock>,
    pub sub_stage: Option<Box<CausalLiftingStage>>,
}

impl CausalLiftingStage {
    pub fn new(
        dim: usize,
        n_heads: usize,
        levels: &[usize],
        loops: &[usize],
        coarse_scale_init: f32,
        even_gate_init: f32,
        rope_base: f32,
        rng: &mut Rng,
    ) -> Self {
        let n_loops = loops.first().copied().unwrap_or(1).max(1);
        let predict = LiftingMLP::new(dim, rng);
        let update = LiftingMLP::new(dim, rng);
        let local_conv_w = rng.normal_buf(dim * 5, 0.02);
        let local_scale = Buf::from_slice(&vec![0.1; dim]);
        let even_bias = Buf::zeros(dim);
        let odd_bias = Buf::zeros(dim);
        let coarse_scale = Buf::from_slice(&vec![coarse_scale_init; dim]);
        let even_gate = Buf::from_slice(&vec![even_gate_init; dim]);

        let coarse_blocks = (0..levels[0])
            .map(|_| TransformerBlock::new(dim, n_heads, 2.5, None, rope_base, rng))
            .collect();
        let sub_stage = if levels.len() > 1 {
            let sub_loops = if loops.len() > 1 { &loops[1..] } else { &[] };
            Some(Box::new(Self::new(
                dim,
                n_heads,
                &levels[1..],
                sub_loops,
                coarse_scale_init,
                even_gate_init,
                rope_base,
                rng,
            )))
        } else {
            None
        };

        Self {
            dim,
            n_loops,
            predict,
            update,
            local_conv_w,
            local_scale,
            even_bias,
            odd_bias,
            coarse_scale,
            even_gate,
            coarse_blocks,
            sub_stage,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut p = self.predict.num_params()
            + self.update.num_params()
            + self.local_conv_w.len()
            + self.local_scale.len()
            + self.even_bias.len()
            + self.odd_bias.len()
            + self.coarse_scale.len()
            + self.even_gate.len()
            + self.coarse_blocks.iter().map(|b| b.num_params()).sum::<usize>();
        if let Some(sub) = &self.sub_stage {
            p += sub.num_params();
        }
        p
    }

    pub fn alloc_cache(&self, max_len: usize) -> LiftingStageCache {
        let coarse_max = (max_len + 1) / 2 + 4;
        let coarse_kvs = (0..self.n_loops * self.coarse_blocks.len()).map(|_| StaticKVCache::new(coarse_max, self.dim, None)).collect();
        let sub_cache = self.sub_stage.as_ref().map(|s| Box::new(s.alloc_cache(coarse_max)));
        LiftingStageCache {
            conv_buf: Buf::zeros(4 * self.dim),
            pending_even: Buf::zeros(self.dim),
            last_delta_c: Buf::zeros(self.dim),
            coarse_kvs,
            sub_cache,
            step: 0,
        }
    }

    pub fn forward_lift(&self, x_even: &Buf, x_odd: &Buf, n_pairs: usize) -> (Buf, Buf) {
        let p_e = self.predict.forward(x_even, n_pairs);
        let detail = backend::axpy(x_odd, &p_e, -1.0);
        let u_d = self.update.forward(&detail, n_pairs);
        let coarse = backend::axpy(x_even, &u_d, 1.0);
        (coarse, detail)
    }

    pub fn inverse_lift(&self, coarse: &Buf, detail: &Buf, n_pairs: usize) -> (Buf, Buf) {
        let u_d = self.update.forward(detail, n_pairs);
        let x_even = backend::axpy(coarse, &u_d, -1.0);
        let p_e = self.predict.forward(&x_even, n_pairs);
        let x_odd = backend::axpy(detail, &p_e, 1.0);
        (x_even, x_odd)
    }

    pub fn forward_prefill(&self, x_in: &Buf, seq_len: usize, mut cache: Option<&mut LiftingStageCache>) -> Buf {
        let d = self.dim;
        let conv_buf_opt = cache.as_mut().map(|c| &mut c.conv_buf);
        let x = backend::causal_conv5_prefill(x_in, &self.local_conv_w, &self.local_scale, conv_buf_opt, seq_len, d);

        let n_pairs = seq_len / 2;
        let has_tail = (seq_len % 2) == 1;

        let (out_pairs, last_dc) = if n_pairs > 0 {
            let (x_even, x_odd) = backend::split_even_odd(&x, n_pairs, d);
            let (coarse, detail) = self.forward_lift(&x_even, &x_odd, n_pairs);

            let mut h_coarse = Buf::zeros(n_pairs * d);
            h_coarse.copy_range_from(0, &coarse, 0, n_pairs * d);
            let n_blk = self.coarse_blocks.len();
            for lp in 0..self.n_loops {
                for (i, blk) in self.coarse_blocks.iter().enumerate() {
                    let kv = cache.as_mut().map(|c| &mut c.coarse_kvs[lp * n_blk + i]);
                    h_coarse = blk.forward(&h_coarse, n_pairs, kv);
                }
            }
            if let Some(sub) = &self.sub_stage {
                let sub_c = cache.as_mut().and_then(|c| c.sub_cache.as_deref_mut());
                h_coarse = sub.forward_prefill(&h_coarse, n_pairs, sub_c);
            }

            let delta_c = backend::scaled_diff(&h_coarse, &coarse, &self.coarse_scale, n_pairs, d);
            let c_hat = backend::axpy(&coarse, &delta_c, 1.0);
            let (_, x_odd_out) = self.inverse_lift(&c_hat, &detail, n_pairs);

            let out_p = backend::interleave_lifting(
                &x_even,
                &x_odd_out,
                &delta_c,
                &self.even_gate,
                &self.even_bias,
                &self.odd_bias,
                n_pairs,
                d,
            );
            let mut ldc = Buf::zeros(d);
            ldc.copy_range_from(0, &delta_c, (n_pairs - 1) * d, d);
            (Some(out_p), ldc)
        } else {
            (None, Buf::zeros(d))
        };

        if let Some(c) = cache.as_mut() {
            c.last_delta_c.copy_range_from(0, &last_dc, 0, d);
            c.step = seq_len;
        }

        if has_tail {
            let mut x_tail = Buf::zeros(d);
            x_tail.copy_range_from(0, &x, (seq_len - 1) * d, d);
            if let Some(c) = cache.as_mut() {
                c.pending_even.copy_range_from(0, &x_tail, 0, d);
            }
            let y_tail = backend::even_inject(&x_tail, &last_dc, &self.even_gate, &self.even_bias, d);
            match out_pairs {
                Some(op) => {
                    let mut full = Buf::zeros(seq_len * d);
                    full.copy_range_from(0, &op, 0, 2 * n_pairs * d);
                    full.copy_range_from(2 * n_pairs * d, &y_tail, 0, d);
                    full
                }
                None => y_tail,
            }
        } else {
            out_pairs.unwrap()
        }
    }

    pub fn forward_step(&self, x_t: &Buf, cache: &mut LiftingStageCache) -> Buf {
        let d = self.dim;
        let x = backend::causal_conv5_step(x_t, &self.local_conv_w, &self.local_scale, &mut cache.conv_buf, d);

        if (cache.step % 2) == 0 {
            cache.pending_even.copy_range_from(0, &x, 0, d);
            let y = backend::even_inject(&x, &cache.last_delta_c, &self.even_gate, &self.even_bias, d);
            cache.step += 1;
            return y;
        }

        let (coarse, detail) = self.forward_lift(&cache.pending_even, &x, 1);
        let mut h_coarse = Buf::zeros(d);
        h_coarse.copy_range_from(0, &coarse, 0, d);
        let n_blk = self.coarse_blocks.len();
        for lp in 0..self.n_loops {
            for (i, blk) in self.coarse_blocks.iter().enumerate() {
                h_coarse = blk.forward(&h_coarse, 1, Some(&mut cache.coarse_kvs[lp * n_blk + i]));
            }
        }
        if let Some(sub) = &self.sub_stage {
            h_coarse = sub.forward_step(&h_coarse, cache.sub_cache.as_deref_mut().unwrap());
        }

        let delta_c = backend::scaled_diff(&h_coarse, &coarse, &self.coarse_scale, 1, d);
        cache.last_delta_c.copy_range_from(0, &delta_c, 0, d);
        let c_hat = backend::axpy(&coarse, &delta_c, 1.0);
        let (_, x_odd_out) = self.inverse_lift(&c_hat, &detail, 1);
        cache.step += 1;
        backend::add_bias(&x_odd_out, &self.odd_bias, d)
    }
}

pub struct GaloisCache {
    pub entry: Vec<StaticKVCache>,
    pub lifting: LiftingStageCache,
    pub exit: Vec<StaticKVCache>,
}

impl GaloisCache {
    pub fn active_bytes(&self) -> usize {
        self.entry.iter().map(|c| c.active_bytes()).sum::<usize>()
            + self.lifting.active_bytes()
            + self.exit.iter().map(|c| c.active_bytes()).sum::<usize>()
    }
}

pub struct GaloisModel {
    pub cfg: ModelConfig,
    pub tok_emb: Buf,
    pub entry_blocks: Vec<TransformerBlock>,
    pub lifting: CausalLiftingStage,
    pub exit_blocks: Vec<TransformerBlock>,
    pub norm_f: Buf,
}

impl GaloisModel {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let tok_emb = rng.normal_buf(cfg.vocab_size * cfg.dim, 0.02);
        let entry_blocks = (0..cfg.n_entry)
            .map(|_| TransformerBlock::new(cfg.dim, cfg.n_heads, 2.5, cfg.swa_window, cfg.rope_base, &mut rng))
            .collect();
        let lifting = CausalLiftingStage::new(
            cfg.dim,
            cfg.n_heads,
            &cfg.coarse_layers,
            &cfg.coarse_loops,
            cfg.coarse_scale_init,
            cfg.even_gate_init,
            cfg.rope_base,
            &mut rng,
        );
        let exit_blocks = (0..cfg.n_exit)
            .map(|_| TransformerBlock::new(cfg.dim, cfg.n_heads, 2.5, cfg.swa_window, cfg.rope_base, &mut rng))
            .collect();
        let norm_f = Buf::from_slice(&vec![1.0; cfg.dim]);
        Self { cfg, tok_emb, entry_blocks, lifting, exit_blocks, norm_f }
    }

    pub fn num_params(&self) -> usize {
        self.tok_emb.len()
            + self.entry_blocks.iter().map(|b| b.num_params()).sum::<usize>()
            + self.lifting.num_params()
            + self.exit_blocks.iter().map(|b| b.num_params()).sum::<usize>()
            + self.norm_f.len()
    }

    pub fn alloc_cache(&self, max_len: usize) -> GaloisCache {
        GaloisCache {
            entry: self.entry_blocks.iter().map(|_| StaticKVCache::new(max_len, self.cfg.dim, self.cfg.swa_window)).collect(),
            lifting: self.lifting.alloc_cache(max_len),
            exit: self.exit_blocks.iter().map(|_| StaticKVCache::new(max_len, self.cfg.dim, self.cfg.swa_window)).collect(),
        }
    }

    pub fn forward_full(&self, tokens: &[usize]) -> Buf {
        let l = tokens.len();
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, self.cfg.dim);
        for blk in &self.entry_blocks {
            x = blk.forward(&x, l, None);
        }
        x = self.lifting.forward_prefill(&x, l, None);
        for blk in &self.exit_blocks {
            x = blk.forward(&x, l, None);
        }
        let h = backend::rmsnorm(&x, &self.norm_f, l, self.cfg.dim, 1e-6);
        backend::linear(&h, &self.tok_emb, l, self.cfg.dim, self.cfg.vocab_size)
    }

    pub fn forward_prefill(&self, tokens: &[usize], cache: &mut GaloisCache) -> Buf {
        let l = tokens.len();
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, self.cfg.dim);
        for (blk, kv) in self.entry_blocks.iter().zip(cache.entry.iter_mut()) {
            x = blk.forward(&x, l, Some(kv));
        }
        x = self.lifting.forward_prefill(&x, l, Some(&mut cache.lifting));
        for (blk, kv) in self.exit_blocks.iter().zip(cache.exit.iter_mut()) {
            x = blk.forward(&x, l, Some(kv));
        }
        let mut last = Buf::zeros(self.cfg.dim);
        last.copy_range_from(0, &x, (l - 1) * self.cfg.dim, self.cfg.dim);
        let h = backend::rmsnorm(&last, &self.norm_f, 1, self.cfg.dim, 1e-6);
        backend::linear(&h, &self.tok_emb, 1, self.cfg.dim, self.cfg.vocab_size)
    }

    pub fn forward_step(&self, token: usize, cache: &mut GaloisCache) -> Buf {
        let mut x = backend::embed_lookup(&self.tok_emb, &[token], self.cfg.dim);
        for (blk, kv) in self.entry_blocks.iter().zip(cache.entry.iter_mut()) {
            x = blk.forward(&x, 1, Some(kv));
        }
        x = self.lifting.forward_step(&x, &mut cache.lifting);
        for (blk, kv) in self.exit_blocks.iter().zip(cache.exit.iter_mut()) {
            x = blk.forward(&x, 1, Some(kv));
        }
        let h = backend::rmsnorm(&x, &self.norm_f, 1, self.cfg.dim, 1e-6);
        backend::linear(&h, &self.tok_emb, 1, self.cfg.dim, self.cfg.vocab_size)
    }
}
