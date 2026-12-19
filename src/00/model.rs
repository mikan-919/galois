//! Llama++ Transformer baseline & Project Galois (v1 / v2 Looped / v3 Staggered / v4 Outer-Loop + FFN-Recycle + MTP).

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
    pub n_layers: usize,            // For Llama++
    pub n_entry: usize,             // For Galois: entry SWA blocks
    pub n_exit: usize,              // For Galois: exit SWA blocks
    pub coarse_layers: Vec<usize>,  // Per lifting cycle: e.g. [2, 2, 6] or [2, 1]
    pub coarse_loops: Vec<usize>,   // Weight-tied inner loops per stage
    pub lifting_phases: Vec<usize>, // Lifting cycles & phases: [0] or [0, 1]
    pub outer_passes: usize, // Idea 1: Outer-loop passes over the full U-Net (2 = staggered φ=0 -> φ=1!)
    pub recycle_detail_ffn: bool, // Idea 2: Recycle coarse_blocks[0] SwiGLU FFN on high-freq detail stream (0 extra matrix params!)
    pub mtp_weight: f32, // Idea 3: Multi-Token Prediction (t+2) auxiliary loss weight during training (0 inference cost!)
    pub use_attn_gate: bool, // Headwise Gated Attention
    pub use_v_res: bool, // Same-Scale Value Residual
    pub use_detail_mlp: bool, // Separate detail MLP (v3)
    pub use_relu2: bool, // Stage 1: 2-GEMM ReLU^2 FFN (exact Iso-Param)
    pub use_canon: bool, // Stage 1: 4-tap Causal Depthwise Conv1D (Canon-A/C)
    pub use_normuon: bool, // Stage 1: NorMuon optimizer on 2D hidden matrices
    pub adaptive_head: usize, // Stage 1: 2-Cluster Adaptive Head size (0 = standard full head)
    pub tail_rank: usize, // Stage 1: Low-rank dim for tail cluster
    pub coarse_scale_init: f32,
    pub even_gate_init: f32,
    pub swa_window: Option<usize>,
    pub rope_base: f32,
}

// =============================================================================
// Transformer Block (Shared by Llama++ and Project Galois v1/v2/v3/v4)
// =============================================================================

pub struct TransformerBlock {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
    pub window_size: Option<usize>,
    pub rope_base: f32,
    pub use_attn_gate: bool,
    pub use_relu2: bool,
    pub use_canon: bool,

    pub norm1: Buf,
    pub canon1_w: Buf,    // [4, dim] causal conv1d before Attn
    pub qkv_w: Buf,       // [3*dim, dim]
    pub q_norm: Buf,      // [head_dim]
    pub k_norm: Buf,      // [head_dim]
    pub attn_gate_w: Buf, // [n_heads, dim]
    pub v_res_alpha: Buf, // [dim]
    pub out_proj_w: Buf,  // [dim, dim]

    pub norm2: Buf,
    pub canon2_w: Buf, // [4, dim] causal conv1d before MLP
    pub w12: Buf,      // [2*hidden, dim] for SwiGLU, or [hidden, dim] for ReLU^2
    pub w3: Buf,       // [dim, hidden]
}

impl TransformerBlock {
    pub fn new(
        dim: usize,
        n_heads: usize,
        mlp_ratio: f32,
        window_size: Option<usize>,
        rope_base: f32,
        use_attn_gate: bool,
        rng: &mut Rng,
    ) -> Self {
        Self::new_ex(
            dim,
            n_heads,
            mlp_ratio,
            window_size,
            rope_base,
            use_attn_gate,
            false,
            false,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_ex(
        dim: usize,
        n_heads: usize,
        mlp_ratio: f32,
        window_size: Option<usize>,
        rope_base: f32,
        use_attn_gate: bool,
        use_relu2: bool,
        use_canon: bool,
        rng: &mut Rng,
    ) -> Self {
        let head_dim = dim / n_heads;
        let swiglu_hidden = (((dim as f32 * mlp_ratio) as usize) / 64 * 64).max(64);
        let hidden = if use_relu2 {
            (((swiglu_hidden as f32 * 1.5) as usize) / 64 * 64).max(64)
        } else {
            swiglu_hidden
        };
        let mut canon_init = vec![0.0f32; 4 * dim];
        for d in 0..dim {
            canon_init[d] = 1.0;
        } // Identity at step 0!
        let w12_rows = if use_relu2 { hidden } else { 2 * hidden };
        Self {
            dim,
            n_heads,
            head_dim,
            hidden,
            window_size,
            rope_base,
            use_attn_gate,
            use_relu2,
            use_canon,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            canon1_w: Buf::from_slice(&canon_init),
            qkv_w: rng.normal_buf(3 * dim * dim, 0.02),
            q_norm: Buf::from_slice(&vec![1.0; head_dim]),
            k_norm: Buf::from_slice(&vec![1.0; head_dim]),
            attn_gate_w: rng.normal_buf(n_heads * dim, 0.02),
            v_res_alpha: Buf::from_slice(&vec![0.25; dim]),
            out_proj_w: rng.normal_buf(dim * dim, 0.02),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            canon2_w: Buf::from_slice(&canon_init),
            w12: rng.normal_buf(w12_rows * dim, 0.02),
            w3: rng.normal_buf(dim * hidden, 0.02),
        }
    }

    pub fn num_params(&self) -> usize {
        let mut p = self.norm1.len()
            + self.qkv_w.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.out_proj_w.len()
            + self.norm2.len()
            + self.w12.len()
            + self.w3.len();
        if self.use_attn_gate {
            p += self.attn_gate_w.len();
        }
        if self.use_canon {
            p += self.canon1_w.len() + self.canon2_w.len();
        }
        p
    }

    pub fn forward_ex(
        &self,
        x: &Buf,
        seq_len: usize,
        kv_cache: Option<&mut StaticKVCache>,
        v_first: Option<&Buf>,
    ) -> (Buf, Buf) {
        let h_norm = backend::rmsnorm(x, &self.norm1, seq_len, self.dim, 1e-6);
        let h = if self.use_canon {
            backend::canon4_fwd_batched(&h_norm, &self.canon1_w, 1, seq_len, self.dim)
        } else {
            h_norm
        };
        let qkv = backend::linear(&h, &self.qkv_w, seq_len, self.dim, 3 * self.dim);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, seq_len, self.dim);

        let v_eff = if let Some(v1) = v_first {
            let diff = backend::scaled_diff(v1, &v_raw, &self.v_res_alpha, seq_len, self.dim);
            backend::axpy(&v_raw, &diff, 1.0)
        } else {
            let mut vc = Buf::uninit(v_raw.len());
            vc.copy_range_from(0, &v_raw, 0, v_raw.len());
            vc
        };

        let mut q = backend::rmsnorm(
            &q_raw,
            &self.q_norm,
            seq_len * self.n_heads,
            self.head_dim,
            1e-6,
        );
        let mut k = backend::rmsnorm(
            &k_raw,
            &self.k_norm,
            seq_len * self.n_heads,
            self.head_dim,
            1e-6,
        );

        let offset = kv_cache.as_ref().map(|c| c.total_pos).unwrap_or(0);
        backend::rope_inplace(
            &mut q,
            seq_len,
            self.n_heads,
            self.head_dim,
            offset,
            self.rope_base,
        );
        backend::rope_inplace(
            &mut k,
            seq_len,
            self.n_heads,
            self.head_dim,
            offset,
            self.rope_base,
        );

        let attn_raw = match kv_cache {
            Some(cache) => {
                let (lk, k_start_log) = cache.update(&k, &v_eff, seq_len);
                if seq_len > 1 && self.window_size.is_some() && seq_len > self.window_size.unwrap()
                {
                    backend::online_sdpa(
                        &q,
                        &k,
                        &v_eff,
                        seq_len,
                        seq_len,
                        self.n_heads,
                        self.head_dim,
                        offset,
                        offset,
                        self.window_size,
                    )
                } else {
                    backend::online_sdpa(
                        &q,
                        &cache.k,
                        &cache.v,
                        seq_len,
                        lk,
                        self.n_heads,
                        self.head_dim,
                        offset,
                        k_start_log,
                        self.window_size,
                    )
                }
            }
            None => backend::online_sdpa(
                &q,
                &k,
                &v_eff,
                seq_len,
                seq_len,
                self.n_heads,
                self.head_dim,
                0,
                0,
                self.window_size,
            ),
        };

        let attn_out = if self.use_attn_gate {
            let g_logits = backend::linear(&h, &self.attn_gate_w, seq_len, self.dim, self.n_heads);
            backend::head_gate_fwd(&attn_raw, &g_logits, seq_len, self.n_heads, self.head_dim)
        } else {
            attn_raw
        };

        let proj = backend::linear(&attn_out, &self.out_proj_w, seq_len, self.dim, self.dim);
        let x1 = backend::axpy(x, &proj, 1.0);

        let h2_norm = backend::rmsnorm(&x1, &self.norm2, seq_len, self.dim, 1e-6);
        let h2 = if self.use_canon {
            backend::canon4_fwd_batched(&h2_norm, &self.canon2_w, 1, seq_len, self.dim)
        } else {
            h2_norm
        };
        let mlp_out = if self.use_relu2 {
            let pre = backend::linear(&h2, &self.w12, seq_len, self.dim, self.hidden);
            let act = backend::relu2(&pre);
            backend::linear(&act, &self.w3, seq_len, self.hidden, self.dim)
        } else {
            let ab = backend::linear(&h2, &self.w12, seq_len, self.dim, 2 * self.hidden);
            let sw = backend::swiglu(&ab, seq_len, self.hidden);
            backend::linear(&sw, &self.w3, seq_len, self.hidden, self.dim)
        };
        (backend::axpy(&x1, &mlp_out, 1.0), v_raw)
    }

    pub fn forward(&self, x: &Buf, seq_len: usize, kv_cache: Option<&mut StaticKVCache>) -> Buf {
        self.forward_ex(x, seq_len, kv_cache, None).0
    }
}

// =============================================================================
// Baseline: Llama++ Transformer (with Stage 1 Co-Design + 2-Cluster Adaptive Head)
// =============================================================================

pub struct LlamaModel {
    pub cfg: ModelConfig,
    pub tok_emb: Buf, // [vocab, dim] OR [(V_h + 1), dim] when adaptive_head > 0
    pub w_tail: Buf,  // [V_t, tail_rank] when adaptive_head > 0
    pub p_tail: Buf,  // [tail_rank, dim] when adaptive_head > 0
    pub tok_to_rank: Vec<usize>, // Bijective frequency LUT: token_id -> freq_rank
    pub blocks: Vec<TransformerBlock>,
    pub norm_f: Buf,
}

impl LlamaModel {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        let lut: Vec<usize> = (0..cfg.vocab_size).collect();
        Self::new_with_lut(cfg, seed, lut)
    }

    pub fn new_with_lut(cfg: ModelConfig, seed: u64, tok_to_rank: Vec<usize>) -> Self {
        let mut rng = Rng::new(seed);
        let (tok_emb, w_tail, p_tail) = if cfg.adaptive_head > 0 {
            let vh = cfg.adaptive_head;
            let vt = cfg.vocab_size - vh;
            let rt = cfg.tail_rank.max(64);
            (
                rng.normal_buf((vh + 1) * cfg.dim, 0.02),
                rng.normal_buf(vt * rt, 0.02),
                rng.normal_buf(rt * cfg.dim, 0.02),
            )
        } else {
            (
                rng.normal_buf(cfg.vocab_size * cfg.dim, 0.02),
                Buf::zeros(1),
                Buf::zeros(1),
            )
        };
        let blocks = (0..cfg.n_layers)
            .map(|_| {
                TransformerBlock::new_ex(
                    cfg.dim,
                    cfg.n_heads,
                    2.66,
                    None,
                    cfg.rope_base,
                    cfg.use_attn_gate,
                    cfg.use_relu2,
                    cfg.use_canon,
                    &mut rng,
                )
            })
            .collect();
        let norm_f = Buf::from_slice(&vec![1.0; cfg.dim]);
        Self {
            cfg,
            tok_emb,
            w_tail,
            p_tail,
            tok_to_rank,
            blocks,
            norm_f,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut p = self.tok_emb.len()
            + self.norm_f.len()
            + self.blocks.iter().map(|b| b.num_params()).sum::<usize>();
        if self.cfg.adaptive_head > 0 {
            p += self.w_tail.len() + self.p_tail.len();
        }
        p
    }

    /// Tied Input Embedding supporting both standard full vocab and 2-Cluster Adaptive Head.
    pub fn embed_tokens(&self, tokens: &[usize]) -> Buf {
        if self.cfg.adaptive_head == 0 {
            return backend::embed_lookup(&self.tok_emb, tokens, self.cfg.dim);
        }
        let vh = self.cfg.adaptive_head;
        let rt = self.cfg.tail_rank.max(64);
        let d = self.cfg.dim;
        let n = tokens.len();
        let mut out = Buf::zeros(n * d);
        let mut head_pos = Vec::with_capacity(n);
        let mut head_idx = Vec::with_capacity(n);
        let mut tail_pos = Vec::new();
        let mut tail_idx = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let r = self.tok_to_rank[tok];
            if r < vh {
                head_pos.push(pos as i32);
                head_idx.push(r as i32);
            } else {
                tail_pos.push(pos as i32);
                tail_idx.push((r - vh) as i32);
            }
        }
        if !head_idx.is_empty() {
            let h_emb = backend::gather_rows(&self.tok_emb, &head_idx, d);
            backend::scatter_rows(&h_emb, &head_pos, &mut out, d);
        }
        if !tail_idx.is_empty() {
            let t_emb = backend::gather_rows(&self.w_tail, &tail_idx, rt);
            // p_tail is [dim, rt]: [n_tail, rt] @ p_tail^T -> [n_tail, dim]
            let t_proj = backend::linear(&t_emb, &self.p_tail, tail_idx.len(), rt, d);
            backend::scatter_rows(&t_proj, &tail_pos, &mut out, d);
        }
        out
    }

    pub fn forward_hidden(&self, tokens: &[usize]) -> Buf {
        let l = tokens.len();
        let mut x = self.embed_tokens(tokens);
        let mut v_first: Option<Buf> = None;
        for (idx, blk) in self.blocks.iter().enumerate() {
            let vf_ref = if self.cfg.use_v_res && idx > 0 {
                v_first.as_ref()
            } else {
                None
            };
            let (xn, vr) = blk.forward_ex(&x, l, None, vf_ref);
            x = xn;
            if idx == 0 && self.cfg.use_v_res {
                v_first = Some(vr);
            }
        }
        backend::rmsnorm(&x, &self.norm_f, l, self.cfg.dim, 1e-6)
    }

    pub fn alloc_cache(&self, max_len: usize) -> Vec<StaticKVCache> {
        self.blocks
            .iter()
            .map(|_| StaticKVCache::new(max_len, self.cfg.dim, None))
            .collect()
    }

    pub fn cache_active_bytes(cache: &[StaticKVCache]) -> usize {
        cache.iter().map(|c| c.active_bytes()).sum()
    }

    pub fn forward_full(&self, tokens: &[usize]) -> Buf {
        let l = tokens.len();
        let h = self.forward_hidden(tokens);
        backend::linear(&h, &self.tok_emb, l, self.cfg.dim, self.cfg.vocab_size)
    }

    pub fn forward_prefill(&self, tokens: &[usize], cache: &mut [StaticKVCache]) -> Buf {
        let l = tokens.len();
        let mut x = self.embed_tokens(tokens);
        let mut v_first: Option<Buf> = None;
        for (idx, (blk, kv)) in self.blocks.iter().zip(cache.iter_mut()).enumerate() {
            let vf_ref = if self.cfg.use_v_res && idx > 0 {
                v_first.as_ref()
            } else {
                None
            };
            let (xn, vr) = blk.forward_ex(&x, l, Some(kv), vf_ref);
            x = xn;
            if idx == 0 && self.cfg.use_v_res {
                v_first = Some(vr);
            }
        }
        let mut last = Buf::zeros(self.cfg.dim);
        last.copy_range_from(0, &x, (l - 1) * self.cfg.dim, self.cfg.dim);
        let h = backend::rmsnorm(&last, &self.norm_f, 1, self.cfg.dim, 1e-6);
        backend::linear(&h, &self.tok_emb, 1, self.cfg.dim, self.cfg.vocab_size)
    }

    pub fn forward_step(&self, token: usize, cache: &mut [StaticKVCache]) -> Buf {
        let mut x = self.embed_tokens(&[token]);
        let mut v_first: Option<Buf> = None;
        for (idx, (blk, kv)) in self.blocks.iter().zip(cache.iter_mut()).enumerate() {
            let vf_ref = if self.cfg.use_v_res && idx > 0 {
                v_first.as_ref()
            } else {
                None
            };
            let (xn, vr) = blk.forward_ex(&x, 1, Some(kv), vf_ref);
            x = xn;
            if idx == 0 && self.cfg.use_v_res {
                v_first = Some(vr);
            }
        }
        let h = backend::rmsnorm(&x, &self.norm_f, 1, self.cfg.dim, 1e-6);
        backend::linear(&h, &self.tok_emb, 1, self.cfg.dim, self.cfg.vocab_size)
    }
}

// =============================================================================
// Project Galois: Recursive Strictly-Causal Lifting Stage
// =============================================================================

pub struct LiftingMLP {
    pub dim: usize,
    pub bottleneck: usize,
    pub norm: Buf,
    pub w1: Buf,
    pub w2: Buf,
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
    pub phase: usize, // default phase (0 or 1); overridden by outer_passes when > 1
    pub use_detail_mlp: bool,
    pub recycle_detail_ffn: bool,
    pub phase_init: Buf, // [dim] learnable x[-1] when effective phase == 1
    pub predict: LiftingMLP,
    pub update: LiftingMLP,
    pub detail_mlp: LiftingMLP,
    pub detail_norm: Buf,  // [dim] for Dual-Scale Coarse FFN Recycling
    pub detail_scale: Buf, // [dim] init 0.1 for Dual-Scale Coarse FFN Recycling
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
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        n_heads: usize,
        levels: &[usize],
        loops: &[usize],
        phase: usize,
        use_attn_gate: bool,
        use_detail_mlp: bool,
        recycle_detail_ffn: bool,
        coarse_scale_init: f32,
        even_gate_init: f32,
        rope_base: f32,
        rng: &mut Rng,
    ) -> Self {
        let n_loops = loops.first().copied().unwrap_or(1).max(1);
        let phase_init = rng.normal_buf(dim, 0.02);
        let predict = LiftingMLP::new(dim, rng);
        let update = LiftingMLP::new(dim, rng);
        let detail_mlp = LiftingMLP::new(dim, rng);
        let detail_norm = Buf::from_slice(&vec![1.0; dim]);
        let detail_scale = Buf::from_slice(&vec![0.1; dim]);
        let local_conv_w = rng.normal_buf(dim * 5, 0.02);
        let local_scale = Buf::from_slice(&vec![0.1; dim]);
        let even_bias = Buf::zeros(dim);
        let odd_bias = Buf::zeros(dim);
        let coarse_scale = Buf::from_slice(&vec![coarse_scale_init; dim]);
        let even_gate = Buf::from_slice(&vec![even_gate_init; dim]);

        let coarse_blocks = (0..levels[0])
            .map(|_| TransformerBlock::new(dim, n_heads, 2.5, None, rope_base, use_attn_gate, rng))
            .collect();
        let sub_stage = if levels.len() > 1 {
            let sub_loops = if loops.len() > 1 { &loops[1..] } else { &[] };
            Some(Box::new(Self::new(
                dim,
                n_heads,
                &levels[1..],
                sub_loops,
                0,
                use_attn_gate,
                use_detail_mlp,
                recycle_detail_ffn,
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
            phase,
            use_detail_mlp,
            recycle_detail_ffn,
            phase_init,
            predict,
            update,
            detail_mlp,
            detail_norm,
            detail_scale,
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
            + self
                .coarse_blocks
                .iter()
                .map(|b| b.num_params())
                .sum::<usize>();
        if self.use_detail_mlp {
            p += self.detail_mlp.num_params();
        }
        if self.recycle_detail_ffn {
            p += self.detail_norm.len() + self.detail_scale.len();
        }
        if let Some(sub) = &self.sub_stage {
            p += sub.num_params();
        }
        p
    }

    pub fn alloc_cache(&self, max_len: usize, eff_phase: usize) -> LiftingStageCache {
        let eff_max = max_len + eff_phase;
        let coarse_max = (eff_max + 1) / 2 + 4;
        let coarse_kvs = (0..self.n_loops * self.coarse_blocks.len())
            .map(|_| StaticKVCache::new(coarse_max, self.dim, None))
            .collect();
        let sub_cache = self
            .sub_stage
            .as_ref()
            .map(|s| Box::new(s.alloc_cache(coarse_max, 0)));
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

    fn process_detail(&self, detail: &Buf, rows: usize) -> Buf {
        if self.recycle_detail_ffn && !self.coarse_blocks.is_empty() {
            let blk = &self.coarse_blocks[0];
            let hd = backend::rmsnorm(detail, &self.detail_norm, rows, self.dim, 1e-6);
            let ab = backend::linear(&hd, &blk.w12, rows, self.dim, 2 * blk.hidden);
            let sw = backend::swiglu(&ab, rows, blk.hidden);
            let mlp = backend::linear(&sw, &blk.w3, rows, blk.hidden, self.dim);
            let zeros = Buf::zeros(mlp.len());
            let scaled = backend::scaled_diff(&mlp, &zeros, &self.detail_scale, rows, self.dim);
            backend::axpy(detail, &scaled, 1.0)
        } else if self.use_detail_mlp {
            let dm = self.detail_mlp.forward(detail, rows);
            backend::axpy(detail, &dm, 1.0)
        } else {
            let mut dc = Buf::uninit(detail.len());
            dc.copy_range_from(0, detail, 0, detail.len());
            dc
        }
    }

    fn forward_prefill_raw(
        &self,
        x_in: &Buf,
        seq_len: usize,
        mut cache: Option<&mut LiftingStageCache>,
    ) -> Buf {
        let d = self.dim;
        let conv_buf_opt = cache.as_mut().map(|c| &mut c.conv_buf);
        let x = backend::causal_conv5_prefill(
            x_in,
            &self.local_conv_w,
            &self.local_scale,
            conv_buf_opt,
            seq_len,
            d,
        );

        let n_pairs = seq_len / 2;
        let has_tail = (seq_len % 2) == 1;

        let (out_pairs, last_dc) = if n_pairs > 0 {
            let (x_even, x_odd) = backend::split_even_odd(&x, n_pairs, d);
            let (coarse, detail) = self.forward_lift(&x_even, &x_odd, n_pairs);

            let mut h_coarse = Buf::uninit(n_pairs * d);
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
                h_coarse = sub.forward_prefill_with_phase(&h_coarse, n_pairs, sub_c, 0);
            }

            let delta_c = backend::scaled_diff(&h_coarse, &coarse, &self.coarse_scale, n_pairs, d);
            let c_hat = backend::axpy(&coarse, &delta_c, 1.0);
            let u_d = self.update.forward(&detail, n_pairs);
            let xe_hat = backend::axpy(&c_hat, &u_d, -1.0);
            let p_e = self.predict.forward(&xe_hat, n_pairs);
            let detail_proc = self.process_detail(&detail, n_pairs);
            let x_odd_out = backend::axpy(&detail_proc, &p_e, 1.0);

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
            let mut ldc = Buf::uninit(d);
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
            let mut x_tail = Buf::uninit(d);
            x_tail.copy_range_from(0, &x, (seq_len - 1) * d, d);
            if let Some(c) = cache.as_mut() {
                c.pending_even.copy_range_from(0, &x_tail, 0, d);
            }
            let y_tail =
                backend::even_inject(&x_tail, &last_dc, &self.even_gate, &self.even_bias, d);
            match out_pairs {
                Some(op) => {
                    let mut full = Buf::uninit(seq_len * d);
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

    pub fn forward_prefill_with_phase(
        &self,
        x_in: &Buf,
        seq_len: usize,
        cache: Option<&mut LiftingStageCache>,
        eff_phase: usize,
    ) -> Buf {
        if eff_phase == 1 {
            let x_shifted =
                backend::prepend_token_batched(x_in, &self.phase_init, 1, seq_len, self.dim);
            let y_shifted = self.forward_prefill_raw(&x_shifted, seq_len + 1, cache);
            backend::slice_drop_first_batched(&y_shifted, None, 1, seq_len, self.dim)
        } else {
            self.forward_prefill_raw(x_in, seq_len, cache)
        }
    }

    fn forward_step_raw(&self, x_t: &Buf, cache: &mut LiftingStageCache) -> Buf {
        let d = self.dim;
        let x = backend::causal_conv5_step(
            x_t,
            &self.local_conv_w,
            &self.local_scale,
            &mut cache.conv_buf,
            d,
        );

        if (cache.step % 2) == 0 {
            cache.pending_even.copy_range_from(0, &x, 0, d);
            let y =
                backend::even_inject(&x, &cache.last_delta_c, &self.even_gate, &self.even_bias, d);
            cache.step += 1;
            return y;
        }

        let (coarse, detail) = self.forward_lift(&cache.pending_even, &x, 1);
        let mut h_coarse = Buf::uninit(d);
        h_coarse.copy_range_from(0, &coarse, 0, d);
        let n_blk = self.coarse_blocks.len();
        for lp in 0..self.n_loops {
            for (i, blk) in self.coarse_blocks.iter().enumerate() {
                h_coarse = blk.forward(&h_coarse, 1, Some(&mut cache.coarse_kvs[lp * n_blk + i]));
            }
        }
        if let Some(sub) = &self.sub_stage {
            h_coarse =
                sub.forward_step_with_phase(&h_coarse, cache.sub_cache.as_deref_mut().unwrap(), 0);
        }

        let delta_c = backend::scaled_diff(&h_coarse, &coarse, &self.coarse_scale, 1, d);
        cache.last_delta_c.copy_range_from(0, &delta_c, 0, d);
        let c_hat = backend::axpy(&coarse, &delta_c, 1.0);
        let u_d = self.update.forward(&detail, 1);
        let xe_hat = backend::axpy(&c_hat, &u_d, -1.0);
        let p_e = self.predict.forward(&xe_hat, 1);
        let detail_proc = self.process_detail(&detail, 1);
        let x_odd_out = backend::axpy(&detail_proc, &p_e, 1.0);
        cache.step += 1;
        backend::add_bias(&x_odd_out, &self.odd_bias, d)
    }

    pub fn forward_step_with_phase(
        &self,
        x_t: &Buf,
        cache: &mut LiftingStageCache,
        eff_phase: usize,
    ) -> Buf {
        if eff_phase == 1 && cache.step == 0 {
            let _ = self.forward_step_raw(&self.phase_init, cache);
        }
        self.forward_step_raw(x_t, cache)
    }
}

pub struct GaloisPassCache {
    pub entry: Vec<StaticKVCache>,
    pub liftings: Vec<LiftingStageCache>,
    pub exit: Vec<StaticKVCache>,
}

impl GaloisPassCache {
    pub fn active_bytes(&self) -> usize {
        self.entry.iter().map(|c| c.active_bytes()).sum::<usize>()
            + self
                .liftings
                .iter()
                .map(|c| c.active_bytes())
                .sum::<usize>()
            + self.exit.iter().map(|c| c.active_bytes()).sum::<usize>()
    }
}

pub struct GaloisCache {
    pub passes: Vec<GaloisPassCache>,
}

impl GaloisCache {
    pub fn active_bytes(&self) -> usize {
        self.passes.iter().map(|p| p.active_bytes()).sum()
    }
}

pub struct GaloisModel {
    pub cfg: ModelConfig,
    pub tok_emb: Buf,
    pub entry_blocks: Vec<TransformerBlock>,
    pub liftings: Vec<CausalLiftingStage>,
    pub exit_blocks: Vec<TransformerBlock>,
    pub norm_f: Buf,
    // Training-only Multi-Token Prediction (t+2) auxiliary head (0 inference cost!)
    pub mtp_norm: Buf,
    pub mtp_w: Buf, // [dim, dim]
}

impl GaloisModel {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let tok_emb = rng.normal_buf(cfg.vocab_size * cfg.dim, 0.02);
        let entry_blocks = (0..cfg.n_entry)
            .map(|_| {
                TransformerBlock::new(
                    cfg.dim,
                    cfg.n_heads,
                    2.5,
                    cfg.swa_window,
                    cfg.rope_base,
                    cfg.use_attn_gate,
                    &mut rng,
                )
            })
            .collect();
        let phases = if cfg.lifting_phases.is_empty() {
            vec![0]
        } else {
            cfg.lifting_phases.clone()
        };
        let liftings = phases
            .iter()
            .map(|&ph| {
                CausalLiftingStage::new(
                    cfg.dim,
                    cfg.n_heads,
                    &cfg.coarse_layers,
                    &cfg.coarse_loops,
                    ph,
                    cfg.use_attn_gate,
                    cfg.use_detail_mlp,
                    cfg.recycle_detail_ffn,
                    cfg.coarse_scale_init,
                    cfg.even_gate_init,
                    cfg.rope_base,
                    &mut rng,
                )
            })
            .collect();
        let exit_blocks = (0..cfg.n_exit)
            .map(|_| {
                TransformerBlock::new(
                    cfg.dim,
                    cfg.n_heads,
                    2.5,
                    cfg.swa_window,
                    cfg.rope_base,
                    cfg.use_attn_gate,
                    &mut rng,
                )
            })
            .collect();
        let norm_f = Buf::from_slice(&vec![1.0; cfg.dim]);
        let mtp_norm = Buf::from_slice(&vec![1.0; cfg.dim]);
        let mtp_w = rng.normal_buf(cfg.dim * cfg.dim, 0.02);
        Self {
            cfg,
            tok_emb,
            entry_blocks,
            liftings,
            exit_blocks,
            norm_f,
            mtp_norm,
            mtp_w,
        }
    }

    pub fn eff_phase(&self, pass_idx: usize, lift_idx: usize) -> usize {
        (self.liftings[lift_idx].phase + pass_idx) % 2
    }

    pub fn num_params(&self) -> usize {
        let mut p = self.tok_emb.len()
            + self
                .entry_blocks
                .iter()
                .map(|b| b.num_params())
                .sum::<usize>()
            + self.liftings.iter().map(|l| l.num_params()).sum::<usize>()
            + self
                .exit_blocks
                .iter()
                .map(|b| b.num_params())
                .sum::<usize>()
            + self.norm_f.len();
        if self.cfg.use_v_res {
            p += self.exit_blocks.len() * self.cfg.dim;
        }
        if self.cfg.outer_passes > 1 || self.liftings.iter().any(|l| l.phase == 1) {
            p += self.liftings.len() * self.cfg.dim; // phase_init
        }
        p
    }

    pub fn alloc_cache(&self, max_len: usize) -> GaloisCache {
        let n_passes = self.cfg.outer_passes.max(1);
        let passes = (0..n_passes)
            .map(|p_idx| GaloisPassCache {
                entry: self
                    .entry_blocks
                    .iter()
                    .map(|_| StaticKVCache::new(max_len, self.cfg.dim, self.cfg.swa_window))
                    .collect(),
                liftings: self
                    .liftings
                    .iter()
                    .enumerate()
                    .map(|(l_idx, l)| l.alloc_cache(max_len, self.eff_phase(p_idx, l_idx)))
                    .collect(),
                exit: self
                    .exit_blocks
                    .iter()
                    .map(|_| StaticKVCache::new(max_len, self.cfg.dim, self.cfg.swa_window))
                    .collect(),
            })
            .collect();
        GaloisCache { passes }
    }

    pub fn forward_full(&self, tokens: &[usize]) -> Buf {
        let l = tokens.len();
        let n_passes = self.cfg.outer_passes.max(1);
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, self.cfg.dim);
        for p_idx in 0..n_passes {
            let mut v_first: Option<Buf> = None;
            for (idx, blk) in self.entry_blocks.iter().enumerate() {
                let (xn, vr) = blk.forward_ex(&x, l, None, None);
                x = xn;
                if idx == 0 && self.cfg.use_v_res {
                    v_first = Some(vr);
                }
            }
            for (l_idx, lift) in self.liftings.iter().enumerate() {
                x = lift.forward_prefill_with_phase(&x, l, None, self.eff_phase(p_idx, l_idx));
            }
            for blk in &self.exit_blocks {
                x = blk.forward_ex(&x, l, None, v_first.as_ref()).0;
            }
        }
        let h = backend::rmsnorm(&x, &self.norm_f, l, self.cfg.dim, 1e-6);
        backend::linear(&h, &self.tok_emb, l, self.cfg.dim, self.cfg.vocab_size)
    }

    pub fn forward_prefill(&self, tokens: &[usize], cache: &mut GaloisCache) -> Buf {
        let l = tokens.len();
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, self.cfg.dim);
        for (p_idx, pc) in cache.passes.iter_mut().enumerate() {
            let mut v_first: Option<Buf> = None;
            for (idx, (blk, kv)) in self
                .entry_blocks
                .iter()
                .zip(pc.entry.iter_mut())
                .enumerate()
            {
                let (xn, vr) = blk.forward_ex(&x, l, Some(kv), None);
                x = xn;
                if idx == 0 && self.cfg.use_v_res {
                    v_first = Some(vr);
                }
            }
            for (l_idx, (lift, lc)) in self.liftings.iter().zip(pc.liftings.iter_mut()).enumerate()
            {
                x = lift.forward_prefill_with_phase(&x, l, Some(lc), self.eff_phase(p_idx, l_idx));
            }
            for (blk, kv) in self.exit_blocks.iter().zip(pc.exit.iter_mut()) {
                x = blk.forward_ex(&x, l, Some(kv), v_first.as_ref()).0;
            }
        }
        let mut last = Buf::uninit(self.cfg.dim);
        last.copy_range_from(0, &x, (l - 1) * self.cfg.dim, self.cfg.dim);
        let h = backend::rmsnorm(&last, &self.norm_f, 1, self.cfg.dim, 1e-6);
        backend::linear(&h, &self.tok_emb, 1, self.cfg.dim, self.cfg.vocab_size)
    }

    pub fn forward_step(&self, token: usize, cache: &mut GaloisCache) -> Buf {
        let mut x = backend::embed_lookup(&self.tok_emb, &[token], self.cfg.dim);
        for (p_idx, pc) in cache.passes.iter_mut().enumerate() {
            let mut v_first: Option<Buf> = None;
            for (idx, (blk, kv)) in self
                .entry_blocks
                .iter()
                .zip(pc.entry.iter_mut())
                .enumerate()
            {
                let (xn, vr) = blk.forward_ex(&x, 1, Some(kv), None);
                x = xn;
                if idx == 0 && self.cfg.use_v_res {
                    v_first = Some(vr);
                }
            }
            for (l_idx, (lift, lc)) in self.liftings.iter().zip(pc.liftings.iter_mut()).enumerate()
            {
                x = lift.forward_step_with_phase(&x, lc, self.eff_phase(p_idx, l_idx));
            }
            for (blk, kv) in self.exit_blocks.iter().zip(pc.exit.iter_mut()) {
                x = blk.forward_ex(&x, 1, Some(kv), v_first.as_ref()).0;
            }
        }
        let h = backend::rmsnorm(&x, &self.norm_f, 1, self.cfg.dim, 1e-6);
        backend::linear(&h, &self.tok_emb, 1, self.cfg.dim, self.cfg.vocab_size)
    }
}
