//! Composable Orthogonal Token-Mixer x Channel-Mixer (FFN-Replacement) 4-Axis Arena.
//!
//! Supports ALL 2^3 - 1 = 7 non-empty combinations of {Looped FFN, Shared Block-MoE, Block-PKM}
//! plus Baseline `relu2` and `pkm_hybrid` (`1d ReLU^2 + Block-PKM`), all strictly Iso-Param (~8*d^2/layer):
//!   - `relu2`            : 4d Dense ReLU^2 (baseline)
//!   - `looped_ffn`       : 2d Looped FFN x2 (0.5x FFN params)
//!   - `shared_moe`       : Cross-Layer Shared 16-Expert Block-MoE (Top-2, Aux-Loss-Free)
//!   - `block_pkm`        : 32x32=1024-slot Block Product-Key Memory (Top-8, 4x LR)
//!   - `pkm_hybrid`       : 1d Dense ReLU^2 (2d^2) + Block-PKM (6d^2)
//!   - `looped+pkm`       : 1d Looped FFN x2 (2d^2) + Block-PKM (6d^2)
//!   - `looped+moe`       : 2d Looped FFN x2 (4d^2) + Shared MoE (4d^2)
//!   - `moe+pkm`          : Shared MoE (4d^2) + Block-PKM (4d^2)
//!   - `looped+moe+pkm`   : 1d Looped FFN x2 (2d^2) + Shared MoE (2d^2) + Block-PKM (4d^2)

use crate::backend::{self, Buf};
use crate::model::{ModelConfig, Rng};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    FullCausal,
    GatedDsca,
    LiftingDsca,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    Relu2,
    SharedMoe,
    LoopedFfn,
    BlockPkm,
    PkmHybrid,
    LoopedPkm,
    LoopedMoe,
    MoePkm,
    LoopedMoePkm,
    Clifford,
    Engram,
    EngramV2,
    Bit2Wide,
    Bit2Wide12,
    EngramBit2,
}

impl FfnKind {
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "relu2" => Some(Self::Relu2),
            "shared_moe" | "moe" => Some(Self::SharedMoe),
            "looped_ffn" | "looped" => Some(Self::LoopedFfn),
            "block_pkm" | "pkm" => Some(Self::BlockPkm),
            "pkm_hybrid" => Some(Self::PkmHybrid),
            "looped+pkm" | "looped_ffn+block_pkm" => Some(Self::LoopedPkm),
            "looped+moe" | "looped_ffn+shared_moe" => Some(Self::LoopedMoe),
            "moe+pkm" | "shared_moe+block_pkm" => Some(Self::MoePkm),
            "looped+moe+pkm" | "looped_ffn+shared_moe+block_pkm" => Some(Self::LoopedMoePkm),
            "clifford" => Some(Self::Clifford),
            "engram" => Some(Self::Engram),
            "engram_v2" => Some(Self::EngramV2),
            "bit2_wide" => Some(Self::Bit2Wide),
            "bit2_12d" => Some(Self::Bit2Wide12),
            "engram_bit2" | "engram+bit2" => Some(Self::EngramBit2),
            _ => None,
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Relu2 => "relu2",
            Self::SharedMoe => "shared_moe",
            Self::LoopedFfn => "looped_ffn",
            Self::BlockPkm => "block_pkm",
            Self::PkmHybrid => "pkm_hybrid",
            Self::LoopedPkm => "looped+pkm",
            Self::LoopedMoe => "looped+moe",
            Self::MoePkm => "moe+pkm",
            Self::LoopedMoePkm => "looped+moe+pkm",
            Self::Clifford => "clifford",
            Self::Engram => "engram",
            Self::EngramV2 => "engram_v2",
            Self::Bit2Wide => "bit2_wide",
            Self::Bit2Wide12 => "bit2_12d",
            Self::EngramBit2 => "engram_bit2",
        }
    }
}

const MOE_EXPERTS: usize = 16;
const PKM_M: usize = 32; // 32 x 32 = 1024 slots

fn engram_shape(dim: usize, is_v2: bool) -> (usize, usize, usize) {
    // Returns (n_slots, n_heads, head_dim) -> total_dim = n_heads * head_dim
    if is_v2 && dim >= 768 {
        (131072, 4, 48) // 25.17M table params, total_dim = 192 -> exact ~101M Iso-Param at d=768, L=12!
    } else if is_v2 {
        (65536, 4, 32)  // 8.39M table params, total_dim = 128 -> exact ~38.1M Iso-Param at d=512, L=8!
    } else {
        (65536, 2, 64)  // 8.39M table params, total_dim = 128
    }
}

#[derive(Clone, Copy, Debug)]
struct FfnSpec {
    dense_w: usize,   // 0, d, 2*d, 4*d, or 8*d
    dense_bit2: bool, // 2-bit STE quantization on dense_w
    looped_w: usize,  // 0, d, or 2*d
    moe_d_e: usize,   // 0 or multiple of 64 (shared bank across all L layers)
    pkm_rank: usize,  // 0, 2, 3, 4, ...
    clifford_w: usize,// 0 or 2*d
    use_engram: bool, // shared N-gram hash memory injected per layer
    engram_v2: bool,  // 4-head multi-hash (2x bigram + trigram + skip-bigram) + context cosine gate
}

impl FfnSpec {
    fn from_kind(kind: FfnKind, dim: usize, n_layers: usize) -> Self {
        let moe_de_for_d2 = |d2_units: usize| -> usize {
            let raw = (d2_units * n_layers * dim) / (2 * MOE_EXPERTS);
            ((raw + 63) / 64).max(1) * 64
        };
        let pkm_r_for_d2 = |d2_units: usize| -> usize {
            ((d2_units * dim) / (PKM_M * PKM_M)).max(2)
        };
        let mut s = Self {
            dense_w: 0, dense_bit2: false, looped_w: 0, moe_d_e: 0,
            pkm_rank: 0, clifford_w: 0, use_engram: false, engram_v2: false,
        };
        match kind {
            FfnKind::Relu2 => s.dense_w = 4 * dim,
            FfnKind::LoopedFfn => s.looped_w = 2 * dim,
            FfnKind::SharedMoe => s.moe_d_e = moe_de_for_d2(8),
            FfnKind::BlockPkm => s.pkm_rank = pkm_r_for_d2(8),
            FfnKind::PkmHybrid => { s.dense_w = dim; s.pkm_rank = pkm_r_for_d2(6); }
            FfnKind::LoopedPkm => { s.looped_w = dim; s.pkm_rank = pkm_r_for_d2(6); }
            FfnKind::LoopedMoe => { s.looped_w = 2 * dim; s.moe_d_e = moe_de_for_d2(4); }
            FfnKind::MoePkm => { s.moe_d_e = moe_de_for_d2(4); s.pkm_rank = pkm_r_for_d2(4); }
            FfnKind::LoopedMoePkm => { s.looped_w = dim; s.moe_d_e = moe_de_for_d2(2); s.pkm_rank = pkm_r_for_d2(4); }
            FfnKind::Clifford => s.clifford_w = 2 * dim,
            FfnKind::Engram => { s.dense_w = 2 * dim; s.use_engram = true; }
            FfnKind::EngramV2 => { s.dense_w = 2 * dim; s.use_engram = true; s.engram_v2 = true; }
            FfnKind::Bit2Wide => { s.dense_w = 8 * dim; s.dense_bit2 = true; }
            FfnKind::Bit2Wide12 => { s.dense_w = 12 * dim; s.dense_bit2 = true; }
            FfnKind::EngramBit2 => { s.dense_w = 4 * dim; s.dense_bit2 = true; s.use_engram = true; }
        }
        s
    }
}

struct Opt2D {
    m: Buf,
    v: Buf,
    rows: usize,
    cols: usize,
    use_normuon: bool,
}

impl Opt2D {
    fn new(rows: usize, cols: usize, use_normuon: bool) -> Self {
        let m = Buf::zeros(rows * cols);
        let v = Buf::zeros(if use_normuon { rows } else { rows * cols });
        Self { m, v, rows, cols, use_normuon }
    }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, step: usize, gscale: f32) {
        if self.use_normuon {
            backend::normuon_step(p, g, &mut self.m, &mut self.v, self.rows, self.cols, lr * 6.0, wd, step, gscale);
        } else {
            backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, step, gscale);
        }
    }
    fn push_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) { out.push(&self.m); out.push(&self.v); }
    fn push_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) { out.push(&mut self.m); out.push(&mut self.v); }
}

struct Opt1D {
    m: Buf,
    v: Buf,
}

impl Opt1D {
    fn new(len: usize) -> Self { Self { m: Buf::zeros(len), v: Buf::zeros(len) } }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, step: usize, gscale: f32) {
        backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, step, gscale);
    }
    fn push_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) { out.push(&self.m); out.push(&self.v); }
    fn push_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) { out.push(&mut self.m); out.push(&mut self.v); }
}

// =============================================================================
// Cross-Layer Shared MoE Bank (16 Experts)
// =============================================================================

struct MoeBank {
    d_e: usize,
    w1: Vec<Buf>, // E x [d_e, d]
    w2: Vec<Buf>, // E x [d, d_e]
}

struct MoeBankGrads {
    w1: Vec<Buf>,
    w2: Vec<Buf>,
}

struct MoeBankOpt {
    w1: Vec<Opt2D>,
    w2: Vec<Opt2D>,
}

impl MoeBank {
    fn new(dim: usize, d_e: usize, n_layers: usize, rng: &mut Rng) -> Self {
        let mut w1 = Vec::with_capacity(MOE_EXPERTS);
        let mut w2 = Vec::with_capacity(MOE_EXPERTS);
        for _ in 0..MOE_EXPERTS {
            w1.push(rng.normal_buf(d_e * dim, 0.02));
            w2.push(rng.normal_buf(dim * d_e, 0.02 / (2.0 * n_layers as f32).sqrt()));
        }
        Self { d_e, w1, w2 }
    }
    fn num_params(&self) -> usize {
        self.w1.iter().map(|b| b.len()).sum::<usize>() + self.w2.iter().map(|b| b.len()).sum::<usize>()
    }
}

impl MoeBankGrads {
    fn zeros_like(b: &MoeBank) -> Self {
        Self {
            w1: b.w1.iter().map(|x| Buf::zeros(x.len())).collect(),
            w2: b.w2.iter().map(|x| Buf::zeros(x.len())).collect(),
        }
    }
    fn zero_fill(&mut self) {
        for x in &mut self.w1 { x.zero_fill(); }
        for x in &mut self.w2 { x.zero_fill(); }
    }
}

impl MoeBankOpt {
    fn new(b: &MoeBank, dim: usize, use_normuon: bool) -> Self {
        Self {
            w1: (0..MOE_EXPERTS).map(|_| Opt2D::new(b.d_e, dim, use_normuon)).collect(),
            w2: (0..MOE_EXPERTS).map(|_| Opt2D::new(dim, b.d_e, use_normuon)).collect(),
        }
    }
    fn step(&mut self, b: &mut MoeBank, g: &MoeBankGrads, lr: f32, wd: f32, s: usize, eff: f32) {
        for e in 0..MOE_EXPERTS {
            self.w1[e].step(&mut b.w1[e], &g.w1[e], lr, wd, s, eff);
            self.w2[e].step(&mut b.w2[e], &g.w2[e], lr, wd, s, eff);
        }
    }
}

// =============================================================================
// Per-Layer Block, Grads, Opt, Tape
// =============================================================================

struct GridBlock {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    swa_window: usize,
    blk_sz: usize,
    attn_kind: AttnKind,
    spec: FfnSpec,

    // Attention
    norm1: Buf,
    qkv_w: Buf,
    q_norm: Buf,
    k_norm: Buf,
    v_res_alpha: Buf,
    lift_w: Buf,
    lift_pos: Buf,
    lift_gamma: Buf,
    gate_loc_w: Buf,
    gate_glb_w: Buf,
    out_proj_w: Buf,

    // Channel Mixer (composable!)
    norm2: Buf,
    // Dense or Looped FFN weights (mutually exclusive in spec)
    w1: Buf,
    w2: Buf,
    // Looped FiLM + gates
    film_g0: Buf,
    film_b0: Buf,
    gate0: Buf,
    film_g1: Buf,
    film_b1: Buf,
    gate1: Buf,
    // SharedMoE layer-private router
    router_w: Buf,
    router_bias: Vec<f32>,
    moe_scale: Buf,
    // Block-PKM
    k1_w: Buf,
    k2_w: Buf,
    u_w: Buf,
    val_bank: Buf,
    // Engram per-layer projection & gate
    engram_proj: Buf,
    engram_gate: Buf,
}

impl GridBlock {
    fn new(
        dim: usize, n_heads: usize, swa_window: usize, blk_sz: usize,
        attn_kind: AttnKind, spec: FfnSpec, rng: &mut Rng,
    ) -> Self {
        let head_dim = dim / n_heads;
        let (w1, w2) = if spec.clifford_w > 0 {
            (rng.normal_buf(2 * spec.clifford_w * dim, 0.02), rng.normal_buf(dim * spec.clifford_w, 0.02))
        } else {
            let mlp_w = spec.dense_w.max(spec.looped_w);
            if mlp_w > 0 {
                (rng.normal_buf(mlp_w * dim, 0.02), rng.normal_buf(dim * mlp_w, 0.02))
            } else {
                (Buf::zeros(1), Buf::zeros(1))
            }
        };
        let (film_g0, film_b0, gate0, film_g1, film_b1, gate1) = if spec.looped_w > 0 {
            (
                Buf::from_slice(&vec![1.0; dim]), Buf::zeros(dim), Buf::from_slice(&vec![0.5; dim]),
                Buf::from_slice(&vec![1.0; dim]), Buf::zeros(dim), Buf::from_slice(&vec![0.5; dim]),
            )
        } else {
            (Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1))
        };
        let (router_w, moe_scale) = if spec.moe_d_e > 0 {
            (rng.normal_buf(MOE_EXPERTS * dim, 0.02), Buf::from_slice(&vec![1.0; dim]))
        } else {
            (Buf::zeros(1), Buf::zeros(1))
        };
        let (k1_w, k2_w, u_w, val_bank) = if spec.pkm_rank > 0 {
            let half = dim / 2;
            (
                rng.normal_buf(PKM_M * half, 1.0 / (half as f32).sqrt()),
                rng.normal_buf(PKM_M * half, 1.0 / (half as f32).sqrt()),
                rng.normal_buf(spec.pkm_rank * dim, 1.0 / (dim as f32).sqrt()),
                rng.normal_buf(PKM_M * PKM_M * spec.pkm_rank * dim, 0.02 / (spec.pkm_rank as f32).sqrt()),
            )
        } else {
            (Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1))
        };
        let (gate_loc_w, gate_glb_w) = if attn_kind != AttnKind::FullCausal {
            (rng.normal_buf(n_heads * dim, 0.02), rng.normal_buf(n_heads * dim, 0.02))
        } else {
            (Buf::zeros(1), Buf::zeros(1))
        };
        let (lift_w, lift_pos, lift_gamma) = if attn_kind == AttnKind::LiftingDsca {
            (Buf::zeros(n_heads * head_dim), Buf::zeros(n_heads * blk_sz), Buf::zeros(n_heads * head_dim))
        } else {
            (Buf::zeros(1), Buf::zeros(1), Buf::zeros(1))
        };

        let (engram_proj, engram_gate) = if spec.use_engram {
            let (_, nh, hd) = engram_shape(dim, spec.engram_v2);
            (rng.normal_buf(dim * (nh * hd), 0.02), Buf::from_slice(&vec![0.25; dim]))
        } else {
            (Buf::zeros(1), Buf::zeros(1))
        };

        Self {
            dim, n_heads, head_dim, swa_window, blk_sz, attn_kind, spec,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, 0.02),
            q_norm: Buf::from_slice(&vec![1.0; head_dim]),
            k_norm: Buf::from_slice(&vec![1.0; head_dim]),
            v_res_alpha: Buf::from_slice(&vec![0.1; dim]),
            lift_w, lift_pos, lift_gamma, gate_loc_w, gate_glb_w,
            out_proj_w: rng.normal_buf(dim * dim, 0.02),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1, w2, film_g0, film_b0, gate0, film_g1, film_b1, gate1,
            router_w, router_bias: vec![0.0; MOE_EXPERTS], moe_scale,
            k1_w, k2_w, u_w, val_bank, engram_proj, engram_gate,
        }
    }

    fn num_params(&self) -> usize {
        let mut p = self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.v_res_alpha.len() + self.out_proj_w.len() + self.norm2.len();
        if self.attn_kind != AttnKind::FullCausal {
            p += self.gate_loc_w.len() + self.gate_glb_w.len();
        }
        if self.attn_kind == AttnKind::LiftingDsca {
            p += self.lift_w.len() + self.lift_pos.len() + self.lift_gamma.len();
        }
        if self.spec.dense_w > 0 || self.spec.looped_w > 0 || self.spec.clifford_w > 0 {
            p += self.w1.len() + self.w2.len();
        }
        if self.spec.looped_w > 0 {
            p += self.film_g0.len() + self.film_b0.len() + self.gate0.len()
                + self.film_g1.len() + self.film_b1.len() + self.gate1.len();
        }
        if self.spec.moe_d_e > 0 {
            p += self.router_w.len() + self.moe_scale.len();
        }
        if self.spec.pkm_rank > 0 {
            p += self.k1_w.len() + self.k2_w.len() + self.u_w.len() + self.val_bank.len();
        }
        if self.spec.use_engram {
            p += self.engram_proj.len() + self.engram_gate.len();
        }
        p
    }
}

struct GridGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    lift_w: Buf, lift_pos: Buf, lift_gamma: Buf, gate_loc_w: Buf, gate_glb_w: Buf, out_proj_w: Buf,
    norm2: Buf, w1: Buf, w2: Buf,
    film_g0: Buf, film_b0: Buf, gate0: Buf, film_g1: Buf, film_b1: Buf, gate1: Buf,
    router_w: Buf, moe_scale: Buf,
    k1_w: Buf, k2_w: Buf, u_w: Buf, val_bank: Buf,
    engram_proj: Buf, engram_gate: Buf,
}

impl GridGrads {
    fn zeros_like(b: &GridBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
            lift_w: Buf::zeros(b.lift_w.len()), lift_pos: Buf::zeros(b.lift_pos.len()),
            lift_gamma: Buf::zeros(b.lift_gamma.len()),
            gate_loc_w: Buf::zeros(b.gate_loc_w.len()), gate_glb_w: Buf::zeros(b.gate_glb_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()), w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
            film_g0: Buf::zeros(b.film_g0.len()), film_b0: Buf::zeros(b.film_b0.len()), gate0: Buf::zeros(b.gate0.len()),
            film_g1: Buf::zeros(b.film_g1.len()), film_b1: Buf::zeros(b.film_b1.len()), gate1: Buf::zeros(b.gate1.len()),
            router_w: Buf::zeros(b.router_w.len()), moe_scale: Buf::zeros(b.moe_scale.len()),
            k1_w: Buf::zeros(b.k1_w.len()), k2_w: Buf::zeros(b.k2_w.len()),
            u_w: Buf::zeros(b.u_w.len()), val_bank: Buf::zeros(b.val_bank.len()),
            engram_proj: Buf::zeros(b.engram_proj.len()), engram_gate: Buf::zeros(b.engram_gate.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.v_res_alpha.zero_fill(); self.lift_w.zero_fill(); self.lift_pos.zero_fill(); self.lift_gamma.zero_fill();
        self.gate_loc_w.zero_fill(); self.gate_glb_w.zero_fill(); self.out_proj_w.zero_fill();
        self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
        self.film_g0.zero_fill(); self.film_b0.zero_fill(); self.gate0.zero_fill();
        self.film_g1.zero_fill(); self.film_b1.zero_fill(); self.gate1.zero_fill();
        self.router_w.zero_fill(); self.moe_scale.zero_fill();
        self.k1_w.zero_fill(); self.k2_w.zero_fill(); self.u_w.zero_fill(); self.val_bank.zero_fill();
        self.engram_proj.zero_fill(); self.engram_gate.zero_fill();
    }
}

struct GridOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, v_res_alpha: Opt1D,
    lift_w: Opt1D, lift_pos: Opt1D, lift_gamma: Opt1D, gate_loc_w: Opt1D, gate_glb_w: Opt1D, out_proj_w: Opt2D,
    norm2: Opt1D, w1: Opt2D, w2: Opt2D,
    film_g0: Opt1D, film_b0: Opt1D, gate0: Opt1D, film_g1: Opt1D, film_b1: Opt1D, gate1: Opt1D,
    router_w: Opt1D, moe_scale: Opt1D,
    k1_w: Opt1D, k2_w: Opt1D, u_w: Opt1D, val_bank: Opt1D,
    engram_proj: Opt2D, engram_gate: Opt1D,
}

impl GridOpt {
    fn new(b: &GridBlock, use_normuon: bool) -> Self {
        let d = b.dim;
        let (w1_r, w1_c, w2_r, w2_c, use_w) = if b.spec.clifford_w > 0 {
            (2 * b.spec.clifford_w, d, d, b.spec.clifford_w, use_normuon)
        } else {
            let mlp_w = b.spec.dense_w.max(b.spec.looped_w);
            if mlp_w > 0 { (mlp_w, d, d, mlp_w, use_normuon) } else { (1, 1, 1, 1, false) }
        };
        let (ep_r, ep_c, ep_nm) = if b.spec.use_engram {
            let (_, nh, hd) = engram_shape(d, b.spec.engram_v2);
            (d, nh * hd, use_normuon)
        } else { (1, 1, false) };
        Self {
            norm1: Opt1D::new(b.norm1.len()), qkv_w: Opt2D::new(3 * d, d, use_normuon),
            q_norm: Opt1D::new(b.q_norm.len()), k_norm: Opt1D::new(b.k_norm.len()),
            v_res_alpha: Opt1D::new(b.v_res_alpha.len()),
            lift_w: Opt1D::new(b.lift_w.len()), lift_pos: Opt1D::new(b.lift_pos.len()),
            lift_gamma: Opt1D::new(b.lift_gamma.len()),
            gate_loc_w: Opt1D::new(b.gate_loc_w.len()), gate_glb_w: Opt1D::new(b.gate_glb_w.len()),
            out_proj_w: Opt2D::new(d, d, use_normuon),
            norm2: Opt1D::new(b.norm2.len()),
            w1: Opt2D::new(w1_r, w1_c, use_w), w2: Opt2D::new(w2_r, w2_c, use_w),
            film_g0: Opt1D::new(b.film_g0.len()), film_b0: Opt1D::new(b.film_b0.len()), gate0: Opt1D::new(b.gate0.len()),
            film_g1: Opt1D::new(b.film_g1.len()), film_b1: Opt1D::new(b.film_b1.len()), gate1: Opt1D::new(b.gate1.len()),
            router_w: Opt1D::new(b.router_w.len()), moe_scale: Opt1D::new(b.moe_scale.len()),
            k1_w: Opt1D::new(b.k1_w.len()), k2_w: Opt1D::new(b.k2_w.len()),
            u_w: Opt1D::new(b.u_w.len()), val_bank: Opt1D::new(b.val_bank.len()),
            engram_proj: Opt2D::new(ep_r, ep_c, ep_nm), engram_gate: Opt1D::new(b.engram_gate.len()),
        }
    }
    fn step(&mut self, b: &mut GridBlock, g: &GridGrads, lr: f32, wd: f32, s: usize, eff: f32) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.v_res_alpha.step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
        if b.attn_kind != AttnKind::FullCausal {
            self.gate_loc_w.step(&mut b.gate_loc_w, &g.gate_loc_w, lr, wd, s, eff);
            self.gate_glb_w.step(&mut b.gate_glb_w, &g.gate_glb_w, lr, wd, s, eff);
        }
        if b.attn_kind == AttnKind::LiftingDsca {
            self.lift_w.step(&mut b.lift_w, &g.lift_w, lr, 0.0, s, eff);
            self.lift_pos.step(&mut b.lift_pos, &g.lift_pos, lr, 0.0, s, eff);
            self.lift_gamma.step(&mut b.lift_gamma, &g.lift_gamma, lr, 0.0, s, eff);
        }
        self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if b.spec.dense_w > 0 || b.spec.looped_w > 0 || b.spec.clifford_w > 0 {
            self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
            self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
        }
        if b.spec.looped_w > 0 {
            self.film_g0.step(&mut b.film_g0, &g.film_g0, lr, 0.0, s, eff);
            self.film_b0.step(&mut b.film_b0, &g.film_b0, lr, 0.0, s, eff);
            self.gate0.step(&mut b.gate0, &g.gate0, lr, 0.0, s, eff);
            self.film_g1.step(&mut b.film_g1, &g.film_g1, lr, 0.0, s, eff);
            self.film_b1.step(&mut b.film_b1, &g.film_b1, lr, 0.0, s, eff);
            self.gate1.step(&mut b.gate1, &g.gate1, lr, 0.0, s, eff);
        }
        if b.spec.moe_d_e > 0 {
            self.router_w.step(&mut b.router_w, &g.router_w, lr, wd, s, eff);
            self.moe_scale.step(&mut b.moe_scale, &g.moe_scale, lr, 0.0, s, eff);
        }
        if b.spec.pkm_rank > 0 {
            self.k1_w.step(&mut b.k1_w, &g.k1_w, lr * 2.0, wd, s, eff);
            self.k2_w.step(&mut b.k2_w, &g.k2_w, lr * 2.0, wd, s, eff);
            self.u_w.step(&mut b.u_w, &g.u_w, lr * 2.0, wd, s, eff);
            self.val_bank.step(&mut b.val_bank, &g.val_bank, lr * 4.0, 0.0, s, eff);
        }
        if b.spec.use_engram {
            self.engram_proj.step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff);
            self.engram_gate.step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
        }
    }
}

struct MoeBranchTape {
    pairs: Vec<(usize, usize, f32, f32)>,
    tok_ids: Vec<i32>,
    tok_wts: Vec<f32>,
    slot_refs: Vec<(usize, u8)>,
    offs: Vec<i32>,
    ffn_out: Buf,
}

struct LoopedBranchTape {
    u0: Buf,
    o0: Buf,
    cur1: Buf,
    u1: Buf,
    o1: Buf,
}

struct PkmBranchTape {
    u: Buf,
    pkm_idx: Buf,
    pkm_w: Buf,
}

struct GridTape {
    batch: usize,
    seq_len: usize,
    x: Buf,
    h1: Buf,
    q_raw: Buf,
    k_raw: Buf,
    v_raw: Buf,
    v_eff: Buf,
    q_rot: Buf,
    k_rot: Buf,
    o_swa: Buf,
    lse_swa: Buf,
    kb: Option<Buf>,
    vb: Option<Buf>,
    pi_lift: Option<Buf>,
    o_lm: Option<Buf>,
    lse_lm: Option<Buf>,
    gloc: Option<Buf>,
    gglb: Option<Buf>,
    attn_out: Buf,
    x1: Buf,
    h2: Buf,
    dense_u: Option<Buf>,
    looped: Option<LoopedBranchTape>,
    moe: Option<MoeBranchTape>,
    pkm: Option<PkmBranchTape>,
    cliff_uv: Option<(Buf, Buf)>,
    engram_out: Option<Buf>,
}

struct EngramTables {
    tables: Vec<Buf>,
    n_slots: usize,
    head_dim: usize,
    is_v2: bool,
}

struct EngramGrads {
    tables: Vec<Buf>,
}

struct EngramOpt {
    tables: Vec<Opt1D>,
}

fn hash_engram_ids(tokens: &[usize], batch: usize, seq_len: usize, n_slots: usize, is_v2: bool) -> Vec<Vec<i32>> {
    let rows = batch * seq_len;
    let mask = (n_slots - 1) as u64;
    if !is_v2 {
        let mut bi = Vec::with_capacity(rows);
        let mut tri = Vec::with_capacity(rows);
        for b in 0..batch {
            let base = b * seq_len;
            for t in 0..seq_len {
                let t0 = tokens[base + t] as u64;
                let t1 = if t >= 1 { tokens[base + t - 1] as u64 } else { 0x9E37_79B9u64 };
                let t2 = if t >= 2 { tokens[base + t - 2] as u64 } else { 0xBF58_476Du64 };
                let h2 = (t1.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let h3 = (t2.wrapping_mul(0x94D0_49BB_1331_11EB) ^ t1.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
                bi.push(((h2 >> 16) & mask) as i32);
                tri.push(((h3 >> 16) & mask) as i32);
            }
        }
        vec![bi, tri]
    } else {
        let mut bi_a = Vec::with_capacity(rows);
        let mut bi_b = Vec::with_capacity(rows);
        let mut tri = Vec::with_capacity(rows);
        let mut skip = Vec::with_capacity(rows);
        for b in 0..batch {
            let base = b * seq_len;
            for t in 0..seq_len {
                let t0 = tokens[base + t] as u64;
                let t1 = if t >= 1 { tokens[base + t - 1] as u64 } else { 0x9E37_79B9u64 };
                let t2 = if t >= 2 { tokens[base + t - 2] as u64 } else { 0xBF58_476Du64 };
                let ha = (t1.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let hb = (t1.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ t0.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let h3 = (t2.wrapping_mul(0x94D0_49BB_1331_11EB) ^ t1.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
                let hs = (t2.wrapping_mul(0xA076_1D64_78BD_642F) ^ t0.wrapping_mul(0xE703_7ED1_A0B4_28DB)).wrapping_mul(0x8EBC_6AF0_9C88_C6E3);
                bi_a.push(((ha >> 16) & mask) as i32);
                bi_b.push(((hb >> 16) & mask) as i32);
                tri.push(((h3 >> 16) & mask) as i32);
                skip.push(((hs >> 16) & mask) as i32);
            }
        }
        vec![bi_a, bi_b, tri, skip]
    }
}

fn gather_engram_raw(eg: &EngramTables, ids: &[Vec<i32>], rows: usize) -> Buf {
    if !eg.is_v2 {
        let e0 = backend::gather_rows(&eg.tables[0], &ids[0], eg.head_dim);
        let e1 = backend::gather_rows(&eg.tables[1], &ids[1], eg.head_dim);
        backend::concat_halves(&e0, &e1, rows, eg.head_dim)
    } else {
        let e0 = backend::gather_rows(&eg.tables[0], &ids[0], eg.head_dim);
        let e1 = backend::gather_rows(&eg.tables[1], &ids[1], eg.head_dim);
        let e2 = backend::gather_rows(&eg.tables[2], &ids[2], eg.head_dim);
        let e3 = backend::gather_rows(&eg.tables[3], &ids[3], eg.head_dim);
        let a = backend::concat_halves(&e0, &e1, rows, eg.head_dim);
        let b = backend::concat_halves(&e2, &e3, rows, eg.head_dim);
        backend::concat_halves(&a, &b, rows, 2 * eg.head_dim)
    }
}

fn scatter_engram_grads(geg: &mut EngramGrads, ids: &[Vec<i32>], de_raw: &Buf, rows: usize, head_dim: usize, is_v2: bool) {
    if !is_v2 {
        let (d0, d1) = backend::split_halves(de_raw, rows, head_dim);
        backend::scatter_add_rows(&d0, &ids[0], &mut geg.tables[0], head_dim);
        backend::scatter_add_rows(&d1, &ids[1], &mut geg.tables[1], head_dim);
    } else {
        let (da, db) = backend::split_halves(de_raw, rows, 2 * head_dim);
        let (d0, d1) = backend::split_halves(&da, rows, head_dim);
        let (d2, d3) = backend::split_halves(&db, rows, head_dim);
        backend::scatter_add_rows(&d0, &ids[0], &mut geg.tables[0], head_dim);
        backend::scatter_add_rows(&d1, &ids[1], &mut geg.tables[1], head_dim);
        backend::scatter_add_rows(&d2, &ids[2], &mut geg.tables[2], head_dim);
        backend::scatter_add_rows(&d3, &ids[3], &mut geg.tables[3], head_dim);
    }
}

pub struct FfnGridTrainer {
    pub cfg: ModelConfig,
    pub tok_emb: Buf,
    pub w_tail: Buf,
    pub p_tail: Buf,
    pub tok_to_rank: Vec<usize>,
    blocks: Vec<GridBlock>,
    moe_bank: Option<MoeBank>,
    engram: Option<EngramTables>,
    norm_f: Buf,
    g_emb: Buf,
    g_w_tail: Buf,
    g_p_tail: Buf,
    g_blocks: Vec<GridGrads>,
    g_moe_bank: Option<MoeBankGrads>,
    g_engram: Option<EngramGrads>,
    g_norm_f: Buf,
    opt_emb: Opt1D,
    opt_w_tail: Opt1D,
    opt_p_tail: Opt1D,
    opt_blocks: Vec<GridOpt>,
    opt_moe_bank: Option<MoeBankOpt>,
    opt_engram: Option<EngramOpt>,
    opt_norm_f: Opt1D,
    pub step_count: usize,
}

impl FfnGridTrainer {
    pub fn new(cfg: ModelConfig, seed: u64, tok_to_rank: Vec<usize>, attn_kind: AttnKind, ffn_kind: FfnKind) -> Self {
        let mut rng = Rng::new(seed);
        let spec = FfnSpec::from_kind(ffn_kind, cfg.dim, cfg.n_layers);
        let (tok_emb, w_tail, p_tail) = if cfg.adaptive_head > 0 {
            let vh = cfg.adaptive_head;
            let vt = cfg.vocab_size - vh;
            let rt = cfg.tail_rank.max(64);
            (
                rng.normal_buf((vh + 1) * cfg.dim, 0.02),
                rng.normal_buf(vt * rt, 0.02),
                rng.normal_buf(cfg.dim * rt, 0.02),
            )
        } else {
            (rng.normal_buf(cfg.vocab_size * cfg.dim, 0.02), Buf::zeros(1), Buf::zeros(1))
        };
        let swa_w = cfg.swa_window.unwrap_or(256);
        let blk_sz = if swa_w >= 256 { 32 } else { 16 };
        let blocks: Vec<GridBlock> = (0..cfg.n_layers)
            .map(|_| GridBlock::new(cfg.dim, cfg.n_heads, swa_w, blk_sz, attn_kind, spec, &mut rng))
            .collect();
        let moe_bank = if spec.moe_d_e > 0 {
            Some(MoeBank::new(cfg.dim, spec.moe_d_e, cfg.n_layers, &mut rng))
        } else {
            None
        };
        let engram = if spec.use_engram {
            let (n_slots, n_heads_eg, hd) = engram_shape(cfg.dim, spec.engram_v2);
            Some(EngramTables {
                tables: (0..n_heads_eg).map(|_| rng.normal_buf(n_slots * hd, 0.02)).collect(),
                n_slots,
                head_dim: hd,
                is_v2: spec.engram_v2,
            })
        } else {
            None
        };
        let norm_f = Buf::from_slice(&vec![1.0; cfg.dim]);
        let g_emb = Buf::zeros(tok_emb.len());
        let g_w_tail = Buf::zeros(w_tail.len());
        let g_p_tail = Buf::zeros(p_tail.len());
        let g_blocks = blocks.iter().map(GridGrads::zeros_like).collect();
        let g_moe_bank = moe_bank.as_ref().map(MoeBankGrads::zeros_like);
        let g_engram = engram.as_ref().map(|e| EngramGrads {
            tables: e.tables.iter().map(|t| Buf::zeros(t.len())).collect(),
        });
        let g_norm_f = Buf::zeros(norm_f.len());
        let opt_emb = Opt1D::new(tok_emb.len());
        let opt_w_tail = Opt1D::new(w_tail.len());
        let opt_p_tail = Opt1D::new(p_tail.len());
        let opt_blocks = blocks.iter().map(|b| GridOpt::new(b, cfg.use_normuon)).collect();
        let opt_moe_bank = moe_bank.as_ref().map(|mb| MoeBankOpt::new(mb, cfg.dim, cfg.use_normuon));
        let opt_engram = engram.as_ref().map(|e| EngramOpt {
            tables: e.tables.iter().map(|t| Opt1D::new(t.len())).collect(),
        });
        let opt_norm_f = Opt1D::new(norm_f.len());
        Self {
            cfg, tok_emb, w_tail, p_tail, tok_to_rank,
            blocks, moe_bank, engram, norm_f,
            g_emb, g_w_tail, g_p_tail, g_blocks, g_moe_bank, g_engram, g_norm_f,
            opt_emb, opt_w_tail, opt_p_tail, opt_blocks, opt_moe_bank, opt_engram, opt_norm_f,
            step_count: 0,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut p = self.tok_emb.len() + self.norm_f.len()
            + self.blocks.iter().map(|b| b.num_params()).sum::<usize>();
        if self.cfg.adaptive_head > 0 { p += self.w_tail.len() + self.p_tail.len(); }
        if let Some(ref mb) = self.moe_bank { p += mb.num_params(); }
        if let Some(ref eg) = self.engram { p += eg.tables.iter().map(|t| t.len()).sum::<usize>(); }
        p
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        self.g_w_tail.zero_fill();
        self.g_p_tail.zero_fill();
        for g in &mut self.g_blocks { g.zero_fill(); }
        if let Some(ref mut gmb) = self.g_moe_bank { gmb.zero_fill(); }
        if let Some(ref mut geg) = self.g_engram { for t in &mut geg.tables { t.zero_fill(); } }
        self.g_norm_f.zero_fill();
    }

    fn forward_block(
        b: &mut GridBlock, moe_bank: Option<&MoeBank>, engram_raw: Option<&Buf>,
        x: &Buf, batch: usize, seq_len: usize, v_first: Option<&Buf>, update_bias: bool,
    ) -> (Buf, GridTape, Buf) {
        let rows = batch * seq_len;
        let d = b.dim;
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, d);
        let mut v_raw_ret = Buf::uninit(v_raw.len());
        v_raw_ret.copy_range_from(0, &v_raw, 0, v_raw.len());

        let v_eff = if let Some(v1) = v_first {
            let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, rows, d);
            backend::axpy(&v_raw, &diff, 1.0)
        } else {
            let mut vc = Buf::uninit(v_raw.len());
            vc.copy_range_from(0, &v_raw, 0, v_raw.len());
            vc
        };

        let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let mut k_rot = backend::rmsnorm(&k_raw, &b.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        backend::rope_inplace_batched(&mut q_rot, batch, seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_inplace_batched(&mut k_rot, batch, seq_len, b.n_heads, b.head_dim, 0, 10000.0);

        let (o_swa, lse_swa, kb, vb, pi_lift, o_lm, lse_lm, gloc, gglb, attn_out) = match b.attn_kind {
            AttnKind::FullCausal => {
                let (o, lse) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, None);
                let mut ao = Buf::uninit(o.len());
                ao.copy_range_from(0, &o, 0, o.len());
                (o, lse, None, None, None, None, None, None, None, ao)
            }
            AttnKind::GatedDsca | AttnKind::LiftingDsca => {
                let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, Some(b.swa_window));
                let (kb, vb, pi, o_lm, lse_lm) = if b.attn_kind == AttnKind::LiftingDsca {
                    let (kb, vb, pi, o, lse) = backend::lifting_landmark_attn_fwd(
                        &q_rot, &k_rot, &v_eff, &b.lift_w, &b.lift_pos, &b.lift_gamma,
                        batch, seq_len, b.n_heads, b.head_dim, b.blk_sz,
                    );
                    (kb, vb, Some(pi), o, lse)
                } else {
                    let (kb, vb, o, lse) = backend::landmark_attn_fwd(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, b.blk_sz);
                    (kb, vb, None, o, lse)
                };
                let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
                let gglb = backend::linear(&h1, &b.gate_glb_w, rows, d, b.n_heads);
                let g_swa = backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
                let g_lm = backend::head_gate_fwd(&o_lm, &gglb, rows, b.n_heads, b.head_dim);
                let attn_out = backend::axpy(&g_swa, &g_lm, 1.0);
                (o_swa, lse_swa, Some(kb), Some(vb), pi, Some(o_lm), Some(lse_lm), Some(gloc), Some(gglb), attn_out)
            }
        };

        let proj = backend::linear(&attn_out, &b.out_proj_w, rows, d, d);
        let x1 = backend::axpy(x, &proj, 1.0);
        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);

        let mut x2 = Buf::uninit(x1.len());
        x2.copy_range_from(0, &x1, 0, x1.len());

        // Branch 1: Dense ReLU^2 (optional 2-bit STE quantization)
        let dense_u = if b.spec.dense_w > 0 {
            let u = if b.spec.dense_bit2 {
                let w1q = backend::quant2_per_row(&b.w1, b.spec.dense_w, d);
                backend::linear(&h2, &w1q, rows, d, b.spec.dense_w)
            } else {
                backend::linear(&h2, &b.w1, rows, d, b.spec.dense_w)
            };
            let act = backend::relu2(&u);
            let mlp = if b.spec.dense_bit2 {
                let w2q = backend::quant2_per_row(&b.w2, d, b.spec.dense_w);
                backend::linear(&act, &w2q, rows, b.spec.dense_w, d)
            } else {
                backend::linear(&act, &b.w2, rows, b.spec.dense_w, d)
            };
            x2 = backend::axpy(&x2, &mlp, 1.0);
            Some(u)
        } else {
            None
        };

        // Branch 2: Modulated Looped Narrow-FFN (x2 iterations)
        let looped = if b.spec.looped_w > 0 {
            let lw = b.spec.looped_w;
            let z0 = backend::film_fwd(&h2, &b.film_g0, &b.film_b0, rows, d);
            let u0 = backend::linear(&z0, &b.w1, rows, d, lw);
            let a0 = backend::relu2(&u0);
            let o0 = backend::linear(&a0, &b.w2, rows, lw, d);
            let cur1 = backend::vec_scale_add_fwd(&h2, &o0, &b.gate0, rows, d);

            let z1 = backend::film_fwd(&cur1, &b.film_g1, &b.film_b1, rows, d);
            let u1 = backend::linear(&z1, &b.w1, rows, d, lw);
            let a1 = backend::relu2(&u1);
            let o1 = backend::linear(&a1, &b.w2, rows, lw, d);

            x2 = backend::vec_scale_add_fwd(&x2, &o0, &b.gate0, rows, d);
            x2 = backend::vec_scale_add_fwd(&x2, &o1, &b.gate1, rows, d);
            Some(LoopedBranchTape { u0, o0, cur1, u1, o1 })
        } else {
            None
        };

        // Branch 3: Cross-Layer Shared Block-MoE (Top-2, E=16)
        let moe = if b.spec.moe_d_e > 0 {
            let bank = moe_bank.expect("MoeBank missing");
            let logits = backend::linear(&h2, &b.router_w, rows, d, MOE_EXPERTS);
            let logits_cpu = logits.to_vec();
            let mut pairs = Vec::with_capacity(rows);
            let mut tok_ids_e: Vec<Vec<i32>> = vec![Vec::new(); MOE_EXPERTS];
            let mut tok_wts_e: Vec<Vec<f32>> = vec![Vec::new(); MOE_EXPERTS];
            let mut slot_refs_e: Vec<Vec<(usize, u8)>> = vec![Vec::new(); MOE_EXPERTS];
            let mut counts = [0usize; MOE_EXPERTS];

            for t in 0..rows {
                let row = &logits_cpu[t * MOE_EXPERTS..(t + 1) * MOE_EXPERTS];
                let mut e0 = 0usize;
                let mut s0 = f32::NEG_INFINITY;
                let mut e1 = 1usize;
                let mut s1 = f32::NEG_INFINITY;
                for e in 0..MOE_EXPERTS {
                    let sc = row[e] + b.router_bias[e];
                    if sc > s0 {
                        e1 = e0; s1 = s0;
                        e0 = e; s0 = sc;
                    } else if sc > s1 {
                        e1 = e; s1 = sc;
                    }
                }
                let l0 = row[e0];
                let l1 = row[e1];
                let mx = l0.max(l1);
                let ex0 = (l0 - mx).exp();
                let ex1 = (l1 - mx).exp();
                let inv = 1.0 / (ex0 + ex1 + 1e-12);
                let w0 = ex0 * inv;
                let w1 = ex1 * inv;
                pairs.push((e0, e1, w0, w1));
                counts[e0] += 1;
                counts[e1] += 1;
                tok_ids_e[e0].push(t as i32); tok_wts_e[e0].push(w0); slot_refs_e[e0].push((t, 0));
                tok_ids_e[e1].push(t as i32); tok_wts_e[e1].push(w1); slot_refs_e[e1].push((t, 1));
            }
            if update_bias {
                let avg = (2.0 * rows as f32) / (MOE_EXPERTS as f32);
                for e in 0..MOE_EXPERTS {
                    if (counts[e] as f32) > avg { b.router_bias[e] -= 0.002; }
                    else if (counts[e] as f32) < avg { b.router_bias[e] += 0.002; }
                }
            }
            let mut tok_ids = Vec::with_capacity(2 * rows);
            let mut tok_wts = Vec::with_capacity(2 * rows);
            let mut slot_refs = Vec::with_capacity(2 * rows);
            let mut offs = Vec::with_capacity(MOE_EXPERTS + 1);
            offs.push(0i32);
            for e in 0..MOE_EXPERTS {
                tok_ids.extend_from_slice(&tok_ids_e[e]);
                tok_wts.extend_from_slice(&tok_wts_e[e]);
                slot_refs.extend_from_slice(&slot_refs_e[e]);
                offs.push(tok_ids.len() as i32);
            }
            let ffn_out = backend::moe_experts_fwd(&h2, &tok_ids, &tok_wts, &offs, &bank.w1, &bank.w2, rows, d, bank.d_e);
            x2 = backend::vec_scale_add_fwd(&x2, &ffn_out, &b.moe_scale, rows, d);
            Some(MoeBranchTape { pairs, tok_ids, tok_wts, slot_refs, offs, ffn_out })
        } else {
            None
        };

        // Branch 4: Block Product-Key Memory (32x32=1024 slots, Top-8)
        let pkm = if b.spec.pkm_rank > 0 {
            let half = d / 2;
            let (x1_h, x2_h) = backend::split_halves(&h2, rows, half);
            let s1 = backend::linear(&x1_h, &b.k1_w, rows, half, PKM_M);
            let s2 = backend::linear(&x2_h, &b.k2_w, rows, half, PKM_M);
            let u = backend::linear(&h2, &b.u_w, rows, d, b.spec.pkm_rank);
            let (pkm_idx, pkm_w, pkm_out) = backend::pkm_fwd(&s1, &s2, &b.val_bank, &u, rows, d, PKM_M, b.spec.pkm_rank);
            x2 = backend::axpy(&x2, &pkm_out, 1.0);
            Some(PkmBranchTape { u, pkm_idx, pkm_w })
        } else {
            None
        };

        // Branch 5: Clifford Cl(3,0) Geometric Algebra Operator (ZERO ReLU/SiLU!)
        let cliff_uv = if b.spec.clifford_w > 0 {
            let cw = b.spec.clifford_w;
            let uv = backend::linear(&h2, &b.w1, rows, d, 2 * cw);
            let (u, v) = backend::split_halves(&uv, rows, cw);
            let g = backend::clifford3_fwd(&u, &v);
            let out = backend::linear(&g, &b.w2, rows, cw, d);
            x2 = backend::axpy(&x2, &out, 1.0);
            Some((u, v))
        } else {
            None
        };

        // Branch 6: Shared Compressed N-gram Hash Memory (Engram v1 / Context-Gated v2)
        let engram_out = if b.spec.use_engram {
            let eraw = engram_raw.expect("engram_raw missing");
            let (_, nh, hd) = engram_shape(d, b.spec.engram_v2);
            let e_l = backend::linear(eraw, &b.engram_proj, rows, nh * hd, d);
            x2 = if b.spec.engram_v2 {
                backend::ctx_gate_add_fwd(&x2, &h2, &e_l, &b.engram_gate, rows, d)
            } else {
                backend::vec_scale_add_fwd(&x2, &e_l, &b.engram_gate, rows, d)
            };
            Some(e_l)
        } else {
            None
        };

        let mut xc = Buf::uninit(x.len());
        xc.copy_range_from(0, x, 0, x.len());
        let tape = GridTape {
            batch, seq_len, x: xc, h1, q_raw, k_raw, v_raw, v_eff, q_rot, k_rot,
            o_swa, lse_swa, kb, vb, pi_lift, o_lm, lse_lm, gloc, gglb, attn_out, x1, h2,
            dense_u, looped, moe, pkm, cliff_uv, engram_out,
        };
        (x2, tape, v_raw_ret)
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_block(
        b: &GridBlock, moe_bank: Option<&MoeBank>, engram_raw: Option<&Buf>,
        tape: &GridTape, dx2: &Buf,
        g: &mut GridGrads, mut g_moe_bank: Option<&mut MoeBankGrads>,
        mut d_engram_raw: Option<&mut Buf>,
        v_first: Option<&Buf>, mut dv_first_acc: Option<&mut Buf>, dv_first_in: Option<&Buf>,
    ) -> Buf {
        let rows = tape.batch * tape.seq_len;
        let d = b.dim;
        let mut dh2_opt: Option<Buf> = None;
        let mut accum_dh2 = |part: Buf| {
            dh2_opt = Some(match dh2_opt.take() {
                None => part,
                Some(prev) => backend::axpy(&prev, &part, 1.0),
            });
        };

        if let Some(ref u) = tape.dense_u {
            let act = backend::relu2(u);
            let dact = if b.spec.dense_bit2 {
                let w2q = backend::quant2_per_row(&b.w2, d, b.spec.dense_w);
                backend::linear_backward(dx2, &act, &w2q, &mut g.w2, rows, b.spec.dense_w, d)
            } else {
                backend::linear_backward(dx2, &act, &b.w2, &mut g.w2, rows, b.spec.dense_w, d)
            };
            let du = backend::relu2_backward(u, &dact);
            let dh2_d = if b.spec.dense_bit2 {
                let w1q = backend::quant2_per_row(&b.w1, b.spec.dense_w, d);
                backend::linear_backward(&du, &tape.h2, &w1q, &mut g.w1, rows, d, b.spec.dense_w)
            } else {
                backend::linear_backward(&du, &tape.h2, &b.w1, &mut g.w1, rows, d, b.spec.dense_w)
            };
            accum_dh2(dh2_d);
        }

        if let Some(ref lp) = tape.looped {
            let lw = b.spec.looped_w;
            let do1 = backend::vec_scale_bwd(&lp.o1, &b.gate1, dx2, &mut g.gate1, rows, d);
            let a1 = backend::relu2(&lp.u1);
            let da1 = backend::linear_backward(&do1, &a1, &b.w2, &mut g.w2, rows, lw, d);
            let du1 = backend::relu2_backward(&lp.u1, &da1);
            let z1 = backend::film_fwd(&lp.cur1, &b.film_g1, &b.film_b1, rows, d);
            let dz1 = backend::linear_backward(&du1, &z1, &b.w1, &mut g.w1, rows, d, lw);
            let dcur1 = backend::film_bwd(&lp.cur1, &b.film_g1, &dz1, &mut g.film_g1, &mut g.film_b1, rows, d);

            let do0_x2 = backend::vec_scale_bwd(&lp.o0, &b.gate0, dx2, &mut g.gate0, rows, d);
            let do0_c1 = backend::vec_scale_bwd(&lp.o0, &b.gate0, &dcur1, &mut g.gate0, rows, d);
            let do0 = backend::axpy(&do0_x2, &do0_c1, 1.0);
            let a0 = backend::relu2(&lp.u0);
            let da0 = backend::linear_backward(&do0, &a0, &b.w2, &mut g.w2, rows, lw, d);
            let du0 = backend::relu2_backward(&lp.u0, &da0);
            let z0 = backend::film_fwd(&tape.h2, &b.film_g0, &b.film_b0, rows, d);
            let dz0 = backend::linear_backward(&du0, &z0, &b.w1, &mut g.w1, rows, d, lw);
            let dh2_z0 = backend::film_bwd(&tape.h2, &b.film_g0, &dz0, &mut g.film_g0, &mut g.film_b0, rows, d);
            accum_dh2(backend::axpy(&dcur1, &dh2_z0, 1.0));
        }

        if let Some(ref mt) = tape.moe {
            let bank = moe_bank.expect("MoeBank missing");
            let gbank = g_moe_bank.as_deref_mut().expect("MoeBankGrads missing");
            let dffn = backend::vec_scale_bwd(&mt.ffn_out, &b.moe_scale, dx2, &mut g.moe_scale, rows, d);
            let (dh2_m, dw_cpu) = backend::moe_experts_bwd(
                &tape.h2, &dffn, &mt.tok_ids, &mt.tok_wts, &mt.offs,
                &bank.w1, &bank.w2, &mut gbank.w1, &mut gbank.w2, rows, d, bank.d_e,
            );
            let mut dw_pairs = vec![[0.0f32; 2]; rows];
            for (i, &(t, slot)) in mt.slot_refs.iter().enumerate() {
                dw_pairs[t][slot as usize] = dw_cpu[i];
            }
            let mut d_logits_cpu = vec![0.0f32; rows * MOE_EXPERTS];
            for (t, &(e0, e1, w0, w1)) in mt.pairs.iter().enumerate() {
                let dw0 = dw_pairs[t][0];
                let dw1 = dw_pairs[t][1];
                let dot = w0 * dw0 + w1 * dw1;
                d_logits_cpu[t * MOE_EXPERTS + e0] = w0 * (dw0 - dot);
                d_logits_cpu[t * MOE_EXPERTS + e1] = w1 * (dw1 - dot);
            }
            let d_logits = Buf::from_slice(&d_logits_cpu);
            let dh2_r = backend::linear_backward(&d_logits, &tape.h2, &b.router_w, &mut g.router_w, rows, d, MOE_EXPERTS);
            accum_dh2(backend::axpy(&dh2_m, &dh2_r, 1.0));
        }

        if let Some(ref pt) = tape.pkm {
            let half = d / 2;
            let (du, ds1, ds2) = backend::pkm_bwd(
                &b.val_bank, &pt.pkm_idx, &pt.pkm_w, &pt.u, dx2, &mut g.val_bank, rows, d, PKM_M, b.spec.pkm_rank,
            );
            let dh2_u = backend::linear_backward(&du, &tape.h2, &b.u_w, &mut g.u_w, rows, d, b.spec.pkm_rank);
            let (x1_h, x2_h) = backend::split_halves(&tape.h2, rows, half);
            let dx1_h = backend::linear_backward(&ds1, &x1_h, &b.k1_w, &mut g.k1_w, rows, half, PKM_M);
            let dx2_h = backend::linear_backward(&ds2, &x2_h, &b.k2_w, &mut g.k2_w, rows, half, PKM_M);
            let dh2_k = backend::concat_halves(&dx1_h, &dx2_h, rows, half);
            accum_dh2(backend::axpy(&dh2_u, &dh2_k, 1.0));
        }

        if let Some((ref u, ref v)) = tape.cliff_uv {
            let cw = b.spec.clifford_w;
            let g_fwd = backend::clifford3_fwd(u, v);
            let dg = backend::linear_backward(dx2, &g_fwd, &b.w2, &mut g.w2, rows, cw, d);
            let (du, dv) = backend::clifford3_bwd(u, v, &dg);
            let duv = backend::concat_halves(&du, &dv, rows, cw);
            accum_dh2(backend::linear_backward(&duv, &tape.h2, &b.w1, &mut g.w1, rows, d, 2 * cw));
        }

        if let Some(ref e_l) = tape.engram_out {
            let eraw = engram_raw.expect("engram_raw missing");
            let (_, nh, hd) = engram_shape(d, b.spec.engram_v2);
            let de_l = if b.spec.engram_v2 {
                let (dh2_eg, de_l) = backend::ctx_gate_bwd(&tape.h2, e_l, &b.engram_gate, dx2, &mut g.engram_gate, rows, d);
                accum_dh2(dh2_eg);
                de_l
            } else {
                backend::vec_scale_bwd(e_l, &b.engram_gate, dx2, &mut g.engram_gate, rows, d)
            };
            let de_r = backend::linear_backward(&de_l, eraw, &b.engram_proj, &mut g.engram_proj, rows, nh * hd, d);
            if let Some(acc) = d_engram_raw.as_deref_mut() {
                let summed = backend::axpy(acc, &de_r, 1.0);
                *acc = summed;
            }
        }

        let dh2 = dh2_opt.expect("At least one FFN branch must be active");
        let dx1_norm = backend::rmsnorm_backward(&tape.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dx2, &dx1_norm, 1.0);

        let d_attn_out = backend::linear_backward(&dx1, &tape.attn_out, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);

        let (mut dq_rot, mut dk_rot, dv_eff, dh1_gates) = match b.attn_kind {
            AttnKind::FullCausal => {
                let (dq, dk, dv) = backend::online_sdpa_backward_batched(
                    &tape.q_rot, &tape.k_rot, &tape.v_eff, &tape.o_swa, &d_attn_out, &tape.lse_swa,
                    tape.batch, tape.seq_len, b.n_heads, b.head_dim, None,
                );
                (dq, dk, dv, None)
            }
            AttnKind::GatedDsca | AttnKind::LiftingDsca => {
                let gloc = tape.gloc.as_ref().unwrap();
                let gglb = tape.gglb.as_ref().unwrap();
                let o_lm = tape.o_lm.as_ref().unwrap();
                let lse_lm = tape.lse_lm.as_ref().unwrap();
                let kb = tape.kb.as_ref().unwrap();
                let vb = tape.vb.as_ref().unwrap();

                let (do_swa, dgloc) = backend::head_gate_bwd(&tape.o_swa, gloc, &d_attn_out, rows, b.n_heads, b.head_dim);
                let (do_lm, dgglb) = backend::head_gate_bwd(o_lm, gglb, &d_attn_out, rows, b.n_heads, b.head_dim);
                let dh1_loc = backend::linear_backward(&dgloc, &tape.h1, &b.gate_loc_w, &mut g.gate_loc_w, rows, d, b.n_heads);
                let dh1_glb = backend::linear_backward(&dgglb, &tape.h1, &b.gate_glb_w, &mut g.gate_glb_w, rows, d, b.n_heads);
                let dh1_g = backend::axpy(&dh1_loc, &dh1_glb, 1.0);

                let (dq_swa, mut dk_swa, mut dv_swa) = backend::online_sdpa_backward_batched(
                    &tape.q_rot, &tape.k_rot, &tape.v_eff, &tape.o_swa, &do_swa, &tape.lse_swa,
                    tape.batch, tape.seq_len, b.n_heads, b.head_dim, Some(b.swa_window),
                );
                let dq_lm = if b.attn_kind == AttnKind::LiftingDsca {
                    backend::lifting_landmark_attn_bwd(
                        &tape.q_rot, &tape.k_rot, &tape.v_eff, kb, vb, tape.pi_lift.as_ref().unwrap(),
                        &b.lift_w, &b.lift_gamma, o_lm, &do_lm, lse_lm,
                        &mut dk_swa, &mut dv_swa, &mut g.lift_w, &mut g.lift_pos, &mut g.lift_gamma,
                        tape.batch, tape.seq_len, b.n_heads, b.head_dim, b.blk_sz,
                    )
                } else {
                    backend::landmark_attn_bwd(
                        &tape.q_rot, kb, vb, o_lm, &do_lm, lse_lm,
                        &mut dk_swa, &mut dv_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, b.blk_sz,
                    )
                };
                let dq = backend::axpy(&dq_swa, &dq_lm, 1.0);
                (dq, dk_swa, dv_swa, Some(dh1_g))
            }
        };

        backend::rope_backward_inplace_batched(&mut dq_rot, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        backend::rope_backward_inplace_batched(&mut dk_rot, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);

        let dq_raw = backend::rmsnorm_backward(&tape.q_raw, &b.q_norm, &dq_rot, &mut g.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&tape.k_raw, &b.k_norm, &dk_rot, &mut g.k_norm, rows * b.n_heads, b.head_dim, 1e-6);

        let mut dv_raw = if let Some(v1) = v_first {
            let dv1 = backend::scaled_diff_backward(v1, &tape.v_raw, &b.v_res_alpha, &dv_eff, &mut g.v_res_alpha, rows, d);
            if let Some(acc) = dv_first_acc.as_deref_mut() {
                let summed = backend::axpy(acc, &dv1, 1.0);
                *acc = summed;
            }
            backend::axpy(&dv_eff, &dv1, -1.0)
        } else {
            dv_eff
        };
        if let Some(dv_in) = dv_first_in {
            dv_raw = backend::axpy(&dv_raw, dv_in, 1.0);
        }

        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
        let mut dh1 = backend::linear_backward(&dqkv, &tape.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
        if let Some(dh1_g) = dh1_gates {
            dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
        }
        let dx_norm = backend::rmsnorm_backward(&tape.x, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }

    pub fn forward_backward_batched_accum(
        &mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let vh = self.cfg.adaptive_head;

        let mut in_head_pos = Vec::new();
        let mut in_head_idx = Vec::new();
        let mut in_tail_pos = Vec::new();
        let mut in_tail_idx = Vec::new();
        let mut in_tail_emb: Option<Buf> = None;
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(rows * d);
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh { in_head_pos.push(pos as i32); in_head_idx.push(r as i32); }
                else { in_tail_pos.push(pos as i32); in_tail_idx.push((r - vh) as i32); }
            }
            if !in_head_idx.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &in_head_idx, d);
                backend::scatter_rows(&he, &in_head_pos, &mut out, d);
            }
            if !in_tail_idx.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &in_tail_idx, rt);
                let tproj = backend::linear(&te, &self.p_tail, in_tail_idx.len(), rt, d);
                backend::scatter_rows(&tproj, &in_tail_pos, &mut out, d);
                in_tail_emb = Some(te);
            }
            out
        };

        let (engram_ids, engram_raw) = if let Some(ref eg) = self.engram {
            let ids = hash_engram_ids(tokens, batch, seq_len, eg.n_slots, eg.is_v2);
            let e_raw = gather_engram_raw(eg, &ids, rows);
            (Some((ids, eg.head_dim, eg.is_v2)), Some(e_raw))
        } else {
            (None, None)
        };

        let mut tapes = Vec::with_capacity(self.blocks.len());
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let (nx, tape, vr) = Self::forward_block(b, moe_ref, engram_raw.as_ref(), &x, batch, seq_len, if idx > 0 { v_first.as_ref() } else { None }, true);
            x = nx;
            tapes.push(tape);
            if idx == 0 { v_first = Some(vr); }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);

        let (loss, dh_f) = if vh == 0 {
            backend::lm_head_cross_entropy_backward_accum(&h_f, &self.tok_emb, targets, &mut self.g_emb, rows, d, v, loss_scale)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = v - vh;
            let mut head_tgts = Vec::with_capacity(rows);
            let mut tail_pos = Vec::new();
            let mut tail_tgts = Vec::new();
            for (pos, &tgt) in targets.iter().enumerate() {
                let r = self.tok_to_rank[tgt];
                if r < vh { head_tgts.push(r); }
                else { head_tgts.push(vh); tail_pos.push(pos as i32); tail_tgts.push(r - vh); }
            }
            let (mut total_loss, mut dh) = backend::lm_head_cross_entropy_backward_accum(
                &h_f, &self.tok_emb, &head_tgts, &mut self.g_emb, rows, d, vh + 1, loss_scale,
            );
            let n_tail = tail_pos.len();
            if n_tail > 0 {
                let tail_frac = (n_tail as f32) / (rows as f32);
                let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
                let (t_loss, dz_tail) = backend::lm_head_cross_entropy_backward_weighted(
                    &z_tail, &self.w_tail, &tail_tgts, &mut self.g_w_tail,
                    n_tail, rt, vt, loss_scale * tail_frac, tail_frac,
                );
                total_loss += t_loss;
                let dh_tail = backend::linear(&dz_tail, &self.p_tail, n_tail, rt, d);
                let _ = backend::linear_backward(&h_tail, &dz_tail, &self.p_tail, &mut self.g_p_tail, n_tail, rt, d);
                backend::scatter_add_rows(&dh_tail, &tail_pos, &mut dh, d);
            }
            (total_loss, dh)
        };

        let mut dx = backend::rmsnorm_backward(&x, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        let mut dv_first_acc = if v_first.is_some() { Some(Buf::zeros(rows * d)) } else { None };
        let mut d_engram_acc = self.engram.as_ref().map(|eg| Buf::zeros(rows * eg.tables.len() * eg.head_dim));
        for i in (0..self.blocks.len()).rev() {
            dx = if i > 0 {
                Self::backward_block(
                    &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &tapes[i], &dx,
                    &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                    v_first.as_ref(), dv_first_acc.as_mut(), None,
                )
            } else {
                Self::backward_block(
                    &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &tapes[i], &dx,
                    &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                    None, None, dv_first_acc.as_ref(),
                )
            };
        }
        if let (Some((ids, hd, is_v2)), Some(de_raw), Some(ref mut geg)) = (engram_ids, d_engram_acc, &mut self.g_engram) {
            scatter_engram_grads(geg, &ids, &de_raw, rows, hd, is_v2);
        }

        if vh == 0 {
            backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        } else {
            let rt = self.cfg.tail_rank.max(64);
            if !in_head_pos.is_empty() {
                let dx_h = backend::gather_rows(&dx, &in_head_pos, d);
                backend::scatter_add_rows(&dx_h, &in_head_idx, &mut self.g_emb, d);
            }
            if let Some(ref t_emb) = in_tail_emb {
                let dx_t = backend::gather_rows(&dx, &in_tail_pos, d);
                let d_t_emb = backend::linear_backward(&dx_t, t_emb, &self.p_tail, &mut self.g_p_tail, in_tail_pos.len(), rt, d);
                backend::scatter_add_rows(&d_t_emb, &in_tail_idx, &mut self.g_w_tail, rt);
            }
        }
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let mut refs: Vec<&Buf> = vec![&self.g_emb, &self.g_norm_f];
        if self.cfg.adaptive_head > 0 {
            refs.push(&self.g_w_tail);
            refs.push(&self.g_p_tail);
        }
        if let Some(ref gmb) = self.g_moe_bank {
            for e in 0..MOE_EXPERTS { refs.push(&gmb.w1[e]); refs.push(&gmb.w2[e]); }
        }
        if let Some(ref geg) = self.g_engram {
            for t in &geg.tables { refs.push(t); }
        }
        for (b, g) in self.blocks.iter().zip(self.g_blocks.iter()) {
            refs.push(&g.norm1); refs.push(&g.qkv_w); refs.push(&g.q_norm); refs.push(&g.k_norm);
            refs.push(&g.v_res_alpha); refs.push(&g.out_proj_w); refs.push(&g.norm2);
            if b.attn_kind != AttnKind::FullCausal { refs.push(&g.gate_loc_w); refs.push(&g.gate_glb_w); }
            if b.attn_kind == AttnKind::LiftingDsca { refs.push(&g.lift_w); refs.push(&g.lift_pos); refs.push(&g.lift_gamma); }
            if b.spec.dense_w > 0 || b.spec.looped_w > 0 || b.spec.clifford_w > 0 { refs.push(&g.w1); refs.push(&g.w2); }
            if b.spec.looped_w > 0 {
                refs.push(&g.film_g0); refs.push(&g.film_b0); refs.push(&g.gate0);
                refs.push(&g.film_g1); refs.push(&g.film_b1); refs.push(&g.gate1);
            }
            if b.spec.moe_d_e > 0 { refs.push(&g.router_w); refs.push(&g.moe_scale); }
            if b.spec.pkm_rank > 0 { refs.push(&g.k1_w); refs.push(&g.k2_w); refs.push(&g.u_w); refs.push(&g.val_bank); }
            if b.spec.use_engram { refs.push(&g.engram_proj); refs.push(&g.engram_gate); }
        }
        let gnorm = if max_grad_norm > 0.0 { backend::global_grad_norm(&refs, grad_scale) } else { 0.0 };
        let eff = if max_grad_norm > 0.0 && gnorm > max_grad_norm { grad_scale * (max_grad_norm / (gnorm + 1e-6)) } else { grad_scale };
        self.step_count += 1;
        let s = self.step_count;
        self.opt_emb.step(&mut self.tok_emb, &self.g_emb, lr, wd, s, eff);
        if self.cfg.adaptive_head > 0 {
            self.opt_w_tail.step(&mut self.w_tail, &self.g_w_tail, lr, wd, s, eff);
            self.opt_p_tail.step(&mut self.p_tail, &self.g_p_tail, lr, wd, s, eff);
        }
        self.opt_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        if let (Some(ref mut omb), Some(ref mut mb), Some(ref gmb)) = (&mut self.opt_moe_bank, &mut self.moe_bank, &self.g_moe_bank) {
            omb.step(mb, gmb, lr, wd, s, eff);
        }
        if let (Some(ref mut oeg), Some(ref mut eg), Some(ref geg)) = (&mut self.opt_engram, &mut self.engram, &self.g_engram) {
            for ((o, t), g) in oeg.tables.iter_mut().zip(eg.tables.iter_mut()).zip(geg.tables.iter()) {
                o.step(t, g, lr * 4.0, 0.0, s, eff);
            }
        }
        for ((o, b), g) in self.opt_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
            o.step(b, g, lr, wd, s, eff);
        }
        gnorm
    }

    pub fn eval_loss(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(l * d);
            let mut hp = Vec::new(); let mut hi = Vec::new();
            let mut tp = Vec::new(); let mut ti = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh { hp.push(pos as i32); hi.push(r as i32); }
                else { tp.push(pos as i32); ti.push((r - vh) as i32); }
            }
            if !hi.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &hi, d);
                backend::scatter_rows(&he, &hp, &mut out, d);
            }
            if !ti.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &ti, rt);
                let tproj = backend::linear(&te, &self.p_tail, ti.len(), rt, d);
                backend::scatter_rows(&tproj, &tp, &mut out, d);
            }
            out
        };
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, 1, l, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, l)
        });
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let (nx, _tape, vr) = Self::forward_block(b, moe_ref, engram_raw.as_ref(), &x, 1, l, if idx > 0 { v_first.as_ref() } else { None }, false);
            x = nx;
            if idx == 0 { v_first = Some(vr); }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        if vh == 0 {
            let logits = backend::linear(&h_f, &self.tok_emb, l, d, self.cfg.vocab_size);
            backend::cross_entropy(&logits, targets, l, self.cfg.vocab_size).0
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = self.cfg.vocab_size - vh;
            let mut head_tgts = Vec::with_capacity(l);
            let mut tail_pos = Vec::new();
            let mut tail_tgts = Vec::new();
            for (pos, &tgt) in targets.iter().enumerate() {
                let r = self.tok_to_rank[tgt];
                if r < vh { head_tgts.push(r); }
                else { head_tgts.push(vh); tail_pos.push(pos as i32); tail_tgts.push(r - vh); }
            }
            let logits_h = backend::linear(&h_f, &self.tok_emb, l, d, vh + 1);
            let mut total_loss = backend::cross_entropy(&logits_h, &head_tgts, l, vh + 1).0;
            let n_tail = tail_pos.len();
            if n_tail > 0 {
                let tail_frac = (n_tail as f32) / (l as f32);
                let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
                let logits_t = backend::linear(&z_tail, &self.w_tail, n_tail, rt, vt);
                let t_loss = backend::cross_entropy(&logits_t, &tail_tgts, n_tail, vt).0;
                total_loss += t_loss * tail_frac;
            }
            total_loss
        }
    }

    pub fn sample_next_token(&mut self, tokens: &[usize], temp: f32, top_k: usize, rng: &mut Rng) -> usize {
        let l = tokens.len();
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(l * d);
            let mut hp = Vec::new(); let mut hi = Vec::new();
            let mut tp = Vec::new(); let mut ti = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh { hp.push(pos as i32); hi.push(r as i32); }
                else { tp.push(pos as i32); ti.push((r - vh) as i32); }
            }
            if !hi.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &hi, d);
                backend::scatter_rows(&he, &hp, &mut out, d);
            }
            if !ti.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &ti, rt);
                let tproj = backend::linear(&te, &self.p_tail, ti.len(), rt, d);
                backend::scatter_rows(&tproj, &tp, &mut out, d);
            }
            out
        };
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, 1, l, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, l)
        });
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let (nx, _tape, vr) = Self::forward_block(b, moe_ref, engram_raw.as_ref(), &x, 1, l, if idx > 0 { v_first.as_ref() } else { None }, false);
            x = nx;
            if idx == 0 { v_first = Some(vr); }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let h_last = backend::gather_rows(&h_f, &[(l - 1) as i32], d);

        let v = self.cfg.vocab_size;
        let log_probs: Vec<f32> = if vh == 0 {
            let logits = backend::linear(&h_last, &self.tok_emb, 1, d, v).to_vec();
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx + logits.iter().map(|&z| (z - mx).exp()).sum::<f32>().ln();
            logits.into_iter().map(|z| z - lse).collect()
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = v - vh;
            let lh = backend::linear(&h_last, &self.tok_emb, 1, d, vh + 1).to_vec();
            let mxh = lh.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lseh = mxh + lh.iter().map(|&z| (z - mxh).exp()).sum::<f32>().ln();
            let log_p_tail_cls = lh[vh] - lseh;

            let z_tail = backend::matmul_nn(&h_last, &self.p_tail, 1, d, rt);
            let lt = backend::linear(&z_tail, &self.w_tail, 1, rt, vt).to_vec();
            let mxt = lt.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lset = mxt + lt.iter().map(|&z| (z - mxt).exp()).sum::<f32>().ln();

            let mut lp = vec![f32::NEG_INFINITY; v];
            for tok in 0..v {
                let r = self.tok_to_rank[tok];
                lp[tok] = if r < vh { lh[r] - lseh } else { log_p_tail_cls + (lt[r - vh] - lset) };
            }
            lp
        };

        if temp <= 1e-4 {
            return log_probs.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap_or(0);
        }
        let mut pairs: Vec<(usize, f32)> = log_probs.into_iter().enumerate().map(|(i, lp)| (i, lp / temp)).collect();
        let k = top_k.min(pairs.len()).max(1);
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap());
        pairs.truncate(k);
        let mx = pairs.iter().map(|&(_, s)| s).fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = pairs.iter().map(|&(_, s)| (s - mx).exp()).collect();
        let sum: f32 = weights.iter().sum();
        let mut r = rng.uniform_f32() * sum;
        for (idx, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 { return pairs[idx].0; }
        }
        pairs[0].0
    }

    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut r: Vec<&Buf> = vec![&self.tok_emb, &self.w_tail, &self.p_tail, &self.norm_f];
        self.opt_emb.push_refs(&mut r); self.opt_w_tail.push_refs(&mut r);
        self.opt_p_tail.push_refs(&mut r); self.opt_norm_f.push_refs(&mut r);
        if let (Some(ref mb), Some(ref omb)) = (&self.moe_bank, &self.opt_moe_bank) {
            for e in 0..MOE_EXPERTS {
                r.push(&mb.w1[e]); r.push(&mb.w2[e]);
                omb.w1[e].push_refs(&mut r); omb.w2[e].push_refs(&mut r);
            }
        }
        if let (Some(ref eg), Some(ref oeg)) = (&self.engram, &self.opt_engram) {
            for (t, o) in eg.tables.iter().zip(oeg.tables.iter()) {
                r.push(t); o.push_refs(&mut r);
            }
        }
        for (b, o) in self.blocks.iter().zip(self.opt_blocks.iter()) {
            r.push(&b.norm1); r.push(&b.qkv_w); r.push(&b.q_norm); r.push(&b.k_norm);
            r.push(&b.v_res_alpha); r.push(&b.lift_w); r.push(&b.lift_pos); r.push(&b.lift_gamma);
            r.push(&b.gate_loc_w); r.push(&b.gate_glb_w); r.push(&b.out_proj_w);
            r.push(&b.norm2); r.push(&b.w1); r.push(&b.w2);
            r.push(&b.film_g0); r.push(&b.film_b0); r.push(&b.gate0);
            r.push(&b.film_g1); r.push(&b.film_b1); r.push(&b.gate1);
            r.push(&b.router_w); r.push(&b.moe_scale);
            r.push(&b.k1_w); r.push(&b.k2_w); r.push(&b.u_w); r.push(&b.val_bank);
            r.push(&b.engram_proj); r.push(&b.engram_gate);
            o.norm1.push_refs(&mut r); o.qkv_w.push_refs(&mut r); o.q_norm.push_refs(&mut r);
            o.k_norm.push_refs(&mut r); o.v_res_alpha.push_refs(&mut r);
            o.lift_w.push_refs(&mut r); o.lift_pos.push_refs(&mut r); o.lift_gamma.push_refs(&mut r);
            o.gate_loc_w.push_refs(&mut r); o.gate_glb_w.push_refs(&mut r); o.out_proj_w.push_refs(&mut r);
            o.norm2.push_refs(&mut r); o.w1.push_refs(&mut r); o.w2.push_refs(&mut r);
            o.film_g0.push_refs(&mut r); o.film_b0.push_refs(&mut r); o.gate0.push_refs(&mut r);
            o.film_g1.push_refs(&mut r); o.film_b1.push_refs(&mut r); o.gate1.push_refs(&mut r);
            o.router_w.push_refs(&mut r); o.moe_scale.push_refs(&mut r);
            o.k1_w.push_refs(&mut r); o.k2_w.push_refs(&mut r); o.u_w.push_refs(&mut r); o.val_bank.push_refs(&mut r);
            o.engram_proj.push_refs(&mut r); o.engram_gate.push_refs(&mut r);
        }
        r
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut r: Vec<&mut Buf> = vec![&mut self.tok_emb, &mut self.w_tail, &mut self.p_tail, &mut self.norm_f];
        self.opt_emb.push_mut(&mut r); self.opt_w_tail.push_mut(&mut r);
        self.opt_p_tail.push_mut(&mut r); self.opt_norm_f.push_mut(&mut r);
        if let (Some(ref mut mb), Some(ref mut omb)) = (&mut self.moe_bank, &mut self.opt_moe_bank) {
            for (((w1, w2), ow1), ow2) in mb.w1.iter_mut().zip(mb.w2.iter_mut()).zip(omb.w1.iter_mut()).zip(omb.w2.iter_mut()) {
                r.push(w1); r.push(w2);
                ow1.push_mut(&mut r); ow2.push_mut(&mut r);
            }
        }
        if let (Some(ref mut eg), Some(ref mut oeg)) = (&mut self.engram, &mut self.opt_engram) {
            for (t, o) in eg.tables.iter_mut().zip(oeg.tables.iter_mut()) {
                r.push(t); o.push_mut(&mut r);
            }
        }
        for (b, o) in self.blocks.iter_mut().zip(self.opt_blocks.iter_mut()) {
            r.push(&mut b.norm1); r.push(&mut b.qkv_w); r.push(&mut b.q_norm); r.push(&mut b.k_norm);
            r.push(&mut b.v_res_alpha); r.push(&mut b.lift_w); r.push(&mut b.lift_pos); r.push(&mut b.lift_gamma);
            r.push(&mut b.gate_loc_w); r.push(&mut b.gate_glb_w); r.push(&mut b.out_proj_w);
            r.push(&mut b.norm2); r.push(&mut b.w1); r.push(&mut b.w2);
            r.push(&mut b.film_g0); r.push(&mut b.film_b0); r.push(&mut b.gate0);
            r.push(&mut b.film_g1); r.push(&mut b.film_b1); r.push(&mut b.gate1);
            r.push(&mut b.router_w); r.push(&mut b.moe_scale);
            r.push(&mut b.k1_w); r.push(&mut b.k2_w); r.push(&mut b.u_w); r.push(&mut b.val_bank);
            r.push(&mut b.engram_proj); r.push(&mut b.engram_gate);
            o.norm1.push_mut(&mut r); o.qkv_w.push_mut(&mut r); o.q_norm.push_mut(&mut r);
            o.k_norm.push_mut(&mut r); o.v_res_alpha.push_mut(&mut r);
            o.lift_w.push_mut(&mut r); o.lift_pos.push_mut(&mut r); o.lift_gamma.push_mut(&mut r);
            o.gate_loc_w.push_mut(&mut r); o.gate_glb_w.push_mut(&mut r); o.out_proj_w.push_mut(&mut r);
            o.norm2.push_mut(&mut r); o.w1.push_mut(&mut r); o.w2.push_mut(&mut r);
            o.film_g0.push_mut(&mut r); o.film_b0.push_mut(&mut r); o.gate0.push_mut(&mut r);
            o.film_g1.push_mut(&mut r); o.film_b1.push_mut(&mut r); o.gate1.push_mut(&mut r);
            o.router_w.push_mut(&mut r); o.moe_scale.push_mut(&mut r);
            o.k1_w.push_mut(&mut r); o.k2_w.push_mut(&mut r); o.u_w.push_mut(&mut r); o.val_bank.push_mut(&mut r);
            o.engram_proj.push_mut(&mut r); o.engram_gate.push_mut(&mut r);
        }
        r
    }
}
