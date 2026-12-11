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
use std::cell::RefCell;
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Default)]
struct TrainProfStats {
    active: bool,
    zero_grad: f64,
    fwd_emb: f64,
    fwd_qkv: f64,
    fwd_mes: f64,
    fwd_sdpa: f64,
    fwd_oproj: f64,
    fwd_ffn: f64,
    lm_head: f64,
    bwd_ffn: f64,
    bwd_oproj: f64,
    bwd_sdpa: f64,
    bwd_mes: f64,
    bwd_qkv: f64,
    bwd_emb: f64,
    opt_gnorm: f64,
    opt_step: f64,
}

thread_local! {
    static TPROF: RefCell<TrainProfStats> = RefCell::new(TrainProfStats::default());
}

#[inline]
fn train_prof_env() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| std::env::var("TRAIN_PROF").map(|v| v == "1").unwrap_or(false))
}

#[inline]
fn tprof_active() -> bool {
    if !train_prof_env() { return false; }
    TPROF.with(|p| p.borrow().active)
}

#[inline]
fn tprof_mark() -> Option<Instant> {
    if tprof_active() {
        backend::sync();
        Some(Instant::now())
    } else {
        None
    }
}

#[inline]
fn tprof_add(t0: Option<Instant>, f: impl FnOnce(&mut TrainProfStats, f64)) {
    if let Some(t) = t0 {
        backend::sync();
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        TPROF.with(|p| f(&mut p.borrow_mut(), ms));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    FullCausal,
    GatedDsca,
    LiftingDsca,
    KvMergeDsca,
    KvMergeUnb,
    MesKv,
    /// BF16 Tensor-Core WY-Chunked Gated DeltaNet (`head_dim = 64`), with optional Local SWA fusion.
    Gdn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopMode {
    None,
    /// Loop 0 writes and snapshots the MES-KV bank; Loops 1..K-1 query it read-only
    /// with exact end-to-end gradient flow into Loop 0's bank write.
    SharedBank,
    /// Every loop runs full MES-KV write+read; Loops 1..K-1 share a fixed conservative
    /// write-gate bias (`-1.5` added to `beta_logit`) so all `l >= 1` share one extrapolatable operator.
    FullWrite,
}

enum MesLoopFwdOpt<'a> {
    Standard,
    SharedWrite,
    SharedRead(&'a backend::MesKvSharedTape),
    FullWriteOffset(f32),
}

enum MesLoopBwdOpt<'a> {
    Standard,
    SharedWrite(&'a Buf, &'a Buf),
    SharedRead(&'a backend::MesKvSharedTape, &'a mut Buf, &'a mut Buf),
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
    Relu2Reuse,
}

impl FfnKind {
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "relu2" => Some(Self::Relu2),
            "relu2_reuse" => Some(Self::Relu2Reuse),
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
            Self::Relu2Reuse => "relu2_reuse",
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
    dense_reuse_tau: f32, // >0: causal non-adjacent FFN reuse threshold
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
            dense_w: 0, dense_bit2: false, dense_reuse_tau: 0.0, looped_w: 0, moe_d_e: 0,
            pkm_rank: 0, clifford_w: 0, use_engram: false, engram_v2: false,
        };
        match kind {
            FfnKind::Relu2 => s.dense_w = 4 * dim,
            FfnKind::Relu2Reuse => { s.dense_w = 4 * dim; s.dense_reuse_tau = 0.80; }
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
    swa_only: bool,
    pure_global: bool,
    mes_bank_cap: usize,
    mes_tau: f32,
    mes_use_key_shift: bool,
    mes_indep_swa_ks: bool,
    mes_use_lse_merge: bool,
    mes_fixed_beta: Option<f32>,
    global_key_shift: bool,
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
    beta_w: Buf,
    shift_w: Buf,
    gdn_b_a: Buf,
    gdn_b_b: Buf,
    gdn_norm: Buf,
    ks_w: Buf,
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
        let (beta_w, shift_w) = if attn_kind == AttnKind::MesKv || attn_kind == AttnKind::Gdn {
            (rng.normal_buf(n_heads * dim, 0.02), rng.normal_buf(n_heads * dim, 0.02))
        } else {
            (Buf::zeros(1), Buf::zeros(1))
        };
        let (gdn_b_a, gdn_b_b, gdn_norm) = if attn_kind == AttnKind::Gdn {
            (Buf::from_slice(&vec![2.0; n_heads]), Buf::from_slice(&vec![-1.0; n_heads]), Buf::from_slice(&vec![1.0; dim]))
        } else {
            (Buf::zeros(1), Buf::zeros(1), Buf::zeros(1))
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
            dim, n_heads, head_dim, swa_window, blk_sz, attn_kind, swa_only: false,
            pure_global: false, mes_bank_cap: 256, mes_tau: 0.70, mes_use_key_shift: true, mes_indep_swa_ks: false, mes_use_lse_merge: false, mes_fixed_beta: None,
            global_key_shift: false,
            spec,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, 0.02),
            q_norm: Buf::from_slice(&vec![1.0; head_dim]),
            k_norm: Buf::from_slice(&vec![1.0; head_dim]),
            v_res_alpha: Buf::from_slice(&vec![0.1; dim]),
            lift_w, lift_pos, lift_gamma, gate_loc_w, gate_glb_w, beta_w, shift_w,
            gdn_b_a, gdn_b_b, gdn_norm, ks_w: Buf::zeros(1),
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
        if self.attn_kind == AttnKind::MesKv || self.attn_kind == AttnKind::Gdn {
            p += self.beta_w.len() + self.shift_w.len();
        }
        if self.attn_kind == AttnKind::Gdn {
            p += self.gdn_b_a.len() + self.gdn_b_b.len() + self.gdn_norm.len();
        }
        if self.global_key_shift && self.ks_w.len() > 1 {
            p += self.ks_w.len();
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
    lift_w: Buf, lift_pos: Buf, lift_gamma: Buf, gate_loc_w: Buf, gate_glb_w: Buf, beta_w: Buf, shift_w: Buf,
    gdn_b_a: Buf, gdn_b_b: Buf, gdn_norm: Buf, ks_w: Buf, out_proj_w: Buf,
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
            beta_w: Buf::zeros(b.beta_w.len()), shift_w: Buf::zeros(b.shift_w.len()),
            gdn_b_a: Buf::zeros(b.gdn_b_a.len()), gdn_b_b: Buf::zeros(b.gdn_b_b.len()),
            gdn_norm: Buf::zeros(b.gdn_norm.len()), ks_w: Buf::zeros(b.ks_w.len()),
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
        self.gate_loc_w.zero_fill(); self.gate_glb_w.zero_fill(); self.beta_w.zero_fill(); self.shift_w.zero_fill();
        self.gdn_b_a.zero_fill(); self.gdn_b_b.zero_fill(); self.gdn_norm.zero_fill(); self.ks_w.zero_fill(); self.out_proj_w.zero_fill();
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
    lift_w: Opt1D, lift_pos: Opt1D, lift_gamma: Opt1D, gate_loc_w: Opt1D, gate_glb_w: Opt1D, beta_w: Opt1D, shift_w: Opt1D,
    gdn_b_a: Opt1D, gdn_b_b: Opt1D, gdn_norm: Opt1D, ks_w: Opt1D, out_proj_w: Opt2D,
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
            beta_w: Opt1D::new(b.beta_w.len()), shift_w: Opt1D::new(b.shift_w.len()),
            gdn_b_a: Opt1D::new(b.gdn_b_a.len()), gdn_b_b: Opt1D::new(b.gdn_b_b.len()),
            gdn_norm: Opt1D::new(b.gdn_norm.len()), ks_w: Opt1D::new(b.ks_w.len()),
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
    fn step(&mut self, b: &mut GridBlock, g: &GridGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_large_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if !(skip_large_nm && self.qkv_w.use_normuon) {
            self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
        }
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.v_res_alpha.step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
        if b.attn_kind != AttnKind::FullCausal {
            self.gate_loc_w.step(&mut b.gate_loc_w, &g.gate_loc_w, lr, wd, s, eff);
            self.gate_glb_w.step(&mut b.gate_glb_w, &g.gate_glb_w, lr, wd, s, eff);
        }
        if (b.attn_kind == AttnKind::MesKv || b.attn_kind == AttnKind::Gdn) && !b.swa_only {
            self.beta_w.step(&mut b.beta_w, &g.beta_w, lr, wd, s, eff);
            self.shift_w.step(&mut b.shift_w, &g.shift_w, lr, wd, s, eff);
        }
        if b.attn_kind == AttnKind::Gdn && !b.swa_only {
            self.gdn_b_a.step(&mut b.gdn_b_a, &g.gdn_b_a, lr, 0.0, s, eff);
            self.gdn_b_b.step(&mut b.gdn_b_b, &g.gdn_b_b, lr, 0.0, s, eff);
            self.gdn_norm.step(&mut b.gdn_norm, &g.gdn_norm, lr, 0.0, s, eff);
        }
        if b.global_key_shift && b.ks_w.len() > 1 {
            self.ks_w.step(&mut b.ks_w, &g.ks_w, lr, wd, s, eff);
        }
        if b.attn_kind == AttnKind::LiftingDsca {
            self.lift_w.step(&mut b.lift_w, &g.lift_w, lr, 0.0, s, eff);
            self.lift_pos.step(&mut b.lift_pos, &g.lift_pos, lr, 0.0, s, eff);
            self.lift_gamma.step(&mut b.lift_gamma, &g.lift_gamma, lr, 0.0, s, eff);
        }
        if !(skip_large_nm && self.out_proj_w.use_normuon) {
            self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
        }
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if b.spec.dense_w > 0 || b.spec.looped_w > 0 || b.spec.clifford_w > 0 {
            if !(skip_large_nm && self.w1.use_normuon) {
                self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
            }
            if !(skip_large_nm && self.w2.use_normuon) {
                self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
            }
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
    q_nope: Option<(Buf, usize)>,
    k_nope: Option<(Buf, usize)>,
    o_swa: Buf,
    lse_swa: Buf,
    kb: Option<Buf>,
    vb: Option<Buf>,
    kv_bank_s: Option<Buf>,
    kv_bank_pos: Option<Buf>,
    kv_assign: Option<Buf>,
    pi_lift: Option<Buf>,
    o_lm: Option<Buf>,
    lse_lm: Option<Buf>,
    gloc: Option<Buf>,
    gglb: Option<Buf>,
    mes_beta_logit: Option<Buf>,
    mes_shift_logit: Option<Buf>,
    mes_q_nope: Option<Buf>,
    mes_k_nope: Option<Buf>,
    mes_k_mes: Option<Buf>,
    mes_tape: Option<backend::MesKvTape>,
    mes_shared_tape: Option<backend::MesKvSharedTape>,
    gdn_tape: Option<(Buf, Buf, Buf, Buf, Buf, Buf)>, // (q_normed, k_normed, alpha, beta, s_ckpt, o_del_raw)
    ks_tape: Option<(Buf, Buf, Buf)>, // (q_pre_ks, k_pre_ks, shift_logit)
    attn_out: Buf,
    x1: Buf,
    h2: Buf,
    dense_u: Option<Buf>,
    dense_u_bf16: bool,
    dense_reuse_map: Option<(Vec<i32>, Vec<i32>)>,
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
    pub grad_ckpt: bool,
    pub local_blocks: bool,
    pub stateful_kv: bool,
    pub bank_cap: usize,
    pub loop_mode: LoopMode,
    pub loop_iters: usize,
    pub reset_lanes: Vec<i32>,
    st_bk: Vec<Buf>,
    st_bv: Vec<Buf>,
    st_bs: Vec<Buf>,
    st_bp: Vec<Buf>,
    st_act: Vec<Buf>,
}

#[derive(Clone, Debug)]
pub struct MesLayerStat {
    pub layer_idx: usize,
    pub n_heads: usize,
    pub bank_cap: usize,
    pub updated_tokens: usize,
    pub inserts: usize,
    pub merges: usize,
    pub evicts: usize,
    pub drops: usize,
    pub active_slots_sum: usize,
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
            grad_ckpt: false,
            local_blocks: false,
            stateful_kv: false,
            bank_cap: 0,
            loop_mode: LoopMode::None,
            loop_iters: 1,
            reset_lanes: Vec::new(),
            st_bk: Vec::new(),
            st_bv: Vec::new(),
            st_bs: Vec::new(),
            st_bp: Vec::new(),
            st_act: Vec::new(),
        }
    }

    pub fn enable_stateful_kv(&mut self, batch: usize, bank_cap: usize) {
        let n_layers = self.blocks.len();
        let nh = self.blocks[0].n_heads;
        let hd = self.blocks[0].head_dim;
        let bh = batch * nh;
        let neg_inf_bp = f32::from_bits((-1000000i32) as u32);
        self.stateful_kv = true;
        self.bank_cap = bank_cap;
        self.reset_lanes = vec![0; batch];
        self.st_bk = (0..n_layers).map(|_| Buf::zeros(bh * bank_cap * hd)).collect();
        self.st_bv = (0..n_layers).map(|_| Buf::zeros(bh * bank_cap * hd)).collect();
        self.st_bs = (0..n_layers).map(|_| Buf::zeros(bh * bank_cap)).collect();
        self.st_bp = (0..n_layers).map(|_| Buf::from_slice(&vec![neg_inf_bp; bh * bank_cap])).collect();
        self.st_act = (0..n_layers).map(|_| Buf::zeros(bh)).collect();
    }

    pub fn set_reset_lanes(&mut self, lanes: &[i32]) {
        self.reset_lanes = lanes.to_vec();
    }

    pub fn set_swa_prefix(&mut self, n_swa: usize) {
        for (i, b) in self.blocks.iter_mut().enumerate() {
            b.swa_only = i < n_swa;
        }
    }

    /// Place global/MES-KV attention on every `stride`-th layer (1-indexed: stride-1, 2*stride-1, ...);
    /// all other layers use SWA-only. E.g. stride=3 on 12L -> 4 MES-KV layers (3:1 SWA:MES ratio).
    pub fn set_global_stride(&mut self, stride: usize) {
        let s = stride.max(1);
        for (i, b) in self.blocks.iter_mut().enumerate() {
            b.swa_only = ((i + 1) % s) != 0;
        }
    }

    pub fn set_pure_global(&mut self, pure: bool) {
        for b in self.blocks.iter_mut() {
            b.pure_global = pure;
        }
    }

    pub fn set_mes_ablation(&mut self, bank_cap: usize, tau: f32, use_key_shift: bool, fixed_beta: Option<f32>) {
        for b in self.blocks.iter_mut() {
            b.mes_bank_cap = bank_cap;
            b.mes_tau = tau;
            b.mes_use_key_shift = use_key_shift;
            b.mes_fixed_beta = fixed_beta;
        }
    }

    pub fn set_mes_v29(&mut self, indep_swa_ks: bool, use_lse_merge: bool) {
        for b in &mut self.blocks {
            b.mes_indep_swa_ks = indep_swa_ks;
            b.mes_use_lse_merge = use_lse_merge;
        }
    }

    pub fn set_global_key_shift(&mut self, enabled: bool, seed: u64) {
        let mut rng = Rng::new(seed);
        for ((b, g), o) in self.blocks.iter_mut().zip(self.g_blocks.iter_mut()).zip(self.opt_blocks.iter_mut()) {
            b.global_key_shift = enabled;
            if enabled && b.ks_w.len() <= 1 {
                b.ks_w = rng.normal_buf(b.n_heads * b.dim, 0.02);
                g.ks_w = Buf::zeros(b.ks_w.len());
                o.ks_w = Opt1D::new(b.ks_w.len());
            }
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
        if train_prof_env() {
            let act = self.step_count == 5;
            TPROF.with(|p| {
                let mut st = p.borrow_mut();
                if act { *st = TrainProfStats { active: true, ..Default::default() }; }
                else { st.active = false; }
            });
        }
        let tp = tprof_mark();
        self.g_emb.zero_fill();
        self.g_w_tail.zero_fill();
        self.g_p_tail.zero_fill();
        for g in &mut self.g_blocks { g.zero_fill(); }
        if let Some(ref mut gmb) = self.g_moe_bank { gmb.zero_fill(); }
        if let Some(ref mut geg) = self.g_engram { for t in &mut geg.tables { t.zero_fill(); } }
        self.g_norm_f.zero_fill();
        tprof_add(tp, |s, ms| s.zero_grad += ms);
    }

    fn forward_block(
        b: &mut GridBlock, moe_bank: Option<&MoeBank>, engram_raw: Option<&Buf>,
        x: &Buf, batch: usize, seq_len: usize, v_first: Option<&Buf>, update_bias: bool,
        stateful_bank: Option<(&mut Buf, &mut Buf, &mut Buf, &mut Buf, &mut Buf, &[i32], usize)>,
    ) -> (Buf, GridTape, Buf) {
        Self::forward_block_ex(b, moe_bank, engram_raw, x, batch, seq_len, v_first, update_bias, stateful_bank, MesLoopFwdOpt::Standard)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_block_ex(
        b: &mut GridBlock, moe_bank: Option<&MoeBank>, engram_raw: Option<&Buf>,
        x: &Buf, batch: usize, seq_len: usize, v_first: Option<&Buf>, update_bias: bool,
        stateful_bank: Option<(&mut Buf, &mut Buf, &mut Buf, &mut Buf, &mut Buf, &[i32], usize)>,
        mes_opt: MesLoopFwdOpt<'_>,
    ) -> (Buf, GridTape, Buf) {
        let rows = batch * seq_len;
        let d = b.dim;
        let tp_qkv = tprof_mark();
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, d);
        let v_raw_ret = if v_first.is_none() {
            let mut vr = Buf::uninit(v_raw.len());
            vr.copy_range_from(0, &v_raw, 0, v_raw.len());
            vr
        } else {
            Buf::zeros(1)
        };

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
        let (q_nope_opt, k_nope_opt) = if b.attn_kind == AttnKind::KvMergeDsca {
            let mut qn = Buf::uninit(q_rot.len());
            qn.copy_range_from(0, &q_rot, 0, q_rot.len());
            let mut kn = Buf::uninit(k_rot.len());
            kn.copy_range_from(0, &k_rot, 0, k_rot.len());
            (Some(qn), Some(kn))
        } else {
            (None, None)
        };
        let unb_chunk_sz = b.swa_window.clamp(32, 256);
        let kvmerge_unb_pre = if b.attn_kind == AttnKind::KvMergeUnb && !b.swa_only {
            if let Some((sbk, sbv, sbs, sbp, sact, rst, bcap)) = stateful_bank {
                Some(backend::kvmerge_unb_stateful_fwd(
                    &q_rot, &k_rot, &v_eff,
                    sbk, sbv, sbs, sbp, sact, rst,
                    batch, seq_len, b.n_heads, b.head_dim, unb_chunk_sz, bcap, 0.80,
                ))
            } else {
                Some(backend::kvmerge_unb_fwd(
                    &q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, unb_chunk_sz, 0.80,
                ))
            }
        } else {
            None
        };
        tprof_add(tp_qkv, |s, ms| s.fwd_qkv += ms);
        let tp_mes = tprof_mark();
        let mes_kv_pre = if b.attn_kind == AttnKind::MesKv && !b.swa_only {
            match mes_opt {
                MesLoopFwdOpt::SharedRead(shared_tape) => {
                    let (o_mes, lse_mes) = backend::mes_kv_readonly_fwd(
                        &q_rot, shared_tape, batch, seq_len, b.n_heads, b.head_dim,
                    );
                    let mut qn_save = Buf::uninit(q_rot.len());
                    qn_save.copy_range_from(0, &q_rot, 0, q_rot.len());
                    Some((None, None, Some(qn_save), None, None, None, None, o_mes, lse_mes))
                }
                MesLoopFwdOpt::SharedWrite => {
                    let beta_logit = if let Some(fb) = b.mes_fixed_beta {
                        Buf::from_slice(&vec![fb; rows * b.n_heads])
                    } else {
                        backend::linear(&h1, &b.beta_w, rows, d, b.n_heads)
                    };
                    let (shift_logit_opt, k_mes) = if b.mes_use_key_shift {
                        let sl = backend::linear(&h1, &b.shift_w, rows, d, b.n_heads);
                        let km = backend::mes_key_shift_fwd(&k_rot, &q_rot, &sl, batch, seq_len, b.n_heads, b.head_dim);
                        (Some(sl), km)
                    } else {
                        let mut km = Buf::uninit(k_rot.len());
                        km.copy_range_from(0, &k_rot, 0, k_rot.len());
                        (None, km)
                    };
                    let (stape, o_mes, lse_mes) = backend::mes_kv_fwd_shared(
                        &q_rot, &k_mes, &v_eff, &beta_logit,
                        batch, seq_len, b.n_heads, b.head_dim, unb_chunk_sz, b.mes_bank_cap, b.mes_tau,
                    );
                    let mut qn_save = Buf::uninit(q_rot.len());
                    qn_save.copy_range_from(0, &q_rot, 0, q_rot.len());
                    let mut kn_save = Buf::uninit(k_rot.len());
                    kn_save.copy_range_from(0, &k_rot, 0, k_rot.len());
                    Some((Some(beta_logit), shift_logit_opt, Some(qn_save), Some(kn_save), Some(k_mes), None, Some(stape), o_mes, lse_mes))
                }
                MesLoopFwdOpt::Standard | MesLoopFwdOpt::FullWriteOffset(_) => {
                    let beta_logit = if let Some(fb) = b.mes_fixed_beta {
                        Buf::from_slice(&vec![fb; rows * b.n_heads])
                    } else {
                        let beta_raw = backend::linear(&h1, &b.beta_w, rows, d, b.n_heads);
                        if let MesLoopFwdOpt::FullWriteOffset(off) = mes_opt {
                            let bias = Buf::from_slice(&vec![off; b.n_heads]);
                            backend::add_bias(&beta_raw, &bias, b.n_heads)
                        } else {
                            beta_raw
                        }
                    };
                    let (shift_logit_opt, k_mes) = if b.mes_use_key_shift {
                        let sl = backend::linear(&h1, &b.shift_w, rows, d, b.n_heads);
                        let km = backend::mes_key_shift_fwd(&k_rot, &q_rot, &sl, batch, seq_len, b.n_heads, b.head_dim);
                        (Some(sl), km)
                    } else {
                        let mut km = Buf::uninit(k_rot.len());
                        km.copy_range_from(0, &k_rot, 0, k_rot.len());
                        (None, km)
                    };
                    let (mtape, o_mes, lse_mes) = backend::mes_kv_fwd(
                        &q_rot, &k_mes, &v_eff, &beta_logit,
                        batch, seq_len, b.n_heads, b.head_dim, unb_chunk_sz, b.mes_bank_cap, b.mes_tau,
                    );
                    let mut qn_save = Buf::uninit(q_rot.len());
                    qn_save.copy_range_from(0, &q_rot, 0, q_rot.len());
                    let mut kn_save = Buf::uninit(k_rot.len());
                    kn_save.copy_range_from(0, &k_rot, 0, k_rot.len());
                    Some((Some(beta_logit), shift_logit_opt, Some(qn_save), Some(kn_save), Some(k_mes), Some(mtape), None, o_mes, lse_mes))
                }
            }
        } else {
            None
        };
        tprof_add(tp_mes, |s, ms| s.fwd_mes += ms);
        let tp_qkv2 = tprof_mark();
        let mut ks_tape: Option<(Buf, Buf, Buf)> = None;
        let gdn_pre = if b.attn_kind == AttnKind::Gdn && !b.swa_only {
            assert_eq!(b.head_dim, 64, "AttnKind::Gdn requires head_dim == 64");
            let unit_gamma = Buf::from_slice(&vec![0.125f32; b.head_dim]);
            let q_normed = backend::rmsnorm(&q_raw, &unit_gamma, rows * b.n_heads, b.head_dim, 1e-6);
            let k_normed = backend::rmsnorm(&k_raw, &unit_gamma, rows * b.n_heads, b.head_dim, 1e-6);
            let k_gdn = if b.global_key_shift {
                let sl = backend::linear(&h1, &b.ks_w, rows, d, b.n_heads);
                let kg = backend::mes_key_shift_fwd(&k_normed, &q_normed, &sl, batch, seq_len, b.n_heads, b.head_dim);
                let mut q_pre = Buf::uninit(q_normed.len());
                q_pre.copy_range_from(0, &q_normed, 0, q_normed.len());
                let mut k_pre = Buf::uninit(k_normed.len());
                k_pre.copy_range_from(0, &k_normed, 0, k_normed.len());
                ks_tape = Some((q_pre, k_pre, sl));
                kg
            } else {
                k_normed
            };
            let a_lin = backend::linear(&h1, &b.shift_w, rows, d, b.n_heads);
            let alpha = backend::sigmoid_bias(&a_lin, &b.gdn_b_a, rows, b.n_heads);
            let b_lin = backend::linear(&h1, &b.beta_w, rows, d, b.n_heads);
            let beta = backend::sigmoid_bias(&b_lin, &b.gdn_b_b, rows, b.n_heads);
            let (o_del_raw, s_ckpt) = backend::delta_fwp_fwd(&q_normed, &k_gdn, &v_eff, &alpha, &beta, batch, seq_len, b.n_heads);
            let o_del = backend::rmsnorm(&o_del_raw, &b.gdn_norm, rows, d, 1e-6);
            Some((q_normed, k_gdn, alpha, beta, s_ckpt, o_del_raw, o_del))
        } else {
            None
        };
        if b.global_key_shift && (b.attn_kind == AttnKind::FullCausal || b.swa_only || (b.attn_kind == AttnKind::MesKv && b.mes_indep_swa_ks)) {
            let mut q_pre = Buf::uninit(q_rot.len());
            q_pre.copy_range_from(0, &q_rot, 0, q_rot.len());
            let mut k_pre = Buf::uninit(k_rot.len());
            k_pre.copy_range_from(0, &k_rot, 0, k_rot.len());
            let sl = backend::linear(&h1, &b.ks_w, rows, d, b.n_heads);
            k_rot = backend::mes_key_shift_fwd(&k_pre, &q_pre, &sl, batch, seq_len, b.n_heads, b.head_dim);
            ks_tape = Some((q_pre, k_pre, sl));
        } else if b.global_key_shift && b.attn_kind == AttnKind::MesKv && !b.swa_only {
            if let Some((_, Some(_), _, _, Some(ref k_mes), _, _, _, _)) = mes_kv_pre {
                k_rot.copy_range_from(0, k_mes, 0, k_rot.len());
            }
        }
        backend::rope_qk_inplace_batched(&mut q_rot, &mut k_rot, batch, seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        tprof_add(tp_qkv2, |s, ms| s.fwd_qkv += ms);

        let tp_sdpa = tprof_mark();
        let (o_swa, lse_swa, kb, vb, kv_bank_s, kv_bank_pos, kv_assign, pi_lift, o_lm, lse_lm, gloc, gglb, mes_beta_logit, mes_shift_logit, mes_q_nope, mes_k_nope, mes_k_mes, mes_tape, mes_shared_tape, gdn_tape, attn_out) = match b.attn_kind {
            AttnKind::FullCausal => {
                let (o, lse) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, None);
                (o, lse, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, Buf::zeros(1))
            }
            AttnKind::Gdn => {
                if b.swa_only {
                    let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, Some(b.swa_window));
                    let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
                    let g_swa = backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
                    (o_swa, lse_swa, None, None, None, None, None, None, None, None, Some(gloc), None, None, None, None, None, None, None, None, None, g_swa)
                } else {
                    let (qn, kn, alpha, beta, s_ckpt, o_del_raw, o_del) = gdn_pre.unwrap();
                    let gglb = backend::linear(&h1, &b.gate_glb_w, rows, d, b.n_heads);
                    let g_del = backend::head_gate_fwd(&o_del, &gglb, rows, b.n_heads, b.head_dim);
                    if b.pure_global {
                        (Buf::zeros(1), Buf::zeros(1), None, None, None, None, None, None, Some(o_del), None, None, Some(gglb), None, None, None, None, None, None, None, Some((qn, kn, alpha, beta, s_ckpt, o_del_raw)), g_del)
                    } else {
                        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, Some(b.swa_window));
                        let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
                        let g_swa = backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
                        let attn_out = backend::axpy(&g_swa, &g_del, 1.0);
                        (o_swa, lse_swa, None, None, None, None, None, None, Some(o_del), None, Some(gloc), Some(gglb), None, None, None, None, None, None, None, Some((qn, kn, alpha, beta, s_ckpt, o_del_raw)), attn_out)
                    }
                }
            }
            AttnKind::GatedDsca | AttnKind::LiftingDsca | AttnKind::KvMergeDsca | AttnKind::KvMergeUnb | AttnKind::MesKv => {
                if b.swa_only {
                    let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, Some(b.swa_window));
                    let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
                    let g_swa = backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
                    (o_swa, lse_swa, None, None, None, None, None, None, None, None, Some(gloc), None, None, None, None, None, None, None, None, None, g_swa)
                } else {
                    let (kb, vb, kv_bs, kv_bp, kv_as, pi, o_lm, lse_lm, m_blog, m_slog, m_qn, m_kn, m_km, m_tape, m_stape) = if let Some((blog, slog, qns, kns, kmes, mtape, stape, o, lse)) = mes_kv_pre {
                        (None, None, None, None, None, None, o, lse, blog, slog, qns, kns, kmes, mtape, stape)
                    } else if let Some((asg, hact, hbp, o, lse)) = kvmerge_unb_pre {
                        (Some(hact), Some(hbp), None, None, Some(asg), None, o, lse, None, None, None, None, None, None, None)
                    } else if b.attn_kind == AttnKind::KvMergeDsca {
                        let qn = q_nope_opt.as_ref().unwrap();
                        let kn = k_nope_opt.as_ref().unwrap();
                        let (bk, bv, bs, bp, asg, o, lse) = backend::kvmerge_attn_fwd(
                            qn, kn, &v_eff, batch, seq_len, b.n_heads, b.head_dim, 64, 0.50,
                        );
                        (Some(bk), Some(bv), Some(bs), Some(bp), Some(asg), None, o, lse, None, None, None, None, None, None, None)
                    } else if b.attn_kind == AttnKind::LiftingDsca {
                        let (kb, vb, pi, o, lse) = backend::lifting_landmark_attn_fwd(
                            &q_rot, &k_rot, &v_eff, &b.lift_w, &b.lift_pos, &b.lift_gamma,
                            batch, seq_len, b.n_heads, b.head_dim, b.blk_sz,
                        );
                        (Some(kb), Some(vb), None, None, None, Some(pi), o, lse, None, None, None, None, None, None, None)
                    } else {
                        let (kb, vb, o, lse) = backend::landmark_attn_fwd(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, b.blk_sz);
                        (Some(kb), Some(vb), None, None, None, None, o, lse, None, None, None, None, None, None, None)
                    };
                    let gglb = backend::linear(&h1, &b.gate_glb_w, rows, d, b.n_heads);
                    if b.pure_global && b.attn_kind == AttnKind::MesKv {
                        let g_lm = backend::head_gate_fwd(&o_lm, &gglb, rows, b.n_heads, b.head_dim);
                        (Buf::zeros(1), Buf::zeros(1), kb, vb, kv_bs, kv_bp, kv_as, pi, Some(o_lm), Some(lse_lm), None, Some(gglb), m_blog, m_slog, m_qn, m_kn, m_km, m_tape, m_stape, None, g_lm)
                    } else if b.attn_kind == AttnKind::MesKv && b.mes_use_lse_merge {
                        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, Some(b.swa_window));
                        let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
                        let attn_out = backend::mes_lse_merge_fwd(
                            &o_swa, &lse_swa, &o_lm, &lse_lm, &gloc, &gglb,
                            batch, seq_len, b.n_heads, b.head_dim,
                        );
                        (o_swa, lse_swa, kb, vb, kv_bs, kv_bp, kv_as, pi, Some(o_lm), Some(lse_lm), Some(gloc), Some(gglb), m_blog, m_slog, m_qn, m_kn, m_km, m_tape, m_stape, None, attn_out)
                    } else {
                        let g_lm = backend::head_gate_fwd(&o_lm, &gglb, rows, b.n_heads, b.head_dim);
                        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, Some(b.swa_window));
                        let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
                        let g_swa = backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
                        let attn_out = backend::axpy(&g_swa, &g_lm, 1.0);
                        (o_swa, lse_swa, kb, vb, kv_bs, kv_bp, kv_as, pi, Some(o_lm), Some(lse_lm), Some(gloc), Some(gglb), m_blog, m_slog, m_qn, m_kn, m_km, m_tape, m_stape, None, attn_out)
                    }
                }
            }
        };

        tprof_add(tp_sdpa, |s, ms| s.fwd_sdpa += ms);
        let tp_oproj = tprof_mark();
        let proj = backend::linear(if b.attn_kind == AttnKind::FullCausal { &o_swa } else { &attn_out }, &b.out_proj_w, rows, d, d);
        let x1 = backend::axpy(x, &proj, 1.0);
        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);

        let mut x2 = Buf::uninit(x1.len());
        x2.copy_range_from(0, &x1, 0, x1.len());
        tprof_add(tp_oproj, |s, ms| s.fwd_oproj += ms);

        let tp_ffn = tprof_mark();
        // Branch 1: Dense ReLU^2 (optional 2-bit STE quantization or causal non-adjacent FFN reuse)
        let (dense_u, dense_u_bf16, dense_reuse_map) = if b.spec.dense_w > 0 {
            if b.spec.dense_reuse_tau > 0.0 {
                let (active_idx, row_to_act) = backend::ffn_reuse_route(&h2, batch, seq_len, d, b.spec.dense_reuse_tau);
                let n_act = active_idx.len();
                let h2_act = backend::gather_rows(&h2, &active_idx, d);
                let u_act = backend::linear(&h2_act, &b.w1, n_act, d, b.spec.dense_w);
                let act_act = backend::relu2(&u_act);
                let mlp_act = backend::linear(&act_act, &b.w2, n_act, b.spec.dense_w, d);
                let mlp = backend::gather_rows(&mlp_act, &row_to_act, d);
                x2 = backend::axpy(&x2, &mlp, 1.0);
                (Some(u_act), false, Some((active_idx, row_to_act)))
            } else if !b.spec.dense_bit2 && backend::is_fast_gemm() && (rows * d * b.spec.dense_w) >= 4_000_000 && (rows * b.spec.dense_w) % 2 == 0 {
                let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut x2, rows, d, b.spec.dense_w);
                (Some(u_bf), true, None)
            } else {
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
                (Some(u), false, None)
            }
        } else {
            (None, false, None)
        };
        tprof_add(tp_ffn, |s, ms| s.fwd_ffn += ms);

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
            q_nope: q_nope_opt.as_ref().map(backend::pack_bf16),
            k_nope: None,
            o_swa, lse_swa, kb, vb, kv_bank_s, kv_bank_pos, kv_assign, pi_lift, o_lm, lse_lm, gloc, gglb, mes_beta_logit, mes_shift_logit, mes_q_nope, mes_k_nope, mes_k_mes, mes_tape, mes_shared_tape, gdn_tape, ks_tape, attn_out, x1, h2,
            dense_u, dense_u_bf16, dense_reuse_map, looped, moe, pkm, cliff_uv, engram_out,
        };
        (x2, tape, v_raw_ret)
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_block(
        b: &GridBlock, moe_bank: Option<&MoeBank>, engram_raw: Option<&Buf>,
        tape: &GridTape, dx2: &Buf,
        g: &mut GridGrads, g_moe_bank: Option<&mut MoeBankGrads>,
        d_engram_raw: Option<&mut Buf>,
        v_first: Option<&Buf>, dv_first_acc: Option<&mut Buf>, dv_first_in: Option<&Buf>,
        stateful_final_bank: Option<(&Buf, &Buf, &Buf, usize)>,
    ) -> Buf {
        Self::backward_block_ex(
            b, moe_bank, engram_raw, tape, dx2, g, g_moe_bank, d_engram_raw,
            v_first, dv_first_acc, dv_first_in, stateful_final_bank, MesLoopBwdOpt::Standard,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_block_ex(
        b: &GridBlock, moe_bank: Option<&MoeBank>, engram_raw: Option<&Buf>,
        tape: &GridTape, dx2: &Buf,
        g: &mut GridGrads, mut g_moe_bank: Option<&mut MoeBankGrads>,
        mut d_engram_raw: Option<&mut Buf>,
        v_first: Option<&Buf>, mut dv_first_acc: Option<&mut Buf>, dv_first_in: Option<&Buf>,
        stateful_final_bank: Option<(&Buf, &Buf, &Buf, usize)>,
        mes_bwd_opt: MesLoopBwdOpt<'_>,
    ) -> Buf {
        let rows = tape.batch * tape.seq_len;
        let d = b.dim;
        let tp_bffn = tprof_mark();
        let mut dh2_opt: Option<Buf> = None;
        let mut accum_dh2 = |part: Buf| {
            dh2_opt = Some(match dh2_opt.take() {
                None => part,
                Some(prev) => backend::axpy(&prev, &part, 1.0),
            });
        };

        if let Some(ref u) = tape.dense_u {
            if let Some((ref active_idx, ref row_to_act)) = tape.dense_reuse_map {
                let n_act = active_idx.len();
                let mut d_mlp_act = Buf::zeros(n_act * d);
                backend::scatter_add_rows(dx2, row_to_act, &mut d_mlp_act, d);
                let act = backend::relu2(u);
                let dact = backend::linear_backward(&d_mlp_act, &act, &b.w2, &mut g.w2, n_act, b.spec.dense_w, d);
                let du = backend::relu2_backward(u, &dact);
                let h2_act = backend::gather_rows(&tape.h2, active_idx, d);
                let dh2_act = backend::linear_backward(&du, &h2_act, &b.w1, &mut g.w1, n_act, d, b.spec.dense_w);
                let mut dh2_full = Buf::zeros(rows * d);
                backend::scatter_rows(&dh2_act, active_idx, &mut dh2_full, d);
                accum_dh2(dh2_full);
            } else if tape.dense_u_bf16 {
                let dh2_d = backend::ffn_relu2_bwd_bf16(
                    dx2, &tape.h2, u, &b.w1, &b.w2, &mut g.w1, &mut g.w2, rows, d, b.spec.dense_w,
                );
                accum_dh2(dh2_d);
            } else {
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
        tprof_add(tp_bffn, |s, ms| s.bwd_ffn += ms);

        let tp_bop = tprof_mark();
        let d_attn_out = backend::linear_backward(
            &dx1,
            if b.attn_kind == AttnKind::FullCausal { &tape.o_swa } else { &tape.attn_out },
            &b.out_proj_w, &mut g.out_proj_w, rows, d, d,
        );
        tprof_add(tp_bop, |s, ms| s.bwd_oproj += ms);

        let tp_bsdpa = tprof_mark();
        let is_std_mes = b.attn_kind == AttnKind::MesKv && !b.swa_only && matches!(mes_bwd_opt, MesLoopBwdOpt::Standard);
        let mut gdn_dq_raw_extra: Option<Buf> = None;
        let mut gdn_dk_raw_extra: Option<Buf> = None;
        let (mut dq_rot, mut dk_rot, dv_eff, mut dh1_gates) = match b.attn_kind {
            AttnKind::FullCausal => {
                let (dq, dk, dv) = backend::online_sdpa_backward_batched(
                    &tape.q_rot, &tape.k_rot, &tape.v_eff, &tape.o_swa, &d_attn_out, &tape.lse_swa,
                    tape.batch, tape.seq_len, b.n_heads, b.head_dim, None,
                );
                (dq, dk, dv, None)
            }
            AttnKind::Gdn => {
                if b.swa_only {
                    let gloc = tape.gloc.as_ref().unwrap();
                    let (do_swa, dgloc) = backend::head_gate_bwd(&tape.o_swa, gloc, &d_attn_out, rows, b.n_heads, b.head_dim);
                    let dh1_loc = backend::linear_backward(&dgloc, &tape.h1, &b.gate_loc_w, &mut g.gate_loc_w, rows, d, b.n_heads);
                    let (mut dq_swa, mut dk_swa, dv_swa) = backend::online_sdpa_backward_batched(
                        &tape.q_rot, &tape.k_rot, &tape.v_eff, &tape.o_swa, &do_swa, &tape.lse_swa,
                        tape.batch, tape.seq_len, b.n_heads, b.head_dim, Some(b.swa_window),
                    );
                    backend::rope_backward_inplace_batched(&mut dq_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                    backend::rope_backward_inplace_batched(&mut dk_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                    (dq_swa, dk_swa, dv_swa, Some(dh1_loc))
                } else {
                    let gglb = tape.gglb.as_ref().unwrap();
                    let o_del = tape.o_lm.as_ref().unwrap();
                    let (qn, kn, alpha, beta, s_ckpt, o_del_raw) = tape.gdn_tape.as_ref().unwrap();
                    let (do_del, dgglb) = backend::head_gate_bwd(o_del, gglb, &d_attn_out, rows, b.n_heads, b.head_dim);
                    let mut dh1_g = backend::linear_backward(&dgglb, &tape.h1, &b.gate_glb_w, &mut g.gate_glb_w, rows, d, b.n_heads);

                    let do_del_raw = backend::rmsnorm_backward(o_del_raw, &b.gdn_norm, &do_del, &mut g.gdn_norm, rows, d, 1e-6);
                    let (mut dq_del, dk_del, dv_del, dalpha, dbeta) = backend::delta_fwp_bwd(
                        qn, kn, &tape.v_eff, alpha, beta, &do_del_raw, s_ckpt,
                        tape.batch, tape.seq_len, b.n_heads,
                    );
                    let dk_del_pre = if let Some((q_pre, k_pre, sl)) = tape.ks_tape.as_ref() {
                        let mut dk_orig = Buf::zeros(k_pre.len());
                        let dshift_logit = backend::mes_key_shift_bwd(
                            k_pre, q_pre, sl, &dk_del, &mut dk_orig, &mut dq_del,
                            tape.batch, tape.seq_len, b.n_heads, b.head_dim,
                        );
                        let dh1_ks = backend::linear_backward(&dshift_logit, &tape.h1, &b.ks_w, &mut g.ks_w, rows, d, b.n_heads);
                        dh1_g = backend::axpy(&dh1_g, &dh1_ks, 1.0);
                        dk_orig
                    } else {
                        dk_del
                    };
                    let da_log = backend::sigmoid_bias_bwd(alpha, &dalpha, &mut g.gdn_b_a, rows, b.n_heads);
                    let dh1_a = backend::linear_backward(&da_log, &tape.h1, &b.shift_w, &mut g.shift_w, rows, d, b.n_heads);
                    let db_log = backend::sigmoid_bias_bwd(beta, &dbeta, &mut g.gdn_b_b, rows, b.n_heads);
                    let dh1_b = backend::linear_backward(&db_log, &tape.h1, &b.beta_w, &mut g.beta_w, rows, d, b.n_heads);
                    dh1_g = backend::axpy(&dh1_g, &dh1_a, 1.0);
                    dh1_g = backend::axpy(&dh1_g, &dh1_b, 1.0);

                    let unit_gamma = Buf::from_slice(&vec![0.125f32; b.head_dim]);
                    let mut dummy_g = Buf::zeros(b.head_dim);
                    gdn_dq_raw_extra = Some(backend::rmsnorm_backward(&tape.q_raw, &unit_gamma, &dq_del, &mut dummy_g, rows * b.n_heads, b.head_dim, 1e-6));
                    gdn_dk_raw_extra = Some(backend::rmsnorm_backward(&tape.k_raw, &unit_gamma, &dk_del_pre, &mut dummy_g, rows * b.n_heads, b.head_dim, 1e-6));

                    if b.pure_global {
                        (Buf::zeros(tape.q_rot.len()), Buf::zeros(tape.k_rot.len()), dv_del, Some(dh1_g))
                    } else {
                        let gloc = tape.gloc.as_ref().unwrap();
                        let (do_swa, dgloc) = backend::head_gate_bwd(&tape.o_swa, gloc, &d_attn_out, rows, b.n_heads, b.head_dim);
                        let dh1_loc = backend::linear_backward(&dgloc, &tape.h1, &b.gate_loc_w, &mut g.gate_loc_w, rows, d, b.n_heads);
                        dh1_g = backend::axpy(&dh1_g, &dh1_loc, 1.0);
                        let (mut dq_swa, mut dk_swa, dv_swa) = backend::online_sdpa_backward_batched(
                            &tape.q_rot, &tape.k_rot, &tape.v_eff, &tape.o_swa, &do_swa, &tape.lse_swa,
                            tape.batch, tape.seq_len, b.n_heads, b.head_dim, Some(b.swa_window),
                        );
                        backend::rope_backward_inplace_batched(&mut dq_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                        backend::rope_backward_inplace_batched(&mut dk_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                        let dv_tot = backend::axpy(&dv_swa, &dv_del, 1.0);
                        (dq_swa, dk_swa, dv_tot, Some(dh1_g))
                    }
                }
            }
            AttnKind::GatedDsca | AttnKind::LiftingDsca | AttnKind::KvMergeDsca | AttnKind::KvMergeUnb | AttnKind::MesKv => {
                if b.swa_only {
                    let gloc = tape.gloc.as_ref().unwrap();
                    let (do_swa, dgloc) = backend::head_gate_bwd(&tape.o_swa, gloc, &d_attn_out, rows, b.n_heads, b.head_dim);
                    let dh1_loc = backend::linear_backward(&dgloc, &tape.h1, &b.gate_loc_w, &mut g.gate_loc_w, rows, d, b.n_heads);
                    let (mut dq_swa, mut dk_swa, dv_swa) = backend::online_sdpa_backward_batched(
                        &tape.q_rot, &tape.k_rot, &tape.v_eff, &tape.o_swa, &do_swa, &tape.lse_swa,
                        tape.batch, tape.seq_len, b.n_heads, b.head_dim, Some(b.swa_window),
                    );
                    backend::rope_backward_inplace_batched(&mut dq_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                    backend::rope_backward_inplace_batched(&mut dk_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                    (dq_swa, dk_swa, dv_swa, Some(dh1_loc))
                } else {
                let gglb = tape.gglb.as_ref().unwrap();
                let o_lm = tape.o_lm.as_ref().unwrap();
                let lse_lm = tape.lse_lm.as_ref().unwrap();

                let use_lse = b.attn_kind == AttnKind::MesKv && b.mes_use_lse_merge && !b.pure_global;
                let (o_union_opt, do_lm, mut dh1_g, mut dq_swa, mut dk_swa, mut dv_swa) = if use_lse {
                    let gloc = tape.gloc.as_ref().unwrap();
                    let (o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                        &tape.o_swa, &tape.lse_swa, o_lm, lse_lm, gloc, gglb, &d_attn_out,
                        tape.batch, tape.seq_len, b.n_heads, b.head_dim,
                    );
                    let dh1_glb = backend::linear_backward(&dgglb, &tape.h1, &b.gate_glb_w, &mut g.gate_glb_w, rows, d, b.n_heads);
                    let dh1_loc = backend::linear_backward(&dgloc, &tape.h1, &b.gate_loc_w, &mut g.gate_loc_w, rows, d, b.n_heads);
                    let dh1_g = backend::axpy(&dh1_glb, &dh1_loc, 1.0);
                    let (dq_s, dk_s, dv_s) = backend::online_sdpa_backward_batched(
                        &tape.q_rot, &tape.k_rot, &tape.v_eff, &o_union, &do_swa, &tape.lse_swa,
                        tape.batch, tape.seq_len, b.n_heads, b.head_dim, Some(b.swa_window),
                    );
                    (Some(o_union), do_lm, dh1_g, dq_s, dk_s, dv_s)
                } else {
                    let (do_lm, dgglb) = backend::head_gate_bwd(o_lm, gglb, &d_attn_out, rows, b.n_heads, b.head_dim);
                    let mut dh1_g = backend::linear_backward(&dgglb, &tape.h1, &b.gate_glb_w, &mut g.gate_glb_w, rows, d, b.n_heads);
                    let (dq_s, dk_s, dv_s) = if b.pure_global && b.attn_kind == AttnKind::MesKv {
                        (Buf::zeros(tape.q_rot.len()), Buf::zeros(tape.k_rot.len()), Buf::zeros(tape.v_eff.len()))
                    } else {
                        let gloc = tape.gloc.as_ref().unwrap();
                        let (do_swa, dgloc) = backend::head_gate_bwd(&tape.o_swa, gloc, &d_attn_out, rows, b.n_heads, b.head_dim);
                        let dh1_loc = backend::linear_backward(&dgloc, &tape.h1, &b.gate_loc_w, &mut g.gate_loc_w, rows, d, b.n_heads);
                        dh1_g = backend::axpy(&dh1_g, &dh1_loc, 1.0);
                        backend::online_sdpa_backward_batched(
                            &tape.q_rot, &tape.k_rot, &tape.v_eff, &tape.o_swa, &do_swa, &tape.lse_swa,
                            tape.batch, tape.seq_len, b.n_heads, b.head_dim, Some(b.swa_window),
                        )
                    };
                    (None, do_lm, dh1_g, dq_s, dk_s, dv_s)
                };
                let o_lm_bwd = o_union_opt.as_ref().unwrap_or(o_lm);
                let unb_chunk_sz = b.swa_window.clamp(32, 256);
                let dq_lm = if b.attn_kind == AttnKind::MesKv {
                    if !b.pure_global {
                        backend::rope_qk_backward_inplace_batched(&mut dq_swa, &mut dk_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                        if b.global_key_shift && b.mes_indep_swa_ks {
                            if let Some((q_pre, k_pre, sl)) = tape.ks_tape.as_ref() {
                                let mut dk_swa_orig = Buf::zeros(k_pre.len());
                                let dsl = backend::mes_key_shift_bwd(
                                    k_pre, q_pre, sl, &dk_swa, &mut dk_swa_orig, &mut dq_swa,
                                    tape.batch, tape.seq_len, b.n_heads, b.head_dim,
                                );
                                let dh1_ks = backend::linear_backward(&dsl, &tape.h1, &b.ks_w, &mut g.ks_w, rows, d, b.n_heads);
                                dh1_g = backend::axpy(&dh1_g, &dh1_ks, 1.0);
                                dk_swa = dk_swa_orig;
                            }
                        }
                    }
                    let qn = tape.mes_q_nope.as_ref().unwrap();
                    match mes_bwd_opt {
                        MesLoopBwdOpt::SharedRead(shared_tape, ext_gk, ext_gv) => {
                            backend::mes_kv_readonly_bwd(
                                qn, shared_tape, o_lm_bwd, &do_lm, lse_lm,
                                Some(ext_gk), Some(ext_gv),
                                tape.batch, tape.seq_len, b.n_heads, b.head_dim,
                            )
                        }
                        MesLoopBwdOpt::SharedWrite(ext_gk, ext_gv) => {
                            let kn = tape.mes_k_nope.as_ref().unwrap();
                            let k_mes = tape.mes_k_mes.as_ref().unwrap();
                            let mut dk_mes = Buf::zeros(kn.len());
                            let (mut dq_mes, dbeta_logit) = backend::mes_kv_bwd_shared(
                                qn, k_mes, &tape.v_eff,
                                tape.mes_beta_logit.as_ref().unwrap(),
                                tape.mes_shared_tape.as_ref().unwrap(),
                                Some(ext_gk), Some(ext_gv),
                                o_lm_bwd, &do_lm, lse_lm, &mut dk_mes, &mut dv_swa,
                                tape.batch, tape.seq_len, b.n_heads, b.head_dim,
                            );
                            if let Some(s_logit) = tape.mes_shift_logit.as_ref() {
                                let (dk_for_ks, mut dk_base) = if b.global_key_shift && !b.mes_indep_swa_ks {
                                    (backend::axpy(&dk_mes, &dk_swa, 1.0), Buf::zeros(kn.len()))
                                } else {
                                    (dk_mes, dk_swa)
                                };
                                let dshift_logit = backend::mes_key_shift_bwd(
                                    kn, qn, s_logit, &dk_for_ks, &mut dk_base, &mut dq_mes,
                                    tape.batch, tape.seq_len, b.n_heads, b.head_dim,
                                );
                                dk_swa = dk_base;
                                let dh1_shift = backend::linear_backward(&dshift_logit, &tape.h1, &b.shift_w, &mut g.shift_w, rows, d, b.n_heads);
                                dh1_g = backend::axpy(&dh1_g, &dh1_shift, 1.0);
                            } else {
                                dk_swa = backend::axpy(&dk_swa, &dk_mes, 1.0);
                            }
                            if b.mes_fixed_beta.is_none() {
                                let dh1_beta = backend::linear_backward(&dbeta_logit, &tape.h1, &b.beta_w, &mut g.beta_w, rows, d, b.n_heads);
                                dh1_g = backend::axpy(&dh1_g, &dh1_beta, 1.0);
                            }
                            dq_mes
                        }
                        MesLoopBwdOpt::Standard => {
                            tprof_add(tp_bsdpa, |s, ms| s.bwd_sdpa += ms);
                            let tp_bmes = tprof_mark();
                            let kn = tape.mes_k_nope.as_ref().unwrap();
                            let k_mes = tape.mes_k_mes.as_ref().unwrap();
                            let mut dk_mes = Buf::zeros(kn.len());
                            let (mut dq_mes, dbeta_logit) = backend::mes_kv_bwd(
                                qn, k_mes, &tape.v_eff,
                                tape.mes_beta_logit.as_ref().unwrap(),
                                tape.mes_tape.as_ref().unwrap(),
                                o_lm_bwd, &do_lm, lse_lm, &mut dk_mes, &mut dv_swa,
                                tape.batch, tape.seq_len, b.n_heads, b.head_dim,
                            );
                            if let Some(s_logit) = tape.mes_shift_logit.as_ref() {
                                let (dk_for_ks, mut dk_base) = if b.global_key_shift && !b.mes_indep_swa_ks {
                                    (backend::axpy(&dk_mes, &dk_swa, 1.0), Buf::zeros(kn.len()))
                                } else {
                                    (dk_mes, dk_swa)
                                };
                                let dshift_logit = backend::mes_key_shift_bwd(
                                    kn, qn, s_logit, &dk_for_ks, &mut dk_base, &mut dq_mes,
                                    tape.batch, tape.seq_len, b.n_heads, b.head_dim,
                                );
                                dk_swa = dk_base;
                                let dh1_shift = backend::linear_backward(&dshift_logit, &tape.h1, &b.shift_w, &mut g.shift_w, rows, d, b.n_heads);
                                dh1_g = backend::axpy(&dh1_g, &dh1_shift, 1.0);
                            } else {
                                dk_swa = backend::axpy(&dk_swa, &dk_mes, 1.0);
                            }
                            if b.mes_fixed_beta.is_none() {
                                let dh1_beta = backend::linear_backward(&dbeta_logit, &tape.h1, &b.beta_w, &mut g.beta_w, rows, d, b.n_heads);
                                dh1_g = backend::axpy(&dh1_g, &dh1_beta, 1.0);
                            }
                            tprof_add(tp_bmes, |s, ms| s.bwd_mes += ms);
                            dq_mes
                        }
                    }
                } else if b.attn_kind == AttnKind::KvMergeUnb {
                    let kb = tape.kb.as_ref().unwrap();
                    let vb = tape.vb.as_ref().unwrap();
                    backend::rope_backward_inplace_batched(&mut dq_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                    backend::rope_backward_inplace_batched(&mut dk_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                    let mut qn = Buf::uninit(tape.q_rot.len());
                    qn.copy_range_from(0, &tape.q_rot, 0, tape.q_rot.len());
                    let mut kn = Buf::uninit(tape.k_rot.len());
                    kn.copy_range_from(0, &tape.k_rot, 0, tape.k_rot.len());
                    backend::rope_backward_inplace_batched(&mut qn, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                    backend::rope_backward_inplace_batched(&mut kn, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                    if let Some((fbk, fbv, fbs, bcap)) = stateful_final_bank {
                        backend::kvmerge_unb_stateful_bwd(
                            &qn, &kn, &tape.v_eff,
                            fbk, fbv, fbs,
                            tape.kv_assign.as_ref().unwrap(), kb, vb,
                            o_lm, &do_lm, lse_lm, &mut dk_swa, &mut dv_swa,
                            tape.batch, tape.seq_len, b.n_heads, b.head_dim, unb_chunk_sz, bcap,
                        )
                    } else {
                        backend::kvmerge_unb_bwd(
                            &qn, &kn, &tape.v_eff,
                            tape.kv_assign.as_ref().unwrap(), kb, vb,
                            o_lm, &do_lm, lse_lm, &mut dk_swa, &mut dv_swa,
                            tape.batch, tape.seq_len, b.n_heads, b.head_dim, unb_chunk_sz,
                        )
                    }
                } else if b.attn_kind == AttnKind::KvMergeDsca {
                    let kb = tape.kb.as_ref().unwrap();
                    let vb = tape.vb.as_ref().unwrap();
                    backend::rope_backward_inplace_batched(&mut dq_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                    backend::rope_backward_inplace_batched(&mut dk_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
                    let qn = backend::unpack_bf16(tape.q_nope.as_ref().unwrap());
                    backend::kvmerge_attn_bwd(
                        &qn, kb, vb,
                        tape.kv_bank_s.as_ref().unwrap(), tape.kv_bank_pos.as_ref().unwrap(),
                        tape.kv_assign.as_ref().unwrap(),
                        o_lm, &do_lm, lse_lm, &mut dk_swa, &mut dv_swa,
                        tape.batch, tape.seq_len, b.n_heads, b.head_dim, 64,
                    )
                } else if b.attn_kind == AttnKind::LiftingDsca {
                    let kb = tape.kb.as_ref().unwrap();
                    let vb = tape.vb.as_ref().unwrap();
                    backend::lifting_landmark_attn_bwd(
                        &tape.q_rot, &tape.k_rot, &tape.v_eff, kb, vb, tape.pi_lift.as_ref().unwrap(),
                        &b.lift_w, &b.lift_gamma, o_lm, &do_lm, lse_lm,
                        &mut dk_swa, &mut dv_swa, &mut g.lift_w, &mut g.lift_pos, &mut g.lift_gamma,
                        tape.batch, tape.seq_len, b.n_heads, b.head_dim, b.blk_sz,
                    )
                } else {
                    let kb = tape.kb.as_ref().unwrap();
                    let vb = tape.vb.as_ref().unwrap();
                    backend::landmark_attn_bwd(
                        &tape.q_rot, kb, vb, o_lm, &do_lm, lse_lm,
                        &mut dk_swa, &mut dv_swa, tape.batch, tape.seq_len, b.n_heads, b.head_dim, b.blk_sz,
                    )
                };
                let dq = backend::axpy(&dq_swa, &dq_lm, 1.0);
                (dq, dk_swa, dv_swa, Some(dh1_g))
                }
            }
        };

        if !is_std_mes {
            tprof_add(tp_bsdpa, |s, ms| s.bwd_sdpa += ms);
        }
        let tp_bqkv = tprof_mark();
        if !b.swa_only && b.attn_kind != AttnKind::KvMergeDsca && b.attn_kind != AttnKind::KvMergeUnb && b.attn_kind != AttnKind::MesKv && b.attn_kind != AttnKind::Gdn {
            backend::rope_qk_backward_inplace_batched(&mut dq_rot, &mut dk_rot, tape.batch, tape.seq_len, b.n_heads, b.head_dim, 0, 10000.0);
        }
        if let Some((q_pre, k_pre, sl)) = tape.ks_tape.as_ref() {
            if b.attn_kind == AttnKind::FullCausal || b.swa_only {
                let mut dk_orig = Buf::zeros(k_pre.len());
                let dshift_logit = backend::mes_key_shift_bwd(
                    k_pre, q_pre, sl, &dk_rot, &mut dk_orig, &mut dq_rot,
                    tape.batch, tape.seq_len, b.n_heads, b.head_dim,
                );
                let dh1_ks = backend::linear_backward(&dshift_logit, &tape.h1, &b.ks_w, &mut g.ks_w, rows, d, b.n_heads);
                dh1_gates = Some(match dh1_gates {
                    Some(prev) => backend::axpy(&prev, &dh1_ks, 1.0),
                    None => dh1_ks,
                });
                dk_rot = dk_orig;
            }
        }

        let mut dq_raw = backend::rmsnorm_backward(&tape.q_raw, &b.q_norm, &dq_rot, &mut g.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let mut dk_raw = backend::rmsnorm_backward(&tape.k_raw, &b.k_norm, &dk_rot, &mut g.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        if let Some(ref extra) = gdn_dq_raw_extra {
            dq_raw = backend::axpy(&dq_raw, extra, 1.0);
        }
        if let Some(ref extra) = gdn_dk_raw_extra {
            dk_raw = backend::axpy(&dk_raw, extra, 1.0);
        }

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
        let dx_out = backend::axpy(&dx1, &dx_norm, 1.0);
        tprof_add(tp_bqkv, |s, ms| s.bwd_qkv += ms);
        dx_out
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
        let tp_femb = tprof_mark();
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
        tprof_add(tp_femb, |s, ms| s.fwd_emb += ms);

        let (engram_ids, engram_raw) = if let Some(ref eg) = self.engram {
            let ids = hash_engram_ids(tokens, batch, seq_len, eg.n_slots, eg.is_v2);
            let e_raw = gather_engram_raw(eg, &ids, rows);
            (Some((ids, eg.head_dim, eg.is_v2)), Some(e_raw))
        } else {
            (None, None)
        };

        if self.local_blocks && vh == 0 && !self.stateful_kv && self.blocks.len() >= 4 {
            let n_l = self.blocks.len();
            let segments: Vec<(usize, usize)> = if n_l >= 6 {
                // 3-way Staggered Block-Local (max ceil(L/3) layers in VRAM; for L=24: [0..8, 8..16, 16..24] / [0..4, 4..12, 12..20, 20..24])
                if self.step_count % 2 == 0 {
                    let c1 = n_l / 3;
                    let c2 = (2 * n_l) / 3;
                    vec![(0, c1), (c1, c2), (c2, n_l)]
                } else {
                    let s1 = (n_l / 6).max(1);
                    let s2 = n_l / 2;
                    let s3 = (n_l - s1).max(s2 + 1);
                    vec![(0, s1), (s1, s2), (s2, s3), (s3, n_l)]
                }
            } else if self.step_count % 2 == 0 {
                let mid = n_l / 2;
                vec![(0, mid), (mid, n_l)]
            } else {
                let q1 = (n_l / 4).max(1);
                let q3 = (n_l - q1).max(q1 + 1);
                vec![(0, q1), (q1, q3), (q3, n_l)]
            };
            let mut v_first: Option<Buf> = None;
            let mut final_loss = 0.0f32;
            for (seg_start, seg_end) in segments {
                let mut seg_tapes: Vec<GridTape> = Vec::with_capacity(seg_end - seg_start);
                for idx in seg_start..seg_end {
                    let (nx, tape, vr) = Self::forward_block(
                        &mut self.blocks[idx], self.moe_bank.as_ref(), engram_raw.as_ref(),
                        &x, batch, seq_len, if idx > 0 { v_first.as_ref() } else { None }, true, None,
                    );
                    x = nx;
                    seg_tapes.push(tape);
                    if idx == 0 { v_first = Some(vr); }
                }
                let h_seg = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);
                let dh_seg = if seg_end < n_l {
                    let (_aux_l, dh) = backend::lm_head_cross_entropy_backward_weighted(
                        &h_seg, &self.tok_emb, targets, &mut self.g_emb, rows, d, v, 0.0, 0.5,
                    );
                    dh
                } else {
                    let (l, dh) = backend::lm_head_cross_entropy_backward_accum(
                        &h_seg, &self.tok_emb, targets, &mut self.g_emb, rows, d, v, loss_scale,
                    );
                    final_loss = l;
                    dh
                };
                let mut dx = backend::rmsnorm_backward(&x, &self.norm_f, &dh_seg, &mut self.g_norm_f, rows, d, 1e-6);
                let mut dv_first_acc = if seg_start == 0 && v_first.is_some() { Some(Buf::zeros(rows * d)) } else { None };
                for i in (seg_start..seg_end).rev() {
                    let tape_ref = &seg_tapes[i - seg_start];
                    dx = if i > 0 {
                        Self::backward_block(
                            &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), tape_ref, &dx,
                            &mut self.g_blocks[i], self.g_moe_bank.as_mut(), None,
                            v_first.as_ref(), dv_first_acc.as_mut(), None, None,
                        )
                    } else {
                        Self::backward_block(
                            &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), tape_ref, &dx,
                            &mut self.g_blocks[i], self.g_moe_bank.as_mut(), None,
                            None, None, dv_first_acc.as_ref(), None,
                        )
                    };
                }
                if seg_start == 0 {
                    backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
                }
                drop(seg_tapes);
            }
            return final_loss;
        }

        let mut tapes: Vec<Option<Vec<GridTape>>> = Vec::with_capacity(self.blocks.len());
        let mut ckpt_xs: Vec<Buf> = if self.grad_ckpt { Vec::with_capacity(self.blocks.len()) } else { Vec::new() };
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        let loop_mode = self.loop_mode;
        let loop_iters = self.loop_iters.max(1);
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            if self.grad_ckpt {
                let mut x_save = Buf::uninit(x.len());
                x_save.copy_range_from(0, &x, 0, x.len());
                ckpt_xs.push(x_save);
            }
            let st_arg = if self.stateful_kv {
                Some((
                    &mut self.st_bk[idx],
                    &mut self.st_bv[idx],
                    &mut self.st_bs[idx],
                    &mut self.st_bp[idx],
                    &mut self.st_act[idx],
                    self.reset_lanes.as_slice(),
                    self.bank_cap,
                ))
            } else {
                None
            };
            let is_looped = loop_mode != LoopMode::None && loop_iters > 1 && b.attn_kind == AttnKind::MesKv && !b.swa_only && !self.stateful_kv;
            if is_looped {
                let mut btapes = Vec::with_capacity(loop_iters);
                match loop_mode {
                    LoopMode::SharedBank => {
                        let (nx, tape0, vr) = Self::forward_block_ex(
                            b, moe_ref, engram_raw.as_ref(), &x, batch, seq_len,
                            if idx > 0 { v_first.as_ref() } else { None }, true, None,
                            MesLoopFwdOpt::SharedWrite,
                        );
                        x = nx;
                        if idx == 0 { v_first = Some(vr); }
                        btapes.push(tape0);
                        for _ in 1..loop_iters {
                            let st = btapes[0].mes_shared_tape.as_ref().unwrap();
                            let (nx_l, tape_l, _vr_l) = Self::forward_block_ex(
                                b, moe_ref, engram_raw.as_ref(), &x, batch, seq_len,
                                if idx > 0 { v_first.as_ref() } else { None }, true, None,
                                MesLoopFwdOpt::SharedRead(st),
                            );
                            x = nx_l;
                            btapes.push(tape_l);
                        }
                    }
                    LoopMode::FullWrite => {
                        for iter in 0..loop_iters {
                            let opt = if iter == 0 { MesLoopFwdOpt::Standard } else { MesLoopFwdOpt::FullWriteOffset(-1.5) };
                            let (nx, tape, vr) = Self::forward_block_ex(
                                b, moe_ref, engram_raw.as_ref(), &x, batch, seq_len,
                                if idx > 0 { v_first.as_ref() } else { None }, true, None,
                                opt,
                            );
                            x = nx;
                            btapes.push(tape);
                            if idx == 0 && iter == 0 { v_first = Some(vr); }
                        }
                    }
                    LoopMode::None => unreachable!(),
                }
                if self.grad_ckpt {
                    tapes.push(None);
                } else {
                    tapes.push(Some(btapes));
                }
            } else {
                let (nx, tape, vr) = Self::forward_block(b, moe_ref, engram_raw.as_ref(), &x, batch, seq_len, if idx > 0 { v_first.as_ref() } else { None }, true, st_arg);
                x = nx;
                if self.grad_ckpt {
                    tapes.push(None);
                } else {
                    tapes.push(Some(vec![tape]));
                }
                if idx == 0 { v_first = Some(vr); }
            }
        }
        let tp_lm = tprof_mark();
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
        tprof_add(tp_lm, |s, ms| s.lm_head += ms);
        let mut dv_first_acc = if v_first.is_some() { Some(Buf::zeros(rows * d)) } else { None };
        let mut d_engram_acc = self.engram.as_ref().map(|eg| Buf::zeros(rows * eg.tables.len() * eg.head_dim));
        for i in (0..self.blocks.len()).rev() {
            let st_fin = if self.stateful_kv {
                Some((&self.st_bk[i], &self.st_bv[i], &self.st_bs[i], self.bank_cap))
            } else {
                None
            };
            let recomputed_tapes = if self.grad_ckpt {
                let (_nx, t_re, _vr) = Self::forward_block(
                    &mut self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(),
                    &ckpt_xs[i], batch, seq_len, if i > 0 { v_first.as_ref() } else { None }, false, None,
                );
                Some(vec![t_re])
            } else {
                None
            };
            let btapes = if let Some(ref tr) = recomputed_tapes {
                tr.as_slice()
            } else {
                tapes[i].as_ref().unwrap().as_slice()
            };
            if btapes.len() > 1 && loop_mode == LoopMode::SharedBank {
                let st = btapes[0].mes_shared_tape.as_ref().unwrap();
                let ext_len = st.n_chunks * batch * self.blocks[i].n_heads * st.tape.bank_cap * self.blocks[i].head_dim;
                let mut ext_gk = Buf::zeros(ext_len);
                let mut ext_gv = Buf::zeros(ext_len);
                for iter in (1..btapes.len()).rev() {
                    dx = Self::backward_block_ex(
                        &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &btapes[iter], &dx,
                        &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                        if i > 0 { v_first.as_ref() } else { None },
                        if i > 0 { dv_first_acc.as_mut() } else { None },
                        None, None,
                        MesLoopBwdOpt::SharedRead(st, &mut ext_gk, &mut ext_gv),
                    );
                }
                dx = if i > 0 {
                    Self::backward_block_ex(
                        &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &btapes[0], &dx,
                        &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                        v_first.as_ref(), dv_first_acc.as_mut(), None, None,
                        MesLoopBwdOpt::SharedWrite(&ext_gk, &ext_gv),
                    )
                } else {
                    Self::backward_block_ex(
                        &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &btapes[0], &dx,
                        &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                        None, None, dv_first_acc.as_ref(), None,
                        MesLoopBwdOpt::SharedWrite(&ext_gk, &ext_gv),
                    )
                };
            } else {
                for iter in (0..btapes.len()).rev() {
                    dx = if i > 0 {
                        Self::backward_block(
                            &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &btapes[iter], &dx,
                            &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                            v_first.as_ref(), dv_first_acc.as_mut(), None, st_fin,
                        )
                    } else {
                        Self::backward_block(
                            &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &btapes[iter], &dx,
                            &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                            None, None, if iter == 0 { dv_first_acc.as_ref() } else { None }, st_fin,
                        )
                    };
                }
            }
        }
        if let (Some((ids, hd, is_v2)), Some(de_raw), Some(ref mut geg)) = (engram_ids, d_engram_acc, &mut self.g_engram) {
            scatter_engram_grads(geg, &ids, &de_raw, rows, hd, is_v2);
        }

        let tp_bemb = tprof_mark();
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
        tprof_add(tp_bemb, |s, ms| s.bwd_emb += ms);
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
            if (b.attn_kind == AttnKind::MesKv || b.attn_kind == AttnKind::Gdn) && !b.swa_only { refs.push(&g.beta_w); refs.push(&g.shift_w); }
            if b.attn_kind == AttnKind::Gdn && !b.swa_only { refs.push(&g.gdn_b_a); refs.push(&g.gdn_b_b); refs.push(&g.gdn_norm); }
            if b.global_key_shift && b.ks_w.len() > 1 { refs.push(&g.ks_w); }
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
        let tp_gn = tprof_mark();
        let gnorm = if max_grad_norm > 0.0 { backend::global_grad_norm(&refs, grad_scale) } else { 0.0 };
        tprof_add(tp_gn, |s, ms| s.opt_gnorm += ms);
        let tp_os = tprof_mark();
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
        #[cfg(feature = "cuda")]
        let use_batched_nm = self.cfg.use_normuon && backend::is_fast_gemm() && self.blocks.len() > 1;
        #[cfg(not(feature = "cuda"))]
        let use_batched_nm = false;

        for ((o, b), g) in self.opt_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
            o.step(b, g, lr, wd, s, eff, use_batched_nm);
        }
        #[cfg(feature = "cuda")]
        if use_batched_nm {
            let nm_lr = lr * 6.0;
            // Batch 1: qkv_w across all blocks
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);
            for ((o, b), g) in self.opt_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
                if o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr()); gp.push(g.qkv_w.as_ptr());
                    mp.push(o.qkv_w.m.as_mut_ptr()); vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            // Batch 2: out_proj_w across all blocks
            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.opt_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
                if o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr()); gp.push(g.out_proj_w.as_ptr());
                    mp.push(o.out_proj_w.m.as_mut_ptr()); vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            // Batch 3 & 4: w1 and w2 grouped by shape
            use std::collections::BTreeMap;
            let mut w1_groups: BTreeMap<(usize, usize), (Vec<*mut f32>, Vec<*const f32>, Vec<*mut f32>, Vec<*mut f32>)> = BTreeMap::new();
            let mut w2_groups: BTreeMap<(usize, usize), (Vec<*mut f32>, Vec<*const f32>, Vec<*mut f32>, Vec<*mut f32>)> = BTreeMap::new();
            for ((o, b), g) in self.opt_blocks.iter_mut().zip(self.blocks.iter_mut()).zip(self.g_blocks.iter()) {
                if b.spec.dense_w > 0 || b.spec.looped_w > 0 || b.spec.clifford_w > 0 {
                    if o.w1.use_normuon {
                        let e = w1_groups.entry((o.w1.rows, o.w1.cols)).or_default();
                        e.0.push(b.w1.as_mut_ptr()); e.1.push(g.w1.as_ptr());
                        e.2.push(o.w1.m.as_mut_ptr()); e.3.push(o.w1.v.as_mut_ptr());
                    }
                    if o.w2.use_normuon {
                        let e = w2_groups.entry((o.w2.rows, o.w2.cols)).or_default();
                        e.0.push(b.w2.as_mut_ptr()); e.1.push(g.w2.as_ptr());
                        e.2.push(o.w2.m.as_mut_ptr()); e.3.push(o.w2.v.as_mut_ptr());
                    }
                }
            }
            for ((r, c), (pp, gp, mp, vp)) in w1_groups {
                backend::normuon_step_batched(&pp, &gp, &mp, &vp, r, c, nm_lr, wd, s, eff);
            }
            for ((r, c), (pp, gp, mp, vp)) in w2_groups {
                backend::normuon_step_batched(&pp, &gp, &mp, &vp, r, c, nm_lr, wd, s, eff);
            }
        }
        tprof_add(tp_os, |s, ms| s.opt_step += ms);
        if tprof_active() {
            TPROF.with(|p| {
                let st = p.borrow();
                let fwd_sum = st.fwd_emb + st.fwd_qkv + st.fwd_mes + st.fwd_sdpa + st.fwd_oproj + st.fwd_ffn;
                let bwd_sum = st.bwd_ffn + st.bwd_oproj + st.bwd_sdpa + st.bwd_mes + st.bwd_qkv + st.bwd_emb;
                let opt_sum = st.zero_grad + st.opt_gnorm + st.opt_step;
                let tot = fwd_sum + st.lm_head + bwd_sum + opt_sum;
                println!("  [TRAIN_PROF step=6 tot={:.2}ms] FWD={:.2}ms (emb={:.2} qkv+prep={:.2} mes={:.2} sdpa={:.2} oproj={:.2} ffn={:.2}) | LM_HEAD={:.2}ms | BWD={:.2}ms (ffn={:.2} oproj={:.2} sdpa={:.2} mes={:.2} qkv+prep={:.2} emb={:.2}) | OPT={:.2}ms (zero={:.2} gnorm={:.2} adamw={:.2})",
                    tot, fwd_sum, st.fwd_emb, st.fwd_qkv, st.fwd_mes, st.fwd_sdpa, st.fwd_oproj, st.fwd_ffn,
                    st.lm_head,
                    bwd_sum, st.bwd_ffn, st.bwd_oproj, st.bwd_sdpa, st.bwd_mes, st.bwd_qkv, st.bwd_emb,
                    opt_sum, st.zero_grad, st.opt_gnorm, st.opt_step);
            });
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
        let loop_mode = self.loop_mode;
        let loop_iters = self.loop_iters.max(1);
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let is_looped = loop_mode != LoopMode::None && loop_iters > 1 && b.attn_kind == AttnKind::MesKv && !b.swa_only;
            if is_looped {
                match loop_mode {
                    LoopMode::SharedBank => {
                        let (nx, tape0, vr) = Self::forward_block_ex(
                            b, moe_ref, engram_raw.as_ref(), &x, 1, l,
                            if idx > 0 { v_first.as_ref() } else { None }, false, None,
                            MesLoopFwdOpt::SharedWrite,
                        );
                        x = nx;
                        if idx == 0 { v_first = Some(vr); }
                        let st = tape0.mes_shared_tape.as_ref().unwrap();
                        for _ in 1..loop_iters {
                            let (nx_l, _tape_l, _vr_l) = Self::forward_block_ex(
                                b, moe_ref, engram_raw.as_ref(), &x, 1, l,
                                if idx > 0 { v_first.as_ref() } else { None }, false, None,
                                MesLoopFwdOpt::SharedRead(st),
                            );
                            x = nx_l;
                        }
                    }
                    LoopMode::FullWrite => {
                        for iter in 0..loop_iters {
                            let opt = if iter == 0 { MesLoopFwdOpt::Standard } else { MesLoopFwdOpt::FullWriteOffset(-1.5) };
                            let (nx, _tape, vr) = Self::forward_block_ex(
                                b, moe_ref, engram_raw.as_ref(), &x, 1, l,
                                if idx > 0 { v_first.as_ref() } else { None }, false, None,
                                opt,
                            );
                            x = nx;
                            if idx == 0 && iter == 0 { v_first = Some(vr); }
                        }
                    }
                    LoopMode::None => unreachable!(),
                }
            } else {
                let (nx, _tape, vr) = Self::forward_block(b, moe_ref, engram_raw.as_ref(), &x, 1, l, if idx > 0 { v_first.as_ref() } else { None }, false, None);
                x = nx;
                if idx == 0 { v_first = Some(vr); }
            }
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

    /// Evaluate loss on a single sequence while collecting per-layer MES-KV merge/evict/drop statistics.
    pub fn eval_loss_with_mes_stats(&mut self, tokens: &[usize], targets: &[usize]) -> (f32, Vec<MesLayerStat>) {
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
        let mut stats = Vec::new();
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let (nx, tape, vr) = Self::forward_block(
                b, moe_ref, engram_raw.as_ref(), &x, 1, l,
                if idx > 0 { v_first.as_ref() } else { None }, false, None,
            );
            if let Some(ref mt) = tape.mes_tape {
                let n_heads = b.n_heads;
                let bank_cap = mt.bank_cap;
                let chunk_sz = mt.chunk_sz;
                let n_chunks = (l + chunk_sz - 1) / chunk_sz;
                let upd_len = if n_chunks > 1 { ((n_chunks - 1) * chunk_sz).min(l) } else { 0 };
                let raw_f = mt.assign.to_vec();
                let mut inserts = 0usize;
                let mut merges = 0usize;
                let mut evicts = 0usize;
                let mut drops = 0usize;
                let mut active_slots_sum = 0usize;
                let mut seen = vec![false; bank_cap];
                for h in 0..n_heads {
                    seen.fill(false);
                    let base = h * l;
                    for t in 0..upd_len {
                        let raw = raw_f[base + t].to_bits() as i32;
                        if raw == -1_000_000 {
                            drops += 1;
                        } else if raw >= 0 {
                            merges += 1;
                        } else {
                            let m = (-raw - 1) as usize;
                            if m < bank_cap {
                                if !seen[m] {
                                    seen[m] = true;
                                    inserts += 1;
                                } else {
                                    evicts += 1;
                                }
                            }
                        }
                    }
                    active_slots_sum += seen.iter().filter(|&&v| v).count();
                }
                stats.push(MesLayerStat {
                    layer_idx: idx,
                    n_heads,
                    bank_cap,
                    updated_tokens: upd_len * n_heads,
                    inserts,
                    merges,
                    evicts,
                    drops,
                    active_slots_sum,
                });
            }
            x = nx;
            if idx == 0 { v_first = Some(vr); }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let loss = if vh == 0 {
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
        };
        (loss, stats)
    }

    /// Evaluate exact-match accuracy and cross-entropy loss at specific `query_positions`.
    /// Works seamlessly at any evaluation sequence length (e.g., 4x length extrapolation).
    pub fn eval_positions_acc(&mut self, tokens: &[usize], targets: &[usize], query_positions: &[usize]) -> (f32, usize, usize) {
        let l = tokens.len();
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, 1, l, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, l)
        });
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        let loop_mode = self.loop_mode;
        let loop_iters = self.loop_iters.max(1);
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let is_looped = loop_mode != LoopMode::None && loop_iters > 1 && b.attn_kind == AttnKind::MesKv && !b.swa_only;
            if is_looped {
                match loop_mode {
                    LoopMode::SharedBank => {
                        let (nx, tape0, vr) = Self::forward_block_ex(
                            b, moe_ref, engram_raw.as_ref(), &x, 1, l,
                            if idx > 0 { v_first.as_ref() } else { None }, false, None,
                            MesLoopFwdOpt::SharedWrite,
                        );
                        x = nx;
                        if idx == 0 { v_first = Some(vr); }
                        let st = tape0.mes_shared_tape.as_ref().unwrap();
                        for _ in 1..loop_iters {
                            let (nx_l, _tape_l, _vr_l) = Self::forward_block_ex(
                                b, moe_ref, engram_raw.as_ref(), &x, 1, l,
                                if idx > 0 { v_first.as_ref() } else { None }, false, None,
                                MesLoopFwdOpt::SharedRead(st),
                            );
                            x = nx_l;
                        }
                    }
                    LoopMode::FullWrite => {
                        for iter in 0..loop_iters {
                            let opt = if iter == 0 { MesLoopFwdOpt::Standard } else { MesLoopFwdOpt::FullWriteOffset(-1.5) };
                            let (nx, _tape, vr) = Self::forward_block_ex(
                                b, moe_ref, engram_raw.as_ref(), &x, 1, l,
                                if idx > 0 { v_first.as_ref() } else { None }, false, None,
                                opt,
                            );
                            x = nx;
                            if idx == 0 && iter == 0 { v_first = Some(vr); }
                        }
                    }
                    LoopMode::None => unreachable!(),
                }
            } else {
                let (nx, _tape, vr) = Self::forward_block(
                    b, moe_ref, engram_raw.as_ref(), &x, 1, l,
                    if idx > 0 { v_first.as_ref() } else { None }, false, None,
                );
                x = nx;
                if idx == 0 { v_first = Some(vr); }
            }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let q_i32: Vec<i32> = query_positions.iter().map(|&p| p as i32).collect();
        let h_q = backend::gather_rows(&h_f, &q_i32, d);
        let logits_q = backend::linear(&h_q, &self.tok_emb, query_positions.len(), d, v);
        let l_host = logits_q.to_vec();
        let mut ce_sum = 0.0f64;
        let mut correct = 0usize;
        for (qi, &pos) in query_positions.iter().enumerate() {
            let row = &l_host[qi * v..(qi + 1) * v];
            let tgt = targets[pos];
            let mut max_v = f32::NEG_INFINITY;
            let mut argmax = 0usize;
            for (i, &val) in row.iter().enumerate() {
                if val > max_v { max_v = val; argmax = i; }
            }
            if argmax == tgt { correct += 1; }
            let sum_exp: f64 = row.iter().map(|&val| ((val - max_v) as f64).exp()).sum();
            let log_p = (row[tgt] - max_v) as f64 - sum_exp.ln();
            ce_sum -= log_p;
        }
        let n = query_positions.len().max(1);
        ((ce_sum / n as f64) as f32, correct, query_positions.len())
    }

    /// Forward + backward computing Cross-Entropy loss ONLY at `query_positions` (indices in `0..batch*seq_len`).
    /// Eliminates random noise token gradient dilution on synthetic recall/state-tracking benchmarks.
    pub fn forward_backward_masked(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        query_positions: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> f32 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, batch, seq_len, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, rows)
        });
        let mut tapes: Vec<Vec<GridTape>> = Vec::with_capacity(self.blocks.len());
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        let loop_mode = self.loop_mode;
        let loop_iters = self.loop_iters.max(1);
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let is_looped = loop_mode != LoopMode::None && loop_iters > 1 && b.attn_kind == AttnKind::MesKv && !b.swa_only;
            let mut btapes = Vec::with_capacity(if is_looped { loop_iters } else { 1 });
            if is_looped {
                match loop_mode {
                    LoopMode::SharedBank => {
                        let (nx, tape0, vr) = Self::forward_block_ex(
                            b, moe_ref, engram_raw.as_ref(), &x, batch, seq_len,
                            if idx > 0 { v_first.as_ref() } else { None }, true, None,
                            MesLoopFwdOpt::SharedWrite,
                        );
                        x = nx;
                        if idx == 0 { v_first = Some(vr); }
                        btapes.push(tape0);
                        for _ in 1..loop_iters {
                            let st = btapes[0].mes_shared_tape.as_ref().unwrap();
                            let (nx_l, tape_l, _vr_l) = Self::forward_block_ex(
                                b, moe_ref, engram_raw.as_ref(), &x, batch, seq_len,
                                if idx > 0 { v_first.as_ref() } else { None }, true, None,
                                MesLoopFwdOpt::SharedRead(st),
                            );
                            x = nx_l;
                            btapes.push(tape_l);
                        }
                    }
                    LoopMode::FullWrite => {
                        for iter in 0..loop_iters {
                            let opt = if iter == 0 { MesLoopFwdOpt::Standard } else { MesLoopFwdOpt::FullWriteOffset(-1.5) };
                            let (nx, tape, vr) = Self::forward_block_ex(
                                b, moe_ref, engram_raw.as_ref(), &x, batch, seq_len,
                                if idx > 0 { v_first.as_ref() } else { None }, true, None,
                                opt,
                            );
                            x = nx;
                            btapes.push(tape);
                            if idx == 0 && iter == 0 { v_first = Some(vr); }
                        }
                    }
                    LoopMode::None => unreachable!(),
                }
            } else {
                let (nx, tape, vr) = Self::forward_block(
                    b, moe_ref, engram_raw.as_ref(), &x, batch, seq_len,
                    if idx > 0 { v_first.as_ref() } else { None }, true, None,
                );
                x = nx;
                btapes.push(tape);
                if idx == 0 { v_first = Some(vr); }
            }
            tapes.push(btapes);
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);

        let q_pos_i32: Vec<i32> = query_positions.iter().map(|&p| p as i32).collect();
        let q_tgts: Vec<usize> = query_positions.iter().map(|&p| targets[p]).collect();
        let n_q = query_positions.len();
        let h_q = backend::gather_rows(&h_f, &q_pos_i32, d);
        let (loss, dh_q) = backend::lm_head_cross_entropy_backward_accum(
            &h_q, &self.tok_emb, &q_tgts, &mut self.g_emb, n_q, d, v, 1.0,
        );
        let mut dh_f = Buf::zeros(rows * d);
        backend::scatter_rows(&dh_q, &q_pos_i32, &mut dh_f, d);

        let mut dx = backend::rmsnorm_backward(&x, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        let mut dv_first_acc = if v_first.is_some() { Some(Buf::zeros(rows * d)) } else { None };
        let mut d_engram_acc = self.engram.as_ref().map(|eg| Buf::zeros(rows * eg.tables.len() * eg.head_dim));
        for i in (0..self.blocks.len()).rev() {
            let btapes = &tapes[i];
            if btapes.len() > 1 && loop_mode == LoopMode::SharedBank {
                let st = btapes[0].mes_shared_tape.as_ref().unwrap();
                let ext_len = st.n_chunks * batch * self.blocks[i].n_heads * st.tape.bank_cap * self.blocks[i].head_dim;
                let mut ext_gk = Buf::zeros(ext_len);
                let mut ext_gv = Buf::zeros(ext_len);
                for iter in (1..btapes.len()).rev() {
                    dx = Self::backward_block_ex(
                        &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &btapes[iter], &dx,
                        &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                        if i > 0 { v_first.as_ref() } else { None },
                        if i > 0 { dv_first_acc.as_mut() } else { None },
                        None, None,
                        MesLoopBwdOpt::SharedRead(st, &mut ext_gk, &mut ext_gv),
                    );
                }
                dx = if i > 0 {
                    Self::backward_block_ex(
                        &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &btapes[0], &dx,
                        &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                        v_first.as_ref(), dv_first_acc.as_mut(), None, None,
                        MesLoopBwdOpt::SharedWrite(&ext_gk, &ext_gv),
                    )
                } else {
                    Self::backward_block_ex(
                        &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &btapes[0], &dx,
                        &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                        None, None, dv_first_acc.as_ref(), None,
                        MesLoopBwdOpt::SharedWrite(&ext_gk, &ext_gv),
                    )
                };
            } else {
                for iter in (0..btapes.len()).rev() {
                    dx = if i > 0 {
                        Self::backward_block(
                            &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &btapes[iter], &dx,
                            &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                            v_first.as_ref(), dv_first_acc.as_mut(), None, None,
                        )
                    } else {
                        Self::backward_block(
                            &self.blocks[i], self.moe_bank.as_ref(), engram_raw.as_ref(), &btapes[iter], &dx,
                            &mut self.g_blocks[i], self.g_moe_bank.as_mut(), d_engram_acc.as_mut(),
                            None, None, if iter == 0 { dv_first_acc.as_ref() } else { None }, None,
                        )
                    };
                }
            }
        }
        backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        loss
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
            let (nx, _tape, vr) = Self::forward_block(b, moe_ref, engram_raw.as_ref(), &x, 1, l, if idx > 0 { v_first.as_ref() } else { None }, false, None);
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
            if b.attn_kind == AttnKind::MesKv {
                r.push(&b.beta_w);
                o.beta_w.push_refs(&mut r);
                r.push(&b.shift_w);
                o.shift_w.push_refs(&mut r);
            }
            if b.global_key_shift && b.ks_w.len() > 1 {
                r.push(&b.ks_w);
                o.ks_w.push_refs(&mut r);
            }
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
            let is_mes = b.attn_kind == AttnKind::MesKv;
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
            let has_ks = b.global_key_shift && b.ks_w.len() > 1;
            if is_mes {
                r.push(&mut b.beta_w);
                o.beta_w.push_mut(&mut r);
                r.push(&mut b.shift_w);
                o.shift_w.push_mut(&mut r);
            }
            if has_ks {
                r.push(&mut b.ks_w);
                o.ks_w.push_mut(&mut r);
            }
        }
        r
    }

    pub fn probe_unbounded_kvmerge(&mut self, tokens: &[usize]) {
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

        let taus: [f32; 8] = [0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95];
        let n_layers = self.blocks.len();
        let n_heads = self.blocks[0].n_heads;
        let hd = self.blocks[0].head_dim;

        let mut sum_nodes = vec![0.0f64; taus.len()];
        let mut min_nodes = vec![l; taus.len()];
        let mut max_nodes = vec![0usize; taus.len()];
        let mut sum_merges = vec![0u64; taus.len()];
        let mut sum_nonadj = vec![0u64; taus.len()];
        let mut sum_far32 = vec![0u64; taus.len()];
        let mut layer_nodes_70 = vec![0.0f64; n_layers];
        let mut layer_nodes_80 = vec![0.0f64; n_layers];
        let mut layer_x_nodes_70 = vec![0usize; n_layers];
        let mut layer_x_nodes_80 = vec![0usize; n_layers];

        let run_merge = |vecs: &[f32], stride: usize, off: usize, dim_v: usize, tau: f32| -> (usize, u64, u64, u64) {
            let mut sums: Vec<Vec<f32>> = Vec::with_capacity(256);
            let mut inv_norms: Vec<f32> = Vec::with_capacity(256);
            let mut last_t: Vec<usize> = Vec::with_capacity(256);
            let mut merges = 0u64;
            let mut nonadj = 0u64;
            let mut far32 = 0u64;
            for t in 0..l {
                let base = t * stride + off;
                let v = &vecs[base..base + dim_v];
                let mut sq = 0.0f32;
                for &val in v { sq += val * val; }
                let inv_n = 1.0f32 / (sq + 1e-12f32).sqrt();
                let mut best_m = 0usize;
                let mut best_sim = -2.0f32;
                for (m, svec) in sums.iter().enumerate() {
                    let mut dot = 0.0f32;
                    for i in 0..dim_v { dot += v[i] * svec[i]; }
                    let sc = dot * inv_n * inv_norms[m];
                    if sc > best_sim { best_sim = sc; best_m = m; }
                }
                if sums.is_empty() || best_sim < tau {
                    sums.push(v.to_vec());
                    inv_norms.push(inv_n);
                    last_t.push(t);
                } else {
                    let svec = &mut sums[best_m];
                    let mut nsq = 0.0f32;
                    for i in 0..dim_v {
                        svec[i] += v[i];
                        nsq += svec[i] * svec[i];
                    }
                    inv_norms[best_m] = 1.0f32 / (nsq + 1e-12f32).sqrt();
                    let dist = t - last_t[best_m];
                    merges += 1;
                    if dist > 1 { nonadj += 1; }
                    if dist >= 32 { far32 += 1; }
                    last_t[best_m] = t;
                }
            }
            (sums.len(), merges, nonadj, far32)
        };

        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let (nx, tape, vr) = Self::forward_block(b, moe_ref, engram_raw.as_ref(), &x, 1, l, if idx > 0 { v_first.as_ref() } else { None }, false, None);
            let k_nope = backend::rmsnorm(&tape.k_raw, &b.k_norm, l * n_heads, hd, 1e-6);
            let k_vec = k_nope.to_vec();
            let x_vec = nx.to_vec();

            layer_x_nodes_70[idx] = run_merge(&x_vec, d, 0, d, 0.70).0;
            layer_x_nodes_80[idx] = run_merge(&x_vec, d, 0, d, 0.80).0;

            for h in 0..n_heads {
                for (ti, &tau) in taus.iter().enumerate() {
                    let (nodes, merges, nonadj, far32) = run_merge(&k_vec, d, h * hd, hd, tau);
                    sum_nodes[ti] += nodes as f64;
                    if nodes < min_nodes[ti] { min_nodes[ti] = nodes; }
                    if nodes > max_nodes[ti] { max_nodes[ti] = nodes; }
                    sum_merges[ti] += merges;
                    sum_nonadj[ti] += nonadj;
                    sum_far32[ti] += far32;
                    if (tau - 0.70).abs() < 1e-3 { layer_nodes_70[idx] += nodes as f64; }
                    if (tau - 0.80).abs() < 1e-3 { layer_nodes_80[idx] += nodes as f64; }
                }
            }
            x = nx;
            if idx == 0 { v_first = Some(vr); }
        }

        let total_heads = (n_layers * n_heads) as f64;
        println!("=== Unbounded Causal Non-Adjacent Key Merge Probe (seq={}, L={}, H={}, D={}) ===", l, n_layers, n_heads, hd);
        println!("{:>5} | {:>10} | {:>8} | {:>11} | {:>9} | {:>9}", "tau", "avg_nodes", "merged%", "min..max", "nonadj%", "dist>=32%");
        for (ti, &tau) in taus.iter().enumerate() {
            let avg_n = sum_nodes[ti] / total_heads;
            let merged_pct = 100.0 * (1.0 - avg_n / (l as f64));
            let nonadj_pct = if sum_merges[ti] > 0 { 100.0 * (sum_nonadj[ti] as f64) / (sum_merges[ti] as f64) } else { 0.0 };
            let far_pct = if sum_merges[ti] > 0 { 100.0 * (sum_far32[ti] as f64) / (sum_merges[ti] as f64) } else { 0.0 };
            println!("{:5.2} | {:10.1} | {:7.1}% | {:4}..{:4} | {:8.1}% | {:8.1}%",
                tau, avg_n, merged_pct, min_nodes[ti], max_nodes[ti], nonadj_pct, far_pct);
        }
        println!("\n=== Per-Layer Breakdown (avg Key nodes vs Hidden-State x nodes, out of {}) ===", l);
        println!("{:>5} | {:>15} | {:>15} | {:>13} | {:>13}", "layer", "Key@0.70", "Key@0.80", "Hidden@0.70", "Hidden@0.80");
        for idx in 0..n_layers {
            println!("{:5} | {:7.1} ({:4.1}%) | {:7.1} ({:4.1}%) | {:5} ({:4.1}%) | {:5} ({:4.1}%)",
                idx,
                layer_nodes_70[idx] / (n_heads as f64), 100.0 * (1.0 - layer_nodes_70[idx] / (n_heads as f64 * l as f64)),
                layer_nodes_80[idx] / (n_heads as f64), 100.0 * (1.0 - layer_nodes_80[idx] / (n_heads as f64 * l as f64)),
                layer_x_nodes_70[idx], 100.0 * (1.0 - layer_x_nodes_70[idx] as f64 / l as f64),
                layer_x_nodes_80[idx], 100.0 * (1.0 - layer_x_nodes_80[idx] as f64 / l as f64),
            );
        }
    }

    /// Zero-shot inference evaluation of Unbounded Causal Non-Adjacent KV Merging on a trained model.
    /// mode: 0 = exact full causal, 1 = SWA-only (window W), 2 = SWA-W + Unbounded Post-RoPE KV Merge,
    ///       3 = SWA-W + Unbounded Pre-RoPE-sim KV Merge (merges k_rot & v).
    pub fn eval_unbounded_kvmerge_loss(&mut self, tokens: &[usize], targets: &[usize], mode: usize, window: usize, tau: f32) -> (f32, f64) {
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
        let mut v_first: Option<Buf> = None;
        let n_layers = self.blocks.len();
        let n_heads = self.blocks[0].n_heads;
        let hd = self.blocks[0].head_dim;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut total_kept_nodes = 0.0f64;

        for idx in 0..n_layers {
            let b = &self.blocks[idx];
            let h1 = backend::rmsnorm(&x, &b.norm1, l, d, 1e-6);
            let qkv = backend::linear(&h1, &b.qkv_w, l, d, 3 * d);
            let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, l, d);
            let mut v_raw_ret = Buf::uninit(v_raw.len());
            v_raw_ret.copy_range_from(0, &v_raw, 0, v_raw.len());
            let v_eff = if let Some(ref v1) = v_first {
                let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, l, d);
                backend::axpy(&v_raw, &diff, 1.0)
            } else {
                let mut vc = Buf::uninit(v_raw.len());
                vc.copy_range_from(0, &v_raw, 0, v_raw.len());
                vc
            };
            let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, l * n_heads, hd, 1e-6);
            let k_nope = backend::rmsnorm(&k_raw, &b.k_norm, l * n_heads, hd, 1e-6);
            let mut k_rot = Buf::uninit(k_nope.len());
            k_rot.copy_range_from(0, &k_nope, 0, k_nope.len());
            backend::rope_inplace_batched(&mut q_rot, 1, l, n_heads, hd, 0, 10000.0);
            backend::rope_inplace_batched(&mut k_rot, 1, l, n_heads, hd, 0, 10000.0);

            let attn_out = if mode == 0 {
                total_kept_nodes += (n_heads * l) as f64;
                backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, 1, l, n_heads, hd, None).0
            } else if mode == 1 {
                total_kept_nodes += (n_heads * window.min(l)) as f64;
                backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, 1, l, n_heads, hd, Some(window)).0
            } else {
                // CPU exact causal SWA-W + Unbounded Non-Adjacent KV Bank
                let qv = q_rot.to_vec();
                let kv = k_rot.to_vec();
                let knv = k_nope.to_vec();
                let vv = v_eff.to_vec();
                let mut out_vec = vec![0.0f32; l * d];
                let use_prerope_sim = mode == 3;

                for h in 0..n_heads {
                    let hoff = h * hd;
                    let mut bank_ksum: Vec<f32> = Vec::with_capacity(512 * hd); // merged k_rot sums
                    let mut bank_vsum: Vec<f32> = Vec::with_capacity(512 * hd); // merged v sums
                    let mut bank_sim_sum: Vec<f32> = Vec::with_capacity(512 * hd); // key used for cosine matching
                    let mut bank_inv_n: Vec<f32> = Vec::with_capacity(512);
                    let mut bank_s: Vec<f32> = Vec::with_capacity(512);
                    let mut scores: Vec<f32> = Vec::with_capacity(l);

                    for t in 0..l {
                        // Evict token (t - window) into unbounded causal bank
                        if t >= window {
                            let te = t - window;
                            let base_e = te * d + hoff;
                            let ke_rot = &kv[base_e..base_e + hd];
                            let ve = &vv[base_e..base_e + hd];
                            let ke_sim = if use_prerope_sim { &knv[base_e..base_e + hd] } else { ke_rot };
                            let mut sq = 0.0f32;
                            for i in 0..hd { sq += ke_sim[i] * ke_sim[i]; }
                            let inv_n = 1.0f32 / (sq + 1e-12f32).sqrt();
                            let n_bank = bank_s.len();
                            let mut best_m = 0usize;
                            let mut best_sim = -2.0f32;
                            for m in 0..n_bank {
                                let off_m = m * hd;
                                let mut dot = 0.0f32;
                                for i in 0..hd { dot += ke_sim[i] * bank_sim_sum[off_m + i]; }
                                let sc = dot * inv_n * bank_inv_n[m];
                                if sc > best_sim { best_sim = sc; best_m = m; }
                            }
                            if n_bank == 0 || best_sim < tau {
                                bank_ksum.extend_from_slice(ke_rot);
                                bank_vsum.extend_from_slice(ve);
                                bank_sim_sum.extend_from_slice(ke_sim);
                                bank_inv_n.push(inv_n);
                                bank_s.push(1.0f32);
                            } else {
                                let off_m = best_m * hd;
                                let mut nsq = 0.0f32;
                                for i in 0..hd {
                                    bank_ksum[off_m + i] += ke_rot[i];
                                    bank_vsum[off_m + i] += ve[i];
                                    bank_sim_sum[off_m + i] += ke_sim[i];
                                    let sv = bank_sim_sum[off_m + i];
                                    nsq += sv * sv;
                                }
                                bank_inv_n[best_m] = 1.0f32 / (nsq + 1e-12f32).sqrt();
                                bank_s[best_m] += 1.0f32;
                            }
                        }

                        // Attend query t to: (a) bank[0..n_bank] with +log(s_m), (b) recent window [win_start..=t]
                        let qt = &qv[t * d + hoff..t * d + hoff + hd];
                        let n_bank = bank_s.len();
                        let win_start = if t >= window { t - window + 1 } else { 0 };
                        let win_len = t + 1 - win_start;
                        scores.clear();
                        let mut mx = f32::NEG_INFINITY;
                        for m in 0..n_bank {
                            let off_m = m * hd;
                            let inv_s = 1.0f32 / bank_s[m];
                            let mut dot = 0.0f32;
                            for i in 0..hd { dot += qt[i] * bank_ksum[off_m + i]; }
                            let sc = dot * inv_s * scale + bank_s[m].ln();
                            if sc > mx { mx = sc; }
                            scores.push(sc);
                        }
                        for tw in win_start..=t {
                            let base_w = tw * d + hoff;
                            let mut dot = 0.0f32;
                            for i in 0..hd { dot += qt[i] * kv[base_w + i]; }
                            let sc = dot * scale;
                            if sc > mx { mx = sc; }
                            scores.push(sc);
                        }
                        let mut denom = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            denom += *s;
                        }
                        let inv_d = 1.0f32 / (denom + 1e-20f32);
                        let out_row = &mut out_vec[t * d + hoff..t * d + hoff + hd];
                        for m in 0..n_bank {
                            let w = scores[m] * inv_d / bank_s[m];
                            let off_m = m * hd;
                            for i in 0..hd { out_row[i] += w * bank_vsum[off_m + i]; }
                        }
                        for j in 0..win_len {
                            let w = scores[n_bank + j] * inv_d;
                            let base_w = (win_start + j) * d + hoff;
                            for i in 0..hd { out_row[i] += w * vv[base_w + i]; }
                        }
                    }
                    total_kept_nodes += (bank_s.len() + window.min(l)) as f64;
                }
                Buf::from_slice(&out_vec)
            };

            let proj = backend::linear(&attn_out, &b.out_proj_w, l, d, d);
            let x1 = backend::axpy(&x, &proj, 1.0);
            let h2 = backend::rmsnorm(&x1, &b.norm2, l, d, 1e-6);
            let u = backend::linear(&h2, &b.w1, l, d, b.spec.dense_w);
            let act = backend::relu2(&u);
            let mlp = backend::linear(&act, &b.w2, l, b.spec.dense_w, d);
            x = backend::axpy(&x1, &mlp, 1.0);
            if idx == 0 { v_first = Some(v_raw_ret); }
        }

        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let loss = if vh == 0 {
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
        };
        (loss, total_kept_nodes / ((n_layers * n_heads) as f64))
    }

    pub fn probe_1m_saturation(&mut self, all_tokens: &[usize], chunk_len: usize, max_cap: usize, tau: f32) {
        let n_layers = self.blocks.len();
        let n_heads = self.blocks[0].n_heads;
        let hd = self.blocks[0].head_dim;
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;

        let mut bank_sums: Vec<Buf> = (0..n_layers).map(|_| Buf::zeros(n_heads * max_cap * hd)).collect();
        let mut bank_units: Vec<Buf> = (0..n_layers).map(|_| Buf::zeros((n_heads * max_cap * hd + 1) / 2)).collect();
        let mut bank_ss: Vec<Buf> = (0..n_layers).map(|_| Buf::zeros(n_heads * max_cap)).collect();
        let mut cur_acts: Vec<Buf> = (0..n_layers).map(|_| Buf::zeros(n_heads)).collect();
        let mut ovf_buf = Buf::zeros(1);

        let n_windows = all_tokens.len() / chunk_len;
        let checkpoints: [usize; 8] = [2048, 8192, 32768, 65536, 131072, 262144, 524288, 1048576];
        let mut next_cp = 0usize;
        let mut last_layer_acts = vec![vec![0i32; n_heads]; n_layers];

        println!("=== 1M-Token Persistent Unbounded KV-Merge Saturation (L={}, H={}, D={}, tau={:.2}, max_cap={}) ===",
            n_layers, n_heads, hd, tau, max_cap);
        println!("{:>9} | {:>10} | {:>8} | {:>13} | {:>11} | {:>11}",
            "Tokens", "Avg Nodes", "KV Save%", "Min..Max", "Merge KV GB", "Llama KV GB");

        for w in 0..n_windows {
            let tokens = &all_tokens[w * chunk_len..(w + 1) * chunk_len];
            let l = tokens.len();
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
            let mut v_first: Option<Buf> = None;
            let moe_ref = self.moe_bank.as_ref();
            for (idx, b) in self.blocks.iter_mut().enumerate() {
                let (nx, tape, vr) = Self::forward_block(b, moe_ref, None, &x, 1, l, if idx > 0 { v_first.as_ref() } else { None }, false, None);
                let k_nope = backend::rmsnorm(&tape.k_raw, &b.k_norm, l * n_heads, hd, 1e-6);
                let acts = backend::probe_1m_step(
                    &k_nope, &mut bank_sums[idx], &mut bank_units[idx], &mut bank_ss[idx],
                    &mut cur_acts[idx], &mut ovf_buf, l, n_heads, hd, max_cap, tau,
                );
                last_layer_acts[idx] = acts;
                x = nx;
                if idx == 0 { v_first = Some(vr); }
            }

            let seen = (w + 1) * chunk_len;
            while next_cp < checkpoints.len() && seen >= checkpoints[next_cp] {
                let mut sum_n = 0u64;
                let mut mn = usize::MAX;
                let mut mx = 0usize;
                for la in &last_layer_acts {
                    for &a in la {
                        let au = a as usize;
                        sum_n += au as u64;
                        if au < mn { mn = au; }
                        if au > mx { mx = au; }
                    }
                }
                let avg_n = sum_n as f64 / ((n_layers * n_heads) as f64);
                let save_pct = 100.0 * (1.0 - avg_n / (seen as f64));
                // BF16 KV bytes = 2 (K+V) * sum_nodes_across_all_heads * hd * 2 bytes
                let merge_gb = (2.0 * (sum_n as f64) * (hd as f64) * 2.0) / (1024.0 * 1024.0 * 1024.0);
                let llama_gb = (2.0 * (n_layers * n_heads) as f64 * (seen as f64) * (hd as f64) * 2.0) / (1024.0 * 1024.0 * 1024.0);
                println!("{:9} | {:10.1} | {:7.2}% | {:5}..{:6} | {:9.3} GB | {:9.3} GB",
                    seen, avg_n, save_pct, mn, mx, merge_gb, llama_gb);
                next_cp += 1;
            }
        }

        let ovf_vec = ovf_buf.to_vec();
        let ovf_count = ovf_vec[0].to_bits();
        println!("\nOverflow events (heads hitting max_cap={}): {}", max_cap, ovf_count);
        println!("=== Per-Layer Avg Nodes at {} Tokens ===", n_windows * chunk_len);
        for (idx, la) in last_layer_acts.iter().enumerate() {
            let s: usize = la.iter().map(|&a| a as usize).sum();
            let avg = s as f64 / (n_heads as f64);
            let mn = la.iter().copied().min().unwrap_or(0);
            let mx = la.iter().copied().max().unwrap_or(0);
            let save = 100.0 * (1.0 - avg / ((n_windows * chunk_len) as f64));
            println!("  Layer {:2}: avg {:8.1} nodes ({:6.2}% saved) | min..max = {}..{}", idx, avg, save, mn, mx);
        }
    }

    /// Evaluates continuous 32K stream (16 x 2048 windows): Stateless (reset every 2K) vs Stateful (persistent merged KV bank).
    pub fn eval_stateful_32k(&mut self, all_tokens: &[usize], all_targets: &[usize], win_len: usize, tau: f32) {
        let n_wins = all_tokens.len() / win_len;
        let n_layers = self.blocks.len();
        let n_heads = self.blocks[0].n_heads;
        let hd = self.blocks[0].head_dim;
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let max_cap = 16384usize;

        let mut st_bk: Vec<Buf> = (0..n_layers).map(|_| Buf::zeros(n_heads * max_cap * hd)).collect();
        let mut st_bv: Vec<Buf> = (0..n_layers).map(|_| Buf::zeros(n_heads * max_cap * hd)).collect();
        let mut st_bs: Vec<Buf> = (0..n_layers).map(|_| Buf::zeros(n_heads * max_cap)).collect();
        let mut st_bp: Vec<Buf> = (0..n_layers).map(|_| Buf::zeros(n_heads * max_cap)).collect();
        let mut st_act: Vec<Buf> = (0..n_layers).map(|_| Buf::zeros(n_heads)).collect();

        println!("=== Experiment 2: Stateful Persistent Cross-Window KV Bank ({} x {} = {} tokens, tau={:.2}) ===",
            n_wins, win_len, n_wins * win_len, tau);
        println!("{:>6} | {:>10} | {:>10} | {:>9}", "Window", "Stateless", "Stateful", "Delta");

        let mut sum_sl = 0.0f64;
        let mut sum_st = 0.0f64;
        let mut sum_sl_w1 = 0.0f64;
        let mut sum_st_w1 = 0.0f64;

        for w in 0..n_wins {
            let toks = &all_tokens[w * win_len..(w + 1) * win_len];
            let tgts = &all_targets[w * win_len..(w + 1) * win_len];
            let sl_loss = self.eval_loss(toks, tgts);

            // Stateful forward
            let l = win_len;
            let mut x = if vh == 0 {
                backend::embed_lookup(&self.tok_emb, toks, d)
            } else {
                let rt = self.cfg.tail_rank.max(64);
                let mut out = Buf::zeros(l * d);
                let mut hp = Vec::new(); let mut hi = Vec::new();
                let mut tp = Vec::new(); let mut ti = Vec::new();
                for (pos, &tok) in toks.iter().enumerate() {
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
            let mut v_first: Option<Buf> = None;
            let t_base = w * win_len;
            for idx in 0..n_layers {
                let b = &self.blocks[idx];
                let h1 = backend::rmsnorm(&x, &b.norm1, l, d, 1e-6);
                let qkv = backend::linear(&h1, &b.qkv_w, l, d, 3 * d);
                let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, l, d);
                let mut v_raw_ret = Buf::uninit(v_raw.len());
                v_raw_ret.copy_range_from(0, &v_raw, 0, v_raw.len());
                let v_eff = if let Some(ref v1) = v_first {
                    let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, l, d);
                    backend::axpy(&v_raw, &diff, 1.0)
                } else {
                    let mut vc = Buf::uninit(v_raw.len());
                    vc.copy_range_from(0, &v_raw, 0, v_raw.len());
                    vc
                };
                let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, l * n_heads, hd, 1e-6);
                let mut k_rot = backend::rmsnorm(&k_raw, &b.k_norm, l * n_heads, hd, 1e-6);
                let o_lm = backend::kvmerge_stateful_fwd(
                    &q_rot, &k_rot, &v_eff,
                    &mut st_bk[idx], &mut st_bv[idx], &mut st_bs[idx], &mut st_bp[idx], &mut st_act[idx],
                    l, n_heads, hd, 256, t_base, max_cap, tau,
                );
                backend::rope_inplace_batched(&mut q_rot, 1, l, n_heads, hd, 0, 10000.0);
                backend::rope_inplace_batched(&mut k_rot, 1, l, n_heads, hd, 0, 10000.0);
                let (o_swa, _) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, 1, l, n_heads, hd, Some(b.swa_window));
                let gloc = backend::linear(&h1, &b.gate_loc_w, l, d, n_heads);
                let gglb = backend::linear(&h1, &b.gate_glb_w, l, d, n_heads);
                let g_swa = backend::head_gate_fwd(&o_swa, &gloc, l, n_heads, hd);
                let g_lm = backend::head_gate_fwd(&o_lm, &gglb, l, n_heads, hd);
                let attn_out = backend::axpy(&g_swa, &g_lm, 1.0);
                let proj = backend::linear(&attn_out, &b.out_proj_w, l, d, d);
                let x1 = backend::axpy(&x, &proj, 1.0);
                let h2 = backend::rmsnorm(&x1, &b.norm2, l, d, 1e-6);
                let u = backend::linear(&h2, &b.w1, l, d, b.spec.dense_w);
                let act = backend::relu2(&u);
                let mlp = backend::linear(&act, &b.w2, l, b.spec.dense_w, d);
                x = backend::axpy(&x1, &mlp, 1.0);
                if idx == 0 { v_first = Some(v_raw_ret); }
            }
            let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
            let st_loss = if vh == 0 {
                let logits = backend::linear(&h_f, &self.tok_emb, l, d, self.cfg.vocab_size);
                backend::cross_entropy(&logits, tgts, l, self.cfg.vocab_size).0
            } else {
                let rt = self.cfg.tail_rank.max(64);
                let vt = self.cfg.vocab_size - vh;
                let mut head_tgts = Vec::with_capacity(l);
                let mut tail_pos = Vec::new();
                let mut tail_tgts = Vec::new();
                for (pos, &tgt) in tgts.iter().enumerate() {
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
            };

            println!("{:6} | {:10.4} | {:10.4} | {:+9.4}", w, sl_loss, st_loss, st_loss - sl_loss);
            sum_sl += sl_loss as f64;
            sum_st += st_loss as f64;
            if w > 0 { sum_sl_w1 += sl_loss as f64; sum_st_w1 += st_loss as f64; }
        }
        println!("---------------------------------------------");
        println!("Avg (all {} wins) : Stateless={:.4} | Stateful={:.4} | Delta={:+.4}",
            n_wins, sum_sl / n_wins as f64, sum_st / n_wins as f64, (sum_st - sum_sl) / n_wins as f64);
        if n_wins > 1 {
            let n1 = (n_wins - 1) as f64;
            println!("Avg (wins 1..{}) : Stateless={:.4} | Stateful={:.4} | Delta={:+.4}",
                n_wins - 1, sum_sl_w1 / n1, sum_st_w1 / n1, (sum_st_w1 - sum_sl_w1) / n1);
        }
    }

    /// Forward pass returning final RMSNorm'd hidden states `[seq_len * dim]` and argmax token predictions `[seq_len]`.
    pub fn collect_hidden_and_preds(&mut self, tokens: &[usize]) -> (Vec<f32>, Vec<usize>) {
        let l = tokens.len();
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, 1, l, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, l)
        });
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        let loop_mode = self.loop_mode;
        let loop_iters = self.loop_iters.max(1);
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let is_looped = loop_mode != LoopMode::None && loop_iters > 1 && b.attn_kind == AttnKind::MesKv && !b.swa_only;
            if is_looped && loop_mode == LoopMode::SharedBank {
                let (nx, tape0, vr) = Self::forward_block_ex(
                    b, moe_ref, engram_raw.as_ref(), &x, 1, l,
                    if idx > 0 { v_first.as_ref() } else { None }, false, None,
                    MesLoopFwdOpt::SharedWrite,
                );
                x = nx;
                if idx == 0 { v_first = Some(vr); }
                let st = tape0.mes_shared_tape.as_ref().unwrap();
                for _ in 1..loop_iters {
                    let (nx_l, _, _) = Self::forward_block_ex(
                        b, moe_ref, engram_raw.as_ref(), &x, 1, l,
                        if idx > 0 { v_first.as_ref() } else { None }, false, None,
                        MesLoopFwdOpt::SharedRead(st),
                    );
                    x = nx_l;
                }
            } else {
                let (nx, _tape, vr) = Self::forward_block(
                    b, moe_ref, engram_raw.as_ref(), &x, 1, l,
                    if idx > 0 { v_first.as_ref() } else { None }, false, None,
                );
                x = nx;
                if idx == 0 { v_first = Some(vr); }
            }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let logits = backend::linear(&h_f, &self.tok_emb, l, d, v);
        let h_host = h_f.to_vec();
        let l_host = logits.to_vec();
        let mut preds = Vec::with_capacity(l);
        for t in 0..l {
            let row = &l_host[t * v..(t + 1) * v];
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &val) in row.iter().enumerate() {
                if val > best_v { best_v = val; best_i = i; }
            }
            preds.push(best_i);
        }
        (h_host, preds)
    }

    /// Update ONLY `tok_emb` (frozen backbone $\phi$ for exact Proposition 1 verification).
    pub fn step_head_only(&mut self, lr: f32, wd: f32, max_grad_norm: f32) -> f32 {
        let refs = vec![&self.g_emb];
        let gnorm = if max_grad_norm > 0.0 { backend::global_grad_norm(&refs, 1.0) } else { 0.0 };
        let eff = if max_grad_norm > 0.0 && gnorm > max_grad_norm { max_grad_norm / (gnorm + 1e-6) } else { 1.0 };
        self.step_count += 1;
        let s = self.step_count;
        self.opt_emb.step(&mut self.tok_emb, &self.g_emb, lr, wd, s, eff);
        gnorm
    }

    /// Precompute `W_0 @ P` (for `tok_emb`) and `(P @ out_proj_w_0, P @ w2_0)` for every block.
    pub fn snapshot_protected_parts(&self, p_mat: &Buf) -> (Buf, Vec<(Buf, Buf)>) {
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let w0_emb_p = backend::matmul_nn(&self.tok_emb, p_mat, v, d, d);
        let mut blk_p = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            let out_p = backend::matmul_nn(p_mat, &b.out_proj_w, d, d, d);
            let w2_p = backend::matmul_nn(p_mat, &b.w2, d, d, b.spec.dense_w);
            blk_p.push((out_p, w2_p));
        }
        (w0_emb_p, blk_p)
    }

    /// Exact post-step projection: `W <- W_0 P + W P_perp`, guaranteeing `(W - W_0) Q = 0`
    /// to machine precision even under AdamW / Muon preconditioning.
    pub fn project_weights_toward(&mut self, w0_emb_p: &Buf, p_perp: &Buf, w0_blocks_p: Option<&[(Buf, Buf)]>) {
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let emb_free = backend::matmul_nn(&self.tok_emb, p_perp, v, d, d);
        self.tok_emb = backend::axpy(w0_emb_p, &emb_free, 1.0);
        if let Some(blk_p) = w0_blocks_p {
            for (b, (out_p, w2_p)) in self.blocks.iter_mut().zip(blk_p.iter()) {
                let out_free = backend::matmul_nn(p_perp, &b.out_proj_w, d, d, d);
                b.out_proj_w = backend::axpy(out_p, &out_free, 1.0);
                let w2_free = backend::matmul_nn(p_perp, &b.w2, d, d, b.spec.dense_w);
                b.w2 = backend::axpy(w2_p, &w2_free, 1.0);
            }
        }
    }
}
