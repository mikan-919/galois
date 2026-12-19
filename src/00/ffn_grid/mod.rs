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

mod block_ops;
mod probes;
mod train_eval;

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
    *EN.get_or_init(|| {
        std::env::var("TRAIN_PROF")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

#[inline]
fn tprof_active() -> bool {
    if !train_prof_env() {
        return false;
    }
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
        (65536, 4, 32) // 8.39M table params, total_dim = 128 -> exact ~38.1M Iso-Param at d=512, L=8!
    } else {
        (65536, 2, 64) // 8.39M table params, total_dim = 128
    }
}

#[derive(Clone, Copy, Debug)]
struct FfnSpec {
    dense_w: usize,       // 0, d, 2*d, 4*d, or 8*d
    dense_bit2: bool,     // 2-bit STE quantization on dense_w
    dense_reuse_tau: f32, // >0: causal non-adjacent FFN reuse threshold
    looped_w: usize,      // 0, d, or 2*d
    moe_d_e: usize,       // 0 or multiple of 64 (shared bank across all L layers)
    pkm_rank: usize,      // 0, 2, 3, 4, ...
    clifford_w: usize,    // 0 or 2*d
    use_engram: bool,     // shared N-gram hash memory injected per layer
    engram_v2: bool, // 4-head multi-hash (2x bigram + trigram + skip-bigram) + context cosine gate
}

impl FfnSpec {
    fn from_kind(kind: FfnKind, dim: usize, n_layers: usize) -> Self {
        let moe_de_for_d2 = |d2_units: usize| -> usize {
            let raw = (d2_units * n_layers * dim) / (2 * MOE_EXPERTS);
            ((raw + 63) / 64).max(1) * 64
        };
        let pkm_r_for_d2 =
            |d2_units: usize| -> usize { ((d2_units * dim) / (PKM_M * PKM_M)).max(2) };
        let mut s = Self {
            dense_w: 0,
            dense_bit2: false,
            dense_reuse_tau: 0.0,
            looped_w: 0,
            moe_d_e: 0,
            pkm_rank: 0,
            clifford_w: 0,
            use_engram: false,
            engram_v2: false,
        };
        match kind {
            FfnKind::Relu2 => s.dense_w = 4 * dim,
            FfnKind::Relu2Reuse => {
                s.dense_w = 4 * dim;
                s.dense_reuse_tau = 0.80;
            }
            FfnKind::LoopedFfn => s.looped_w = 2 * dim,
            FfnKind::SharedMoe => s.moe_d_e = moe_de_for_d2(8),
            FfnKind::BlockPkm => s.pkm_rank = pkm_r_for_d2(8),
            FfnKind::PkmHybrid => {
                s.dense_w = dim;
                s.pkm_rank = pkm_r_for_d2(6);
            }
            FfnKind::LoopedPkm => {
                s.looped_w = dim;
                s.pkm_rank = pkm_r_for_d2(6);
            }
            FfnKind::LoopedMoe => {
                s.looped_w = 2 * dim;
                s.moe_d_e = moe_de_for_d2(4);
            }
            FfnKind::MoePkm => {
                s.moe_d_e = moe_de_for_d2(4);
                s.pkm_rank = pkm_r_for_d2(4);
            }
            FfnKind::LoopedMoePkm => {
                s.looped_w = dim;
                s.moe_d_e = moe_de_for_d2(2);
                s.pkm_rank = pkm_r_for_d2(4);
            }
            FfnKind::Clifford => s.clifford_w = 2 * dim,
            FfnKind::Engram => {
                s.dense_w = 2 * dim;
                s.use_engram = true;
            }
            FfnKind::EngramV2 => {
                s.dense_w = 2 * dim;
                s.use_engram = true;
                s.engram_v2 = true;
            }
            FfnKind::Bit2Wide => {
                s.dense_w = 8 * dim;
                s.dense_bit2 = true;
            }
            FfnKind::Bit2Wide12 => {
                s.dense_w = 12 * dim;
                s.dense_bit2 = true;
            }
            FfnKind::EngramBit2 => {
                s.dense_w = 4 * dim;
                s.dense_bit2 = true;
                s.use_engram = true;
            }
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
        Self {
            m,
            v,
            rows,
            cols,
            use_normuon,
        }
    }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, step: usize, gscale: f32) {
        if self.use_normuon {
            backend::normuon_step(
                p,
                g,
                &mut self.m,
                &mut self.v,
                self.rows,
                self.cols,
                lr * 6.0,
                wd,
                step,
                gscale,
            );
        } else {
            backend::adamw_step(
                p,
                g,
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
    fn push_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.m);
        out.push(&self.v);
    }
    fn push_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.push(&mut self.m);
        out.push(&mut self.v);
    }
}

struct Opt1D {
    m: Buf,
    v: Buf,
}

impl Opt1D {
    fn new(len: usize) -> Self {
        Self {
            m: Buf::zeros(len),
            v: Buf::zeros(len),
        }
    }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, step: usize, gscale: f32) {
        backend::adamw_step(
            p,
            g,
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
    fn push_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.m);
        out.push(&self.v);
    }
    fn push_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.push(&mut self.m);
        out.push(&mut self.v);
    }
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
        self.w1.iter().map(|b| b.len()).sum::<usize>()
            + self.w2.iter().map(|b| b.len()).sum::<usize>()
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
        for x in &mut self.w1 {
            x.zero_fill();
        }
        for x in &mut self.w2 {
            x.zero_fill();
        }
    }
}

impl MoeBankOpt {
    fn new(b: &MoeBank, dim: usize, use_normuon: bool) -> Self {
        Self {
            w1: (0..MOE_EXPERTS)
                .map(|_| Opt2D::new(b.d_e, dim, use_normuon))
                .collect(),
            w2: (0..MOE_EXPERTS)
                .map(|_| Opt2D::new(dim, b.d_e, use_normuon))
                .collect(),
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

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum PosMode {
    StandardRoPE,
    NoPE,
    YaRN { scale: f32, orig_max_pos: usize },
}

fn init_gdn_conv4_identity(dim: usize, rng: &mut Rng) -> Buf {
    let mut w = rng.normal_buf(4 * dim, 0.02).to_vec();
    for c in 0..dim {
        w[c] = 1.0;
    }
    Buf::from_slice(&w)
}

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
    ks_use_k_prev: bool,
    pos_mode: PosMode,
    gdn_short_conv: bool,
    gdn_fair_swa_ks: bool,
    gdn_branch_ks: Option<bool>,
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
    gdn_conv_q: Buf,
    gdn_conv_k: Buf,
    gdn_conv_v: Buf,
    gdn_ks_w: Buf,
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
        dim: usize,
        n_heads: usize,
        swa_window: usize,
        blk_sz: usize,
        attn_kind: AttnKind,
        spec: FfnSpec,
        rng: &mut Rng,
    ) -> Self {
        let head_dim = dim / n_heads;
        let (w1, w2) = if spec.clifford_w > 0 {
            (
                rng.normal_buf(2 * spec.clifford_w * dim, 0.02),
                rng.normal_buf(dim * spec.clifford_w, 0.02),
            )
        } else {
            let mlp_w = spec.dense_w.max(spec.looped_w);
            if mlp_w > 0 {
                (
                    rng.normal_buf(mlp_w * dim, 0.02),
                    rng.normal_buf(dim * mlp_w, 0.02),
                )
            } else {
                (Buf::zeros(1), Buf::zeros(1))
            }
        };
        let (film_g0, film_b0, gate0, film_g1, film_b1, gate1) = if spec.looped_w > 0 {
            (
                Buf::from_slice(&vec![1.0; dim]),
                Buf::zeros(dim),
                Buf::from_slice(&vec![0.5; dim]),
                Buf::from_slice(&vec![1.0; dim]),
                Buf::zeros(dim),
                Buf::from_slice(&vec![0.5; dim]),
            )
        } else {
            (
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
            )
        };
        let (router_w, moe_scale) = if spec.moe_d_e > 0 {
            (
                rng.normal_buf(MOE_EXPERTS * dim, 0.02),
                Buf::from_slice(&vec![1.0; dim]),
            )
        } else {
            (Buf::zeros(1), Buf::zeros(1))
        };
        let (k1_w, k2_w, u_w, val_bank) = if spec.pkm_rank > 0 {
            let half = dim / 2;
            (
                rng.normal_buf(PKM_M * half, 1.0 / (half as f32).sqrt()),
                rng.normal_buf(PKM_M * half, 1.0 / (half as f32).sqrt()),
                rng.normal_buf(spec.pkm_rank * dim, 1.0 / (dim as f32).sqrt()),
                rng.normal_buf(
                    PKM_M * PKM_M * spec.pkm_rank * dim,
                    0.02 / (spec.pkm_rank as f32).sqrt(),
                ),
            )
        } else {
            (Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1))
        };
        let (gate_loc_w, gate_glb_w) = if attn_kind != AttnKind::FullCausal {
            (
                rng.normal_buf(n_heads * dim, 0.02),
                rng.normal_buf(n_heads * dim, 0.02),
            )
        } else {
            (Buf::zeros(1), Buf::zeros(1))
        };
        let (beta_w, shift_w) = if attn_kind == AttnKind::MesKv || attn_kind == AttnKind::Gdn {
            (
                rng.normal_buf(n_heads * dim, 0.02),
                rng.normal_buf(n_heads * dim, 0.02),
            )
        } else {
            (Buf::zeros(1), Buf::zeros(1))
        };
        let (gdn_b_a, gdn_b_b, gdn_norm) = if attn_kind == AttnKind::Gdn {
            (
                Buf::from_slice(&vec![2.0; n_heads]),
                Buf::from_slice(&vec![-1.0; n_heads]),
                Buf::from_slice(&vec![1.0; dim]),
            )
        } else {
            (Buf::zeros(1), Buf::zeros(1), Buf::zeros(1))
        };
        let (lift_w, lift_pos, lift_gamma) = if attn_kind == AttnKind::LiftingDsca {
            (
                Buf::zeros(n_heads * head_dim),
                Buf::zeros(n_heads * blk_sz),
                Buf::zeros(n_heads * head_dim),
            )
        } else {
            (Buf::zeros(1), Buf::zeros(1), Buf::zeros(1))
        };

        let (engram_proj, engram_gate) = if spec.use_engram {
            let (_, nh, hd) = engram_shape(dim, spec.engram_v2);
            (
                rng.normal_buf(dim * (nh * hd), 0.02),
                Buf::from_slice(&vec![0.25; dim]),
            )
        } else {
            (Buf::zeros(1), Buf::zeros(1))
        };

        Self {
            dim,
            n_heads,
            head_dim,
            swa_window,
            blk_sz,
            attn_kind,
            swa_only: false,
            pure_global: false,
            mes_bank_cap: 256,
            mes_tau: 0.70,
            mes_use_key_shift: true,
            mes_indep_swa_ks: false,
            mes_use_lse_merge: false,
            mes_fixed_beta: None,
            global_key_shift: false,
            ks_use_k_prev: false,
            pos_mode: PosMode::StandardRoPE,
            gdn_short_conv: false,
            gdn_fair_swa_ks: false,
            gdn_branch_ks: None,
            spec,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, 0.02),
            q_norm: Buf::from_slice(&vec![1.0; head_dim]),
            k_norm: Buf::from_slice(&vec![1.0; head_dim]),
            v_res_alpha: Buf::from_slice(&vec![0.1; dim]),
            lift_w,
            lift_pos,
            lift_gamma,
            gate_loc_w,
            gate_glb_w,
            beta_w,
            shift_w,
            gdn_b_a,
            gdn_b_b,
            gdn_norm,
            gdn_conv_q: Buf::zeros(1),
            gdn_conv_k: Buf::zeros(1),
            gdn_conv_v: Buf::zeros(1),
            gdn_ks_w: Buf::zeros(1),
            ks_w: Buf::zeros(1),
            out_proj_w: rng.normal_buf(dim * dim, 0.02),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1,
            w2,
            film_g0,
            film_b0,
            gate0,
            film_g1,
            film_b1,
            gate1,
            router_w,
            router_bias: vec![0.0; MOE_EXPERTS],
            moe_scale,
            k1_w,
            k2_w,
            u_w,
            val_bank,
            engram_proj,
            engram_gate,
        }
    }

    fn num_params(&self) -> usize {
        let mut p = self.norm1.len()
            + self.qkv_w.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.v_res_alpha.len()
            + self.out_proj_w.len()
            + self.norm2.len();
        if self.attn_kind != AttnKind::FullCausal {
            p += self.gate_loc_w.len() + self.gate_glb_w.len();
        }
        if self.attn_kind == AttnKind::MesKv || self.attn_kind == AttnKind::Gdn {
            p += self.beta_w.len() + self.shift_w.len();
        }
        if self.attn_kind == AttnKind::Gdn {
            p += self.gdn_b_a.len() + self.gdn_b_b.len() + self.gdn_norm.len();
            if self.gdn_short_conv && self.gdn_conv_q.len() > 1 {
                p += self.gdn_conv_q.len() + self.gdn_conv_k.len() + self.gdn_conv_v.len();
            }
            if self.gdn_ks_w.len() > 1 {
                p += self.gdn_ks_w.len();
            }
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
            p += self.film_g0.len()
                + self.film_b0.len()
                + self.gate0.len()
                + self.film_g1.len()
                + self.film_b1.len()
                + self.gate1.len();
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
    gdn_conv_q: Buf,
    gdn_conv_k: Buf,
    gdn_conv_v: Buf,
    gdn_ks_w: Buf,
    ks_w: Buf,
    out_proj_w: Buf,
    norm2: Buf,
    w1: Buf,
    w2: Buf,
    film_g0: Buf,
    film_b0: Buf,
    gate0: Buf,
    film_g1: Buf,
    film_b1: Buf,
    gate1: Buf,
    router_w: Buf,
    moe_scale: Buf,
    k1_w: Buf,
    k2_w: Buf,
    u_w: Buf,
    val_bank: Buf,
    engram_proj: Buf,
    engram_gate: Buf,
}

impl GridGrads {
    fn zeros_like(b: &GridBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()),
            k_norm: Buf::zeros(b.k_norm.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
            lift_w: Buf::zeros(b.lift_w.len()),
            lift_pos: Buf::zeros(b.lift_pos.len()),
            lift_gamma: Buf::zeros(b.lift_gamma.len()),
            gate_loc_w: Buf::zeros(b.gate_loc_w.len()),
            gate_glb_w: Buf::zeros(b.gate_glb_w.len()),
            beta_w: Buf::zeros(b.beta_w.len()),
            shift_w: Buf::zeros(b.shift_w.len()),
            gdn_b_a: Buf::zeros(b.gdn_b_a.len()),
            gdn_b_b: Buf::zeros(b.gdn_b_b.len()),
            gdn_norm: Buf::zeros(b.gdn_norm.len()),
            gdn_conv_q: Buf::zeros(b.gdn_conv_q.len()),
            gdn_conv_k: Buf::zeros(b.gdn_conv_k.len()),
            gdn_conv_v: Buf::zeros(b.gdn_conv_v.len()),
            gdn_ks_w: Buf::zeros(b.gdn_ks_w.len()),
            ks_w: Buf::zeros(b.ks_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
            film_g0: Buf::zeros(b.film_g0.len()),
            film_b0: Buf::zeros(b.film_b0.len()),
            gate0: Buf::zeros(b.gate0.len()),
            film_g1: Buf::zeros(b.film_g1.len()),
            film_b1: Buf::zeros(b.film_b1.len()),
            gate1: Buf::zeros(b.gate1.len()),
            router_w: Buf::zeros(b.router_w.len()),
            moe_scale: Buf::zeros(b.moe_scale.len()),
            k1_w: Buf::zeros(b.k1_w.len()),
            k2_w: Buf::zeros(b.k2_w.len()),
            u_w: Buf::zeros(b.u_w.len()),
            val_bank: Buf::zeros(b.val_bank.len()),
            engram_proj: Buf::zeros(b.engram_proj.len()),
            engram_gate: Buf::zeros(b.engram_gate.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill();
        self.qkv_w.zero_fill();
        self.q_norm.zero_fill();
        self.k_norm.zero_fill();
        self.v_res_alpha.zero_fill();
        self.lift_w.zero_fill();
        self.lift_pos.zero_fill();
        self.lift_gamma.zero_fill();
        self.gate_loc_w.zero_fill();
        self.gate_glb_w.zero_fill();
        self.beta_w.zero_fill();
        self.shift_w.zero_fill();
        self.gdn_b_a.zero_fill();
        self.gdn_b_b.zero_fill();
        self.gdn_norm.zero_fill();
        self.gdn_conv_q.zero_fill();
        self.gdn_conv_k.zero_fill();
        self.gdn_conv_v.zero_fill();
        self.gdn_ks_w.zero_fill();
        self.ks_w.zero_fill();
        self.out_proj_w.zero_fill();
        self.norm2.zero_fill();
        self.w1.zero_fill();
        self.w2.zero_fill();
        self.film_g0.zero_fill();
        self.film_b0.zero_fill();
        self.gate0.zero_fill();
        self.film_g1.zero_fill();
        self.film_b1.zero_fill();
        self.gate1.zero_fill();
        self.router_w.zero_fill();
        self.moe_scale.zero_fill();
        self.k1_w.zero_fill();
        self.k2_w.zero_fill();
        self.u_w.zero_fill();
        self.val_bank.zero_fill();
        self.engram_proj.zero_fill();
        self.engram_gate.zero_fill();
    }
}

struct GridOpt {
    norm1: Opt1D,
    qkv_w: Opt2D,
    q_norm: Opt1D,
    k_norm: Opt1D,
    v_res_alpha: Opt1D,
    lift_w: Opt1D,
    lift_pos: Opt1D,
    lift_gamma: Opt1D,
    gate_loc_w: Opt1D,
    gate_glb_w: Opt1D,
    beta_w: Opt1D,
    shift_w: Opt1D,
    gdn_b_a: Opt1D,
    gdn_b_b: Opt1D,
    gdn_norm: Opt1D,
    gdn_conv_q: Opt1D,
    gdn_conv_k: Opt1D,
    gdn_conv_v: Opt1D,
    gdn_ks_w: Opt1D,
    ks_w: Opt1D,
    out_proj_w: Opt2D,
    norm2: Opt1D,
    w1: Opt2D,
    w2: Opt2D,
    film_g0: Opt1D,
    film_b0: Opt1D,
    gate0: Opt1D,
    film_g1: Opt1D,
    film_b1: Opt1D,
    gate1: Opt1D,
    router_w: Opt1D,
    moe_scale: Opt1D,
    k1_w: Opt1D,
    k2_w: Opt1D,
    u_w: Opt1D,
    val_bank: Opt1D,
    engram_proj: Opt2D,
    engram_gate: Opt1D,
}

impl GridOpt {
    fn new(b: &GridBlock, use_normuon: bool) -> Self {
        let d = b.dim;
        let (w1_r, w1_c, w2_r, w2_c, use_w) = if b.spec.clifford_w > 0 {
            (2 * b.spec.clifford_w, d, d, b.spec.clifford_w, use_normuon)
        } else {
            let mlp_w = b.spec.dense_w.max(b.spec.looped_w);
            if mlp_w > 0 {
                (mlp_w, d, d, mlp_w, use_normuon)
            } else {
                (1, 1, 1, 1, false)
            }
        };
        let (ep_r, ep_c, ep_nm) = if b.spec.use_engram {
            let (_, nh, hd) = engram_shape(d, b.spec.engram_v2);
            (d, nh * hd, use_normuon)
        } else {
            (1, 1, false)
        };
        Self {
            norm1: Opt1D::new(b.norm1.len()),
            qkv_w: Opt2D::new(3 * d, d, use_normuon),
            q_norm: Opt1D::new(b.q_norm.len()),
            k_norm: Opt1D::new(b.k_norm.len()),
            v_res_alpha: Opt1D::new(b.v_res_alpha.len()),
            lift_w: Opt1D::new(b.lift_w.len()),
            lift_pos: Opt1D::new(b.lift_pos.len()),
            lift_gamma: Opt1D::new(b.lift_gamma.len()),
            gate_loc_w: Opt1D::new(b.gate_loc_w.len()),
            gate_glb_w: Opt1D::new(b.gate_glb_w.len()),
            beta_w: Opt1D::new(b.beta_w.len()),
            shift_w: Opt1D::new(b.shift_w.len()),
            gdn_b_a: Opt1D::new(b.gdn_b_a.len()),
            gdn_b_b: Opt1D::new(b.gdn_b_b.len()),
            gdn_norm: Opt1D::new(b.gdn_norm.len()),
            gdn_conv_q: Opt1D::new(b.gdn_conv_q.len()),
            gdn_conv_k: Opt1D::new(b.gdn_conv_k.len()),
            gdn_conv_v: Opt1D::new(b.gdn_conv_v.len()),
            gdn_ks_w: Opt1D::new(b.gdn_ks_w.len()),
            ks_w: Opt1D::new(b.ks_w.len()),
            out_proj_w: Opt2D::new(d, d, use_normuon),
            norm2: Opt1D::new(b.norm2.len()),
            w1: Opt2D::new(w1_r, w1_c, use_w),
            w2: Opt2D::new(w2_r, w2_c, use_w),
            film_g0: Opt1D::new(b.film_g0.len()),
            film_b0: Opt1D::new(b.film_b0.len()),
            gate0: Opt1D::new(b.gate0.len()),
            film_g1: Opt1D::new(b.film_g1.len()),
            film_b1: Opt1D::new(b.film_b1.len()),
            gate1: Opt1D::new(b.gate1.len()),
            router_w: Opt1D::new(b.router_w.len()),
            moe_scale: Opt1D::new(b.moe_scale.len()),
            k1_w: Opt1D::new(b.k1_w.len()),
            k2_w: Opt1D::new(b.k2_w.len()),
            u_w: Opt1D::new(b.u_w.len()),
            val_bank: Opt1D::new(b.val_bank.len()),
            engram_proj: Opt2D::new(ep_r, ep_c, ep_nm),
            engram_gate: Opt1D::new(b.engram_gate.len()),
        }
    }
    fn step(
        &mut self,
        b: &mut GridBlock,
        g: &GridGrads,
        lr: f32,
        wd: f32,
        s: usize,
        eff: f32,
        skip_large_nm: bool,
    ) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if !(skip_large_nm && self.qkv_w.use_normuon) {
            self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
        }
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.v_res_alpha
            .step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
        if b.attn_kind != AttnKind::FullCausal {
            self.gate_loc_w
                .step(&mut b.gate_loc_w, &g.gate_loc_w, lr, wd, s, eff);
            self.gate_glb_w
                .step(&mut b.gate_glb_w, &g.gate_glb_w, lr, wd, s, eff);
        }
        if (b.attn_kind == AttnKind::MesKv || b.attn_kind == AttnKind::Gdn) && !b.swa_only {
            self.beta_w.step(&mut b.beta_w, &g.beta_w, lr, wd, s, eff);
            self.shift_w
                .step(&mut b.shift_w, &g.shift_w, lr, wd, s, eff);
        }
        if b.attn_kind == AttnKind::Gdn && !b.swa_only {
            self.gdn_b_a
                .step(&mut b.gdn_b_a, &g.gdn_b_a, lr, 0.0, s, eff);
            self.gdn_b_b
                .step(&mut b.gdn_b_b, &g.gdn_b_b, lr, 0.0, s, eff);
            self.gdn_norm
                .step(&mut b.gdn_norm, &g.gdn_norm, lr, 0.0, s, eff);
            if b.gdn_short_conv && b.gdn_conv_q.len() > 1 {
                self.gdn_conv_q
                    .step(&mut b.gdn_conv_q, &g.gdn_conv_q, lr, 0.0, s, eff);
                self.gdn_conv_k
                    .step(&mut b.gdn_conv_k, &g.gdn_conv_k, lr, 0.0, s, eff);
                self.gdn_conv_v
                    .step(&mut b.gdn_conv_v, &g.gdn_conv_v, lr, 0.0, s, eff);
            }
            if b.gdn_ks_w.len() > 1 {
                self.gdn_ks_w
                    .step(&mut b.gdn_ks_w, &g.gdn_ks_w, lr, wd, s, eff);
            }
        }
        if b.global_key_shift && b.ks_w.len() > 1 {
            self.ks_w.step(&mut b.ks_w, &g.ks_w, lr, wd, s, eff);
        }
        if b.attn_kind == AttnKind::LiftingDsca {
            self.lift_w.step(&mut b.lift_w, &g.lift_w, lr, 0.0, s, eff);
            self.lift_pos
                .step(&mut b.lift_pos, &g.lift_pos, lr, 0.0, s, eff);
            self.lift_gamma
                .step(&mut b.lift_gamma, &g.lift_gamma, lr, 0.0, s, eff);
        }
        if !(skip_large_nm && self.out_proj_w.use_normuon) {
            self.out_proj_w
                .step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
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
            self.film_g0
                .step(&mut b.film_g0, &g.film_g0, lr, 0.0, s, eff);
            self.film_b0
                .step(&mut b.film_b0, &g.film_b0, lr, 0.0, s, eff);
            self.gate0.step(&mut b.gate0, &g.gate0, lr, 0.0, s, eff);
            self.film_g1
                .step(&mut b.film_g1, &g.film_g1, lr, 0.0, s, eff);
            self.film_b1
                .step(&mut b.film_b1, &g.film_b1, lr, 0.0, s, eff);
            self.gate1.step(&mut b.gate1, &g.gate1, lr, 0.0, s, eff);
        }
        if b.spec.moe_d_e > 0 {
            self.router_w
                .step(&mut b.router_w, &g.router_w, lr, wd, s, eff);
            self.moe_scale
                .step(&mut b.moe_scale, &g.moe_scale, lr, 0.0, s, eff);
        }
        if b.spec.pkm_rank > 0 {
            self.k1_w.step(&mut b.k1_w, &g.k1_w, lr * 2.0, wd, s, eff);
            self.k2_w.step(&mut b.k2_w, &g.k2_w, lr * 2.0, wd, s, eff);
            self.u_w.step(&mut b.u_w, &g.u_w, lr * 2.0, wd, s, eff);
            self.val_bank
                .step(&mut b.val_bank, &g.val_bank, lr * 4.0, 0.0, s, eff);
        }
        if b.spec.use_engram {
            self.engram_proj
                .step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff);
            self.engram_gate
                .step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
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

#[allow(dead_code)]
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
    gdn_tape: Option<(Buf, Buf, Buf, Buf, Buf, Buf)>, // (q_normed, k_gdn, alpha, beta, s_ckpt, o_del_raw)
    gdn_conv_tape: Option<(Buf, Buf, Buf, Buf, Buf, Buf)>, // (q_c_pre, q_c, k_c_pre, k_c, v_c_pre, v_c)
    gdn_ks_tape: Option<(Buf, Buf, Buf, Option<Buf>)>, // (q_pre_ks, k_pre_ks, shift_logit, kg_unnorm_opt)
    ks_tape: Option<(Buf, Buf, Buf)>,                  // (q_pre_ks, k_pre_ks, shift_logit)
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

fn hash_engram_ids(
    tokens: &[usize],
    batch: usize,
    seq_len: usize,
    n_slots: usize,
    is_v2: bool,
) -> Vec<Vec<i32>> {
    let rows = batch * seq_len;
    let mask = (n_slots - 1) as u64;
    if !is_v2 {
        let mut bi = Vec::with_capacity(rows);
        let mut tri = Vec::with_capacity(rows);
        for b in 0..batch {
            let base = b * seq_len;
            for t in 0..seq_len {
                let t0 = tokens[base + t] as u64;
                let t1 = if t >= 1 {
                    tokens[base + t - 1] as u64
                } else {
                    0x9E37_79B9u64
                };
                let t2 = if t >= 2 {
                    tokens[base + t - 2] as u64
                } else {
                    0xBF58_476Du64
                };
                let h2 = (t1.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                .wrapping_mul(0x94D0_49BB_1331_11EB);
                let h3 = (t2.wrapping_mul(0x94D0_49BB_1331_11EB)
                    ^ t1.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                .wrapping_mul(0xD6E8_FEB8_6659_FD93);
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
                let t1 = if t >= 1 {
                    tokens[base + t - 1] as u64
                } else {
                    0x9E37_79B9u64
                };
                let t2 = if t >= 2 {
                    tokens[base + t - 2] as u64
                } else {
                    0xBF58_476Du64
                };
                let ha = (t1.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                .wrapping_mul(0x94D0_49BB_1331_11EB);
                let hb = (t1.wrapping_mul(0xD6E8_FEB8_6659_FD93)
                    ^ t0.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17))
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let h3 = (t2.wrapping_mul(0x94D0_49BB_1331_11EB)
                    ^ t1.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ t0.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                .wrapping_mul(0xD6E8_FEB8_6659_FD93);
                let hs = (t2.wrapping_mul(0xA076_1D64_78BD_642F)
                    ^ t0.wrapping_mul(0xE703_7ED1_A0B4_28DB))
                .wrapping_mul(0x8EBC_6AF0_9C88_C6E3);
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

fn scatter_engram_grads(
    geg: &mut EngramGrads,
    ids: &[Vec<i32>],
    de_raw: &Buf,
    rows: usize,
    head_dim: usize,
    is_v2: bool,
) {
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
    pub fn new(
        cfg: ModelConfig,
        seed: u64,
        tok_to_rank: Vec<usize>,
        attn_kind: AttnKind,
        ffn_kind: FfnKind,
    ) -> Self {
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
            (
                rng.normal_buf(cfg.vocab_size * cfg.dim, 0.02),
                Buf::zeros(1),
                Buf::zeros(1),
            )
        };
        let swa_w = cfg.swa_window.unwrap_or(256);
        let blk_sz = if swa_w >= 256 { 32 } else { 16 };
        let blocks: Vec<GridBlock> = (0..cfg.n_layers)
            .map(|_| {
                GridBlock::new(
                    cfg.dim,
                    cfg.n_heads,
                    swa_w,
                    blk_sz,
                    attn_kind,
                    spec,
                    &mut rng,
                )
            })
            .collect();
        let moe_bank = if spec.moe_d_e > 0 {
            Some(MoeBank::new(cfg.dim, spec.moe_d_e, cfg.n_layers, &mut rng))
        } else {
            None
        };
        let engram = if spec.use_engram {
            let (n_slots, n_heads_eg, hd) = engram_shape(cfg.dim, spec.engram_v2);
            Some(EngramTables {
                tables: (0..n_heads_eg)
                    .map(|_| rng.normal_buf(n_slots * hd, 0.02))
                    .collect(),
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
        let opt_blocks = blocks
            .iter()
            .map(|b| GridOpt::new(b, cfg.use_normuon))
            .collect();
        let opt_moe_bank = moe_bank
            .as_ref()
            .map(|mb| MoeBankOpt::new(mb, cfg.dim, cfg.use_normuon));
        let opt_engram = engram.as_ref().map(|e| EngramOpt {
            tables: e.tables.iter().map(|t| Opt1D::new(t.len())).collect(),
        });
        let opt_norm_f = Opt1D::new(norm_f.len());
        Self {
            cfg,
            tok_emb,
            w_tail,
            p_tail,
            tok_to_rank,
            blocks,
            moe_bank,
            engram,
            norm_f,
            g_emb,
            g_w_tail,
            g_p_tail,
            g_blocks,
            g_moe_bank,
            g_engram,
            g_norm_f,
            opt_emb,
            opt_w_tail,
            opt_p_tail,
            opt_blocks,
            opt_moe_bank,
            opt_engram,
            opt_norm_f,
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
        self.st_bk = (0..n_layers)
            .map(|_| Buf::zeros(bh * bank_cap * hd))
            .collect();
        self.st_bv = (0..n_layers)
            .map(|_| Buf::zeros(bh * bank_cap * hd))
            .collect();
        self.st_bs = (0..n_layers).map(|_| Buf::zeros(bh * bank_cap)).collect();
        self.st_bp = (0..n_layers)
            .map(|_| Buf::from_slice(&vec![neg_inf_bp; bh * bank_cap]))
            .collect();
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

    pub fn set_mes_ablation(
        &mut self,
        bank_cap: usize,
        tau: f32,
        use_key_shift: bool,
        fixed_beta: Option<f32>,
    ) {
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
        for ((b, g), o) in self
            .blocks
            .iter_mut()
            .zip(self.g_blocks.iter_mut())
            .zip(self.opt_blocks.iter_mut())
        {
            b.global_key_shift = enabled;
            if enabled && b.ks_w.len() <= 1 {
                b.ks_w = rng.normal_buf(b.n_heads * b.dim, 0.02);
                g.ks_w = Buf::zeros(b.ks_w.len());
                o.ks_w = Opt1D::new(b.ks_w.len());
            }
        }
    }

    pub fn set_key_shift_k_prev(&mut self, use_k_prev: bool) {
        for b in self.blocks.iter_mut() {
            b.ks_use_k_prev = use_k_prev;
        }
    }

    pub fn set_pos_mode(&mut self, mode: PosMode) {
        for b in self.blocks.iter_mut() {
            b.pos_mode = mode;
        }
    }

    pub fn set_gdn_short_conv(&mut self, enabled: bool, seed: u64) {
        let mut rng = Rng::new(seed);
        for ((b, g), o) in self
            .blocks
            .iter_mut()
            .zip(self.g_blocks.iter_mut())
            .zip(self.opt_blocks.iter_mut())
        {
            b.gdn_short_conv = enabled;
            if enabled && b.attn_kind == AttnKind::Gdn && !b.swa_only && b.gdn_conv_q.len() <= 1 {
                b.gdn_conv_q = init_gdn_conv4_identity(b.dim, &mut rng);
                b.gdn_conv_k = init_gdn_conv4_identity(b.dim, &mut rng);
                b.gdn_conv_v = init_gdn_conv4_identity(b.dim, &mut rng);
                g.gdn_conv_q = Buf::zeros(b.gdn_conv_q.len());
                g.gdn_conv_k = Buf::zeros(b.gdn_conv_k.len());
                g.gdn_conv_v = Buf::zeros(b.gdn_conv_v.len());
                o.gdn_conv_q = Opt1D::new(b.gdn_conv_q.len());
                o.gdn_conv_k = Opt1D::new(b.gdn_conv_k.len());
                o.gdn_conv_v = Opt1D::new(b.gdn_conv_v.len());
            }
        }
    }

    pub fn set_gdn_ks_decoupled(&mut self, swa_ks: bool, branch_ks: bool, seed: u64) {
        let mut rng = Rng::new(seed);
        for ((b, g), o) in self
            .blocks
            .iter_mut()
            .zip(self.g_blocks.iter_mut())
            .zip(self.opt_blocks.iter_mut())
        {
            b.global_key_shift = swa_ks;
            b.gdn_fair_swa_ks = swa_ks;
            b.gdn_branch_ks = Some(branch_ks);
            if swa_ks && b.ks_w.len() <= 1 {
                b.ks_w = rng.normal_buf(b.n_heads * b.dim, 0.02);
                g.ks_w = Buf::zeros(b.ks_w.len());
                o.ks_w = Opt1D::new(b.ks_w.len());
            }
            if branch_ks && b.attn_kind == AttnKind::Gdn && !b.swa_only && b.gdn_ks_w.len() <= 1 {
                b.gdn_ks_w = rng.normal_buf(b.n_heads * b.dim, 0.02);
                g.gdn_ks_w = Buf::zeros(b.gdn_ks_w.len());
                o.gdn_ks_w = Opt1D::new(b.gdn_ks_w.len());
            }
        }
    }

    /// Finite-difference numerical gradient check across active parameters of layer `layer_idx`.
    /// Returns `(param_name, max_abs_diff, max_rel_err)`.
    pub fn finite_diff_check_layer(
        &mut self,
        layer_idx: usize,
        b_x: &[usize],
        b_y: &[usize],
        batch: usize,
        seq_len: usize,
        eps: f32,
    ) -> Vec<(&'static str, f32, f32)> {
        self.zero_grad();
        let _ = self.forward_backward_batched_accum(b_x, b_y, batch, seq_len, 1.0);
        backend::sync();

        let fields: &[(
            &'static str,
            fn(&GridBlock) -> &Buf,
            fn(&mut GridBlock) -> &mut Buf,
            fn(&GridGrads) -> &Buf,
        )] = &[
            ("qkv_w", |b| &b.qkv_w, |b| &mut b.qkv_w, |g| &g.qkv_w),
            ("ks_w", |b| &b.ks_w, |b| &mut b.ks_w, |g| &g.ks_w),
            (
                "shift_w",
                |b| &b.shift_w,
                |b| &mut b.shift_w,
                |g| &g.shift_w,
            ),
            (
                "gdn_conv_q",
                |b| &b.gdn_conv_q,
                |b| &mut b.gdn_conv_q,
                |g| &g.gdn_conv_q,
            ),
            (
                "gdn_conv_k",
                |b| &b.gdn_conv_k,
                |b| &mut b.gdn_conv_k,
                |g| &g.gdn_conv_k,
            ),
            (
                "gdn_conv_v",
                |b| &b.gdn_conv_v,
                |b| &mut b.gdn_conv_v,
                |g| &g.gdn_conv_v,
            ),
            (
                "gdn_ks_w",
                |b| &b.gdn_ks_w,
                |b| &mut b.gdn_ks_w,
                |g| &g.gdn_ks_w,
            ),
        ];

        let mut out = Vec::new();
        for &(fname, get_w, get_w_mut, get_g) in fields {
            let w_len = get_w(&self.blocks[layer_idx]).len();
            if w_len <= 1 {
                continue;
            }
            let ana_vec = get_g(&self.g_blocks[layer_idx]).to_vec();
            let mut w_vec = get_w(&self.blocks[layer_idx]).to_vec();
            let step_stride = (w_len / 6).max(1);
            let probe_indices: Vec<usize> = (0..w_len).step_by(step_stride).take(6).collect();
            let mut max_abs = 0.0f32;
            let mut max_rel = 0.0f32;
            for idx in probe_indices {
                let orig = w_vec[idx];
                w_vec[idx] = orig + eps;
                *get_w_mut(&mut self.blocks[layer_idx]) = Buf::from_slice(&w_vec);
                let mut lp = 0.0f32;
                for bi in 0..batch {
                    lp += self.eval_loss(
                        &b_x[bi * seq_len..(bi + 1) * seq_len],
                        &b_y[bi * seq_len..(bi + 1) * seq_len],
                    );
                }
                lp /= batch as f32;

                w_vec[idx] = orig - eps;
                *get_w_mut(&mut self.blocks[layer_idx]) = Buf::from_slice(&w_vec);
                let mut lm = 0.0f32;
                for bi in 0..batch {
                    lm += self.eval_loss(
                        &b_x[bi * seq_len..(bi + 1) * seq_len],
                        &b_y[bi * seq_len..(bi + 1) * seq_len],
                    );
                }
                lm /= batch as f32;

                w_vec[idx] = orig;
                *get_w_mut(&mut self.blocks[layer_idx]) = Buf::from_slice(&w_vec);

                let num = (lp - lm) / (2.0 * eps);
                let ana = ana_vec[idx];
                let diff = (num - ana).abs();
                let denom = num.abs().max(ana.abs()).max(1e-4);
                let rel = diff / denom;
                if diff > max_abs {
                    max_abs = diff;
                }
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            out.push((fname, max_abs, max_rel));
        }
        out
    }

    pub fn num_params(&self) -> usize {
        let mut p = self.tok_emb.len()
            + self.norm_f.len()
            + self.blocks.iter().map(|b| b.num_params()).sum::<usize>();
        if self.cfg.adaptive_head > 0 {
            p += self.w_tail.len() + self.p_tail.len();
        }
        if let Some(ref mb) = self.moe_bank {
            p += mb.num_params();
        }
        if let Some(ref eg) = self.engram {
            p += eg.tables.iter().map(|t| t.len()).sum::<usize>();
        }
        p
    }

    pub fn zero_grad(&mut self) {
        if train_prof_env() {
            let act = self.step_count == 5;
            TPROF.with(|p| {
                let mut st = p.borrow_mut();
                if act {
                    *st = TrainProfStats {
                        active: true,
                        ..Default::default()
                    };
                } else {
                    st.active = false;
                }
            });
        }
        let tp = tprof_mark();
        self.g_emb.zero_fill();
        self.g_w_tail.zero_fill();
        self.g_p_tail.zero_fill();
        for g in &mut self.g_blocks {
            g.zero_fill();
        }
        if let Some(ref mut gmb) = self.g_moe_bank {
            gmb.zero_fill();
        }
        if let Some(ref mut geg) = self.g_engram {
            for t in &mut geg.tables {
                t.zero_fill();
            }
        }
        self.g_norm_f.zero_fill();
        tprof_add(tp, |s, ms| s.zero_grad += ms);
    }
}
