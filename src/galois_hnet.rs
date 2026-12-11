//! Galois-HNet v2: GPU-Fused Surprisal-LIF Router + Flash-2 SWA(32)/Canon-4 Local
//! + Context-Gated Two-Tier Engram + Hybrid MES-KV / Shared Key-Shift / V-Residual Trunk
//!
//! v2 Upgrades over v1:
//!   1. **GPU-Fused Causal Byte Surprisal + Uncapped PI Control**:
//!      Computes s_t = clamp(-log P_aux(x_t | h_{t-1}), 0, 8) on GPU via `byte_surprisal_causal`
//!      (256x less D2H transfer: 16KB vs 4MB) and tracks `uncapped_fires` across the full sequence
//!      so PI threshold `tau_pi` never saturates `m_max` or starves the sequence tail.
//!   2. **Hybrid Local Encoder/Decoder (`d_local = 256, H = 4, hd = 64`)**:
//!      Fuses FlashAttention-2 Tensor-Core SWA(32) + parallel Canon-4 depthwise conv + 2d ReLU^2 FFN
//!      + Context-Gated 4-head Byte-Engram (`ctx_gate_add_fwd` + fused `engram4_gather`/`scatter_add`),
//!      restoring rich 32-byte within-chunk modeling while keeping VRAM low.
//!   3. **Context-Gated Two-Tier Chunk-Span Engram**:
//!      Hashes each completed variable-length byte span (up to 16 bytes) into a 2-head low-rank table
//!      context-gated (`ctx_gate_add_fwd`) into the Main Trunk input to suppress hash collisions.
//!   4. **Hybrid MES-KV + Shared Key-Shift + V-Residual Trunk**:
//!      SWA(64) + 1/4-stride MES-KV (bank_cap=256, tau=0.70) + Shared Query-Aligned Key-Shift
//!      + V-Residual skip from Trunk Layer 0 + 4d ReLU^2 FFN with NorMuon optimization.

use crate::backend::{self, Buf, MesKvTape};
use crate::model::{ModelConfig, Rng};

const MAX_CHUNK_BYTES: usize = 12;
const AUX_LOSS_WEIGHT: f32 = 0.03;
const LIF_KAPPA: f32 = 1.5;

/// Compute FA2-aligned (multiple of 64) chunk slot capacity targeting ~2.40 B/chunk (BPE-exact 448 slots at seq=1024).
fn compute_m_max(seq_len: usize) -> usize {
    (((seq_len * 7 + 15) / 16 + 63) / 64 * 64).max(64)
}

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

/// 4-Head Multi-Byte Hash Memory (strictly causal): 2-byte, 3-byte, 4-byte, 6-byte.
/// Returns flat `[4 * rows]` array matching `backend::engram4_gather` layout (`h * rows + r`).
fn hash_byte_engram_flat(tokens: &[usize], batch: usize, seq_len: usize, n_slots: usize) -> Vec<i32> {
    let rows = batch * seq_len;
    let mask = (n_slots - 1) as u64;
    let mut idx4 = vec![0i32; 4 * rows];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            let r = base + t;
            let b0 = tokens[r] as u64;
            let b1 = if t >= 1 { tokens[r - 1] as u64 } else { 256 };
            let b2 = if t >= 2 { tokens[r - 2] as u64 } else { 257 };
            let b3 = if t >= 3 { tokens[r - 3] as u64 } else { 258 };
            let b4 = if t >= 4 { tokens[r - 4] as u64 } else { 259 };
            let b5 = if t >= 5 { tokens[r - 5] as u64 } else { 260 };

            let v2 = ((b1 & 0xFF) << 8) | (b0 & 0xFF);
            let v3 = (b2.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b1.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ b0.wrapping_mul(0x94D0_49BB_1331_11EB)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            let v4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let v6 = (((b5 << 40) | (b4 << 32) | (b3 << 24) | (b2 << 16) | (b1 << 8) | b0).wrapping_mul(0x94D0_49BB_1331_11EB) ^ 0xA076_1D64_78BD_642F).wrapping_mul(0xE703_7ED1_A0B4_28DB);

            idx4[r] = (v2 & mask) as i32;
            idx4[rows + r] = ((v3 >> 16) & mask) as i32;
            idx4[2 * rows + r] = ((v4 >> 16) & mask) as i32;
            idx4[3 * rows + r] = ((v6 >> 16) & mask) as i32;
        }
    }
    idx4
}

fn hash_span_2head(bytes: &[usize], n_slots: usize) -> (i32, i32) {
    let mask = (n_slots - 1) as u64;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in bytes.iter().take(16) {
        h1 ^= (b as u64) & 0xFF;
        h1 = h1.wrapping_mul(0x1000_0000_01b3);
        h2 ^= ((b as u64) & 0xFF).wrapping_add(0x9E37);
        h2 = h2.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h1 ^= (bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h2 ^= (bytes.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((h1 >> 16) & mask) as i32, ((h2 >> 16) & mask) as i32)
}

// =============================================================================
// 1. Hybrid Local Block (Flash-2 SWA(32) + Canon-4 + 2d ReLU^2 + Ctx-Gated Byte-Engram)
// =============================================================================

struct LocalBlock {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    swa_window: usize,
    eg_in: usize,
    norm1: Buf,
    qkv_w: Buf,       // [3*dim, dim]
    q_norm: Buf,      // [head_dim]
    k_norm: Buf,      // [head_dim]
    out_proj_w: Buf,  // [dim, dim]
    canon_w: Buf,     // [4, dim]
    norm2: Buf,
    w1: Buf,          // [2*dim, dim]
    w2: Buf,          // [dim, 2*dim]
    engram_proj: Buf, // [dim, eg_in]
    engram_gate: Buf, // [dim]
}

impl LocalBlock {
    fn new(dim: usize, n_heads: usize, swa_window: usize, eg_in: usize, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let use_swa = swa_window > 0;
        let mut canon_init = vec![0.0f32; 4 * dim];
        for d in 0..dim {
            canon_init[d] = 0.25;
            canon_init[dim + d] = 0.10;
        }
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        Self {
            dim, n_heads, head_dim: hd, swa_window, eg_in,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: if use_swa { rng.normal_buf(3 * dim * dim, s) } else { Buf::zeros(1) },
            q_norm: if use_swa { Buf::from_slice(&vec![1.0; hd]) } else { Buf::zeros(1) },
            k_norm: if use_swa { Buf::from_slice(&vec![1.0; hd]) } else { Buf::zeros(1) },
            out_proj_w: if use_swa { rng.normal_buf(dim * dim, s * 0.5) } else { Buf::zeros(1) },
            canon_w: Buf::from_slice(&canon_init),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(2 * dim * dim, s),
            w2: rng.normal_buf(dim * 2 * dim, s * 0.5),
            engram_proj: rng.normal_buf(dim * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5),
            engram_gate: Buf::from_slice(&vec![0.50; dim]),
        }
    }
    fn num_params(&self) -> usize {
        let swa_p = if self.swa_window > 0 {
            self.qkv_w.len() + self.q_norm.len() + self.k_norm.len() + self.out_proj_w.len()
        } else { 0 };
        self.norm1.len() + swa_p + self.canon_w.len() + self.norm2.len()
            + self.w1.len() + self.w2.len() + self.engram_proj.len() + self.engram_gate.len()
    }
}

struct LocalGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, out_proj_w: Buf, canon_w: Buf,
    norm2: Buf, w1: Buf, w2: Buf, engram_proj: Buf, engram_gate: Buf,
}
impl LocalGrads {
    fn new(b: &LocalBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()), canon_w: Buf::zeros(b.canon_w.len()),
            norm2: Buf::zeros(b.norm2.len()), w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
            engram_proj: Buf::zeros(b.engram_proj.len()), engram_gate: Buf::zeros(b.engram_gate.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.out_proj_w.zero_fill(); self.canon_w.zero_fill(); self.norm2.zero_fill();
        self.w1.zero_fill(); self.w2.zero_fill(); self.engram_proj.zero_fill(); self.engram_gate.zero_fill();
    }
}

struct LocalOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, out_proj_w: Opt2D, canon_w: Opt1D,
    norm2: Opt1D, w1: Opt2D, w2: Opt2D, engram_proj: Opt2D, engram_gate: Opt1D,
}
impl LocalOpt {
    fn new(b: &LocalBlock, use_nm: bool) -> Self {
        let d = b.dim;
        let use_swa = b.swa_window > 0;
        Self {
            norm1: Opt1D::new(d),
            qkv_w: if use_swa { Opt2D::new(3 * d, d, use_nm) } else { Opt2D::new(1, 1, false) },
            q_norm: Opt1D::new(if use_swa { b.head_dim } else { 1 }),
            k_norm: Opt1D::new(if use_swa { b.head_dim } else { 1 }),
            out_proj_w: if use_swa { Opt2D::new(d, d, use_nm) } else { Opt2D::new(1, 1, false) },
            canon_w: Opt1D::new(4 * d),
            norm2: Opt1D::new(d),
            w1: Opt2D::new(2 * d, d, use_nm),
            w2: Opt2D::new(d, 2 * d, use_nm),
            engram_proj: Opt2D::new(d, b.eg_in, use_nm),
            engram_gate: Opt1D::new(d),
        }
    }
    fn step(&mut self, b: &mut LocalBlock, g: &LocalGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if b.swa_window > 0 {
            self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
            self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
            self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
            self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
        }
        self.canon_w.step(&mut b.canon_w, &g.canon_w, lr, 0.0, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !(skip_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
        if !(skip_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
        if !(skip_nm && self.engram_proj.use_normuon) { self.engram_proj.step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff); }
        self.engram_gate.step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
    }
}

struct LocalTape {
    x_in: Buf, h1: Buf,
    q_raw: Option<Buf>, k_raw: Option<Buf>, v: Option<Buf>,
    q_rope: Option<Buf>, k_rope: Option<Buf>, o_swa: Option<Buf>, lse_swa: Option<Buf>,
    x1: Buf, h2: Buf, ffn_u: Buf, ffn_a: Option<Buf>, ffn_bf16: bool, e_proj: Buf,
    batch: usize, seq_len: usize,
}

// =============================================================================
// 2. Main Trunk Block (Hybrid MES-KV + SWA(64) + Shared Key-Shift + V-Res + 4d ReLU^2)
// =============================================================================

struct MesTrunkBlock {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    swa_window: usize,
    use_mes: bool,
    bank_cap: usize,
    tau: f32,
    norm1: Buf,
    qkv_w: Buf,     // [3*d, d]
    q_norm: Buf,    // [hd]
    k_norm: Buf,    // [hd]
    v_res_alpha: Buf, // [d] V-residual skip from Trunk layer 0
    ks_w: Buf,      // [H, d] Shared Query-Aligned Key-Shift
    beta_w: Buf,    // [H, d] MES-KV write gate (used when use_mes)
    gate_w: Buf,    // [2*H, d] SWA + MES-KV head gates (or [H, d] if SWA-only)
    out_proj_w: Buf,// [d, d]
    norm2: Buf,
    w1: Buf,        // [4*d, d]
    w2: Buf,        // [d, 4*d]
}

impl MesTrunkBlock {
    fn new(dim: usize, n_heads: usize, swa_window: usize, use_mes: bool, bank_cap: usize, tau: f32, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let gate_rows = if use_mes { 2 * n_heads } else { n_heads };
        Self {
            dim, n_heads, head_dim: hd, swa_window, use_mes, bank_cap, tau,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, s),
            q_norm: Buf::from_slice(&vec![1.0; hd]),
            k_norm: Buf::from_slice(&vec![1.0; hd]),
            v_res_alpha: Buf::zeros(dim),
            ks_w: rng.normal_buf(n_heads * dim, 0.02),
            beta_w: rng.normal_buf(if use_mes { n_heads * dim } else { 1 }, 0.02),
            gate_w: rng.normal_buf(gate_rows * dim, 0.02),
            out_proj_w: rng.normal_buf(dim * dim, s * 0.5),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(3 * dim * dim, s),
            w2: rng.normal_buf(dim * 3 * dim, s * 0.5),
        }
    }
    fn num_params(&self) -> usize {
        self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.v_res_alpha.len() + self.ks_w.len() + (if self.use_mes { self.beta_w.len() } else { 0 })
            + self.gate_w.len() + self.out_proj_w.len()
            + self.norm2.len() + self.w1.len() + self.w2.len()
    }
}

struct MesTrunkGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    ks_w: Buf, beta_w: Buf, gate_w: Buf, out_proj_w: Buf, norm2: Buf, w1: Buf, w2: Buf,
}
impl MesTrunkGrads {
    fn new(b: &MesTrunkBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
            ks_w: Buf::zeros(b.ks_w.len()), beta_w: Buf::zeros(b.beta_w.len()),
            gate_w: Buf::zeros(b.gate_w.len()), out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()), w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.v_res_alpha.zero_fill(); self.ks_w.zero_fill(); self.beta_w.zero_fill(); self.gate_w.zero_fill();
        self.out_proj_w.zero_fill(); self.norm2.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
    }
}

struct MesTrunkOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, v_res_alpha: Opt1D,
    ks_w: Opt2D, beta_w: Opt2D, gate_w: Opt2D, out_proj_w: Opt2D, norm2: Opt1D, w1: Opt2D, w2: Opt2D,
}
impl MesTrunkOpt {
    fn new(b: &MesTrunkBlock, use_nm: bool) -> Self {
        let d = b.dim;
        let gate_rows = if b.use_mes { 2 * b.n_heads } else { b.n_heads };
        Self {
            norm1: Opt1D::new(d),
            qkv_w: Opt2D::new(3 * d, d, use_nm),
            q_norm: Opt1D::new(b.head_dim),
            k_norm: Opt1D::new(b.head_dim),
            v_res_alpha: Opt1D::new(d),
            ks_w: Opt2D::new(b.n_heads, d, false),
            beta_w: Opt2D::new(if b.use_mes { b.n_heads } else { 1 }, if b.use_mes { d } else { 1 }, false),
            gate_w: Opt2D::new(gate_rows, d, false),
            out_proj_w: Opt2D::new(d, d, use_nm),
            norm2: Opt1D::new(d),
            w1: Opt2D::new(3 * d, d, use_nm),
            w2: Opt2D::new(d, 3 * d, use_nm),
        }
    }
    fn step(&mut self, b: &mut MesTrunkBlock, g: &MesTrunkGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if !(skip_nm && self.qkv_w.use_normuon) { self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff); }
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.v_res_alpha.step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
        self.ks_w.step(&mut b.ks_w, &g.ks_w, lr, wd, s, eff);
        if b.use_mes { self.beta_w.step(&mut b.beta_w, &g.beta_w, lr, wd, s, eff); }
        self.gate_w.step(&mut b.gate_w, &g.gate_w, lr, wd, s, eff);
        if !(skip_nm && self.out_proj_w.use_normuon) { self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff); }
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !(skip_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
        if !(skip_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
    }
}

struct MesTrunkTape {
    x_in: Buf, h1: Buf,
    q_raw: Buf, k_raw: Buf, v_raw: Buf, v_eff: Buf, q_n: Buf, k_n: Buf,
    ks_logit: Buf, k_ks: Buf, q_rope: Buf, k_rope: Buf,
    o_swa: Buf, lse_swa: Buf,
    beta_logit: Option<Buf>, mes_tape: Option<MesKvTape>, o_mes: Option<Buf>, lse_mes: Option<Buf>,
    g_swa: Buf, g_mes: Option<Buf>, attn_comb: Buf,
    x1: Buf, h2: Buf, ffn_u: Buf, ffn_a: Option<Buf>, ffn_bf16: bool,
    batch: usize, seq_len: usize,
}

// =============================================================================
// 3. GaloisHNetTrainer (v2 Full End-to-End Trainer)
// =============================================================================

pub struct GaloisHNetTrainer {
    #[allow(dead_code)]
    pub cfg: ModelConfig,
    pub d_local: usize,
    pub d_trunk: usize,
    pub engram_n_slots: usize,
    pub engram_hd: usize,
    pub span_n_slots: usize,
    pub span_hd: usize,
    pub tau_pi: f32,
    pub last_mean_chunk_len: f32,

    tok_emb: Buf,           // [256, d_local]
    engram_tables: Vec<Buf>,// 4 x [engram_n_slots, engram_hd]
    enc_blocks: Vec<LocalBlock>,

    // GPU-Fused Online Surprisal-LIF Router (1-sync pure surprisal)
    aux_norm: Buf,          // [d_local]
    w_aux: Buf,             // [256, d_local]

    // Two-Tier Chunk-Span Engram (Context-Gated)
    span_tables: Vec<Buf>,  // 2 x [span_n_slots, span_hd]
    w_span_proj: Buf,       // [d_trunk, 2 * span_hd]
    span_gate: Buf,         // [d_trunk]

    // Zero-Drop Strictly Causal Chunk Mean-Pool
    pool_norm: Buf,         // [d_local]
    pool_scale: Buf,        // [d_local]

    w_up: Buf,              // [d_trunk, d_local]
    trunk_blocks: Vec<MesTrunkBlock>,
    w_down: Buf,            // [d_local, d_trunk]
    coarse_scale: Buf,      // [d_local]
    chunk_pos_emb: Buf,     // [MAX_CHUNK_BYTES, d_local] within-chunk byte phase

    dec_blocks: Vec<LocalBlock>,
    out_engram_proj: Buf,   // [d_local, 4 * engram_hd] direct lexical shortcut
    out_engram_gate: Buf,   // [d_local]
    norm_f: Buf,            // [d_local]
    lm_head: Buf,           // [256, d_local] untied 256-way byte classifier (0.065M)

    // Grads
    g_emb: Buf,
    g_engram_tables: Vec<Buf>,
    g_enc: Vec<LocalGrads>,
    g_aux_norm: Buf,
    g_w_aux: Buf,
    g_span_tables: Vec<Buf>,
    g_w_span_proj: Buf,
    g_span_gate: Buf,
    g_pool_norm: Buf,
    g_pool_scale: Buf,
    g_w_up: Buf,
    g_trunk: Vec<MesTrunkGrads>,
    g_w_down: Buf,
    g_coarse_scale: Buf,
    g_chunk_pos_emb: Buf,
    g_dec: Vec<LocalGrads>,
    g_out_engram_proj: Buf,
    g_out_engram_gate: Buf,
    g_norm_f: Buf,
    g_lm_head: Buf,

    // Optimizer
    step: usize,
    o_emb: Opt1D,
    o_engram: Vec<Opt1D>,
    o_enc: Vec<LocalOpt>,
    o_aux_norm: Opt1D,
    o_w_aux: Opt2D,
    o_span: Vec<Opt1D>,
    o_w_span_proj: Opt2D,
    o_span_gate: Opt1D,
    o_pool_norm: Opt1D,
    o_pool_scale: Opt1D,
    o_w_up: Opt2D,
    o_trunk: Vec<MesTrunkOpt>,
    o_w_down: Opt2D,
    o_coarse_scale: Opt1D,
    o_chunk_pos_emb: Opt1D,
    o_dec: Vec<LocalOpt>,
    o_out_engram_proj: Opt2D,
    o_out_engram_gate: Opt1D,
    o_norm_f: Opt1D,
    o_lm_head: Opt2D,
}

impl GaloisHNetTrainer {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d_trunk = cfg.dim;
        // Fast Asymmetric Hybrid Local: 1L O(T) Conv-Enc (Canon-4 + FFN + Engram) + 1L SWA(64)+Canon-4 Dec
        let d_local = (d_trunk / 2).max(128);
        let h_local = (d_local / 64).max(2);
        let use_nm = cfg.use_normuon;

        // O(1) Lexical Memory matching BPE's ~40% lookup-table param share (16.78M + 1.05M = 17.83M)
        let engram_n_slots = 131072usize;
        let engram_hd = 32usize; // 4 x 131072 x 32 = 16.78M sparse O(1) memory
        let eg_in = 4 * engram_hd;

        let span_n_slots = 16384usize;
        let span_hd = 32usize;   // 2 x 16384 x 32 = 1.05M sparse
        let span_in = 2 * span_hd;

        let tok_emb = rng.normal_buf(256 * d_local, 0.02);
        let engram_tables: Vec<Buf> = (0..4).map(|_| rng.normal_buf(engram_n_slots * engram_hd, 0.02)).collect();
        // Encoder uses swa_window=0 (O(T) Canon-4 + 2d FFN + 4-head 6-byte Engram -> zero T=1024 attention cost!)
        let enc_blocks: Vec<LocalBlock> = (0..1).map(|_| LocalBlock::new(d_local, h_local, 0, eg_in, &mut rng)).collect();

        let aux_norm = Buf::from_slice(&vec![1.0; d_local]);
        let w_aux = rng.normal_buf(256 * d_local, 0.02);

        let span_tables: Vec<Buf> = (0..2).map(|_| rng.normal_buf(span_n_slots * span_hd, 0.02)).collect();
        let w_span_proj = rng.normal_buf(d_trunk * span_in, (1.0 / span_in as f32).sqrt() * 0.5);
        let span_gate = Buf::from_slice(&vec![0.25; d_trunk]);

        let pool_norm = Buf::from_slice(&vec![1.0; d_local]);
        let pool_scale = Buf::from_slice(&vec![0.50; d_local]);

        let w_up = rng.normal_buf(d_trunk * d_local, (1.0 / d_local as f32).sqrt());
        let w_down = rng.normal_buf(d_local * d_trunk, (1.0 / d_trunk as f32).sqrt() * 0.5);
        let coarse_scale = Buf::from_slice(&vec![0.5; d_local]);
        let chunk_pos_emb = rng.normal_buf(MAX_CHUNK_BYTES * d_local, 0.02);

        let n_trunk = cfg.n_layers.max(4);
        let trunk_swa = cfg.swa_window.unwrap_or(0); // 0 = Full Causal FA2 (fastest for m_max <= 512); >0 = SWA + 1/4 MES-KV
        let mut trunk_blocks = Vec::with_capacity(n_trunk);
        for l in 0..n_trunk {
            let use_mes = trunk_swa > 0 && ((l + 1) % 4 == 0);
            trunk_blocks.push(MesTrunkBlock::new(d_trunk, cfg.n_heads, trunk_swa, use_mes, 256, 0.70, &mut rng));
        }

        // Pure O(T) Conv Local Decoder (Canon-4 + 2d FFN + Engram, zero T=1024 attention!)
        let dec_blocks: Vec<LocalBlock> = (0..1).map(|_| LocalBlock::new(d_local, h_local, 0, eg_in, &mut rng)).collect();
        let out_engram_proj = rng.normal_buf(d_local * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5);
        let out_engram_gate = Buf::from_slice(&vec![0.50; d_local]);
        let norm_f = Buf::from_slice(&vec![1.0; d_local]);
        let lm_head = rng.normal_buf(256 * d_local, 0.02);

        let g_emb = Buf::zeros(tok_emb.len());
        let g_engram_tables: Vec<Buf> = engram_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_enc: Vec<LocalGrads> = enc_blocks.iter().map(LocalGrads::new).collect();
        let g_aux_norm = Buf::zeros(aux_norm.len());
        let g_w_aux = Buf::zeros(w_aux.len());
        let g_span_tables: Vec<Buf> = span_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_w_span_proj = Buf::zeros(w_span_proj.len());
        let g_span_gate = Buf::zeros(span_gate.len());
        let g_pool_norm = Buf::zeros(pool_norm.len());
        let g_pool_scale = Buf::zeros(pool_scale.len());
        let g_w_up = Buf::zeros(w_up.len());
        let g_trunk: Vec<MesTrunkGrads> = trunk_blocks.iter().map(MesTrunkGrads::new).collect();
        let g_w_down = Buf::zeros(w_down.len());
        let g_coarse_scale = Buf::zeros(coarse_scale.len());
        let g_chunk_pos_emb = Buf::zeros(chunk_pos_emb.len());
        let g_dec: Vec<LocalGrads> = dec_blocks.iter().map(LocalGrads::new).collect();
        let g_out_engram_proj = Buf::zeros(out_engram_proj.len());
        let g_out_engram_gate = Buf::zeros(out_engram_gate.len());
        let g_norm_f = Buf::zeros(norm_f.len());
        let g_lm_head = Buf::zeros(lm_head.len());

        let o_emb = Opt1D::new(tok_emb.len());
        let o_engram: Vec<Opt1D> = engram_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_enc: Vec<LocalOpt> = enc_blocks.iter().map(|b| LocalOpt::new(b, use_nm)).collect();
        let o_aux_norm = Opt1D::new(aux_norm.len());
        let o_w_aux = Opt2D::new(256, d_local, false);
        let o_span: Vec<Opt1D> = span_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_w_span_proj = Opt2D::new(d_trunk, span_in, use_nm);
        let o_span_gate = Opt1D::new(d_trunk);
        let o_pool_norm = Opt1D::new(d_local);
        let o_pool_scale = Opt1D::new(d_local);
        let o_w_up = Opt2D::new(d_trunk, d_local, use_nm);
        let o_trunk: Vec<MesTrunkOpt> = trunk_blocks.iter().map(|b| MesTrunkOpt::new(b, use_nm)).collect();
        let o_w_down = Opt2D::new(d_local, d_trunk, use_nm);
        let o_coarse_scale = Opt1D::new(d_local);
        let o_chunk_pos_emb = Opt1D::new(chunk_pos_emb.len());
        let o_dec: Vec<LocalOpt> = dec_blocks.iter().map(|b| LocalOpt::new(b, use_nm)).collect();
        let o_out_engram_proj = Opt2D::new(d_local, eg_in, use_nm);
        let o_out_engram_gate = Opt1D::new(d_local);
        let o_norm_f = Opt1D::new(d_local);
        let o_lm_head = Opt2D::new(256, d_local, false);

        Self {
            cfg, d_local, d_trunk, engram_n_slots, engram_hd, span_n_slots, span_hd,
            tau_pi: 11.0, // calibrated for ~3.0B x ~3.7 nats/byte
            last_mean_chunk_len: 3.1,
            tok_emb, engram_tables, enc_blocks, aux_norm, w_aux,
            span_tables, w_span_proj, span_gate, pool_norm, pool_scale, w_up, trunk_blocks, w_down, coarse_scale, chunk_pos_emb,
            dec_blocks, out_engram_proj, out_engram_gate, norm_f, lm_head,
            g_emb, g_engram_tables, g_enc, g_aux_norm, g_w_aux,
            g_span_tables, g_w_span_proj, g_span_gate, g_pool_norm, g_pool_scale, g_w_up, g_trunk, g_w_down, g_coarse_scale, g_chunk_pos_emb,
            g_dec, g_out_engram_proj, g_out_engram_gate, g_norm_f, g_lm_head,
            step: 0,
            o_emb, o_engram, o_enc, o_aux_norm, o_w_aux,
            o_span, o_w_span_proj, o_span_gate, o_pool_norm, o_pool_scale, o_w_up, o_trunk, o_w_down, o_coarse_scale, o_chunk_pos_emb,
            o_dec, o_out_engram_proj, o_out_engram_gate, o_norm_f, o_lm_head,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut n = self.tok_emb.len() + self.aux_norm.len() + self.w_aux.len()
            + self.w_span_proj.len() + self.span_gate.len() + self.pool_norm.len() + self.pool_scale.len()
            + self.w_up.len() + self.w_down.len()
            + self.coarse_scale.len() + self.chunk_pos_emb.len()
            + self.out_engram_proj.len() + self.out_engram_gate.len() + self.norm_f.len() + self.lm_head.len();
        for t in &self.engram_tables { n += t.len(); }
        for t in &self.span_tables { n += t.len(); }
        for b in &self.enc_blocks { n += b.num_params(); }
        for b in &self.trunk_blocks { n += b.num_params(); }
        for b in &self.dec_blocks { n += b.num_params(); }
        n
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_engram_tables { g.zero_fill(); }
        for g in &mut self.g_enc { g.zero_fill(); }
        self.g_aux_norm.zero_fill();
        self.g_w_aux.zero_fill();
        for g in &mut self.g_span_tables { g.zero_fill(); }
        self.g_w_span_proj.zero_fill();
        self.g_span_gate.zero_fill();
        self.g_pool_norm.zero_fill();
        self.g_pool_scale.zero_fill();
        self.g_w_up.zero_fill();
        for g in &mut self.g_trunk { g.zero_fill(); }
        self.g_w_down.zero_fill();
        self.g_coarse_scale.zero_fill();
        self.g_chunk_pos_emb.zero_fill();
        for g in &mut self.g_dec { g.zero_fill(); }
        self.g_out_engram_proj.zero_fill();
        self.g_out_engram_gate.zero_fill();
        self.g_norm_f.zero_fill();
        self.g_lm_head.zero_fill();
    }

    fn fwd_local(b: &LocalBlock, eraw: &Buf, x: &Buf, batch: usize, seq_len: usize) -> (Buf, LocalTape) {
        let rows = batch * seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let c4 = backend::canon4_fwd_batched(&h1, &b.canon_w, batch, seq_len, d);
        let (q_raw, k_raw, v, q_rope, k_rope, o_swa, lse_swa, x1) = if b.swa_window > 0 {
            let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
            let (qr, kr, vv) = backend::qkv_split(&qkv, rows, d);
            let mut qrp = backend::rmsnorm(&qr, &b.q_norm, rows * nh, hd, 1e-6);
            let mut krp = backend::rmsnorm(&kr, &b.k_norm, rows * nh, hd, 1e-6);
            backend::rope_qk_inplace_batched(&mut qrp, &mut krp, batch, seq_len, nh, hd, 0, 10000.0);
            let (os, ls) = backend::online_sdpa_fwd_lse_batched(&qrp, &krp, &vv, batch, seq_len, nh, hd, Some(b.swa_window));
            let attn_out = backend::linear(&os, &b.out_proj_w, rows, d, d);
            let x1_a = backend::axpy(x, &attn_out, 1.0);
            let x1 = backend::axpy(&x1_a, &c4, 1.0);
            (Some(qr), Some(kr), Some(vv), Some(qrp), Some(krp), Some(os), Some(ls), x1)
        } else {
            let x1 = backend::axpy(x, &c4, 1.0);
            (None, None, None, None, None, None, None, x1)
        };

        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let (x_plus_ffn, ffn_u, ffn_a, ffn_bf16) = if backend::is_fast_gemm() && (rows * d * 2 * d) >= 4_000_000 && (rows * 2 * d) % 2 == 0 {
            let mut x_pf = clone_buf(&x1);
            let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut x_pf, rows, d, 2 * d);
            (x_pf, u_bf, None, true)
        } else {
            let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
            let a = backend::relu2(&u);
            let out = backend::linear(&a, &b.w2, rows, 2 * d, d);
            (backend::axpy(&x1, &out, 1.0), u, Some(a), false)
        };

        let e_proj = backend::linear(eraw, &b.engram_proj, rows, b.eg_in, d);
        let x_out = backend::ctx_gate_add_fwd(&x_plus_ffn, &h2, &e_proj, &b.engram_gate, rows, d);

        let tape = LocalTape {
            x_in: clone_buf(x), h1, q_raw, k_raw, v, q_rope, k_rope, o_swa, lse_swa,
            x1, h2, ffn_u, ffn_a, ffn_bf16, e_proj, batch, seq_len,
        };
        (x_out, tape)
    }

    fn bwd_local(b: &LocalBlock, eraw: &Buf, t: &LocalTape, dout: &Buf, g: &mut LocalGrads, d_eraw: &mut Buf) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        // Context-Gated Engram backward
        let (dh2_eg, de_proj) = backend::ctx_gate_bwd(&t.h2, &t.e_proj, &b.engram_gate, dout, &mut g.engram_gate, rows, d);
        let de_local = backend::linear_backward(&de_proj, eraw, &b.engram_proj, &mut g.engram_proj, rows, b.eg_in, d);
        *d_eraw = backend::axpy(d_eraw, &de_local, 1.0);

        // FFN backward
        let dh2_ffn = if t.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(dout, &t.h2, &t.ffn_u, &b.w1, &b.w2, &mut g.w1, &mut g.w2, rows, d, 2 * d)
        } else {
            let da = backend::linear_backward(dout, t.ffn_a.as_ref().unwrap(), &b.w2, &mut g.w2, rows, 2 * d, d);
            let du = backend::relu2_backward(&t.ffn_u, &da);
            backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 2 * d)
        };
        let dh2 = backend::axpy(&dh2_ffn, &dh2_eg, 1.0);
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        // Parallel Canon-4 (+ optional Flash-2 SWA) backward
        let dh1_c4 = backend::canon4_bwd_batched(&t.h1, &b.canon_w, &dx1, &mut g.canon_w, t.batch, t.seq_len, d);
        let dh1 = if b.swa_window > 0 {
            let os = t.o_swa.as_ref().unwrap();
            let ls = t.lse_swa.as_ref().unwrap();
            let qrp = t.q_rope.as_ref().unwrap();
            let krp = t.k_rope.as_ref().unwrap();
            let vv = t.v.as_ref().unwrap();
            let qr = t.q_raw.as_ref().unwrap();
            let kr = t.k_raw.as_ref().unwrap();
            let do_swa = backend::linear_backward(&dx1, os, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);
            let (mut dq_rope, mut dk_rope, dv) = backend::online_sdpa_backward_batched(
                qrp, krp, vv, os, &do_swa, ls,
                t.batch, t.seq_len, nh, hd, Some(b.swa_window),
            );
            backend::rope_qk_backward_inplace_batched(&mut dq_rope, &mut dk_rope, t.batch, t.seq_len, nh, hd, 0, 10000.0);
            let dq_raw = backend::rmsnorm_backward(qr, &b.q_norm, &dq_rope, &mut g.q_norm, rows * nh, hd, 1e-6);
            let dk_raw = backend::rmsnorm_backward(kr, &b.k_norm, &dk_rope, &mut g.k_norm, rows * nh, hd, 1e-6);
            let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv, rows, d);
            let dh1_attn = backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
            backend::axpy(&dh1_c4, &dh1_attn, 1.0)
        } else {
            dh1_c4
        };

        let dx_norm = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }

    fn fwd_trunk(b: &MesTrunkBlock, x: &Buf, batch: usize, seq_len: usize, v_first: Option<&Buf>) -> (Buf, MesTrunkTape, Buf) {
        let rows = batch * seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, d);
        let vr_ret = clone_buf(&v_raw);

        let v_eff = if let Some(v1) = v_first {
            let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, rows, d);
            backend::axpy(&v_raw, &diff, 1.0)
        } else {
            clone_buf(&v_raw)
        };

        let q_n = backend::rmsnorm(&q_raw, &b.q_norm, rows * nh, hd, 1e-6);
        let k_n = backend::rmsnorm(&k_raw, &b.k_norm, rows * nh, hd, 1e-6);

        // Shared Query-Aligned Key-Shift (strictly causal)
        let ks_logit = backend::linear(&h1, &b.ks_w, rows, d, nh);
        let k_ks = backend::mes_key_shift_fwd(&k_n, &q_n, &ks_logit, batch, seq_len, nh, hd);

        let mut q_rope = clone_buf(&q_n);
        let mut k_rope = clone_buf(&k_ks);
        backend::rope_qk_inplace_batched(&mut q_rope, &mut k_rope, batch, seq_len, nh, hd, 0, 10000.0);

        let swa_opt = if b.swa_window == 0 { None } else { Some(b.swa_window) };
        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rope, &k_rope, &v_eff, batch, seq_len, nh, hd, swa_opt);

        let (beta_logit, mes_tape, o_mes, lse_mes, g_swa, g_mes, attn_comb) = if b.use_mes {
            let bl = backend::linear(&h1, &b.beta_w, rows, d, nh);
            let (mt, om, lse_m) = backend::mes_kv_fwd(&q_n, &k_ks, &v_eff, &bl, batch, seq_len, nh, hd, 64, b.bank_cap, b.tau);
            let gates = backend::linear(&h1, &b.gate_w, rows, d, 2 * nh);
            let (gs, gm) = backend::split_halves(&gates, rows, nh);
            let swa_g = backend::head_gate_fwd(&o_swa, &gs, rows, nh, hd);
            let mes_g = backend::head_gate_fwd(&om, &gm, rows, nh, hd);
            let comb = backend::axpy(&swa_g, &mes_g, 1.0);
            (Some(bl), Some(mt), Some(om), Some(lse_m), gs, Some(gm), comb)
        } else {
            let gs = backend::linear(&h1, &b.gate_w, rows, d, nh);
            let comb = backend::head_gate_fwd(&o_swa, &gs, rows, nh, hd);
            (None, None, None, None, gs, None, comb)
        };

        let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
        let x1 = backend::axpy(x, &attn_out, 1.0);

        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let (x_out, ffn_u, ffn_a, ffn_bf16) = if backend::is_fast_gemm() && (rows * d * 3 * d) >= 4_000_000 && (rows * 3 * d) % 2 == 0 {
            let mut xo = clone_buf(&x1);
            let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut xo, rows, d, 3 * d);
            (xo, u_bf, None, true)
        } else {
            let u = backend::linear(&h2, &b.w1, rows, d, 3 * d);
            let a = backend::relu2(&u);
            let out = backend::linear(&a, &b.w2, rows, 3 * d, d);
            (backend::axpy(&x1, &out, 1.0), u, Some(a), false)
        };

        let tape = MesTrunkTape {
            x_in: clone_buf(x), h1, q_raw, k_raw, v_raw, v_eff, q_n, k_n,
            ks_logit, k_ks, q_rope, k_rope, o_swa, lse_swa,
            beta_logit, mes_tape, o_mes, lse_mes, g_swa, g_mes, attn_comb,
            x1, h2, ffn_u, ffn_a, ffn_bf16, batch, seq_len,
        };
        (x_out, tape, vr_ret)
    }

    fn bwd_trunk(
        b: &MesTrunkBlock, t: &MesTrunkTape, dout: &Buf, g: &mut MesTrunkGrads,
        v_first: Option<&Buf>, mut dv_acc: Option<&mut Buf>, dv_in: Option<&Buf>,
    ) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        // FFN backward
        let dh2 = if t.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(dout, &t.h2, &t.ffn_u, &b.w1, &b.w2, &mut g.w1, &mut g.w2, rows, d, 3 * d)
        } else {
            let da = backend::linear_backward(dout, t.ffn_a.as_ref().unwrap(), &b.w2, &mut g.w2, rows, 3 * d, d);
            let du = backend::relu2_backward(&t.ffn_u, &da);
            backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 3 * d)
        };
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        // Attention backward
        let d_comb = backend::linear_backward(&dx1, &t.attn_comb, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);
        let (do_swa, dg_swa) = backend::head_gate_bwd(&t.o_swa, &t.g_swa, &d_comb, rows, nh, hd);

        let swa_opt = if b.swa_window == 0 { None } else { Some(b.swa_window) };
        let (mut dq_rope, mut dk_rope, mut dv_eff) = backend::online_sdpa_backward_batched(
            &t.q_rope, &t.k_rope, &t.v_eff, &t.o_swa, &do_swa, &t.lse_swa,
            t.batch, t.seq_len, nh, hd, swa_opt,
        );
        backend::rope_qk_backward_inplace_batched(&mut dq_rope, &mut dk_rope, t.batch, t.seq_len, nh, hd, 0, 10000.0);

        let mut dq_n = dq_rope;
        let mut dk_ks = dk_rope;
        let mut dh1 = Buf::zeros(rows * d);

        if b.use_mes {
            let om = t.o_mes.as_ref().unwrap();
            let lm = t.lse_mes.as_ref().unwrap();
            let gm = t.g_mes.as_ref().unwrap();
            let mt = t.mes_tape.as_ref().unwrap();
            let bl = t.beta_logit.as_ref().unwrap();
            let (do_mes, dg_mes) = backend::head_gate_bwd(om, gm, &d_comb, rows, nh, hd);
            let dg_all = backend::concat_halves(&dg_swa, &dg_mes, rows, nh);
            let dh1_g = backend::linear_backward(&dg_all, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, 2 * nh);
            dh1 = backend::axpy(&dh1, &dh1_g, 1.0);

            let (dq_m, dbeta_m) = backend::mes_kv_bwd(
                &t.q_n, &t.k_ks, &t.v_eff, bl, mt, om, &do_mes, lm,
                &mut dk_ks, &mut dv_eff, t.batch, t.seq_len, nh, hd,
            );
            dq_n = backend::axpy(&dq_n, &dq_m, 1.0);
            let dh1_b = backend::linear_backward(&dbeta_m, &t.h1, &b.beta_w, &mut g.beta_w, rows, d, nh);
            dh1 = backend::axpy(&dh1, &dh1_b, 1.0);
        } else {
            let dh1_g = backend::linear_backward(&dg_swa, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, nh);
            dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
        }

        // Shared Key-Shift backward
        let mut dk_n = Buf::zeros(rows * d);
        let dks_logit = backend::mes_key_shift_bwd(
            &t.k_n, &t.q_n, &t.ks_logit, &dk_ks, &mut dk_n, &mut dq_n, t.batch, t.seq_len, nh, hd,
        );
        let dh1_ks = backend::linear_backward(&dks_logit, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, nh);
        dh1 = backend::axpy(&dh1, &dh1_ks, 1.0);

        let dq_raw = backend::rmsnorm_backward(&t.q_raw, &b.q_norm, &dq_n, &mut g.q_norm, rows * nh, hd, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&t.k_raw, &b.k_norm, &dk_n, &mut g.k_norm, rows * nh, hd, 1e-6);
        let mut dv_raw = if let Some(v1) = v_first {
            let dv1 = backend::scaled_diff_backward(v1, &t.v_raw, &b.v_res_alpha, &dv_eff, &mut g.v_res_alpha, rows, d);
            if let Some(acc) = dv_acc.as_deref_mut() { *acc = backend::axpy(acc, &dv1, 1.0); }
            backend::axpy(&dv_eff, &dv1, -1.0)
        } else {
            dv_eff
        };
        if let Some(dvi) = dv_in { dv_raw = backend::axpy(&dv_raw, dvi, 1.0); }

        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
        let dh1_qkv = backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
        dh1 = backend::axpy(&dh1, &dh1_qkv, 1.0);

        let dx_attn = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_attn, 1.0)
    }

    /// 1-Sync Online Surprisal-LIF Router using GPU-computed surprisals + uncapped rate PI control.
    /// Also builds `pool_dst` mapping every byte of completed chunk m-1 (strictly < t_m) into slot m.
    fn run_surprisal_lif_router(
        &self,
        tokens: &[usize],
        surp_cpu: &[f32],
        batch: usize,
        seq_len: usize,
        m_max: usize,
    ) -> (Vec<i32>, Vec<f32>, Vec<i32>, Vec<usize>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, f32) {
        let total_slots = batch * m_max;
        let rows = batch * seq_len;
        let mut sel_idx = vec![0i32; total_slots];
        let mut p_sel = vec![0.0f32; total_slots];
        let mut chunk_of_tok = vec![0i32; rows];
        let mut chunk_pos = vec![0usize; rows];
        let mut pool_dst = vec![total_slots as i32; rows]; // default sink row at index total_slots
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut span_h0 = vec![0i32; total_slots];
        let mut span_h1 = vec![0i32; total_slots];
        let mut uncapped_fires = 0usize;

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let slot_base = bi * m_max;
            seq_offs.push(slot_base as i32);

            let mut m = 0usize;
            let mut accum = 0.0f32;
            let mut run_len = 0usize;
            let mut chunk_start = 0usize;

            for t in 0..seq_len {
                let row = row_base + t;
                let s_t = if t == 0 { self.tau_pi } else { surp_cpu[row] };
                accum += s_t;
                run_len += 1;

                let p_t = 1.0 / (1.0 + (-(accum - self.tau_pi) / LIF_KAPPA).exp());

                let want_fire = (t == 0) || (accum >= self.tau_pi) || (run_len >= MAX_CHUNK_BYTES);
                if want_fire {
                    uncapped_fires += 1;
                    if m < m_max {
                        let slot = slot_base + m;
                        sel_idx[slot] = row as i32;
                        p_sel[slot] = if m == 0 { 1.0 } else { p_t.clamp(0.05, 0.995) };
                        if m > 0 {
                            for r_prev in (row_base + chunk_start)..row {
                                pool_dst[r_prev] = slot as i32;
                            }
                        }
                        let (sh0, sh1) = hash_span_2head(&tokens[row_base + chunk_start..=row], self.span_n_slots);
                        span_h0[slot] = sh0;
                        span_h1[slot] = sh1;
                        chunk_of_tok[row] = slot as i32;
                        chunk_pos[row] = 0;
                        m += 1;
                        chunk_start = t;
                    } else {
                        chunk_of_tok[row] = (slot_base + m_max - 1) as i32;
                        chunk_pos[row] = (t - chunk_start).min(MAX_CHUNK_BYTES - 1);
                    }
                    accum = 0.0;
                    run_len = 0;
                } else {
                    chunk_of_tok[row] = (slot_base + m.saturating_sub(1)) as i32;
                    chunk_pos[row] = (t - chunk_start).min(MAX_CHUNK_BYTES - 1);
                }
            }
            let last_tok = (row_base + seq_len - 1) as i32;
            for pad in m..m_max {
                sel_idx[slot_base + pad] = last_tok;
                p_sel[slot_base + pad] = 0.0;
            }
        }
        seq_offs.push(total_slots as i32);
        let uncapped_rate = (uncapped_fires as f32) / (rows.max(1) as f32);
        (sel_idx, p_sel, chunk_of_tok, chunk_pos, pool_dst, seq_offs, span_h0, span_h1, uncapped_rate)
    }

    pub fn forward_backward_batched_accum(
        &mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let dl = self.d_local;
        let dt = self.d_trunk;
        let m_max = compute_m_max(seq_len);
        let total_slots = batch * m_max;

        let mut x = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, batch, seq_len, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, rows, self.engram_hd);

        // 1. O(T) Conv Local Encoder (Canon-4 + 2d ReLU^2 + Ctx-Gated Byte-Engram, zero T=1024 attention!)
        let mut enc_tapes = Vec::with_capacity(self.enc_blocks.len());
        for b in &self.enc_blocks {
            let (nx, tape) = Self::fwd_local(b, &eraw, &x, batch, seq_len);
            x = nx;
            enc_tapes.push(tape);
        }
        let x_enc = x;

        // 2. 1-Sync GPU-Fused Online Surprisal-LIF Router + Auxiliary 256-way Next-Byte Head
        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, rows, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, rows, dl, 256);
        let surp_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, batch, seq_len);

        let (sel_idx, p_sel, chunk_of_tok, chunk_pos, pool_dst, seq_offs, span_h0, span_h1, uncapped_rate) =
            self.run_surprisal_lif_router(tokens, &surp_cpu, batch, seq_len, m_max);

        // Uncapped PI Controller: target 95% of m_max (~2.40 B/chunk at seq=1024, m_max=448) matching BPE's 2.43 B/tok
        let target_rate = 0.95f32 * (m_max as f32) / (seq_len.max(1) as f32);
        let err = uncapped_rate - target_rate;
        self.tau_pi = (self.tau_pi * (1.0 + 0.15 * err) + 0.8 * err).clamp(1.0, 48.0);
        self.last_mean_chunk_len = 1.0 / uncapped_rate.max(1e-3);

        // 3. Zero-Drop Strictly Causal Chunk Mean-Pool + Two-Tier Chunk-Span Engram -> Full-Causal + KS + V-Res Trunk
        let c_bnd = backend::gather_rows(&x_enc, &sel_idx, dl);
        let mut c_pool_sum = Buf::zeros((total_slots + 1) * dl);
        backend::scatter_add_rows(&x_enc, &pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, total_slots, dl, 1e-6);
        let c_byte = backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, total_slots, dl);
        let c_up = backend::linear(&c_byte, &self.w_up, total_slots, dl, dt);
        let s0 = backend::gather_rows(&self.span_tables[0], &span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_slots, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, total_slots, 2 * self.span_hd, dt);
        let mut c = backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, total_slots, dt);

        let mut trunk_tapes = Vec::with_capacity(self.trunk_blocks.len());
        let mut v_first: Option<Buf> = None;
        for (l, b) in self.trunk_blocks.iter().enumerate() {
            let (nc, tape, vr) = Self::fwd_trunk(b, &c, batch, m_max, if l > 0 { v_first.as_ref() } else { None });
            c = nc;
            trunk_tapes.push(tape);
            if l == 0 { v_first = Some(vr); }
        }
        let c_out = c;

        // 4. Causal EMA De-Chunker + Down-Proj + Fine Skip + Within-Chunk Byte Phase Embedding
        let p_sel_buf = Buf::from_slice(&p_sel);
        let c_bar = backend::hnet_ema_fwd(&c_out, &p_sel_buf, &seq_offs, batch, dt);
        let c_bar_b = backend::linear(&c_bar, &self.w_down, total_slots, dt, dl);
        let c_full = backend::gather_rows(&c_bar_b, &chunk_of_tok, dl);
        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &chunk_pos, dl);
        let mut x_dec = backend::axpy(&x_dec0, &pos_emb, 1.0);

        // 5. SWA(64)+Canon-4 Local Decoder + Direct Byte-Engram Shortcut + Untied 256-way Byte LM Head
        let mut dec_tapes = Vec::with_capacity(self.dec_blocks.len());
        for b in &self.dec_blocks {
            let (nx, tape) = Self::fwd_local(b, &eraw, &x_dec, batch, seq_len);
            x_dec = nx;
            dec_tapes.push(tape);
        }
        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, rows, 4 * self.engram_hd, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, rows, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, rows, dl, 1e-6);
        backend::loss_reset();
        let (loss_cpu, dh_f) = backend::lm_head_cross_entropy_backward_accum(
            &h_f, &self.lm_head, targets, &mut self.g_lm_head, rows, dl, 256, loss_scale,
        );
        let loss = if cfg!(feature = "cuda") { backend::loss_read() } else { loss_cpu };

        // === Backward (ZERO GPU->CPU syncs!) ===
        let dx_final = backend::rmsnorm_backward(&x_final, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, dl, 1e-6);
        let (dx_dec_ctx, d_out_e_proj) = backend::ctx_gate_bwd(
            &x_dec, &out_e_proj, &self.out_engram_gate, &dx_final, &mut self.g_out_engram_gate, rows, dl,
        );
        let mut d_eraw = backend::linear_backward(
            &d_out_e_proj, &eraw, &self.out_engram_proj, &mut self.g_out_engram_proj, rows, 4 * self.engram_hd, dl,
        );
        let mut dx = backend::axpy(&dx_final, &dx_dec_ctx, 1.0);

        for i in (0..self.dec_blocks.len()).rev() {
            dx = Self::bwd_local(&self.dec_blocks[i], &eraw, &dec_tapes[i], &dx, &mut self.g_dec[i], &mut d_eraw);
        }

        backend::embed_backward(&dx, &chunk_pos, &mut self.g_chunk_pos_emb, dl);
        let dc_full = backend::vec_scale_bwd(&c_full, &self.coarse_scale, &dx, &mut self.g_coarse_scale, rows, dl);
        let mut d_cbar_b = Buf::zeros(total_slots * dl);
        backend::scatter_add_rows(&dc_full, &chunk_of_tok, &mut d_cbar_b, dl);
        let d_cbar = backend::linear_backward(&d_cbar_b, &c_bar, &self.w_down, &mut self.g_w_down, total_slots, dt, dl);
        let (mut dc, _dp_sel_buf) = backend::hnet_ema_bwd(&c_out, &c_bar, &p_sel_buf, &seq_offs, &d_cbar, batch, total_slots, dt);

        let mut dv_first_acc = Buf::zeros(total_slots * dt);
        for i in (0..self.trunk_blocks.len()).rev() {
            dc = if i > 0 {
                Self::bwd_trunk(
                    &self.trunk_blocks[i], &trunk_tapes[i], &dc, &mut self.g_trunk[i],
                    v_first.as_ref(), Some(&mut dv_first_acc), None,
                )
            } else {
                Self::bwd_trunk(
                    &self.trunk_blocks[i], &trunk_tapes[i], &dc, &mut self.g_trunk[i],
                    None, None, Some(&dv_first_acc),
                )
            };
        }

        // Context-Gated Two-Tier Chunk-Span Engram backward
        let (dc_up_ctx, ds_proj) = backend::ctx_gate_bwd(&c_up, &s_proj, &self.span_gate, &dc, &mut self.g_span_gate, total_slots, dt);
        let ds_raw = backend::linear_backward(&ds_proj, &s_raw, &self.w_span_proj, &mut self.g_w_span_proj, total_slots, 2 * self.span_hd, dt);
        let (ds0, ds1) = backend::split_halves(&ds_raw, total_slots, self.span_hd);
        backend::scatter_add_rows(&ds0, &span_h0, &mut self.g_span_tables[0], self.span_hd);
        backend::scatter_add_rows(&ds1, &span_h1, &mut self.g_span_tables[1], self.span_hd);

        // Up-Proj + Zero-Drop Causal Chunk Mean-Pool backward -> scatter + gather into x_enc grad
        let dc_up_tot = backend::axpy(&dc, &dc_up_ctx, 1.0);
        let dc_byte = backend::linear_backward(&dc_up_tot, &c_byte, &self.w_up, &mut self.g_w_up, total_slots, dl, dt);
        let dc_pool_norm = backend::vec_scale_bwd(&c_pool_norm, &self.pool_scale, &dc_byte, &mut self.g_pool_scale, total_slots, dl);
        let dc_pool_sum = backend::rmsnorm_backward(&c_pool_sum, &self.pool_norm, &dc_pool_norm, &mut self.g_pool_norm, total_slots, dl, 1e-6);
        let mut dc_pool_pad = Buf::zeros((total_slots + 1) * dl);
        dc_pool_pad.copy_range_from(0, &dc_pool_sum, 0, total_slots * dl);
        let dx_pool = backend::gather_rows(&dc_pool_pad, &pool_dst, dl);
        let mut dx_enc = backend::axpy(&dx, &dx_pool, 1.0);
        backend::scatter_add_rows(&dc_byte, &sel_idx, &mut dx_enc, dl);

        // Auxiliary Next-Byte Head backward
        let (_aux_loss, dh_aux_ce) = backend::lm_head_cross_entropy_backward_accum(
            &h_aux, &self.w_aux, targets, &mut self.g_w_aux, rows, dl, 256, loss_scale * AUX_LOSS_WEIGHT,
        );
        let dx_aux = backend::rmsnorm_backward(&x_enc, &self.aux_norm, &dh_aux_ce, &mut self.g_aux_norm, rows, dl, 1e-6);
        let mut dx_e = backend::axpy(&dx_enc, &dx_aux, 1.0);

        for i in (0..self.enc_blocks.len()).rev() {
            dx_e = Self::bwd_local(&self.enc_blocks[i], &eraw, &enc_tapes[i], &dx_e, &mut self.g_enc[i], &mut d_eraw);
        }
        backend::engram4_scatter_add(&mut self.g_engram_tables, &eg_idx4, &d_eraw, rows, self.engram_hd);
        backend::embed_backward(&dx_e, tokens, &mut self.g_emb, dl);
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step += 1;
        let s = self.step;

        let mut all_g: Vec<&Buf> = Vec::with_capacity(160);
        all_g.push(&self.g_emb);
        for g in &self.g_engram_tables { all_g.push(g); }
        for g in &self.g_span_tables { all_g.push(g); }
        for (b, g) in self.enc_blocks.iter().zip(self.g_enc.iter()) {
            all_g.push(&g.norm1);
            if b.swa_window > 0 { all_g.extend([&g.qkv_w, &g.q_norm, &g.k_norm, &g.out_proj_w]); }
            all_g.extend([&g.canon_w, &g.norm2, &g.w1, &g.w2, &g.engram_proj, &g.engram_gate]);
        }
        all_g.extend([
            &self.g_aux_norm, &self.g_w_aux,
            &self.g_w_span_proj, &self.g_span_gate,
            &self.g_pool_norm, &self.g_pool_scale,
            &self.g_w_up, &self.g_w_down, &self.g_coarse_scale, &self.g_chunk_pos_emb,
        ]);
        for (b, g) in self.trunk_blocks.iter().zip(self.g_trunk.iter()) {
            all_g.extend([
                &g.norm1, &g.qkv_w, &g.q_norm, &g.k_norm, &g.v_res_alpha,
                &g.ks_w, &g.gate_w,
                &g.out_proj_w, &g.norm2, &g.w1, &g.w2,
            ]);
            if b.use_mes { all_g.push(&g.beta_w); }
        }
        for (b, g) in self.dec_blocks.iter().zip(self.g_dec.iter()) {
            all_g.push(&g.norm1);
            if b.swa_window > 0 { all_g.extend([&g.qkv_w, &g.q_norm, &g.k_norm, &g.out_proj_w]); }
            all_g.extend([&g.canon_w, &g.norm2, &g.w1, &g.w2, &g.engram_proj, &g.engram_gate]);
        }
        all_g.extend([&self.g_out_engram_proj, &self.g_out_engram_gate, &self.g_norm_f, &self.g_lm_head]);

        let gnorm = backend::global_grad_norm(&all_g, grad_scale);
        let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm { max_grad_norm / gnorm } else { 1.0 };
        let eff = grad_scale * clip;

        self.o_emb.step(&mut self.tok_emb, &self.g_emb, lr * 2.0, 0.0, s, eff);
        // Balanced sparse Engram tables (wd=0.005, lr*3.5) to reduce 2nd-half overfitting without erasing rare n-grams
        for i in 0..self.engram_tables.len() {
            self.o_engram[i].step(&mut self.engram_tables[i], &self.g_engram_tables[i], lr * 3.5, 0.005, s, eff);
        }
        for i in 0..self.span_tables.len() {
            self.o_span[i].step(&mut self.span_tables[i], &self.g_span_tables[i], lr * 3.5, 0.005, s, eff);
        }
        let use_batched_nm = self.cfg.use_normuon && backend::is_fast_gemm() && self.trunk_blocks.len() > 1;
        for i in 0..self.enc_blocks.len() {
            self.o_enc[i].step(&mut self.enc_blocks[i], &self.g_enc[i], lr, wd, s, eff, use_batched_nm);
        }
        self.o_aux_norm.step(&mut self.aux_norm, &self.g_aux_norm, lr, 0.0, s, eff);
        self.o_w_aux.step(&mut self.w_aux, &self.g_w_aux, lr * 2.0, wd, s, eff);
        self.o_w_span_proj.step(&mut self.w_span_proj, &self.g_w_span_proj, lr, wd, s, eff);
        self.o_span_gate.step(&mut self.span_gate, &self.g_span_gate, lr, 0.0, s, eff);
        self.o_pool_norm.step(&mut self.pool_norm, &self.g_pool_norm, lr, 0.0, s, eff);
        self.o_pool_scale.step(&mut self.pool_scale, &self.g_pool_scale, lr, 0.0, s, eff);
        if !use_batched_nm || !self.o_w_up.use_normuon {
            self.o_w_up.step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
        }
        for i in 0..self.trunk_blocks.len() {
            self.o_trunk[i].step(&mut self.trunk_blocks[i], &self.g_trunk[i], lr, wd, s, eff, use_batched_nm);
        }
        // Batched NorMuon across all trunk layers (matches FfnGridTrainer: 4 batched launches instead of 28)
        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let n_tr = self.trunk_blocks.len();
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::with_capacity(n_tr), Vec::with_capacity(n_tr), Vec::with_capacity(n_tr), Vec::with_capacity(n_tr));
            let mut sh = (0usize, 0usize);
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr()); gp.push(g.qkv_w.as_ptr());
                    mp.push(o.qkv_w.m.as_mut_ptr()); vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr()); gp.push(g.out_proj_w.as_ptr());
                    mp.push(o.out_proj_w.m.as_mut_ptr()); vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.w1.use_normuon {
                    sh = (o.w1.rows, o.w1.cols);
                    pp.push(b.w1.as_mut_ptr()); gp.push(g.w1.as_ptr());
                    mp.push(o.w1.m.as_mut_ptr()); vp.push(o.w1.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.w2.use_normuon {
                    sh = (o.w2.rows, o.w2.cols);
                    pp.push(b.w2.as_mut_ptr()); gp.push(g.w2.as_ptr());
                    mp.push(o.w2.m.as_mut_ptr()); vp.push(o.w2.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }
        }
        if !use_batched_nm || !self.o_w_down.use_normuon {
            self.o_w_down.step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
        }
        self.o_coarse_scale.step(&mut self.coarse_scale, &self.g_coarse_scale, lr, 0.0, s, eff);
        self.o_chunk_pos_emb.step(&mut self.chunk_pos_emb, &self.g_chunk_pos_emb, lr * 2.0, 0.0, s, eff);
        for i in 0..self.dec_blocks.len() {
            self.o_dec[i].step(&mut self.dec_blocks[i], &self.g_dec[i], lr, wd, s, eff, use_batched_nm);
        }
        if !use_batched_nm || !self.o_out_engram_proj.use_normuon {
            self.o_out_engram_proj.step(&mut self.out_engram_proj, &self.g_out_engram_proj, lr, wd, s, eff);
        }
        // Batch LocalBlock (enc + dec) w1 + w_up [512,256], w2 + w_down [256,512], and engram_proj + out_engram_proj [256,128] (9 -> 3 launches)
        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);
            for ((o, b), g) in self.o_enc.iter_mut().zip(self.enc_blocks.iter_mut()).zip(self.g_enc.iter())
                .chain(self.o_dec.iter_mut().zip(self.dec_blocks.iter_mut()).zip(self.g_dec.iter()))
            {
                if o.w1.use_normuon {
                    sh = (o.w1.rows, o.w1.cols);
                    pp.push(b.w1.as_mut_ptr()); gp.push(g.w1.as_ptr());
                    mp.push(o.w1.m.as_mut_ptr()); vp.push(o.w1.v.as_mut_ptr());
                }
            }
            if self.o_w_up.use_normuon && (self.o_w_up.rows, self.o_w_up.cols) == sh {
                pp.push(self.w_up.as_mut_ptr()); gp.push(self.g_w_up.as_ptr());
                mp.push(self.o_w_up.m.as_mut_ptr()); vp.push(self.o_w_up.v.as_mut_ptr());
            } else if self.o_w_up.use_normuon {
                self.o_w_up.step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_enc.iter_mut().zip(self.enc_blocks.iter_mut()).zip(self.g_enc.iter())
                .chain(self.o_dec.iter_mut().zip(self.dec_blocks.iter_mut()).zip(self.g_dec.iter()))
            {
                if o.w2.use_normuon {
                    sh = (o.w2.rows, o.w2.cols);
                    pp.push(b.w2.as_mut_ptr()); gp.push(g.w2.as_ptr());
                    mp.push(o.w2.m.as_mut_ptr()); vp.push(o.w2.v.as_mut_ptr());
                }
            }
            if self.o_w_down.use_normuon && (self.o_w_down.rows, self.o_w_down.cols) == sh {
                pp.push(self.w_down.as_mut_ptr()); gp.push(self.g_w_down.as_ptr());
                mp.push(self.o_w_down.m.as_mut_ptr()); vp.push(self.o_w_down.v.as_mut_ptr());
            } else if self.o_w_down.use_normuon {
                self.o_w_down.step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_enc.iter_mut().zip(self.enc_blocks.iter_mut()).zip(self.g_enc.iter())
                .chain(self.o_dec.iter_mut().zip(self.dec_blocks.iter_mut()).zip(self.g_dec.iter()))
            {
                if o.engram_proj.use_normuon {
                    sh = (o.engram_proj.rows, o.engram_proj.cols);
                    pp.push(b.engram_proj.as_mut_ptr()); gp.push(g.engram_proj.as_ptr());
                    mp.push(o.engram_proj.m.as_mut_ptr()); vp.push(o.engram_proj.v.as_mut_ptr());
                }
            }
            if self.o_out_engram_proj.use_normuon {
                sh = (self.o_out_engram_proj.rows, self.o_out_engram_proj.cols);
                pp.push(self.out_engram_proj.as_mut_ptr()); gp.push(self.g_out_engram_proj.as_ptr());
                mp.push(self.o_out_engram_proj.m.as_mut_ptr()); vp.push(self.o_out_engram_proj.v.as_mut_ptr());
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }
        }
        self.o_out_engram_gate.step(&mut self.out_engram_gate, &self.g_out_engram_gate, lr, 0.0, s, eff);
        self.o_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        self.o_lm_head.step(&mut self.lm_head, &self.g_lm_head, lr * 2.0, wd, s, eff);
        gnorm
    }

    pub fn eval_loss(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let dl = self.d_local;
        let dt = self.d_trunk;
        let m_max = compute_m_max(l);

        let mut x = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, 1, l, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, l, self.engram_hd);
        for b in &self.enc_blocks {
            let (nx, _) = Self::fwd_local(b, &eraw, &x, 1, l);
            x = nx;
        }
        let x_enc = x;

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, l, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, l, dl, 256);
        let surp_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, 1, l);
        let (sel_idx, p_sel, chunk_of_tok, chunk_pos, pool_dst, seq_offs, span_h0, span_h1, _) =
            self.run_surprisal_lif_router(tokens, &surp_cpu, 1, l, m_max);

        let c_bnd = backend::gather_rows(&x_enc, &sel_idx, dl);
        let mut c_pool_sum = Buf::zeros((m_max + 1) * dl);
        backend::scatter_add_rows(&x_enc, &pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, m_max, dl, 1e-6);
        let c_byte = backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, m_max, dl);
        let c_up = backend::linear(&c_byte, &self.w_up, m_max, dl, dt);
        let s0 = backend::gather_rows(&self.span_tables[0], &span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, m_max, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, m_max, 2 * self.span_hd, dt);
        let mut c = backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, m_max, dt);

        let mut v_first: Option<Buf> = None;
        for (i, b) in self.trunk_blocks.iter().enumerate() {
            let (nc, _, vr) = Self::fwd_trunk(b, &c, 1, m_max, if i > 0 { v_first.as_ref() } else { None });
            c = nc;
            if i == 0 { v_first = Some(vr); }
        }
        let p_sel_buf = Buf::from_slice(&p_sel);
        let c_bar = backend::hnet_ema_fwd(&c, &p_sel_buf, &seq_offs, 1, dt);
        let c_bar_b = backend::linear(&c_bar, &self.w_down, m_max, dt, dl);
        let c_full = backend::gather_rows(&c_bar_b, &chunk_of_tok, dl);
        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, l, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &chunk_pos, dl);
        let mut x_dec = backend::axpy(&x_dec0, &pos_emb, 1.0);

        for b in &self.dec_blocks {
            let (nx, _) = Self::fwd_local(b, &eraw, &x_dec, 1, l);
            x_dec = nx;
        }
        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, l, 4 * self.engram_hd, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, l, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, l, dl, 1e-6);
        let logits = backend::linear(&h_f, &self.lm_head, l, dl, 256);
        let (loss, _) = backend::cross_entropy(&logits, targets, l, 256);
        loss
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_galois_hnet_smoke_finite() {
        let cfg = crate::mes_paper_bench::make_cfg(256, 512, 8, 4, 256);
        let mut tr = GaloisHNetTrainer::new(cfg, 42);
        let batch = 2;
        let seq_len = 256;
        let x: Vec<usize> = (0..batch * seq_len).map(|i| (i * 37 + 13) % 256).collect();
        let y: Vec<usize> = (0..batch * seq_len).map(|i| ((i + 1) * 37 + 13) % 256).collect();
        for s in 0..5 {
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&x, &y, batch, seq_len, 1.0);
            let gnorm = tr.step_opt(1e-3, 0.05, 1.0, 1.0);
            eprintln!("step={} loss={:.4} gnorm={:.4} tau={:.3} chunk={:.2}", s, loss, gnorm, tr.tau_pi, tr.last_mean_chunk_len);
            assert!(loss.is_finite() && loss > 0.0, "loss invalid at step {}: {}", s, loss);
            assert!(gnorm.is_finite() && gnorm > 0.0, "gnorm invalid at step {}: {}", s, gnorm);
        }
        let val = tr.eval_loss(&x[..seq_len], &y[..seq_len]);
        eprintln!("val_loss={:.4}", val);
        assert!(val.is_finite() && val > 0.0, "val_loss invalid: {}", val);
    }
}
