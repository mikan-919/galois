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

/// Configuration for Galois-HNet v10 vector-space accelerations:
/// - Axis 1 (Time/VSA): Phasor-VSA (Complex FHRR) superposition packing & parallel unbinding
/// - Axis 3 (Compute): Hadamard-Monarch FFN (FWHT + BF16 StridedBatched Block-Diagonal)
#[derive(Clone, Copy, Debug)]
pub struct HNetV10Cfg {
    pub monarch_groups: usize,
    pub monarch_trunk_hg: usize,
    pub monarch_local_hg: usize,
    pub monarch_out_proj: bool,
    pub skip_bridge_proj: bool,
    pub use_phasor: bool,
    pub target_chunk_bytes: f32,
    pub engram_hd: usize,    // 0 -> default 32
    pub span_n_slots: usize, // 0 -> default 16384 (must be power of 2)
    pub span_hd: usize,      // 0 -> default 32
    pub moe_experts: usize,  // 0 -> dense/Monarch; >0 -> Hadamard-Subspace Monarch-MoE (E experts per subspace)
    pub d_local_override: usize, // 0 -> d_local == d_trunk; >0 -> U-Net asymmetric width (d_local < d_trunk)
    pub d_coarse_override: usize, // 0 -> 1-stage; >0 -> 2-stage U-Net (d_local -> d_trunk -> d_coarse)
    pub n_coarse_layers: usize,   // Stage-2 coarse trunk layers at d_coarse
    pub coarse_heads: usize,      // Stage-2 attention heads at d_coarse
    pub phase_enc_k: usize,       // 0/1 -> single bag-of-bytes pool; 2 -> ordered head/tail 2-bin causal pool
    pub phase_dec_k: usize,       // 0/1 -> single-vec dechunk; >1 (e.g. 4) -> multi-phase sub-slot unpacking
    pub causal_mod_mid: bool,     // Zero-bridge same-width strictly-causal MoD shortcut on middle trunk layers
    pub mod_div: usize,           // Super-chunk reduction divisor for causal_mod_mid (default 2)
    pub trunk_ffn_mult: usize,    // 0 -> default 3d FFN; >0 (e.g. 2) -> custom dense FFN multiplier
    pub enc_no_ffn: bool,         // Asymmetric outer: 0-FFN Canon-4 + Ctx-Gated 4-head Byte-Engram Micro-Encoder
    pub n_dec_layers: usize,      // Asymmetric outer: 0 -> default 1L decoder; >0 -> multi-layer local decoder
    pub dec_swa_window: usize,    // Asymmetric outer: >0 (e.g. 32) -> FA2 SWA local self-attention in Decoder only
    pub dtpr_qaks_mode: u8,       // 0 -> Attn trunk; 1 -> Hybrid SWA + DTPR-H (Static QAKS-R1Only); 2 -> Hybrid SWA + DTPR-H (Dyn-SwiGLU QAKS-R1Only)
    pub micro_s2_bytes: f32,      // >0.0 -> J-Shaped 2-stage MicroX2 cascade (Byte -> M1 Word Micro -> M2 Clause Trunk -> Word RichDec -> Byte RichDec)
    pub micro_s2_mode: u8,        // 0 -> Canon-4 WordDec; 1 -> Word-SWA32+KS + 2Bin/4Phase Clause Bridge; 2 -> Word-DTPR-H + 2Bin/4Phase Clause Bridge
}

impl HNetV10Cfg {
    pub fn v9() -> Self {
        Self { monarch_groups: 0, monarch_trunk_hg: 0, monarch_local_hg: 0, monarch_out_proj: false, skip_bridge_proj: false, use_phasor: false, target_chunk_bytes: 0.0, engram_hd: 0, span_n_slots: 0, span_hd: 0, moe_experts: 0, d_local_override: 0, d_coarse_override: 0, n_coarse_layers: 0, coarse_heads: 0, phase_enc_k: 0, phase_dec_k: 0, causal_mod_mid: false, mod_div: 0, trunk_ffn_mult: 0, enc_no_ffn: false, n_dec_layers: 0, dec_swa_window: 0, dtpr_qaks_mode: 0, micro_s2_bytes: 0.0, micro_s2_mode: 0 }
    }
    pub fn v9_unet(d_local: usize) -> Self {
        let mut c = Self::v9();
        c.d_local_override = d_local;
        c
    }
    pub fn v9_unet_asym(d_local: usize, enc_no_ffn: bool, n_dec_layers: usize, dtpr_qaks_mode: u8) -> Self {
        let mut c = Self::v9_unet(d_local);
        c.enc_no_ffn = enc_no_ffn;
        c.n_dec_layers = n_dec_layers;
        c.dtpr_qaks_mode = dtpr_qaks_mode;
        c
    }
    pub fn v9_unet_asym_swa(d_local: usize, enc_no_ffn: bool, dec_swa_window: usize, dtpr_qaks_mode: u8) -> Self {
        let mut c = Self::v9_unet(d_local);
        c.enc_no_ffn = enc_no_ffn;
        c.dec_swa_window = dec_swa_window;
        c.dtpr_qaks_mode = dtpr_qaks_mode;
        c
    }
    pub fn v9_micro_1x(d_local: usize, target_bytes: f32, dtpr_qaks_mode: u8) -> Self {
        let mut c = Self::v9_unet_asym(d_local, true, 1, dtpr_qaks_mode);
        c.target_chunk_bytes = target_bytes;
        c
    }
    pub fn v9_micro_x2(d_local: usize, s1_bytes: f32, s2_bytes: f32, dtpr_qaks_mode: u8) -> Self {
        let mut c = Self::v9_unet_asym(d_local, true, 1, dtpr_qaks_mode);
        c.target_chunk_bytes = s1_bytes;
        c.micro_s2_bytes = s2_bytes;
        c
    }
    pub fn v9_micro_x2_plus(d_local: usize, s1_bytes: f32, s2_bytes: f32, dtpr_qaks_mode: u8, s2_mode: u8) -> Self {
        let mut c = Self::v9_micro_x2(d_local, s1_bytes, s2_bytes, dtpr_qaks_mode);
        c.micro_s2_mode = s2_mode;
        if s2_mode > 0 {
            c.phase_dec_k = 4; // 4-phase sub-slot clause unpacking (w_down: [4*d_local, d_trunk])
        }
        c
    }
    pub fn v9_phase(d_local: usize, target_chunk_bytes: f32, phase_enc_k: usize, phase_dec_k: usize) -> Self {
        let mut c = Self::v9_unet(d_local);
        c.target_chunk_bytes = target_chunk_bytes;
        c.phase_enc_k = phase_enc_k;
        c.phase_dec_k = phase_dec_k;
        c
    }
    pub fn v9_phase_mod(
        d_local: usize, target_chunk_bytes: f32, phase_enc_k: usize, phase_dec_k: usize,
        trunk_ffn_mult: usize, mod_div: usize,
    ) -> Self {
        let mut c = Self::v9_phase(d_local, target_chunk_bytes, phase_enc_k, phase_dec_k);
        c.causal_mod_mid = true;
        c.mod_div = mod_div;
        c.trunk_ffn_mult = trunk_ffn_mult;
        c
    }
    pub fn v9_unet2(d_local: usize, d_coarse: usize, n_coarse_layers: usize, coarse_heads: usize) -> Self {
        let mut c = Self::v9_unet(d_local);
        c.d_coarse_override = d_coarse;
        c.n_coarse_layers = n_coarse_layers;
        c.coarse_heads = coarse_heads;
        c
    }
    pub fn monarch() -> Self {
        // G=8 groups: d_g=64, trunk h_g=192 (total 1536 = 3d, 8x fewer FLOPs), local h_g=128 (total 1024 = 2d, 8x fewer FLOPs)
        Self { monarch_groups: 8, monarch_trunk_hg: 192, monarch_local_hg: 128, monarch_out_proj: false, skip_bridge_proj: false, use_phasor: false, target_chunk_bytes: 0.0, engram_hd: 0, span_n_slots: 0, span_hd: 0, moe_experts: 0, d_local_override: 0, d_coarse_override: 0, n_coarse_layers: 0, coarse_heads: 0, phase_enc_k: 0, phase_dec_k: 0, causal_mod_mid: false, mod_div: 0, trunk_ffn_mult: 0, enc_no_ffn: false, n_dec_layers: 0, dec_swa_window: 0, dtpr_qaks_mode: 0, micro_s2_bytes: 0.0, micro_s2_mode: 0 }
    }
    pub fn monarch_pp() -> Self {
        // Monarch8++: Monarch FFN + Monarch Attention out_proj (fused residual) + identity w_up/w_down skip
        Self { monarch_groups: 8, monarch_trunk_hg: 192, monarch_local_hg: 128, monarch_out_proj: true, skip_bridge_proj: true, use_phasor: false, target_chunk_bytes: 0.0, engram_hd: 0, span_n_slots: 0, span_hd: 0, moe_experts: 0, d_local_override: 0, d_coarse_override: 0, n_coarse_layers: 0, coarse_heads: 0, phase_enc_k: 0, phase_dec_k: 0, causal_mod_mid: false, mod_div: 0, trunk_ffn_mult: 0, enc_no_ffn: false, n_dec_layers: 0, dec_swa_window: 0, dtpr_qaks_mode: 0, micro_s2_bytes: 0.0, micro_s2_mode: 0 }
    }
    pub fn monarch8_iso_engram() -> Self {
        // Iso-Param (~39.68M, 7L): reinvest saved 11.5M FFN params into O(1) Byte+Span Engram tables
        Self { monarch_groups: 8, monarch_trunk_hg: 192, monarch_local_hg: 128, monarch_out_proj: false, skip_bridge_proj: false, use_phasor: false, target_chunk_bytes: 0.0, engram_hd: 48, span_n_slots: 65536, span_hd: 32, moe_experts: 0, d_local_override: 0, d_coarse_override: 0, n_coarse_layers: 0, coarse_heads: 0, phase_enc_k: 0, phase_dec_k: 0, causal_mod_mid: false, mod_div: 0, trunk_ffn_mult: 0, enc_no_ffn: false, n_dec_layers: 0, dec_swa_window: 0, dtpr_qaks_mode: 0, micro_s2_bytes: 0.0, micro_s2_mode: 0 }
    }
    pub fn monarch4_iso_wide() -> Self {
        // Iso-Param (~39.31M, 7L): G=4 (d_g=128) with 6d Trunk FFN (h_g=768) + 4d Local FFN (h_g=512) + O(1) Engram
        Self { monarch_groups: 4, monarch_trunk_hg: 768, monarch_local_hg: 512, monarch_out_proj: false, skip_bridge_proj: false, use_phasor: false, target_chunk_bytes: 0.0, engram_hd: 40, span_n_slots: 32768, span_hd: 48, moe_experts: 0, d_local_override: 0, d_coarse_override: 0, n_coarse_layers: 0, coarse_heads: 0, phase_enc_k: 0, phase_dec_k: 0, causal_mod_mid: false, mod_div: 0, trunk_ffn_mult: 0, enc_no_ffn: false, n_dec_layers: 0, dec_swa_window: 0, dtpr_qaks_mode: 0, micro_s2_bytes: 0.0, micro_s2_mode: 0 }
    }
    pub fn hmon_moe_8x8() -> Self {
        // Iso-Param (~39.54M, 7L): G=8 subspaces x E=8 experts (h_e=224 -> 28d virtual FFN width, 3.5d active, ~5.4x fewer FFN FLOPs)
        Self { monarch_groups: 8, monarch_trunk_hg: 224, monarch_local_hg: 128, monarch_out_proj: false, skip_bridge_proj: false, use_phasor: false, target_chunk_bytes: 0.0, engram_hd: 0, span_n_slots: 0, span_hd: 0, moe_experts: 8, d_local_override: 0, d_coarse_override: 0, n_coarse_layers: 0, coarse_heads: 0, phase_enc_k: 0, phase_dec_k: 0, causal_mod_mid: false, mod_div: 0, trunk_ffn_mult: 0, enc_no_ffn: false, n_dec_layers: 0, dec_swa_window: 0, dtpr_qaks_mode: 0, micro_s2_bytes: 0.0, micro_s2_mode: 0 }
    }
    pub fn hmon_moe_8x4() -> Self {
        // Iso-Param (~39.53M, 7L): G=8 subspaces x E=4 experts (h_e=448 -> 28d virtual FFN width, 7d active!)
        Self { monarch_groups: 8, monarch_trunk_hg: 448, monarch_local_hg: 128, monarch_out_proj: false, skip_bridge_proj: false, use_phasor: false, target_chunk_bytes: 0.0, engram_hd: 0, span_n_slots: 0, span_hd: 0, moe_experts: 4, d_local_override: 0, d_coarse_override: 0, n_coarse_layers: 0, coarse_heads: 0, phase_enc_k: 0, phase_dec_k: 0, causal_mod_mid: false, mod_div: 0, trunk_ffn_mult: 0, enc_no_ffn: false, n_dec_layers: 0, dec_swa_window: 0, dtpr_qaks_mode: 0, micro_s2_bytes: 0.0, micro_s2_mode: 0 }
    }
    pub fn phasor(target_chunk_bytes: f32) -> Self {
        Self { monarch_groups: 0, monarch_trunk_hg: 0, monarch_local_hg: 0, monarch_out_proj: false, skip_bridge_proj: false, use_phasor: true, target_chunk_bytes, engram_hd: 0, span_n_slots: 0, span_hd: 0, moe_experts: 0, d_local_override: 0, d_coarse_override: 0, n_coarse_layers: 0, coarse_heads: 0, phase_enc_k: 0, phase_dec_k: 0, causal_mod_mid: false, mod_div: 0, trunk_ffn_mult: 0, enc_no_ffn: false, n_dec_layers: 0, dec_swa_window: 0, dtpr_qaks_mode: 0, micro_s2_bytes: 0.0, micro_s2_mode: 0 }
    }
    pub fn combined(target_chunk_bytes: f32) -> Self {
        Self { monarch_groups: 8, monarch_trunk_hg: 192, monarch_local_hg: 128, monarch_out_proj: false, skip_bridge_proj: false, use_phasor: true, target_chunk_bytes, engram_hd: 0, span_n_slots: 0, span_hd: 0, moe_experts: 0, d_local_override: 0, d_coarse_override: 0, n_coarse_layers: 0, coarse_heads: 0, phase_enc_k: 0, phase_dec_k: 0, causal_mod_mid: false, mod_div: 0, trunk_ffn_mult: 0, enc_no_ffn: false, n_dec_layers: 0, dec_swa_window: 0, dtpr_qaks_mode: 0, micro_s2_bytes: 0.0, micro_s2_mode: 0 }
    }
}

/// Compute FA2-aligned (multiple of 64) chunk slot capacity.
/// Default (target_chunk_bytes <= 0.0) targets ~2.40 B/chunk (448 slots at seq=1024).
fn compute_m_max(seq_len: usize, target_chunk_bytes: f32) -> usize {
    if target_chunk_bytes > 0.0 {
        let raw = ((seq_len as f32) / target_chunk_bytes).ceil() as usize;
        (((raw + 63) / 64) * 64).max(64)
    } else {
        (((seq_len * 7 + 15) / 16 + 63) / 64 * 64).max(64)
    }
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
    monarch_g: usize,
    monarch_hg: usize,
    no_ffn: bool,
    norm1: Buf,
    qkv_w: Buf,       // [3*dim, dim]
    q_norm: Buf,      // [head_dim]
    k_norm: Buf,      // [head_dim]
    out_proj_w: Buf,  // [dim, dim]
    canon_w: Buf,     // [4, dim]
    norm2: Buf,
    w1: Buf,          // [2*dim, dim] or [g, h_g, d_g]
    w2: Buf,          // [dim, 2*dim] or [g, d_g, h_g]
    engram_proj: Buf, // [dim, eg_in]
    engram_gate: Buf, // [dim]
}

impl LocalBlock {
    fn new(dim: usize, n_heads: usize, swa_window: usize, eg_in: usize, monarch_g: usize, monarch_hg: usize, no_ffn: bool, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let use_swa = swa_window > 0;
        let mut canon_init = vec![0.0f32; 4 * dim];
        for d in 0..dim {
            canon_init[d] = 0.25;
            canon_init[dim + d] = 0.10;
        }
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let (w1, w2) = if no_ffn {
            (Buf::zeros(1), Buf::zeros(1))
        } else if monarch_g > 0 {
            let d_g = dim / monarch_g;
            let sm = (2.0 / d_g as f32).sqrt() * 0.5;
            (
                rng.normal_buf(monarch_g * monarch_hg * d_g, sm),
                rng.normal_buf(monarch_g * d_g * monarch_hg, (2.0 / monarch_hg as f32).sqrt() * 0.5),
            )
        } else {
            (
                rng.normal_buf(2 * dim * dim, s),
                rng.normal_buf(dim * 2 * dim, s * 0.5),
            )
        };
        Self {
            dim, n_heads, head_dim: hd, swa_window, eg_in, monarch_g, monarch_hg, no_ffn,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: if use_swa { rng.normal_buf(3 * dim * dim, s) } else { Buf::zeros(1) },
            q_norm: if use_swa { Buf::from_slice(&vec![1.0; hd]) } else { Buf::zeros(1) },
            k_norm: if use_swa { Buf::from_slice(&vec![1.0; hd]) } else { Buf::zeros(1) },
            out_proj_w: if use_swa { rng.normal_buf(dim * dim, s * 0.5) } else { Buf::zeros(1) },
            canon_w: Buf::from_slice(&canon_init),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1, w2,
            engram_proj: rng.normal_buf(dim * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5),
            engram_gate: Buf::from_slice(&vec![0.50; dim]),
        }
    }
    fn num_params(&self) -> usize {
        let swa_p = if self.swa_window > 0 {
            self.qkv_w.len() + self.q_norm.len() + self.k_norm.len() + self.out_proj_w.len()
        } else { 0 };
        let ffn_p = if self.no_ffn { 0 } else { self.w1.len() + self.w2.len() };
        self.norm1.len() + swa_p + self.canon_w.len() + self.norm2.len()
            + ffn_p + self.engram_proj.len() + self.engram_gate.len()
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
            w1: if b.no_ffn { Opt2D::new(1, 1, false) } else if b.monarch_g > 0 { Opt2D::new(b.monarch_g * b.monarch_hg, d / b.monarch_g, use_nm) } else { Opt2D::new(2 * d, d, use_nm) },
            w2: if b.no_ffn { Opt2D::new(1, 1, false) } else if b.monarch_g > 0 { Opt2D::new(b.monarch_g * (d / b.monarch_g), b.monarch_hg, use_nm) } else { Opt2D::new(d, 2 * d, use_nm) },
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
        if !b.no_ffn {
            if !(skip_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
            if !(skip_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
        }
        if !(skip_nm && self.engram_proj.use_normuon) { self.engram_proj.step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff); }
        self.engram_gate.step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
    }
}

struct LocalTape {
    x_in: Buf, h1: Buf,
    q_raw: Option<Buf>, k_raw: Option<Buf>, v: Option<Buf>,
    q_rope: Option<Buf>, k_rope: Option<Buf>, o_swa: Option<Buf>, lse_swa: Option<Buf>,
    x1: Buf, h2: Buf, ffn_z: Option<Buf>, ffn_u: Buf, ffn_a: Option<Buf>, ffn_bf16: bool, e_proj: Buf,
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
    dtpr_mode: u8,
    bank_cap: usize,
    tau: f32,
    monarch_g: usize,
    monarch_hg: usize,
    monarch_out_proj: bool,
    moe_e: usize,
    ffn_mult: usize,
    norm1: Buf,
    qkv_w: Buf,     // [3*d, d] or [5*d_tpr, d] when dtpr_mode > 0
    q_norm: Buf,    // [hd] or [h_tpr] static QAKS theta when dtpr_mode == 1
    k_norm: Buf,    // [hd]
    v_res_alpha: Buf, // [d] V-residual skip from Trunk layer 0
    ks_w: Buf,      // [H, d] Shared Key-Shift or [2*h_tpr, d] TPR gates
    beta_w: Buf,    // [H, d] MES-KV write gate (used when use_mes)
    gate_w: Buf,    // [2*H, d] / [H, d] head gates or [2*h_tpr, d] SwiGLU QAKS when dtpr_mode == 2
    out_proj_w: Buf,// [d, d] or [g, d_g, d_g] or [d, d_tpr] when dtpr_mode > 0
    norm2: Buf,
    moe_wr: Buf,    // [g * e, d_g] when moe_e > 0 else [1]
    moe_br: Buf,    // [g * e] GPU aux-loss-free load-balancing bias
    w1: Buf,        // [3*d, d] or [g, h_g, d_g] or [g*e, h_e, d_g]
    w2: Buf,        // [d, 3*d] or [g, d_g, h_g] or [g*e, d_g, h_e]
}

impl MesTrunkBlock {
    fn new(dim: usize, n_heads: usize, swa_window: usize, use_mes: bool, dtpr_mode: u8, bank_cap: usize, tau: f32, monarch_g: usize, monarch_hg: usize, monarch_out_proj: bool, moe_e: usize, ffn_mult_in: usize, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let fm = if ffn_mult_in > 0 { ffn_mult_in } else { 3 };
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let std_d = (1.0 / dim as f32).sqrt();
        let gate_rows = if use_mes { 2 * n_heads } else { n_heads };
        let use_moe = moe_e > 0 && monarch_g > 0;
        let e_mult = if use_moe { moe_e } else { 1 };
        let (w1, w2) = if monarch_g > 0 {
            let d_g = dim / monarch_g;
            let sm = (2.0 / d_g as f32).sqrt() * 0.5;
            (
                rng.normal_buf(monarch_g * e_mult * monarch_hg * d_g, sm),
                rng.normal_buf(monarch_g * e_mult * d_g * monarch_hg, (2.0 / monarch_hg as f32).sqrt() * 0.5),
            )
        } else {
            (
                rng.normal_buf(fm * dim * dim, s),
                rng.normal_buf(dim * fm * dim, s * 0.5),
            )
        };
        let (moe_wr, moe_br) = if use_moe {
            let d_g = dim / monarch_g;
            (rng.normal_buf(monarch_g * moe_e * d_g, 0.02), Buf::zeros(monarch_g * moe_e))
        } else {
            (Buf::zeros(1), Buf::zeros(1))
        };
        if dtpr_mode > 0 {
            assert!(dim % 32 == 0, "DTPR-H requires dim % 32 == 0 (got {})", dim);
            let d_tpr = dim / 2;
            let h_tpr = d_tpr / 16;
            let gate_w = if dtpr_mode == 2 {
                let mut wq = rng.normal_buf(2 * h_tpr * dim, 0.25 * std_d).to_vec();
                for hi in 0..h_tpr {
                    let row_g = (2 * hi) * dim;
                    for c in 0..dim { wq[row_g + c] *= 0.2; }
                }
                Buf::from_slice(&wq)
            } else {
                Buf::zeros(1)
            };
            return Self {
                dim, n_heads, head_dim: hd, swa_window: 0, use_mes: false, dtpr_mode,
                bank_cap, tau, monarch_g, monarch_hg, monarch_out_proj: false,
                moe_e: if use_moe { moe_e } else { 0 },
                ffn_mult: fm,
                norm1: Buf::from_slice(&vec![1.0; dim]),
                qkv_w: rng.normal_buf(5 * d_tpr * dim, std_d),
                q_norm: if dtpr_mode == 1 { Buf::from_slice(&vec![-1.5f32; h_tpr]) } else { Buf::zeros(1) },
                k_norm: Buf::zeros(1),
                v_res_alpha: Buf::zeros(1),
                ks_w: rng.normal_buf(2 * h_tpr * dim, 0.1 * std_d),
                beta_w: Buf::zeros(1),
                gate_w,
                out_proj_w: rng.normal_buf(dim * d_tpr, (1.0 / d_tpr as f32).sqrt() * 0.5),
                norm2: Buf::from_slice(&vec![1.0; dim]),
                moe_wr, moe_br,
                w1, w2,
            };
        }
        let out_proj_w = if monarch_out_proj && monarch_g > 0 {
            let d_g = dim / monarch_g;
            rng.normal_buf(monarch_g * d_g * d_g, (2.0 / d_g as f32).sqrt() * 0.5)
        } else {
            rng.normal_buf(dim * dim, s * 0.5)
        };
        Self {
            dim, n_heads, head_dim: hd, swa_window, use_mes, dtpr_mode: 0, bank_cap, tau, monarch_g, monarch_hg,
            monarch_out_proj: monarch_out_proj && monarch_g > 0,
            moe_e: if use_moe { moe_e } else { 0 },
            ffn_mult: fm,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, s),
            q_norm: Buf::from_slice(&vec![1.0; hd]),
            k_norm: Buf::from_slice(&vec![1.0; hd]),
            v_res_alpha: Buf::zeros(dim),
            ks_w: rng.normal_buf(n_heads * dim, 0.02),
            beta_w: rng.normal_buf(if use_mes { n_heads * dim } else { 1 }, 0.02),
            gate_w: rng.normal_buf(gate_rows * dim, 0.02),
            out_proj_w,
            norm2: Buf::from_slice(&vec![1.0; dim]),
            moe_wr, moe_br,
            w1, w2,
        }
    }
    fn num_params(&self) -> usize {
        if self.dtpr_mode > 0 {
            let qaks_p = if self.dtpr_mode == 1 { self.q_norm.len() } else { self.gate_w.len() };
            return self.norm1.len() + self.qkv_w.len() + self.ks_w.len() + qaks_p
                + self.out_proj_w.len() + self.norm2.len()
                + (if self.moe_e > 0 { self.moe_wr.len() } else { 0 })
                + self.w1.len() + self.w2.len();
        }
        self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.v_res_alpha.len() + self.ks_w.len() + (if self.use_mes { self.beta_w.len() } else { 0 })
            + self.gate_w.len() + self.out_proj_w.len()
            + self.norm2.len() + (if self.moe_e > 0 { self.moe_wr.len() } else { 0 })
            + self.w1.len() + self.w2.len()
    }
}

struct MesTrunkGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, v_res_alpha: Buf,
    ks_w: Buf, beta_w: Buf, gate_w: Buf, out_proj_w: Buf, norm2: Buf, moe_wr: Buf, w1: Buf, w2: Buf,
}
impl MesTrunkGrads {
    fn new(b: &MesTrunkBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()), qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()), k_norm: Buf::zeros(b.k_norm.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
            ks_w: Buf::zeros(b.ks_w.len()), beta_w: Buf::zeros(b.beta_w.len()),
            gate_w: Buf::zeros(b.gate_w.len()), out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()), moe_wr: Buf::zeros(b.moe_wr.len()),
            w1: Buf::zeros(b.w1.len()), w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.v_res_alpha.zero_fill(); self.ks_w.zero_fill(); self.beta_w.zero_fill(); self.gate_w.zero_fill();
        self.out_proj_w.zero_fill(); self.norm2.zero_fill(); self.moe_wr.zero_fill(); self.w1.zero_fill(); self.w2.zero_fill();
    }
}

struct MesTrunkOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, v_res_alpha: Opt1D,
    ks_w: Opt2D, beta_w: Opt2D, gate_w: Opt2D, out_proj_w: Opt2D, norm2: Opt1D, moe_wr: Opt2D, w1: Opt2D, w2: Opt2D,
}
impl MesTrunkOpt {
    fn new(b: &MesTrunkBlock, use_nm: bool) -> Self {
        let d = b.dim;
        let e_mult = if b.moe_e > 0 { b.moe_e } else { 1 };
        let w1 = if b.monarch_g > 0 { Opt2D::new(b.monarch_g * e_mult * b.monarch_hg, d / b.monarch_g, use_nm) } else { Opt2D::new(b.ffn_mult * d, d, use_nm) };
        let w2 = if b.monarch_g > 0 { Opt2D::new(b.monarch_g * e_mult * (d / b.monarch_g), b.monarch_hg, use_nm) } else { Opt2D::new(d, b.ffn_mult * d, use_nm) };
        let moe_wr = if b.moe_e > 0 { Opt2D::new(b.monarch_g * b.moe_e, d / b.monarch_g, false) } else { Opt2D::new(1, 1, false) };
        if b.dtpr_mode > 0 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            return Self {
                norm1: Opt1D::new(d),
                qkv_w: Opt2D::new(5 * d_tpr, d, false),
                q_norm: Opt1D::new(if b.dtpr_mode == 1 { h_tpr } else { 1 }),
                k_norm: Opt1D::new(1),
                v_res_alpha: Opt1D::new(1),
                ks_w: Opt2D::new(2 * h_tpr, d, false),
                beta_w: Opt2D::new(1, 1, false),
                gate_w: if b.dtpr_mode == 2 { Opt2D::new(2 * h_tpr, d, false) } else { Opt2D::new(1, 1, false) },
                out_proj_w: Opt2D::new(d, d_tpr, false),
                norm2: Opt1D::new(d),
                moe_wr, w1, w2,
            };
        }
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
            out_proj_w: if b.monarch_out_proj { Opt2D::new(b.monarch_g * (d / b.monarch_g), d / b.monarch_g, use_nm) } else { Opt2D::new(d, d, use_nm) },
            norm2: Opt1D::new(d),
            moe_wr, w1, w2,
        }
    }
    fn step(&mut self, b: &mut MesTrunkBlock, g: &MesTrunkGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if b.dtpr_mode > 0 {
            let dtpr_lr = lr * 2.5;
            self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, dtpr_lr, wd, s, eff);
            if b.dtpr_mode == 1 {
                self.q_norm.step(&mut b.q_norm, &g.q_norm, dtpr_lr * 5.0, 0.0, s, eff);
            } else {
                self.gate_w.step(&mut b.gate_w, &g.gate_w, dtpr_lr, wd, s, eff);
            }
            self.ks_w.step(&mut b.ks_w, &g.ks_w, dtpr_lr, wd, s, eff);
            self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, dtpr_lr, wd, s, eff);
            self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
            if b.moe_e > 0 { self.moe_wr.step(&mut b.moe_wr, &g.moe_wr, lr * 2.0, wd, s, eff); }
            if !(skip_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
            if !(skip_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
            return;
        }
        if !(skip_nm && self.qkv_w.use_normuon) { self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff); }
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.v_res_alpha.step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
        self.ks_w.step(&mut b.ks_w, &g.ks_w, lr, wd, s, eff);
        if b.use_mes { self.beta_w.step(&mut b.beta_w, &g.beta_w, lr, wd, s, eff); }
        self.gate_w.step(&mut b.gate_w, &g.gate_w, lr, wd, s, eff);
        if !(skip_nm && self.out_proj_w.use_normuon) { self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff); }
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if b.moe_e > 0 { self.moe_wr.step(&mut b.moe_wr, &g.moe_wr, lr * 2.0, wd, s, eff); }
        if !(skip_nm && self.w1.use_normuon) { self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff); }
        if !(skip_nm && self.w2.use_normuon) { self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff); }
    }
}

struct DtprSubTape {
    r1: Buf, r1_inv: Buf, r2: Buf, r2_inv: Buf,
    r1_sh: Buf, r1_sh_inv: Buf, gv1: Option<Buf>,
    q1: Buf, q1_inv: Buf, q2: Buf, q2_inv: Buf,
    f: Buf, gamma: Buf, beta: Buf, s_ckpt: Buf,
    y_out: Buf,
}

struct MesTrunkTape {
    x_in: Buf, h1: Buf,
    q_raw: Buf, k_raw: Buf, v_raw: Buf, v_eff: Buf, q_n: Buf, k_n: Buf,
    ks_logit: Buf, k_ks: Buf, q_rope: Buf, k_rope: Buf,
    o_swa: Buf, lse_swa: Buf,
    beta_logit: Option<Buf>, mes_tape: Option<MesKvTape>, o_mes: Option<Buf>, lse_mes: Option<Buf>,
    g_swa: Buf, g_mes: Option<Buf>, attn_comb: Buf, attn_z: Option<Buf>,
    dtpr: Option<DtprSubTape>,
    x1: Buf, h2: Buf, ffn_z: Option<Buf>, ffn_u: Buf, ffn_a: Option<Buf>, ffn_bf16: bool,
    moe_tape: Option<backend::HMonMoeTape>,
    batch: usize, seq_len: usize,
}

struct Stage2Route {
    sel_idx: Vec<i32>,
    p_sel: Vec<f32>,
    chunk_of_mid: Vec<i32>,
    pool_dst: Vec<i32>,
    seq_offs: Vec<i32>,
    m2: usize,
}

pub struct Stage2Unet {
    pub d_mid: usize,
    pub d_coarse: usize,
    pub tau_pi2: f32,
    pub last_mean_chunk2_len: f32,

    pool_norm2: Buf,
    pool_scale2: Buf,
    w_up2: Buf,
    coarse_blocks: Vec<MesTrunkBlock>,
    w_down2: Buf,
    coarse_scale2: Buf,
    mid_dec_blocks: Vec<MesTrunkBlock>,

    g_pool_norm2: Buf,
    g_pool_scale2: Buf,
    g_w_up2: Buf,
    g_coarse: Vec<MesTrunkGrads>,
    g_w_down2: Buf,
    g_coarse_scale2: Buf,
    g_mid_dec: Vec<MesTrunkGrads>,

    o_pool_norm2: Opt1D,
    o_pool_scale2: Opt1D,
    o_w_up2: Opt2D,
    o_coarse: Vec<MesTrunkOpt>,
    o_w_down2: Opt2D,
    o_coarse_scale2: Opt1D,
    o_mid_dec: Vec<MesTrunkOpt>,
}

impl Stage2Unet {
    fn new(
        d_mid: usize, mid_heads: usize, d_coarse: usize, coarse_heads: usize, n_coarse: usize,
        trunk_swa: usize, v10: HNetV10Cfg, use_nm: bool, rng: &mut Rng,
    ) -> Self {
        let pool_norm2 = Buf::from_slice(&vec![1.0; d_mid]);
        let pool_scale2 = Buf::from_slice(&vec![0.50; d_mid]);
        let w_up2 = rng.normal_buf(d_coarse * d_mid, (1.0 / d_mid as f32).sqrt());
        let mut coarse_blocks = Vec::with_capacity(n_coarse);
        for l in 0..n_coarse {
            let use_mes = trunk_swa > 0 && ((l + 1) % 4 == 0);
            coarse_blocks.push(MesTrunkBlock::new(
                d_coarse, coarse_heads, trunk_swa, use_mes, 0, 256, 0.70,
                v10.monarch_groups, v10.monarch_trunk_hg, v10.monarch_out_proj, v10.moe_experts, v10.trunk_ffn_mult, rng,
            ));
        }
        let w_down2 = rng.normal_buf(d_mid * d_coarse, (1.0 / d_coarse as f32).sqrt() * 0.5);
        let coarse_scale2 = Buf::from_slice(&vec![0.50; d_mid]);
        let mid_dec_blocks = vec![MesTrunkBlock::new(
            d_mid, mid_heads, trunk_swa, false, 0, 256, 0.70,
            v10.monarch_groups, v10.monarch_trunk_hg, v10.monarch_out_proj, v10.moe_experts, v10.trunk_ffn_mult, rng,
        )];

        let g_pool_norm2 = Buf::zeros(pool_norm2.len());
        let g_pool_scale2 = Buf::zeros(pool_scale2.len());
        let g_w_up2 = Buf::zeros(w_up2.len());
        let g_coarse: Vec<MesTrunkGrads> = coarse_blocks.iter().map(MesTrunkGrads::new).collect();
        let g_w_down2 = Buf::zeros(w_down2.len());
        let g_coarse_scale2 = Buf::zeros(coarse_scale2.len());
        let g_mid_dec: Vec<MesTrunkGrads> = mid_dec_blocks.iter().map(MesTrunkGrads::new).collect();

        let o_pool_norm2 = Opt1D::new(d_mid);
        let o_pool_scale2 = Opt1D::new(d_mid);
        let o_w_up2 = Opt2D::new(d_coarse, d_mid, use_nm);
        let o_coarse: Vec<MesTrunkOpt> = coarse_blocks.iter().map(|b| MesTrunkOpt::new(b, use_nm)).collect();
        let o_w_down2 = Opt2D::new(d_mid, d_coarse, use_nm);
        let o_coarse_scale2 = Opt1D::new(d_mid);
        let o_mid_dec: Vec<MesTrunkOpt> = mid_dec_blocks.iter().map(|b| MesTrunkOpt::new(b, use_nm)).collect();

        Self {
            d_mid, d_coarse, tau_pi2: 20.0, last_mean_chunk2_len: 2.1,
            pool_norm2, pool_scale2, w_up2, coarse_blocks, w_down2, coarse_scale2, mid_dec_blocks,
            g_pool_norm2, g_pool_scale2, g_w_up2, g_coarse, g_w_down2, g_coarse_scale2, g_mid_dec,
            o_pool_norm2, o_pool_scale2, o_w_up2, o_coarse, o_w_down2, o_coarse_scale2, o_mid_dec,
        }
    }

    fn num_params(&self) -> usize {
        let mut n = self.pool_norm2.len() + self.pool_scale2.len() + self.w_up2.len() + self.w_down2.len() + self.coarse_scale2.len();
        for b in &self.coarse_blocks { n += b.num_params(); }
        for b in &self.mid_dec_blocks { n += b.num_params(); }
        n
    }

    fn zero_grad(&mut self) {
        self.g_pool_norm2.zero_fill();
        self.g_pool_scale2.zero_fill();
        self.g_w_up2.zero_fill();
        for g in &mut self.g_coarse { g.zero_fill(); }
        self.g_w_down2.zero_fill();
        self.g_coarse_scale2.zero_fill();
        for g in &mut self.g_mid_dec { g.zero_fill(); }
    }

    fn push_grads<'a>(&'a self, all_g: &mut Vec<&'a Buf>) {
        all_g.extend([&self.g_pool_norm2, &self.g_pool_scale2, &self.g_w_up2, &self.g_w_down2, &self.g_coarse_scale2]);
        for (b, g) in self.coarse_blocks.iter().zip(self.g_coarse.iter())
            .chain(self.mid_dec_blocks.iter().zip(self.g_mid_dec.iter()))
        {
            all_g.extend([&g.norm1, &g.qkv_w, &g.q_norm, &g.k_norm, &g.v_res_alpha, &g.ks_w, &g.gate_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
            if b.use_mes { all_g.push(&g.beta_w); }
            if b.moe_e > 0 { all_g.push(&g.moe_wr); }
        }
    }

    fn step_opt(&mut self, lr: f32, wd: f32, s: usize, eff: f32, use_nm: bool) {
        self.o_pool_norm2.step(&mut self.pool_norm2, &self.g_pool_norm2, lr, 0.0, s, eff);
        self.o_pool_scale2.step(&mut self.pool_scale2, &self.g_pool_scale2, lr, 0.0, s, eff);
        self.o_w_up2.step(&mut self.w_up2, &self.g_w_up2, lr, wd, s, eff);
        self.o_w_down2.step(&mut self.w_down2, &self.g_w_down2, lr, wd, s, eff);
        self.o_coarse_scale2.step(&mut self.coarse_scale2, &self.g_coarse_scale2, lr, 0.0, s, eff);
        for i in 0..self.mid_dec_blocks.len() {
            self.o_mid_dec[i].step(&mut self.mid_dec_blocks[i], &self.g_mid_dec[i], lr, wd, s, eff, false);
        }
        let batch_coarse = use_nm && backend::is_fast_gemm() && self.coarse_blocks.len() > 1;
        for i in 0..self.coarse_blocks.len() {
            self.o_coarse[i].step(&mut self.coarse_blocks[i], &self.g_coarse[i], lr, wd, s, eff, batch_coarse);
        }
        if batch_coarse {
            let nm_lr = lr * 6.0;
            let n_c = self.coarse_blocks.len();
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::with_capacity(n_c), Vec::with_capacity(n_c), Vec::with_capacity(n_c), Vec::with_capacity(n_c));
            let mut sh = (0usize, 0usize);
            for ((o, b), g) in self.o_coarse.iter_mut().zip(self.coarse_blocks.iter_mut()).zip(self.g_coarse.iter()) {
                if o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr()); gp.push(g.qkv_w.as_ptr()); mp.push(o.qkv_w.m.as_mut_ptr()); vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }
            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_coarse.iter_mut().zip(self.coarse_blocks.iter_mut()).zip(self.g_coarse.iter()) {
                if o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr()); gp.push(g.out_proj_w.as_ptr()); mp.push(o.out_proj_w.m.as_mut_ptr()); vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }
            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_coarse.iter_mut().zip(self.coarse_blocks.iter_mut()).zip(self.g_coarse.iter()) {
                if o.w1.use_normuon {
                    sh = (o.w1.rows, o.w1.cols);
                    pp.push(b.w1.as_mut_ptr()); gp.push(g.w1.as_ptr()); mp.push(o.w1.m.as_mut_ptr()); vp.push(o.w1.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }
            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_coarse.iter_mut().zip(self.coarse_blocks.iter_mut()).zip(self.g_coarse.iter()) {
                if o.w2.use_normuon {
                    sh = (o.w2.rows, o.w2.cols);
                    pp.push(b.w2.as_mut_ptr()); gp.push(g.w2.as_ptr()); mp.push(o.w2.m.as_mut_ptr()); vp.push(o.w2.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }
        }
    }

    fn run_router(
        &mut self, surp_cpu: &[f32], s1_sel_idx: &[i32], s1_p_sel: &[f32],
        batch: usize, seq_len: usize, m1: usize, update_pi: bool,
    ) -> Stage2Route {
        let m2 = ((m1 + 1) / 2).max(16);
        let total1 = batch * m1;
        let total2 = batch * m2;
        let mut sel_idx = vec![0i32; total2];
        let mut p_sel = vec![0.0f32; total2];
        let mut chunk_of_mid = vec![0i32; total1];
        let mut pool_dst = vec![total2 as i32; total1];
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut uncapped_fires = 0usize;
        let mut valid_m1_total = 0usize;

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let s1_base = bi * m1;
            let s2_base = bi * m2;
            seq_offs.push(s2_base as i32);

            let mut k = 0usize;
            let mut accum2 = 0.0f32;
            let mut run_len2 = 0usize;
            let mut s2_start = 0usize;
            let mut prev_byte = row_base;

            for m in 0..m1 {
                let s1_slot = s1_base + m;
                let is_pad = m > 0 && s1_p_sel[s1_slot] == 0.0;
                if is_pad {
                    let active = s2_base + k.saturating_sub(1);
                    chunk_of_mid[s1_slot] = active as i32;
                    continue;
                }
                valid_m1_total += 1;
                let cur_byte = s1_sel_idx[s1_slot] as usize;
                let mut s_m = 0.0f32;
                if m == 0 {
                    s_m = self.tau_pi2;
                } else {
                    let start_b = (prev_byte + 1).min(cur_byte);
                    for r in start_b..=cur_byte {
                        s_m += surp_cpu[r];
                    }
                }
                prev_byte = cur_byte;
                accum2 += s_m;
                run_len2 += 1;

                let p2 = 1.0 / (1.0 + (-(accum2 - self.tau_pi2) / 2.0).exp());
                let want_fire = (m == 0) || (accum2 >= self.tau_pi2) || (run_len2 >= 6);
                if want_fire {
                    uncapped_fires += 1;
                    if k < m2 {
                        let s2_slot = s2_base + k;
                        sel_idx[s2_slot] = s1_slot as i32;
                        p_sel[s2_slot] = if k == 0 { 1.0 } else { p2.clamp(0.05, 0.995) };
                        if k > 0 {
                            for m_prev in s2_start..m {
                                pool_dst[s1_base + m_prev] = s2_slot as i32;
                            }
                        }
                        chunk_of_mid[s1_slot] = s2_slot as i32;
                        k += 1;
                        s2_start = m;
                    } else {
                        let active = s2_base + m2 - 1;
                        chunk_of_mid[s1_slot] = active as i32;
                    }
                    accum2 = 0.0;
                    run_len2 = 0;
                } else {
                    let active = s2_base + k.saturating_sub(1);
                    chunk_of_mid[s1_slot] = active as i32;
                }
            }
            let last_s1 = (s1_base + m1 - 1) as i32;
            for pad in k..m2 {
                sel_idx[s2_base + pad] = last_s1;
                p_sel[s2_base + pad] = 0.0;
            }
        }
        seq_offs.push(total2 as i32);
        if update_pi {
            let uncapped_rate = (uncapped_fires as f32) / (valid_m1_total.max(1) as f32);
            let target_rate = 0.95f32 * (m2 as f32) / (m1.max(1) as f32);
            let err = uncapped_rate - target_rate;
            self.tau_pi2 = (self.tau_pi2 * (1.0 + 0.15 * err) + 0.8 * err).clamp(1.0, 128.0);
            self.last_mean_chunk2_len = 1.0 / uncapped_rate.max(1e-3);
        }
        Stage2Route { sel_idx, p_sel, chunk_of_mid, pool_dst, seq_offs, m2 }
    }
}

const MAX_WORDS_IN_CLAUSE: usize = 16;

struct Micro2Route {
    sel_idx: Vec<i32>,
    p_sel: Vec<f32>,
    chunk_of_mid: Vec<i32>,
    pos_in_s2: Vec<usize>,
    pool_dst: Vec<i32>,
    pool2_dst: Vec<i32>,
    seq_offs: Vec<i32>,
    m2: usize,
}

/// J-Shaped 2nd-Stage Micro Hierarchy (`MicroX2` / `MicroX2+`):
/// - Encoder side (`M1` words, width `dl`): ultra-light 0-FFN `RMSNorm + Canon-4` (4-word ~17B causal receptive field, 0 attention!)
/// - Router (`M1 -> M2` clauses): 0-sync online Surprisal-LIF targeting `target_s2_bytes` (e.g. 24B) into 64-aligned Tensor-Core slots
/// - Optional `s2_mode > 0`: Ordered 2-Bin + Boundary Full-Rank Clause Pack (`w_pool2_up: [dt, 2*dl]`) + 4-Phase Unpack (`w_down: [4*dl, dt]`)
///   + Stateful Word Decoder (`s2_mode == 1`: `SWA(32)+KS+2d FFN`, `s2_mode == 2`: `DTPR-H Static QAKS+2d FFN`) curing the 24B intra-clause blind spot!
pub struct Micro2Stage {
    pub dl: usize,
    pub dt: usize,
    pub s2_mode: u8,
    pub target_s2_bytes: f32,
    pub tau_pi2: f32,
    pub last_mean_s2_bytes: f32,

    enc_norm: Buf,
    enc_canon: Buf,
    pool_norm: Buf,
    pool_scale: Buf,
    w_pool2_up: Buf,
    coarse_scale: Buf,
    word_pos_emb: Buf,
    dec_norm1: Buf,
    dec_canon: Buf,
    dec_norm2: Buf,
    dec_w1: Buf,
    dec_w2: Buf,
    word_block: Option<MesTrunkBlock>,

    g_enc_norm: Buf,
    g_enc_canon: Buf,
    g_pool_norm: Buf,
    g_pool_scale: Buf,
    g_w_pool2_up: Buf,
    g_coarse_scale: Buf,
    g_word_pos_emb: Buf,
    g_dec_norm1: Buf,
    g_dec_canon: Buf,
    g_dec_norm2: Buf,
    g_dec_w1: Buf,
    g_dec_w2: Buf,
    g_word_block: Option<MesTrunkGrads>,

    o_enc_norm: Opt1D,
    o_enc_canon: Opt1D,
    o_pool_norm: Opt1D,
    o_pool_scale: Opt1D,
    o_w_pool2_up: Opt2D,
    o_coarse_scale: Opt1D,
    o_word_pos_emb: Opt1D,
    o_dec_norm1: Opt1D,
    o_dec_canon: Opt1D,
    o_dec_norm2: Opt1D,
    o_dec_w1: Opt2D,
    o_dec_w2: Opt2D,
    o_word_block: Option<MesTrunkOpt>,
}

impl Micro2Stage {
    fn new(dl: usize, dt: usize, target_s2_bytes: f32, s2_mode: u8, use_nm: bool, rng: &mut Rng) -> Self {
        let mut canon_init = vec![0.0f32; 4 * dl];
        for c in 0..dl {
            canon_init[c] = 0.25;
            canon_init[dl + c] = 0.10;
        }
        let s = (2.0 / dl as f32).sqrt() * 0.5;
        let enc_norm = Buf::from_slice(&vec![1.0; dl]);
        let enc_canon = Buf::from_slice(&canon_init);
        let pool_norm = Buf::from_slice(&vec![1.0; dl]);
        let pool_scale = Buf::from_slice(&vec![0.50; dl]);
        let w_pool2_up = if s2_mode > 0 {
            rng.normal_buf(dt * (2 * dl), (1.0 / (2 * dl) as f32).sqrt() * 0.5)
        } else {
            Buf::zeros(1)
        };
        let coarse_scale = Buf::from_slice(&vec![0.50; dl]);
        let word_pos_emb = rng.normal_buf(MAX_WORDS_IN_CLAUSE * dl, 0.02);
        let dec_norm1 = Buf::from_slice(&vec![1.0; dl]);
        let dec_canon = Buf::from_slice(&canon_init);

        let (dec_norm2, dec_w1, dec_w2, o_dec_norm2, o_dec_w1, o_dec_w2, word_block, g_word_block, o_word_block) =
            if s2_mode > 0 {
                let h_w = (dl / 64).max(2);
                let (w_swa, w_dtpr) = if s2_mode == 2 { (0usize, 1u8) } else { (32usize, 0u8) };
                let wb = MesTrunkBlock::new(dl, h_w, w_swa, false, w_dtpr, 256, 0.70, 0, 0, false, 0, 2, rng);
                let gwb = MesTrunkGrads::new(&wb);
                let owb = MesTrunkOpt::new(&wb, use_nm);
                (
                    Buf::zeros(1),
                    Buf::zeros(1),
                    Buf::zeros(1),
                    Opt1D::new(1),
                    Opt2D::new(1, 1, false),
                    Opt2D::new(1, 1, false),
                    Some(wb),
                    Some(gwb),
                    Some(owb),
                )
            } else {
                let dn2 = Buf::from_slice(&vec![1.0; dl]);
                let dw1 = rng.normal_buf(2 * dl * dl, s);
                let dw2 = rng.normal_buf(dl * 2 * dl, s * 0.5);
                (
                    dn2,
                    dw1,
                    dw2,
                    Opt1D::new(dl),
                    Opt2D::new(2 * dl, dl, use_nm),
                    Opt2D::new(dl, 2 * dl, use_nm),
                    None,
                    None,
                    None,
                )
            };

        Self {
            dl,
            dt,
            s2_mode,
            target_s2_bytes,
            tau_pi2: (target_s2_bytes * 2.5).clamp(8.0, 160.0),
            last_mean_s2_bytes: target_s2_bytes,
            g_enc_norm: Buf::zeros(dl),
            g_enc_canon: Buf::zeros(4 * dl),
            g_pool_norm: Buf::zeros(dl),
            g_pool_scale: Buf::zeros(dl),
            g_w_pool2_up: Buf::zeros(w_pool2_up.len()),
            g_coarse_scale: Buf::zeros(dl),
            g_word_pos_emb: Buf::zeros(word_pos_emb.len()),
            g_dec_norm1: Buf::zeros(dl),
            g_dec_canon: Buf::zeros(4 * dl),
            g_dec_norm2: Buf::zeros(dec_norm2.len()),
            g_dec_w1: Buf::zeros(dec_w1.len()),
            g_dec_w2: Buf::zeros(dec_w2.len()),
            g_word_block,
            o_enc_norm: Opt1D::new(dl),
            o_enc_canon: Opt1D::new(4 * dl),
            o_pool_norm: Opt1D::new(dl),
            o_pool_scale: Opt1D::new(dl),
            o_w_pool2_up: if s2_mode > 0 { Opt2D::new(dt, 2 * dl, use_nm) } else { Opt2D::new(1, 1, false) },
            o_coarse_scale: Opt1D::new(dl),
            o_word_pos_emb: Opt1D::new(word_pos_emb.len()),
            o_dec_norm1: Opt1D::new(dl),
            o_dec_canon: Opt1D::new(4 * dl),
            o_dec_norm2,
            o_dec_w1,
            o_dec_w2,
            o_word_block,
            enc_norm, enc_canon, pool_norm, pool_scale, w_pool2_up, coarse_scale, word_pos_emb,
            dec_norm1, dec_canon, dec_norm2, dec_w1, dec_w2, word_block,
        }
    }

    fn num_params(&self) -> usize {
        let base = self.enc_norm.len() + self.enc_canon.len() + self.pool_norm.len()
            + (if self.s2_mode > 0 { self.w_pool2_up.len() } else { self.pool_scale.len() })
            + self.coarse_scale.len() + self.word_pos_emb.len()
            + self.dec_norm1.len() + self.dec_canon.len();
        if let Some(ref wb) = self.word_block {
            base + wb.num_params()
        } else {
            base + self.dec_norm2.len() + self.dec_w1.len() + self.dec_w2.len()
        }
    }

    fn zero_grad(&mut self) {
        self.g_enc_norm.zero_fill(); self.g_enc_canon.zero_fill();
        self.g_pool_norm.zero_fill(); self.g_pool_scale.zero_fill();
        self.g_w_pool2_up.zero_fill();
        self.g_coarse_scale.zero_fill(); self.g_word_pos_emb.zero_fill();
        self.g_dec_norm1.zero_fill(); self.g_dec_canon.zero_fill();
        self.g_dec_norm2.zero_fill(); self.g_dec_w1.zero_fill(); self.g_dec_w2.zero_fill();
        if let Some(ref mut gwb) = self.g_word_block { gwb.zero_fill(); }
    }

    fn push_grads<'a>(&'a self, all_g: &mut Vec<&'a Buf>) {
        all_g.extend([
            &self.g_enc_norm, &self.g_enc_canon, &self.g_pool_norm,
            &self.g_coarse_scale, &self.g_word_pos_emb,
            &self.g_dec_norm1, &self.g_dec_canon,
        ]);
        if self.s2_mode > 0 {
            all_g.push(&self.g_w_pool2_up);
        } else {
            all_g.push(&self.g_pool_scale);
        }
        if let (Some(ref wb), Some(ref g)) = (&self.word_block, &self.g_word_block) {
            if wb.dtpr_mode > 0 {
                all_g.extend([&g.norm1, &g.qkv_w, &g.ks_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
                if wb.dtpr_mode == 1 { all_g.push(&g.q_norm); } else { all_g.push(&g.gate_w); }
            } else {
                all_g.extend([
                    &g.norm1, &g.qkv_w, &g.q_norm, &g.k_norm, &g.v_res_alpha,
                    &g.ks_w, &g.gate_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2,
                ]);
            }
        } else {
            all_g.extend([&self.g_dec_norm2, &self.g_dec_w1, &self.g_dec_w2]);
        }
    }

    fn step_1d(&mut self, lr: f32, wd: f32, s: usize, eff: f32, skip_nm: bool) {
        self.o_enc_norm.step(&mut self.enc_norm, &self.g_enc_norm, lr, 0.0, s, eff);
        self.o_enc_canon.step(&mut self.enc_canon, &self.g_enc_canon, lr, 0.0, s, eff);
        self.o_pool_norm.step(&mut self.pool_norm, &self.g_pool_norm, lr, 0.0, s, eff);
        if self.s2_mode > 0 {
            self.o_w_pool2_up.step(&mut self.w_pool2_up, &self.g_w_pool2_up, lr, wd, s, eff);
        } else {
            self.o_pool_scale.step(&mut self.pool_scale, &self.g_pool_scale, lr, 0.0, s, eff);
        }
        self.o_coarse_scale.step(&mut self.coarse_scale, &self.g_coarse_scale, lr, 0.0, s, eff);
        self.o_word_pos_emb.step(&mut self.word_pos_emb, &self.g_word_pos_emb, lr * 2.0, 0.0, s, eff);
        self.o_dec_norm1.step(&mut self.dec_norm1, &self.g_dec_norm1, lr, 0.0, s, eff);
        self.o_dec_canon.step(&mut self.dec_canon, &self.g_dec_canon, lr, 0.0, s, eff);
        if let (Some(ref mut wb), Some(ref gwb), Some(ref mut owb)) =
            (&mut self.word_block, &self.g_word_block, &mut self.o_word_block)
        {
            owb.step(wb, gwb, lr, wd, s, eff, false);
        } else {
            self.o_dec_norm2.step(&mut self.dec_norm2, &self.g_dec_norm2, lr, 0.0, s, eff);
            if !(skip_nm && self.o_dec_w1.use_normuon) {
                self.o_dec_w1.step(&mut self.dec_w1, &self.g_dec_w1, lr, wd, s, eff);
            }
            if !(skip_nm && self.o_dec_w2.use_normuon) {
                self.o_dec_w2.step(&mut self.dec_w2, &self.g_dec_w2, lr, wd, s, eff);
            }
        }
    }

    fn run_router(
        &mut self, surp_cpu: &[f32], s1_sel_idx: &[i32], s1_p_sel: &[f32],
        batch: usize, seq_len: usize, m1: usize, update_pi: bool,
    ) -> Micro2Route {
        let m2 = compute_m_max(seq_len, self.target_s2_bytes).min(m1);
        let total1 = batch * m1;
        let total2 = batch * m2;
        let mut sel_idx = vec![0i32; total2];
        let mut p_sel = vec![0.0f32; total2];
        let mut chunk_of_mid = vec![0i32; total1];
        let mut pos_in_s2 = vec![0usize; total1];
        let mut pool_dst = vec![total2 as i32; total1];
        let mut pool2_dst = vec![(2 * total2) as i32; total1];
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut uncapped_fires = 0usize;

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let s1_base = bi * m1;
            let s2_base = bi * m2;
            seq_offs.push(s2_base as i32);

            let mut k = 0usize;
            let mut accum2 = 0.0f32;
            let mut run_len2 = 0usize;
            let mut s2_start = 0usize;
            let mut prev_byte = row_base;

            for m in 0..m1 {
                let s1_slot = s1_base + m;
                let is_pad = m > 0 && s1_p_sel[s1_slot] == 0.0;
                if is_pad {
                    let active = s2_base + k.saturating_sub(1);
                    chunk_of_mid[s1_slot] = active as i32;
                    pos_in_s2[s1_slot] = 0;
                    continue;
                }
                let cur_byte = s1_sel_idx[s1_slot] as usize;
                let s_m = if m == 0 {
                    self.tau_pi2
                } else {
                    let start_b = (prev_byte + 1).min(cur_byte);
                    let mut sm = 0.0f32;
                    for r in start_b..=cur_byte { sm += surp_cpu[r]; }
                    sm
                };
                prev_byte = cur_byte;
                accum2 += s_m;
                run_len2 += 1;

                let p2 = 1.0 / (1.0 + (-(accum2 - self.tau_pi2) / 2.5).exp());
                let want_fire = (m == 0) || (accum2 >= self.tau_pi2) || (run_len2 >= (MAX_WORDS_IN_CLAUSE - 1));
                if want_fire {
                    uncapped_fires += 1;
                    if k < m2 {
                        let s2_slot = s2_base + k;
                        sel_idx[s2_slot] = s1_slot as i32;
                        p_sel[s2_slot] = if k == 0 { 1.0 } else { p2.clamp(0.05, 0.995) };
                        if k > 0 {
                            let span_w = m - s2_start;
                            let split_m = s2_start + (span_w + 1) / 2;
                            for m_prev in s2_start..m {
                                pool_dst[s1_base + m_prev] = s2_slot as i32;
                                let bin = if m_prev < split_m { 0 } else { 1 };
                                pool2_dst[s1_base + m_prev] = (2 * s2_slot + bin) as i32;
                            }
                        }
                        chunk_of_mid[s1_slot] = s2_slot as i32;
                        pos_in_s2[s1_slot] = 0;
                        k += 1;
                        s2_start = m;
                    } else {
                        let active = s2_base + m2 - 1;
                        chunk_of_mid[s1_slot] = active as i32;
                        pos_in_s2[s1_slot] = (m - s2_start).min(MAX_WORDS_IN_CLAUSE - 1);
                    }
                    accum2 = 0.0;
                    run_len2 = 0;
                } else {
                    let active = s2_base + k.saturating_sub(1);
                    chunk_of_mid[s1_slot] = active as i32;
                    pos_in_s2[s1_slot] = run_len2.min(MAX_WORDS_IN_CLAUSE - 1);
                }
            }
            let last_s1 = (s1_base + m1 - 1) as i32;
            for pad in k..m2 {
                sel_idx[s2_base + pad] = last_s1;
                p_sel[s2_base + pad] = 0.0;
            }
        }
        seq_offs.push(total2 as i32);
        if update_pi {
            let uncapped_byte_rate = (uncapped_fires as f32) / ((batch * seq_len).max(1) as f32);
            let cap_rate2 = 0.95f32 * (m2 as f32) / (seq_len.max(1) as f32);
            let target_rate2 = (1.0f32 / self.target_s2_bytes.max(2.0)).min(cap_rate2);
            let err2 = uncapped_byte_rate - target_rate2;
            self.tau_pi2 = (self.tau_pi2 * (1.0 + 0.20 * err2) + 2.0 * err2).clamp(2.0, 256.0);
            self.last_mean_s2_bytes = 1.0 / uncapped_byte_rate.max(1e-4);
        }
        Micro2Route { sel_idx, p_sel, chunk_of_mid, pos_in_s2, pool_dst, pool2_dst, seq_offs, m2 }
    }
}

// =============================================================================
// 3. GaloisHNetTrainer (v2..v10 Full End-to-End Trainer)
// =============================================================================

pub struct GaloisHNetTrainer {
    #[allow(dead_code)]
    pub cfg: ModelConfig,
    pub v10: HNetV10Cfg,
    pub d_local: usize,
    pub d_trunk: usize,
    pub stage2: Option<Stage2Unet>,
    pub micro2: Option<Micro2Stage>,
    pub engram_n_slots: usize,
    pub engram_hd: usize,
    pub span_n_slots: usize,
    pub span_hd: usize,
    pub tau_pi: f32,
    pub last_mean_chunk_len: f32,
    pub tau_pi_mod: f32,
    pub last_mean_mod_len: f32,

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

    // Zero-Drop Strictly Causal Chunk Mean-Pool / Phasor-VSA Superposition
    pool_norm: Buf,         // [d_local]
    pool_scale: Buf,        // [d_local]
    phasor_omega: Buf,      // [d_local / 2] learnable complex FHRR frequencies

    w_up: Buf,              // [d_trunk, d_local]
    w_pool_up: Buf,         // [d_trunk, 2 * d_local] when phase_enc_k == 2
    trunk_blocks: Vec<MesTrunkBlock>,
    mod_pool_norm: Buf,     // [d_trunk] when causal_mod_mid
    mod_pool_scale: Buf,    // [d_trunk] when causal_mod_mid
    mod_coarse_scale: Buf,  // [d_trunk] when causal_mod_mid
    w_down: Buf,            // [phase_dec_k.max(1) * d_local, d_trunk]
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
    g_phasor_omega: Buf,
    g_w_up: Buf,
    g_w_pool_up: Buf,
    g_trunk: Vec<MesTrunkGrads>,
    g_mod_pool_norm: Buf,
    g_mod_pool_scale: Buf,
    g_mod_coarse_scale: Buf,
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
    o_phasor_omega: Opt1D,
    o_w_up: Opt2D,
    o_w_pool_up: Opt2D,
    o_trunk: Vec<MesTrunkOpt>,
    o_mod_pool_norm: Opt1D,
    o_mod_pool_scale: Opt1D,
    o_mod_coarse_scale: Opt1D,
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
        Self::new_v10(cfg, seed, HNetV10Cfg::v9())
    }

    pub fn new_v10(cfg: ModelConfig, seed: u64, v10: HNetV10Cfg) -> Self {
        let mut rng = Rng::new(seed);
        let d_trunk = cfg.dim;
        // U-Net width-widening: allow narrower byte-level local encoder/decoder (d_local < d_trunk)
        let d_local = if v10.d_local_override > 0 { v10.d_local_override } else { d_trunk };
        let h_local = (d_local / 64).max(2);
        let use_nm = cfg.use_normuon;

        // O(1) Lexical Memory matching BPE's ~40% lookup-table param share (default: 16.78M + 1.05M = 17.83M)
        let engram_n_slots = 131072usize;
        let engram_hd = if v10.engram_hd > 0 { v10.engram_hd } else { 32usize };
        let eg_in = 4 * engram_hd;

        let span_n_slots = if v10.span_n_slots > 0 { v10.span_n_slots } else { 16384usize };
        let span_hd = if v10.span_hd > 0 { v10.span_hd } else { 32usize };
        let span_in = 2 * span_hd;

        let tok_emb = rng.normal_buf(256 * d_local, 0.02);
        let engram_tables: Vec<Buf> = (0..4).map(|_| rng.normal_buf(engram_n_slots * engram_hd, 0.02)).collect();
        // Encoder uses swa_window=0 (O(T) Canon-4 + [optional 2d FFN] + 4-head 6-byte Engram -> zero T=1024 attention cost!)
        let enc_blocks: Vec<LocalBlock> = (0..1)
            .map(|_| LocalBlock::new(d_local, h_local, 0, eg_in, v10.monarch_groups, v10.monarch_local_hg, v10.enc_no_ffn, &mut rng))
            .collect();

        let aux_norm = Buf::from_slice(&vec![1.0; d_local]);
        let w_aux = rng.normal_buf(256 * d_local, 0.02);

        let span_tables: Vec<Buf> = (0..2).map(|_| rng.normal_buf(span_n_slots * span_hd, 0.02)).collect();
        let span_out_dim = if v10.micro_s2_bytes > 0.0 { d_local } else { d_trunk };
        let w_span_proj = rng.normal_buf(span_out_dim * span_in, (1.0 / span_in as f32).sqrt() * 0.5);
        let span_gate = Buf::from_slice(&vec![0.25; span_out_dim]);

        let pool_norm = Buf::from_slice(&vec![1.0; d_local]);
        let pool_scale = Buf::from_slice(&vec![0.50; d_local]);
        let half = d_local / 2;
        let mut omega_init = vec![0.0f32; half];
        for j in 0..half {
            let frac = (j as f32) / ((half - 1).max(1) as f32);
            omega_init[j] = std::f32::consts::PI * 50.0f32.powf(-frac);
        }
        let phasor_omega = Buf::from_slice(&omega_init);

        let skip_bridge = v10.skip_bridge_proj && d_local == d_trunk;
        let p_dec = v10.phase_dec_k.max(1);
        let use_pool2 = v10.phase_enc_k == 2;
        let w_up = if skip_bridge { Buf::zeros(1) } else { rng.normal_buf(d_trunk * d_local, (1.0 / d_local as f32).sqrt()) };
        let w_pool_up = if use_pool2 { rng.normal_buf(d_trunk * (2 * d_local), (1.0 / (2 * d_local) as f32).sqrt() * 0.5) } else { Buf::zeros(1) };
        let w_down = if skip_bridge && p_dec == 1 { Buf::zeros(1) } else { rng.normal_buf((p_dec * d_local) * d_trunk, (1.0 / d_trunk as f32).sqrt() * 0.5) };
        let coarse_scale = Buf::from_slice(&vec![0.5; d_local]);
        let chunk_pos_cap = if v10.target_chunk_bytes > 6.0 { 64usize } else { MAX_CHUNK_BYTES };
        let chunk_pos_emb = rng.normal_buf(chunk_pos_cap * d_local, 0.02);

        let n_trunk = cfg.n_layers.max(1);
        let use_mod = v10.causal_mod_mid && n_trunk >= 3;
        let mod_pool_norm = if use_mod { Buf::from_slice(&vec![1.0; d_trunk]) } else { Buf::zeros(1) };
        let mod_pool_scale = if use_mod { Buf::from_slice(&vec![0.50; d_trunk]) } else { Buf::zeros(1) };
        let mod_coarse_scale = if use_mod { Buf::from_slice(&vec![0.50; d_trunk]) } else { Buf::zeros(1) };

        let trunk_swa = cfg.swa_window.unwrap_or(0); // 0 = Full Causal FA2 (fastest for m_max <= 512); >0 = SWA + 1/4 MES-KV or SWA + DTPR-H
        let mut trunk_blocks = Vec::with_capacity(n_trunk);
        let dtpr_l = n_trunk / 2;
        for l in 0..n_trunk {
            let l_dtpr = if v10.dtpr_qaks_mode > 0 && l == dtpr_l { v10.dtpr_qaks_mode } else { 0 };
            let use_mes = l_dtpr == 0 && v10.dtpr_qaks_mode == 0 && trunk_swa > 0 && ((l + 1) % 4 == 0);
            trunk_blocks.push(MesTrunkBlock::new(
                d_trunk, cfg.n_heads, trunk_swa, use_mes, l_dtpr, 256, 0.70,
                v10.monarch_groups, v10.monarch_trunk_hg, v10.monarch_out_proj, v10.moe_experts, v10.trunk_ffn_mult, &mut rng,
            ));
        }

        // Pure O(T) Conv (+ optional SWA) Local Decoder (Canon-4 + 2d FFN + Engram)
        let n_dec = v10.n_dec_layers.max(1);
        let dec_blocks: Vec<LocalBlock> = (0..n_dec)
            .map(|_| LocalBlock::new(d_local, h_local, v10.dec_swa_window, eg_in, v10.monarch_groups, v10.monarch_local_hg, false, &mut rng))
            .collect();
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
        let g_phasor_omega = Buf::zeros(phasor_omega.len());
        let g_w_up = Buf::zeros(w_up.len());
        let g_w_pool_up = Buf::zeros(w_pool_up.len());
        let g_trunk: Vec<MesTrunkGrads> = trunk_blocks.iter().map(MesTrunkGrads::new).collect();
        let g_mod_pool_norm = Buf::zeros(mod_pool_norm.len());
        let g_mod_pool_scale = Buf::zeros(mod_pool_scale.len());
        let g_mod_coarse_scale = Buf::zeros(mod_coarse_scale.len());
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
        let o_w_span_proj = Opt2D::new(span_out_dim, span_in, use_nm);
        let o_span_gate = Opt1D::new(span_out_dim);
        let o_pool_norm = Opt1D::new(d_local);
        let o_pool_scale = Opt1D::new(d_local);
        let o_phasor_omega = Opt1D::new(phasor_omega.len());
        let o_w_up = if skip_bridge { Opt2D::new(1, 1, false) } else { Opt2D::new(d_trunk, d_local, use_nm) };
        let o_w_pool_up = if use_pool2 { Opt2D::new(d_trunk, 2 * d_local, use_nm) } else { Opt2D::new(1, 1, false) };
        let o_trunk: Vec<MesTrunkOpt> = trunk_blocks.iter().map(|b| MesTrunkOpt::new(b, use_nm)).collect();
        let o_mod_pool_norm = Opt1D::new(mod_pool_norm.len());
        let o_mod_pool_scale = Opt1D::new(mod_pool_scale.len());
        let o_mod_coarse_scale = Opt1D::new(mod_coarse_scale.len());
        let o_w_down = if skip_bridge && p_dec == 1 { Opt2D::new(1, 1, false) } else { Opt2D::new(p_dec * d_local, d_trunk, use_nm) };
        let o_coarse_scale = Opt1D::new(d_local);
        let o_chunk_pos_emb = Opt1D::new(chunk_pos_emb.len());
        let o_dec: Vec<LocalOpt> = dec_blocks.iter().map(|b| LocalOpt::new(b, use_nm)).collect();
        let o_out_engram_proj = Opt2D::new(d_local, eg_in, use_nm);
        let o_out_engram_gate = Opt1D::new(d_local);
        let o_norm_f = Opt1D::new(d_local);
        let o_lm_head = Opt2D::new(256, d_local, false);

        let stage2 = if v10.d_coarse_override > 0 {
            let n_c = v10.n_coarse_layers.max(1);
            let h_c = if v10.coarse_heads > 0 { v10.coarse_heads } else { (v10.d_coarse_override / 64).max(2) };
            Some(Stage2Unet::new(d_trunk, cfg.n_heads, v10.d_coarse_override, h_c, n_c, trunk_swa, v10, use_nm, &mut rng))
        } else {
            None
        };
        let micro2 = if v10.micro_s2_bytes > 0.0 {
            Some(Micro2Stage::new(d_local, d_trunk, v10.micro_s2_bytes, v10.micro_s2_mode, use_nm, &mut rng))
        } else {
            None
        };

        Self {
            cfg, v10, d_local, d_trunk, stage2, micro2, engram_n_slots, engram_hd, span_n_slots, span_hd,
            tau_pi: if v10.target_chunk_bytes > 0.0 { (v10.target_chunk_bytes * 2.8).clamp(4.0, 90.0) } else { 11.0 },
            last_mean_chunk_len: if v10.target_chunk_bytes > 0.0 { v10.target_chunk_bytes } else { 3.1 },
            tau_pi_mod: 20.0,
            last_mean_mod_len: 2.0,
            tok_emb, engram_tables, enc_blocks, aux_norm, w_aux,
            span_tables, w_span_proj, span_gate, pool_norm, pool_scale, phasor_omega,
            w_up, w_pool_up, trunk_blocks, mod_pool_norm, mod_pool_scale, mod_coarse_scale,
            w_down, coarse_scale, chunk_pos_emb,
            dec_blocks, out_engram_proj, out_engram_gate, norm_f, lm_head,
            g_emb, g_engram_tables, g_enc, g_aux_norm, g_w_aux,
            g_span_tables, g_w_span_proj, g_span_gate, g_pool_norm, g_pool_scale, g_phasor_omega,
            g_w_up, g_w_pool_up, g_trunk, g_mod_pool_norm, g_mod_pool_scale, g_mod_coarse_scale,
            g_w_down, g_coarse_scale, g_chunk_pos_emb,
            g_dec, g_out_engram_proj, g_out_engram_gate, g_norm_f, g_lm_head,
            step: 0,
            o_emb, o_engram, o_enc, o_aux_norm, o_w_aux,
            o_span, o_w_span_proj, o_span_gate, o_pool_norm, o_pool_scale, o_phasor_omega,
            o_w_up, o_w_pool_up, o_trunk, o_mod_pool_norm, o_mod_pool_scale, o_mod_coarse_scale,
            o_w_down, o_coarse_scale, o_chunk_pos_emb,
            o_dec, o_out_engram_proj, o_out_engram_gate, o_norm_f, o_lm_head,
        }
    }

    pub fn num_params(&self) -> usize {
        let skip_bridge = self.v10.skip_bridge_proj && self.d_local == self.d_trunk;
        let p_dec = self.v10.phase_dec_k.max(1);
        let use_pool2 = self.v10.phase_enc_k == 2;
        let use_mod = self.v10.causal_mod_mid && self.trunk_blocks.len() >= 3;
        let mut n = self.tok_emb.len() + self.aux_norm.len() + self.w_aux.len()
            + self.w_span_proj.len() + self.span_gate.len() + self.pool_norm.len()
            + (if use_pool2 { self.w_pool_up.len() } else { self.pool_scale.len() })
            + (if self.v10.use_phasor { self.phasor_omega.len() } else { 0 })
            + (if skip_bridge { 0 } else { self.w_up.len() })
            + (if skip_bridge && p_dec == 1 { 0 } else { self.w_down.len() })
            + (if use_mod { self.mod_pool_norm.len() + self.mod_pool_scale.len() + self.mod_coarse_scale.len() } else { 0 })
            + self.coarse_scale.len() + self.chunk_pos_emb.len()
            + self.out_engram_proj.len() + self.out_engram_gate.len() + self.norm_f.len() + self.lm_head.len();
        for t in &self.engram_tables { n += t.len(); }
        for t in &self.span_tables { n += t.len(); }
        for b in &self.enc_blocks { n += b.num_params(); }
        for b in &self.trunk_blocks { n += b.num_params(); }
        if let Some(s2) = &self.stage2 { n += s2.num_params(); }
        if let Some(m2) = &self.micro2 { n += m2.num_params(); }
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
        self.g_phasor_omega.zero_fill();
        self.g_w_up.zero_fill();
        self.g_w_pool_up.zero_fill();
        for g in &mut self.g_trunk { g.zero_fill(); }
        self.g_mod_pool_norm.zero_fill();
        self.g_mod_pool_scale.zero_fill();
        self.g_mod_coarse_scale.zero_fill();
        if let Some(s2) = &mut self.stage2 { s2.zero_grad(); }
        if let Some(m2) = &mut self.micro2 { m2.zero_grad(); }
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
        let (x_plus_ffn, ffn_z, ffn_u, ffn_a, ffn_bf16) = if b.no_ffn {
            (clone_buf(&x1), None, Buf::zeros(1), None, false)
        } else if b.monarch_g > 0 {
            let mut x_pf = clone_buf(&x1);
            let (z_bf, u_bf) = backend::monarch_ffn_fwd_bf16(&h2, &b.w1, &b.w2, &mut x_pf, rows, d, b.monarch_g, b.monarch_hg);
            (x_pf, Some(z_bf), u_bf, None, true)
        } else if backend::is_fast_gemm() && (rows * d * 2 * d) >= 4_000_000 && (rows * 2 * d) % 2 == 0 {
            let mut x_pf = clone_buf(&x1);
            let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut x_pf, rows, d, 2 * d);
            (x_pf, None, u_bf, None, true)
        } else {
            let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
            let a = backend::relu2(&u);
            let out = backend::linear(&a, &b.w2, rows, 2 * d, d);
            (backend::axpy(&x1, &out, 1.0), None, u, Some(a), false)
        };

        let e_proj = backend::linear(eraw, &b.engram_proj, rows, b.eg_in, d);
        let x_out = backend::ctx_gate_add_fwd(&x_plus_ffn, &h2, &e_proj, &b.engram_gate, rows, d);

        let tape = LocalTape {
            x_in: clone_buf(x), h1, q_raw, k_raw, v, q_rope, k_rope, o_swa, lse_swa,
            x1, h2, ffn_z, ffn_u, ffn_a, ffn_bf16, e_proj, batch, seq_len,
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
        let dh2 = if b.no_ffn {
            dh2_eg
        } else {
            let dh2_ffn = if b.monarch_g > 0 {
                backend::monarch_ffn_bwd_bf16(
                    dout, t.ffn_z.as_ref().unwrap(), &t.ffn_u, &b.w1, &b.w2,
                    &mut g.w1, &mut g.w2, rows, d, b.monarch_g, b.monarch_hg,
                )
            } else if t.ffn_bf16 {
                backend::ffn_relu2_bwd_bf16(dout, &t.h2, &t.ffn_u, &b.w1, &b.w2, &mut g.w1, &mut g.w2, rows, d, 2 * d)
            } else {
                let da = backend::linear_backward(dout, t.ffn_a.as_ref().unwrap(), &b.w2, &mut g.w2, rows, 2 * d, d);
                let du = backend::relu2_backward(&t.ffn_u, &da);
                backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 2 * d)
            };
            backend::axpy(&dh2_ffn, &dh2_eg, 1.0)
        };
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

    fn fwd_trunk(b: &mut MesTrunkBlock, x: &Buf, batch: usize, seq_len: usize, v_first: Option<&Buf>, update_bias: bool) -> (Buf, MesTrunkTape, Buf) {
        let rows = batch * seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);

        let (
            q_raw, k_raw, v_raw, v_eff, q_n, k_n, ks_logit, k_ks, q_rope, k_rope,
            o_swa, lse_swa, beta_logit, mes_tape, o_mes, lse_mes, g_swa, g_mes, attn_comb, attn_z,
            dtpr, x1, vr_ret,
        ) = if b.dtpr_mode > 0 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let proj = backend::linear(&h1, &b.qkv_w, rows, d, 5 * d_tpr);
            let gates_raw = backend::linear(&h1, &b.ks_w, rows, d, 2 * h_tpr);
            let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta) =
                backend::tpr_prep_fwd(&proj, &gates_raw, rows, h_tpr, 1, 0);
            let (r1_sh, r1_sh_inv, gv1) = if b.dtpr_mode == 2 {
                let g1 = backend::linear(&h1, &b.gate_w, rows, d, 2 * h_tpr);
                let (k1s, k1i) = backend::qaks_swiglu_fwd(&r1, &q1, &g1, None, batch, seq_len, h_tpr);
                (k1s, k1i, Some(g1))
            } else {
                let (k1s, k1i) = backend::qaks_shift_fwd(&r1, &q1, &b.q_norm, batch, seq_len, h_tpr);
                (k1s, k1i, None)
            };
            let (y_out, s_ckpt) = backend::tri_delta_tpr_fwd(&r1_sh, &r2, &q1, &q2, &f, &gamma, &beta, batch, seq_len, h_tpr);
            let attn_out = backend::linear(&y_out, &b.out_proj_w, rows, d_tpr, d);
            let x1_d = backend::axpy(x, &attn_out, 1.0);
            let sub = DtprSubTape {
                r1, r1_inv, r2, r2_inv, r1_sh, r1_sh_inv, gv1, q1, q1_inv, q2, q2_inv,
                f, gamma, beta, s_ckpt, y_out,
            };
            (
                Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1),
                Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1), Buf::zeros(1),
                None, None, None, None, Buf::zeros(1), None, Buf::zeros(1), None,
                Some(sub), x1_d, Buf::zeros(1),
            )
        } else {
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

            let (x1, attn_z) = if b.monarch_out_proj {
                let mut x1_out = clone_buf(x);
                let az = backend::monarch_linear_fwd_bf16(&attn_comb, &b.out_proj_w, &mut x1_out, rows, d, b.monarch_g);
                (x1_out, Some(az))
            } else {
                let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
                (backend::axpy(x, &attn_out, 1.0), None)
            };
            (
                q_raw, k_raw, v_raw, v_eff, q_n, k_n, ks_logit, k_ks, q_rope, k_rope,
                o_swa, lse_swa, beta_logit, mes_tape, o_mes, lse_mes, g_swa, g_mes, attn_comb, attn_z,
                None, x1, vr_ret,
            )
        };

        let fm = b.ffn_mult;
        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let (x_out, ffn_z, ffn_u, ffn_a, ffn_bf16, moe_tape) = if b.moe_e > 0 {
            let mut xo = clone_buf(&x1);
            let mt = backend::hmon_moe_ffn_fwd_bf16(
                &h2, &b.w1, &b.w2, &b.moe_wr, &mut b.moe_br, &mut xo,
                rows, d, b.monarch_g, b.moe_e, b.monarch_hg, update_bias,
            );
            (xo, None, Buf::zeros(1), None, true, Some(mt))
        } else if b.monarch_g > 0 {
            let mut xo = clone_buf(&x1);
            let (z_bf, u_bf) = backend::monarch_ffn_fwd_bf16(&h2, &b.w1, &b.w2, &mut xo, rows, d, b.monarch_g, b.monarch_hg);
            (xo, Some(z_bf), u_bf, None, true, None)
        } else if backend::is_fast_gemm() && (rows * d * fm * d) >= 4_000_000 && (rows * fm * d) % 2 == 0 {
            let mut xo = clone_buf(&x1);
            let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut xo, rows, d, fm * d);
            (xo, None, u_bf, None, true, None)
        } else {
            let u = backend::linear(&h2, &b.w1, rows, d, fm * d);
            let a = backend::relu2(&u);
            let out = backend::linear(&a, &b.w2, rows, fm * d, d);
            (backend::axpy(&x1, &out, 1.0), None, u, Some(a), false, None)
        };

        let tape = MesTrunkTape {
            x_in: clone_buf(x), h1, q_raw, k_raw, v_raw, v_eff, q_n, k_n,
            ks_logit, k_ks, q_rope, k_rope, o_swa, lse_swa,
            beta_logit, mes_tape, o_mes, lse_mes, g_swa, g_mes, attn_comb, attn_z,
            dtpr, x1, h2, ffn_z, ffn_u, ffn_a, ffn_bf16, moe_tape, batch, seq_len,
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

        let fm = b.ffn_mult;
        // FFN backward
        let dh2 = if b.moe_e > 0 {
            backend::hmon_moe_ffn_bwd_bf16(
                dout, t.moe_tape.as_ref().unwrap(), &b.w1, &b.w2, &b.moe_wr,
                &mut g.w1, &mut g.w2, &mut g.moe_wr,
                rows, d, b.monarch_g, b.moe_e, b.monarch_hg,
            )
        } else if b.monarch_g > 0 {
            backend::monarch_ffn_bwd_bf16(
                dout, t.ffn_z.as_ref().unwrap(), &t.ffn_u, &b.w1, &b.w2,
                &mut g.w1, &mut g.w2, rows, d, b.monarch_g, b.monarch_hg,
            )
        } else if t.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(dout, &t.h2, &t.ffn_u, &b.w1, &b.w2, &mut g.w1, &mut g.w2, rows, d, fm * d)
        } else {
            let da = backend::linear_backward(dout, t.ffn_a.as_ref().unwrap(), &b.w2, &mut g.w2, rows, fm * d, d);
            let du = backend::relu2_backward(&t.ffn_u, &da);
            backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, fm * d)
        };
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        if b.dtpr_mode > 0 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let dt = t.dtpr.as_ref().unwrap();
            let dy_out = backend::linear_backward(&dx1, &dt.y_out, &b.out_proj_w, &mut g.out_proj_w, rows, d_tpr, d);
            let (dr1_eff, dr2_n, mut dq1_n, dq2_n, df, dgam, dbet) = backend::tri_delta_tpr_bwd(
                &dt.r1_sh, &dt.r2, &dt.q1, &dt.q2, &dt.f, &dt.gamma, &dt.beta, &dt.s_ckpt,
                &dy_out, t.batch, t.seq_len, h_tpr,
            );
            let (dr1_n, dgv1_opt) = if b.dtpr_mode == 2 {
                let (dk, dgv) = backend::qaks_swiglu_bwd_accum(
                    &dt.r1, &dt.q1, &dt.r1_sh, &dt.r1_sh_inv, dt.gv1.as_ref().unwrap(), None,
                    &dr1_eff, &mut dq1_n, None, t.batch, t.seq_len, h_tpr,
                );
                (dk, Some(dgv))
            } else {
                let dk = backend::qaks_shift_bwd_accum(
                    &dt.r1, &dt.q1, &dt.r1_sh, &dt.r1_sh_inv, &b.q_norm,
                    &dr1_eff, &mut dq1_n, &mut g.q_norm, t.batch, t.seq_len, h_tpr,
                );
                (dk, None)
            };
            let (dproj, dgates) = backend::tpr_prep_bwd(
                &dt.r1, &dt.r1_inv, &dt.r2, &dt.r2_inv, &dt.q1, &dt.q1_inv, &dt.q2, &dt.q2_inv,
                &dt.gamma, &dt.beta, &dr1_n, &dr2_n, &dq1_n, &dq2_n, &df, &dgam, &dbet,
                rows, h_tpr, 1, 0,
            );
            let dh_proj = backend::linear_backward(&dproj, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 5 * d_tpr);
            let dh_g = backend::linear_backward(&dgates, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, 2 * h_tpr);
            let mut dh1 = backend::axpy(&dh_proj, &dh_g, 1.0);
            if let Some(ref dgv1) = dgv1_opt {
                let dh_q = backend::linear_backward(dgv1, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, 2 * h_tpr);
                dh1 = backend::axpy(&dh1, &dh_q, 1.0);
            }
            let dx_attn = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
            return backend::axpy(&dx1, &dx_attn, 1.0);
        }

        // Attention backward
        let d_comb = if b.monarch_out_proj {
            backend::monarch_linear_bwd_bf16(&dx1, t.attn_z.as_ref().unwrap(), &b.out_proj_w, &mut g.out_proj_w, rows, d, b.monarch_g)
        } else {
            backend::linear_backward(&dx1, &t.attn_comb, &b.out_proj_w, &mut g.out_proj_w, rows, d, d)
        };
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
    /// Also builds `pool_dst` / `span_start..span_end` / `dec_start..dec_end` / `phasor_pos`.
    fn run_surprisal_lif_router(
        &self,
        tokens: &[usize],
        surp_cpu: &[f32],
        batch: usize,
        seq_len: usize,
        m_max: usize,
    ) -> (Vec<i32>, Vec<f32>, Vec<i32>, Vec<usize>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, f32) {
        let total_slots = batch * m_max;
        let rows = batch * seq_len;
        let use_pool2 = self.v10.phase_enc_k == 2;
        let pool_sink = if use_pool2 { 2 * total_slots } else { total_slots };
        let mut sel_idx = vec![0i32; total_slots];
        let mut p_sel = vec![0.0f32; total_slots];
        let mut chunk_of_tok = vec![0i32; rows];
        let mut chunk_pos = vec![0usize; rows];
        let mut phasor_pos = vec![0i32; rows];
        let mut pool_dst = vec![pool_sink as i32; rows]; // default sink row
        let mut span_start = vec![0i32; total_slots];
        let mut span_end = vec![0i32; total_slots];
        let mut dec_start = vec![0i32; total_slots];
        let mut dec_end = vec![0i32; total_slots];
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut span_h0 = vec![0i32; total_slots];
        let mut span_h1 = vec![0i32; total_slots];
        let mut uncapped_fires = 0usize;
        let pos_cap = (self.chunk_pos_emb.len() / self.d_local.max(1)).max(MAX_CHUNK_BYTES);
        let max_chunk_len = if self.v10.target_chunk_bytes > 6.0 {
            ((self.v10.target_chunk_bytes * 2.5).ceil() as usize).clamp(24, pos_cap)
        } else if self.v10.target_chunk_bytes > 4.0 {
            24
        } else {
            MAX_CHUNK_BYTES
        };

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

                let want_fire = (t == 0) || (accum >= self.tau_pi) || (run_len >= max_chunk_len);
                if want_fire {
                    uncapped_fires += 1;
                    if m < m_max {
                        let slot = slot_base + m;
                        sel_idx[slot] = row as i32;
                        p_sel[slot] = if m == 0 { 1.0 } else { p_t.clamp(0.05, 0.995) };
                        if m > 0 {
                            let start_r = row_base + chunk_start;
                            dec_end[slot - 1] = row as i32;
                            span_start[slot] = start_r as i32;
                            span_end[slot] = row as i32;
                            if use_pool2 {
                                let len_prev = row - start_r;
                                let split_r = start_r + (len_prev + 1) / 2;
                                for r_prev in start_r..split_r {
                                    pool_dst[r_prev] = (2 * slot) as i32;
                                }
                                for r_prev in split_r..row {
                                    pool_dst[r_prev] = (2 * slot + 1) as i32;
                                }
                            } else {
                                for r_prev in start_r..row {
                                    pool_dst[r_prev] = slot as i32;
                                }
                            }
                        }
                        dec_start[slot] = row as i32;
                        let (sh0, sh1) = hash_span_2head(&tokens[row_base + chunk_start..=row], self.span_n_slots);
                        span_h0[slot] = sh0;
                        span_h1[slot] = sh1;
                        chunk_of_tok[row] = slot as i32;
                        chunk_pos[row] = 0;
                        phasor_pos[row] = 0;
                        m += 1;
                        chunk_start = t;
                    } else {
                        let active = slot_base + m_max - 1;
                        chunk_of_tok[row] = active as i32;
                        chunk_pos[row] = (t - chunk_start).min(pos_cap - 1);
                        phasor_pos[row] = (row as i32) - dec_start[active];
                    }
                    accum = 0.0;
                    run_len = 0;
                } else {
                    let active = slot_base + m.saturating_sub(1);
                    chunk_of_tok[row] = active as i32;
                    chunk_pos[row] = (t - chunk_start).min(pos_cap - 1);
                    phasor_pos[row] = (row as i32) - dec_start[active];
                }
            }
            if m > 0 {
                dec_end[slot_base + m - 1] = (row_base + seq_len) as i32;
            }
            let last_tok = (row_base + seq_len - 1) as i32;
            for pad in m..m_max {
                sel_idx[slot_base + pad] = last_tok;
                p_sel[slot_base + pad] = 0.0;
            }
        }
        seq_offs.push(total_slots as i32);
        let uncapped_rate = (uncapped_fires as f32) / (rows.max(1) as f32);
        (sel_idx, p_sel, chunk_of_tok, chunk_pos, phasor_pos, pool_dst, span_start, span_end, dec_start, dec_end, seq_offs, span_h0, span_h1, uncapped_rate)
    }

    /// 64-aligned strictly-causal online LIF super-chunk router for Zero-Bridge Same-Width MoD.
    fn run_same_width_mod_router(
        &mut self, surp_cpu: &[f32], s1_sel_idx: &[i32], s1_p_sel: &[f32],
        batch: usize, seq_len: usize, m1: usize, update_pi: bool,
    ) -> Stage2Route {
        let div = self.v10.mod_div.max(2);
        let raw_m2 = (m1 + div - 1) / div;
        let m2 = ((raw_m2 + 31) / 64 * 64).max(64).min(m1);
        let total1 = batch * m1;
        let total2 = batch * m2;
        let mut sel_idx = vec![0i32; total2];
        let mut p_sel = vec![0.0f32; total2];
        let mut chunk_of_mid = vec![0i32; total1];
        let mut pool_dst = vec![total2 as i32; total1];
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut uncapped_fires = 0usize;
        let mut valid_m1_total = 0usize;

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let s1_base = bi * m1;
            let s2_base = bi * m2;
            seq_offs.push(s2_base as i32);

            let mut k = 0usize;
            let mut accum2 = 0.0f32;
            let mut run_len2 = 0usize;
            let mut s2_start = 0usize;
            let mut prev_byte = row_base;

            for m in 0..m1 {
                let s1_slot = s1_base + m;
                let is_pad = m > 0 && s1_p_sel[s1_slot] == 0.0;
                if is_pad {
                    let active = s2_base + k.saturating_sub(1);
                    chunk_of_mid[s1_slot] = active as i32;
                    continue;
                }
                valid_m1_total += 1;
                let cur_byte = s1_sel_idx[s1_slot] as usize;
                let mut s_m = 0.0f32;
                if m == 0 {
                    s_m = self.tau_pi_mod;
                } else {
                    let start_b = (prev_byte + 1).min(cur_byte);
                    for r in start_b..=cur_byte {
                        s_m += surp_cpu[r];
                    }
                }
                prev_byte = cur_byte;
                accum2 += s_m;
                run_len2 += 1;

                let p2 = 1.0 / (1.0 + (-(accum2 - self.tau_pi_mod) / 2.0).exp());
                let want_fire = (m == 0) || (accum2 >= self.tau_pi_mod) || (run_len2 >= 6);
                if want_fire {
                    uncapped_fires += 1;
                    if k < m2 {
                        let s2_slot = s2_base + k;
                        sel_idx[s2_slot] = s1_slot as i32;
                        p_sel[s2_slot] = if k == 0 { 1.0 } else { p2.clamp(0.05, 0.995) };
                        if k > 0 {
                            for m_prev in s2_start..m {
                                pool_dst[s1_base + m_prev] = s2_slot as i32;
                            }
                        }
                        chunk_of_mid[s1_slot] = s2_slot as i32;
                        k += 1;
                        s2_start = m;
                    } else {
                        let active = s2_base + m2 - 1;
                        chunk_of_mid[s1_slot] = active as i32;
                    }
                    accum2 = 0.0;
                    run_len2 = 0;
                } else {
                    let active = s2_base + k.saturating_sub(1);
                    chunk_of_mid[s1_slot] = active as i32;
                }
            }
            let last_s1 = (s1_base + m1 - 1) as i32;
            for pad in k..m2 {
                sel_idx[s2_base + pad] = last_s1;
                p_sel[s2_base + pad] = 0.0;
            }
        }
        seq_offs.push(total2 as i32);
        if update_pi {
            let uncapped_rate = (uncapped_fires as f32) / (valid_m1_total.max(1) as f32);
            let target_rate = 0.95f32 * (m2 as f32) / (m1.max(1) as f32);
            let err = uncapped_rate - target_rate;
            self.tau_pi_mod = (self.tau_pi_mod * (1.0 + 0.15 * err) + 0.8 * err).clamp(1.0, 128.0);
            self.last_mean_mod_len = 1.0 / uncapped_rate.max(1e-3);
        }
        Stage2Route { sel_idx, p_sel, chunk_of_mid, pool_dst, seq_offs, m2 }
    }

    pub fn forward_backward_batched_accum(
        &mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32,
    ) -> f32 {
        if self.micro2.is_some() {
            return self.forward_backward_micro2(tokens, targets, batch, seq_len, loss_scale);
        }
        let rows = batch * seq_len;
        let dl = self.d_local;
        let dt = self.d_trunk;
        let m_max = compute_m_max(seq_len, self.v10.target_chunk_bytes);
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

        let (sel_idx, p_sel, chunk_of_tok, chunk_pos, phasor_pos, pool_dst, span_start, span_end, dec_start, dec_end, seq_offs, span_h0, span_h1, uncapped_rate) =
            self.run_surprisal_lif_router(tokens, &surp_cpu, batch, seq_len, m_max);

        // Uncapped PI Controller: target 95% of m_max (or true target_chunk_bytes when >= 6.0B)
        let cap_rate = 0.95f32 * (m_max as f32) / (seq_len.max(1) as f32);
        let target_rate = if self.v10.target_chunk_bytes >= 6.0 {
            (1.0f32 / self.v10.target_chunk_bytes).min(cap_rate)
        } else {
            cap_rate
        };
        let err = uncapped_rate - target_rate;
        self.tau_pi = (self.tau_pi * (1.0 + 0.15 * err) + 0.8 * err).clamp(1.0, 192.0);
        self.last_mean_chunk_len = 1.0 / uncapped_rate.max(1e-3);

        // 3. Zero-Drop Strictly Causal Chunk Pool (1-bin / 2-bin ordered / Phasor-VSA) -> Trunk
        let skip_bridge = self.v10.skip_bridge_proj && dl == dt;
        let use_pool2 = self.v10.phase_enc_k == 2;
        let p_dec = self.v10.phase_dec_k.max(1);
        let use_mod = self.v10.causal_mod_mid && self.trunk_blocks.len() >= 3;

        let c_bnd = backend::gather_rows(&x_enc, &sel_idx, dl);
        let (c_pool_sum, c_pool_norm, c_byte, c_up) = if use_pool2 {
            let mut s = Buf::zeros((2 * total_slots + 1) * dl);
            backend::scatter_add_rows(&x_enc, &pool_dst, &mut s, dl);
            let cpn = backend::rmsnorm(&s, &self.pool_norm, 2 * total_slots, dl, 1e-6);
            let up_b = backend::linear(&c_bnd, &self.w_up, total_slots, dl, dt);
            let up_p = backend::linear(&cpn, &self.w_pool_up, total_slots, 2 * dl, dt);
            let cup = backend::axpy(&up_b, &up_p, 1.0);
            (s, cpn, Buf::zeros(1), cup)
        } else {
            let cps = if self.v10.use_phasor {
                backend::phasor_pack_fwd(&x_enc, &self.phasor_omega, &span_start, &span_end, total_slots, dl)
            } else {
                let mut s = Buf::zeros((total_slots + 1) * dl);
                backend::scatter_add_rows(&x_enc, &pool_dst, &mut s, dl);
                s
            };
            let cpn = backend::rmsnorm(&cps, &self.pool_norm, total_slots, dl, 1e-6);
            let cb = backend::vec_scale_add_fwd(&c_bnd, &cpn, &self.pool_scale, total_slots, dl);
            let cup = if skip_bridge { clone_buf(&cb) } else { backend::linear(&cb, &self.w_up, total_slots, dl, dt) };
            (cps, cpn, cb, cup)
        };
        let s0 = backend::gather_rows(&self.span_tables[0], &span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_slots, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, total_slots, 2 * self.span_hd, dt);
        let mut c = backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, total_slots, dt);

        struct SameWidthModTape {
            r_mod: Stage2Route,
            tape0: MesTrunkTape,
            v0: Buf,
            cm_pool_sum: Buf,
            cm_pool_norm: Buf,
            mid_tapes: Vec<MesTrunkTape>,
            vm_first: Option<Buf>,
            cm_out: Buf,
            pm_buf: Buf,
            cm_bar: Buf,
            cm_full: Buf,
            tape_last: MesTrunkTape,
        }

        let mut trunk_tapes = Vec::new();
        let mut v_first: Option<Buf> = None;
        let mod_tape: Option<SameWidthModTape> = if use_mod {
            let n_tr = self.trunk_blocks.len();
            let (c_after_0, tape0, v0) = Self::fwd_trunk(&mut self.trunk_blocks[0], &c, batch, m_max, None, true);
            let r_mod = self.run_same_width_mod_router(&surp_cpu, &sel_idx, &p_sel, batch, seq_len, m_max, true);
            let total_m2 = batch * r_mod.m2;
            let cm_bnd = backend::gather_rows(&c_after_0, &r_mod.sel_idx, dt);
            let mut cm_pool_sum = Buf::zeros((total_m2 + 1) * dt);
            backend::scatter_add_rows(&c_after_0, &r_mod.pool_dst, &mut cm_pool_sum, dt);
            let cm_pool_norm = backend::rmsnorm(&cm_pool_sum, &self.mod_pool_norm, total_m2, dt, 1e-6);
            let mut cm = backend::vec_scale_add_fwd(&cm_bnd, &cm_pool_norm, &self.mod_pool_scale, total_m2, dt);

            let mut mid_tapes = Vec::with_capacity(n_tr - 2);
            let mut vm_first: Option<Buf> = None;
            for l in 1..(n_tr - 1) {
                let (ncm, tm, vrm) = Self::fwd_trunk(
                    &mut self.trunk_blocks[l], &cm, batch, r_mod.m2,
                    if l > 1 { vm_first.as_ref() } else { None }, true,
                );
                cm = ncm;
                mid_tapes.push(tm);
                if l == 1 { vm_first = Some(vrm); }
            }
            let cm_out = cm;
            let pm_buf = Buf::from_slice(&r_mod.p_sel);
            let cm_bar = backend::hnet_ema_fwd(&cm_out, &pm_buf, &r_mod.seq_offs, batch, dt);
            let cm_full = backend::gather_rows(&cm_bar, &r_mod.chunk_of_mid, dt);
            let c_pre_last = backend::vec_scale_add_fwd(&c_after_0, &cm_full, &self.mod_coarse_scale, total_slots, dt);
            let (c_last, tape_last, _) = Self::fwd_trunk(
                &mut self.trunk_blocks[n_tr - 1], &c_pre_last, batch, m_max, Some(&v0), true,
            );
            c = c_last;
            Some(SameWidthModTape {
                r_mod, tape0, v0, cm_pool_sum, cm_pool_norm,
                mid_tapes, vm_first, cm_out, pm_buf, cm_bar, cm_full, tape_last,
            })
        } else {
            trunk_tapes.reserve(self.trunk_blocks.len());
            for (l, b) in self.trunk_blocks.iter_mut().enumerate() {
                let (nc, tape, vr) = Self::fwd_trunk(b, &c, batch, m_max, if l > 0 { v_first.as_ref() } else { None }, true);
                c = nc;
                trunk_tapes.push(tape);
                if l == 0 { v_first = Some(vr); }
            }
            None
        };
        struct Stage2Tape {
            r2: Stage2Route,
            c2_pool_sum: Buf,
            c2_pool_norm: Buf,
            c2_in_mid: Buf,
            coarse_tapes: Vec<MesTrunkTape>,
            v_first2: Option<Buf>,
            c2_out: Buf,
            p2_buf: Buf,
            c2_bar: Buf,
            c2_full: Buf,
            mid_dec_tapes: Vec<MesTrunkTape>,
        }
        let (c_out, s2_tape) = if let Some(s2) = &mut self.stage2 {
            let c_mid = c;
            let r2 = s2.run_router(&surp_cpu, &sel_idx, &p_sel, batch, seq_len, m_max, true);
            let total2 = batch * r2.m2;
            let dc2_dim = s2.d_coarse;
            let c2_bnd = backend::gather_rows(&c_mid, &r2.sel_idx, dt);
            let mut c2_pool_sum = Buf::zeros((total2 + 1) * dt);
            backend::scatter_add_rows(&c_mid, &r2.pool_dst, &mut c2_pool_sum, dt);
            let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &s2.pool_norm2, total2, dt, 1e-6);
            let c2_in_mid = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, &s2.pool_scale2, total2, dt);
            let mut c2 = backend::linear(&c2_in_mid, &s2.w_up2, total2, dt, dc2_dim);
            let mut coarse_tapes = Vec::with_capacity(s2.coarse_blocks.len());
            let mut v_first2: Option<Buf> = None;
            for (l, b) in s2.coarse_blocks.iter_mut().enumerate() {
                let (nc2, tape, vr) = Self::fwd_trunk(b, &c2, batch, r2.m2, if l > 0 { v_first2.as_ref() } else { None }, true);
                c2 = nc2;
                coarse_tapes.push(tape);
                if l == 0 { v_first2 = Some(vr); }
            }
            let c2_out = c2;
            let p2_buf = Buf::from_slice(&r2.p_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2_out, &p2_buf, &r2.seq_offs, batch, dc2_dim);
            let c2_bar_mid = backend::linear(&c2_bar, &s2.w_down2, total2, dc2_dim, dt);
            let c2_full = backend::gather_rows(&c2_bar_mid, &r2.chunk_of_mid, dt);
            let mut c_md = backend::vec_scale_add_fwd(&c_mid, &c2_full, &s2.coarse_scale2, total_slots, dt);
            let mut mid_dec_tapes = Vec::with_capacity(s2.mid_dec_blocks.len());
            for b in s2.mid_dec_blocks.iter_mut() {
                let (nc, tape, _) = Self::fwd_trunk(b, &c_md, batch, m_max, None, true);
                c_md = nc;
                mid_dec_tapes.push(tape);
            }
            (c_md, Some(Stage2Tape { r2, c2_pool_sum, c2_pool_norm, c2_in_mid, coarse_tapes, v_first2, c2_out, p2_buf, c2_bar, c2_full, mid_dec_tapes }))
        } else {
            (c, None)
        };

        // 4. Causal EMA De-Chunker + Multi-Phase / Down-Proj + Phasor Unbind (or Gather) + Fine Skip + Within-Chunk Phase
        let p_sel_buf = Buf::from_slice(&p_sel);
        let c_bar = backend::hnet_ema_fwd(&c_out, &p_sel_buf, &seq_offs, batch, dt);
        let phase_tok: Vec<i32> = if p_dec > 1 {
            chunk_of_tok.iter().zip(chunk_pos.iter())
                .map(|(&s, &p)| s * (p_dec as i32) + (p.min(p_dec - 1) as i32))
                .collect()
        } else {
            Vec::new()
        };
        let c_bar_b = if skip_bridge && p_dec == 1 {
            clone_buf(&c_bar)
        } else {
            backend::linear(&c_bar, &self.w_down, total_slots, dt, p_dec * dl)
        };
        let c_full = if p_dec > 1 {
            backend::gather_rows(&c_bar_b, &phase_tok, dl)
        } else if self.v10.use_phasor {
            backend::phasor_unbind_fwd(&c_bar_b, &self.phasor_omega, &chunk_of_tok, &phasor_pos, rows, dl)
        } else {
            backend::gather_rows(&c_bar_b, &chunk_of_tok, dl)
        };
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
        let d_cbar_b = if p_dec > 1 {
            let mut db = Buf::zeros(total_slots * p_dec * dl);
            backend::scatter_add_rows(&dc_full, &phase_tok, &mut db, dl);
            db
        } else if self.v10.use_phasor {
            backend::phasor_unbind_bwd(&c_bar_b, &self.phasor_omega, &dec_start, &dec_end, &dc_full, &mut self.g_phasor_omega, total_slots, dl)
        } else {
            let mut db = Buf::zeros(total_slots * dl);
            backend::scatter_add_rows(&dc_full, &chunk_of_tok, &mut db, dl);
            db
        };
        let d_cbar = if skip_bridge && p_dec == 1 {
            d_cbar_b
        } else {
            backend::linear_backward(&d_cbar_b, &c_bar, &self.w_down, &mut self.g_w_down, total_slots, dt, p_dec * dl)
        };
        let (mut dc, _dp_sel_buf) = backend::hnet_ema_bwd(&c_out, &c_bar, &p_sel_buf, &seq_offs, &d_cbar, batch, total_slots, dt);

        if let (Some(s2), Some(t2)) = (&mut self.stage2, s2_tape) {
            let total2 = batch * t2.r2.m2;
            let dc2_dim = s2.d_coarse;
            let mut dc_md = dc;
            for i in (0..s2.mid_dec_blocks.len()).rev() {
                dc_md = Self::bwd_trunk(&s2.mid_dec_blocks[i], &t2.mid_dec_tapes[i], &dc_md, &mut s2.g_mid_dec[i], None, None, None);
            }
            let dc2_full = backend::vec_scale_bwd(&t2.c2_full, &s2.coarse_scale2, &dc_md, &mut s2.g_coarse_scale2, total_slots, dt);
            let mut d_c2bar_mid = Buf::zeros(total2 * dt);
            backend::scatter_add_rows(&dc2_full, &t2.r2.chunk_of_mid, &mut d_c2bar_mid, dt);
            let d_c2bar = backend::linear_backward(&d_c2bar_mid, &t2.c2_bar, &s2.w_down2, &mut s2.g_w_down2, total2, dc2_dim, dt);
            let (mut dc2, _) = backend::hnet_ema_bwd(&t2.c2_out, &t2.c2_bar, &t2.p2_buf, &t2.r2.seq_offs, &d_c2bar, batch, total2, dc2_dim);
            let mut dv_first2_acc = Buf::zeros(total2 * dc2_dim);
            for i in (0..s2.coarse_blocks.len()).rev() {
                dc2 = if i > 0 {
                    Self::bwd_trunk(&s2.coarse_blocks[i], &t2.coarse_tapes[i], &dc2, &mut s2.g_coarse[i], t2.v_first2.as_ref(), Some(&mut dv_first2_acc), None)
                } else {
                    Self::bwd_trunk(&s2.coarse_blocks[i], &t2.coarse_tapes[i], &dc2, &mut s2.g_coarse[i], None, None, Some(&dv_first2_acc))
                };
            }
            let dc2_in_mid = backend::linear_backward(&dc2, &t2.c2_in_mid, &s2.w_up2, &mut s2.g_w_up2, total2, dt, dc2_dim);
            let dc2_pool_norm = backend::vec_scale_bwd(&t2.c2_pool_norm, &s2.pool_scale2, &dc2_in_mid, &mut s2.g_pool_scale2, total2, dt);
            let dc2_pool_sum = backend::rmsnorm_backward(&t2.c2_pool_sum, &s2.pool_norm2, &dc2_pool_norm, &mut s2.g_pool_norm2, total2, dt, 1e-6);
            let mut dc2_pool_pad = Buf::zeros((total2 + 1) * dt);
            dc2_pool_pad.copy_range_from(0, &dc2_pool_sum, 0, total2 * dt);
            let dc_mid_pool = backend::gather_rows(&dc2_pool_pad, &t2.r2.pool_dst, dt);
            let mut dc_mid = backend::axpy(&dc_md, &dc_mid_pool, 1.0);
            backend::scatter_add_rows(&dc2_in_mid, &t2.r2.sel_idx, &mut dc_mid, dt);
            dc = dc_mid;
        }

        if let Some(tm) = mod_tape {
            let n_tr = self.trunk_blocks.len();
            let total_m2 = batch * tm.r_mod.m2;
            let mut dv0_acc = Buf::zeros(total_slots * dt);
            let dc_pre_last = Self::bwd_trunk(
                &self.trunk_blocks[n_tr - 1], &tm.tape_last, &dc, &mut self.g_trunk[n_tr - 1],
                Some(&tm.v0), Some(&mut dv0_acc), None,
            );
            let dcm_full = backend::vec_scale_bwd(&tm.cm_full, &self.mod_coarse_scale, &dc_pre_last, &mut self.g_mod_coarse_scale, total_slots, dt);
            let mut d_cmbar = Buf::zeros(total_m2 * dt);
            backend::scatter_add_rows(&dcm_full, &tm.r_mod.chunk_of_mid, &mut d_cmbar, dt);
            let (mut dcm, _) = backend::hnet_ema_bwd(&tm.cm_out, &tm.cm_bar, &tm.pm_buf, &tm.r_mod.seq_offs, &d_cmbar, batch, total_m2, dt);

            let n_mid = n_tr - 2;
            let mut dvm_acc = Buf::zeros(total_m2 * dt);
            for idx in (0..n_mid).rev() {
                let l = 1 + idx;
                dcm = if idx > 0 {
                    Self::bwd_trunk(
                        &self.trunk_blocks[l], &tm.mid_tapes[idx], &dcm, &mut self.g_trunk[l],
                        tm.vm_first.as_ref(), Some(&mut dvm_acc), None,
                    )
                } else if n_mid > 1 {
                    Self::bwd_trunk(
                        &self.trunk_blocks[l], &tm.mid_tapes[idx], &dcm, &mut self.g_trunk[l],
                        None, None, Some(&dvm_acc),
                    )
                } else {
                    Self::bwd_trunk(
                        &self.trunk_blocks[l], &tm.mid_tapes[idx], &dcm, &mut self.g_trunk[l],
                        None, None, None,
                    )
                };
            }
            let dcm_pool_norm = backend::vec_scale_bwd(&tm.cm_pool_norm, &self.mod_pool_scale, &dcm, &mut self.g_mod_pool_scale, total_m2, dt);
            let dcm_pool_sum = backend::rmsnorm_backward(&tm.cm_pool_sum, &self.mod_pool_norm, &dcm_pool_norm, &mut self.g_mod_pool_norm, total_m2, dt, 1e-6);
            let mut dcm_pool_pad = Buf::zeros((total_m2 + 1) * dt);
            dcm_pool_pad.copy_range_from(0, &dcm_pool_sum, 0, total_m2 * dt);
            let dc0_pool = backend::gather_rows(&dcm_pool_pad, &tm.r_mod.pool_dst, dt);
            let mut dc_after_0 = backend::axpy(&dc_pre_last, &dc0_pool, 1.0);
            backend::scatter_add_rows(&dcm, &tm.r_mod.sel_idx, &mut dc_after_0, dt);
            dc = Self::bwd_trunk(
                &self.trunk_blocks[0], &tm.tape0, &dc_after_0, &mut self.g_trunk[0],
                None, None, Some(&dv0_acc),
            );
        } else {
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
        }

        // Context-Gated Two-Tier Chunk-Span Engram backward
        let (dc_up_ctx, ds_proj) = backend::ctx_gate_bwd(&c_up, &s_proj, &self.span_gate, &dc, &mut self.g_span_gate, total_slots, dt);
        let ds_raw = backend::linear_backward(&ds_proj, &s_raw, &self.w_span_proj, &mut self.g_w_span_proj, total_slots, 2 * self.span_hd, dt);
        let (ds0, ds1) = backend::split_halves(&ds_raw, total_slots, self.span_hd);
        backend::scatter_add_rows(&ds0, &span_h0, &mut self.g_span_tables[0], self.span_hd);
        backend::scatter_add_rows(&ds1, &span_h1, &mut self.g_span_tables[1], self.span_hd);

        // Up-Proj + Zero-Drop Causal Chunk Pool (or Phasor Pack) backward -> into x_enc grad
        let dc_up_tot = backend::axpy(&dc, &dc_up_ctx, 1.0);
        let dx_enc = if use_pool2 {
            let dc_bnd = backend::linear_backward(&dc_up_tot, &c_bnd, &self.w_up, &mut self.g_w_up, total_slots, dl, dt);
            let dc_pool_norm = backend::linear_backward(&dc_up_tot, &c_pool_norm, &self.w_pool_up, &mut self.g_w_pool_up, total_slots, 2 * dl, dt);
            let dc_pool_sum = backend::rmsnorm_backward(&c_pool_sum, &self.pool_norm, &dc_pool_norm, &mut self.g_pool_norm, 2 * total_slots, dl, 1e-6);
            let mut dc_pool_pad = Buf::zeros((2 * total_slots + 1) * dl);
            dc_pool_pad.copy_range_from(0, &dc_pool_sum, 0, 2 * total_slots * dl);
            let dx_pool = backend::gather_rows(&dc_pool_pad, &pool_dst, dl);
            let mut dxe = backend::axpy(&dx, &dx_pool, 1.0);
            backend::scatter_add_rows(&dc_bnd, &sel_idx, &mut dxe, dl);
            dxe
        } else {
            let dc_byte = if skip_bridge {
                dc_up_tot
            } else {
                backend::linear_backward(&dc_up_tot, &c_byte, &self.w_up, &mut self.g_w_up, total_slots, dl, dt)
            };
            let dc_pool_norm = backend::vec_scale_bwd(&c_pool_norm, &self.pool_scale, &dc_byte, &mut self.g_pool_scale, total_slots, dl);
            let dc_pool_sum = backend::rmsnorm_backward(&c_pool_sum, &self.pool_norm, &dc_pool_norm, &mut self.g_pool_norm, total_slots, dl, 1e-6);
            let mut dxe = if self.v10.use_phasor {
                let mut d0 = clone_buf(&dx);
                backend::phasor_pack_bwd(&x_enc, &self.phasor_omega, &span_start, &span_end, &dc_pool_sum, &mut d0, &mut self.g_phasor_omega, total_slots, dl);
                d0
            } else {
                let mut dc_pool_pad = Buf::zeros((total_slots + 1) * dl);
                dc_pool_pad.copy_range_from(0, &dc_pool_sum, 0, total_slots * dl);
                let dx_pool = backend::gather_rows(&dc_pool_pad, &pool_dst, dl);
                backend::axpy(&dx, &dx_pool, 1.0)
            };
            backend::scatter_add_rows(&dc_byte, &sel_idx, &mut dxe, dl);
            dxe
        };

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
            all_g.extend([&g.canon_w, &g.norm2, &g.engram_proj, &g.engram_gate]);
            if !b.no_ffn { all_g.extend([&g.w1, &g.w2]); }
        }
        let skip_bridge = self.v10.skip_bridge_proj && self.d_local == self.d_trunk;
        let p_dec = self.v10.phase_dec_k.max(1);
        let use_pool2 = self.v10.phase_enc_k == 2;
        let use_mod = self.v10.causal_mod_mid && self.trunk_blocks.len() >= 3;
        all_g.extend([
            &self.g_aux_norm, &self.g_w_aux,
            &self.g_w_span_proj, &self.g_span_gate,
            &self.g_pool_norm,
            &self.g_coarse_scale, &self.g_chunk_pos_emb,
        ]);
        if use_pool2 {
            all_g.push(&self.g_w_pool_up);
        } else {
            all_g.push(&self.g_pool_scale);
        }
        if !skip_bridge { all_g.push(&self.g_w_up); }
        if !(skip_bridge && p_dec == 1) { all_g.push(&self.g_w_down); }
        if use_mod {
            all_g.extend([&self.g_mod_pool_norm, &self.g_mod_pool_scale, &self.g_mod_coarse_scale]);
        }
        if self.v10.use_phasor { all_g.push(&self.g_phasor_omega); }
        for (b, g) in self.trunk_blocks.iter().zip(self.g_trunk.iter()) {
            if b.dtpr_mode > 0 {
                all_g.extend([&g.norm1, &g.qkv_w, &g.ks_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2]);
                if b.dtpr_mode == 1 { all_g.push(&g.q_norm); } else { all_g.push(&g.gate_w); }
                if b.moe_e > 0 { all_g.push(&g.moe_wr); }
            } else {
                all_g.extend([
                    &g.norm1, &g.qkv_w, &g.q_norm, &g.k_norm, &g.v_res_alpha,
                    &g.ks_w, &g.gate_w,
                    &g.out_proj_w, &g.norm2, &g.w1, &g.w2,
                ]);
                if b.use_mes { all_g.push(&g.beta_w); }
                if b.moe_e > 0 { all_g.push(&g.moe_wr); }
            }
        }
        if let Some(s2) = &self.stage2 { s2.push_grads(&mut all_g); }
        if let Some(m2) = &self.micro2 { m2.push_grads(&mut all_g); }
        for (b, g) in self.dec_blocks.iter().zip(self.g_dec.iter()) {
            all_g.push(&g.norm1);
            if b.swa_window > 0 { all_g.extend([&g.qkv_w, &g.q_norm, &g.k_norm, &g.out_proj_w]); }
            all_g.extend([&g.canon_w, &g.norm2, &g.engram_proj, &g.engram_gate]);
            if !b.no_ffn { all_g.extend([&g.w1, &g.w2]); }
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
        if use_pool2 {
            self.o_w_pool_up.step(&mut self.w_pool_up, &self.g_w_pool_up, lr, wd, s, eff);
        } else {
            self.o_pool_scale.step(&mut self.pool_scale, &self.g_pool_scale, lr, 0.0, s, eff);
        }
        if use_mod {
            self.o_mod_pool_norm.step(&mut self.mod_pool_norm, &self.g_mod_pool_norm, lr, 0.0, s, eff);
            self.o_mod_pool_scale.step(&mut self.mod_pool_scale, &self.g_mod_pool_scale, lr, 0.0, s, eff);
            self.o_mod_coarse_scale.step(&mut self.mod_coarse_scale, &self.g_mod_coarse_scale, lr, 0.0, s, eff);
        }
        if self.v10.use_phasor {
            self.o_phasor_omega.step(&mut self.phasor_omega, &self.g_phasor_omega, lr * 0.5, 0.0, s, eff);
        }
        if !skip_bridge && (!use_batched_nm || !self.o_w_up.use_normuon) {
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
                    if b.monarch_out_proj {
                        let d_g = b.dim / b.monarch_g;
                        sh = (d_g, d_g);
                        let stride_w = d_g * d_g;
                        for gi in 0..b.monarch_g {
                            unsafe {
                                pp.push(b.out_proj_w.as_mut_ptr().add(gi * stride_w));
                                gp.push(g.out_proj_w.as_ptr().add(gi * stride_w));
                                mp.push(o.out_proj_w.m.as_mut_ptr().add(gi * stride_w));
                                vp.push(o.out_proj_w.v.as_mut_ptr().add(gi * d_g));
                            }
                        }
                    } else {
                        sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                        pp.push(b.out_proj_w.as_mut_ptr()); gp.push(g.out_proj_w.as_ptr());
                        mp.push(o.out_proj_w.m.as_mut_ptr()); vp.push(o.out_proj_w.v.as_mut_ptr());
                    }
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.w1.use_normuon {
                    if b.monarch_g > 0 {
                        let d_g = b.dim / b.monarch_g;
                        let h_g = b.monarch_hg;
                        let n_blk = b.monarch_g * (if b.moe_e > 0 { b.moe_e } else { 1 });
                        sh = (h_g, d_g);
                        let stride_w = h_g * d_g;
                        for gi in 0..n_blk {
                            unsafe {
                                pp.push(b.w1.as_mut_ptr().add(gi * stride_w));
                                gp.push(g.w1.as_ptr().add(gi * stride_w));
                                mp.push(o.w1.m.as_mut_ptr().add(gi * stride_w));
                                vp.push(o.w1.v.as_mut_ptr().add(gi * h_g));
                            }
                        }
                    } else {
                        sh = (o.w1.rows, o.w1.cols);
                        pp.push(b.w1.as_mut_ptr()); gp.push(g.w1.as_ptr());
                        mp.push(o.w1.m.as_mut_ptr()); vp.push(o.w1.v.as_mut_ptr());
                    }
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.w2.use_normuon {
                    if b.monarch_g > 0 {
                        let d_g = b.dim / b.monarch_g;
                        let h_g = b.monarch_hg;
                        let n_blk = b.monarch_g * (if b.moe_e > 0 { b.moe_e } else { 1 });
                        sh = (d_g, h_g);
                        let stride_w = d_g * h_g;
                        for gi in 0..n_blk {
                            unsafe {
                                pp.push(b.w2.as_mut_ptr().add(gi * stride_w));
                                gp.push(g.w2.as_ptr().add(gi * stride_w));
                                mp.push(o.w2.m.as_mut_ptr().add(gi * stride_w));
                                vp.push(o.w2.v.as_mut_ptr().add(gi * d_g));
                            }
                        }
                    } else {
                        sh = (o.w2.rows, o.w2.cols);
                        pp.push(b.w2.as_mut_ptr()); gp.push(g.w2.as_ptr());
                        mp.push(o.w2.m.as_mut_ptr()); vp.push(o.w2.v.as_mut_ptr());
                    }
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }
        }
        if !(skip_bridge && p_dec == 1) && (!use_batched_nm || !self.o_w_down.use_normuon) {
            self.o_w_down.step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
        }
        self.o_coarse_scale.step(&mut self.coarse_scale, &self.g_coarse_scale, lr, 0.0, s, eff);
        self.o_chunk_pos_emb.step(&mut self.chunk_pos_emb, &self.g_chunk_pos_emb, lr * 2.0, 0.0, s, eff);
        for i in 0..self.dec_blocks.len() {
            self.o_dec[i].step(&mut self.dec_blocks[i], &self.g_dec[i], lr, wd, s, eff, use_batched_nm);
        }
        if let Some(m2) = &mut self.micro2 {
            m2.step_1d(lr, wd, s, eff, use_batched_nm);
        }
        if !use_batched_nm || !self.o_out_engram_proj.use_normuon {
            self.o_out_engram_proj.step(&mut self.out_engram_proj, &self.g_out_engram_proj, lr, wd, s, eff);
        }
        // Batch LocalBlock (enc + dec + micro2) w1 + w_up, w2 + w_down, and engram_proj + out_engram_proj
        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);
            for ((o, b), g) in self.o_enc.iter_mut().zip(self.enc_blocks.iter_mut()).zip(self.g_enc.iter())
                .chain(self.o_dec.iter_mut().zip(self.dec_blocks.iter_mut()).zip(self.g_dec.iter()))
            {
                if o.w1.use_normuon {
                    if b.monarch_g > 0 {
                        let d_g = b.dim / b.monarch_g;
                        let h_g = b.monarch_hg;
                        sh = (h_g, d_g);
                        let stride_w = h_g * d_g;
                        for gi in 0..b.monarch_g {
                            unsafe {
                                pp.push(b.w1.as_mut_ptr().add(gi * stride_w));
                                gp.push(g.w1.as_ptr().add(gi * stride_w));
                                mp.push(o.w1.m.as_mut_ptr().add(gi * stride_w));
                                vp.push(o.w1.v.as_mut_ptr().add(gi * h_g));
                            }
                        }
                    } else {
                        sh = (o.w1.rows, o.w1.cols);
                        pp.push(b.w1.as_mut_ptr()); gp.push(g.w1.as_ptr());
                        mp.push(o.w1.m.as_mut_ptr()); vp.push(o.w1.v.as_mut_ptr());
                    }
                }
            }
            if let Some(m2) = &mut self.micro2 {
                if m2.o_dec_w1.use_normuon && (sh == (0, 0) || (m2.o_dec_w1.rows, m2.o_dec_w1.cols) == sh) {
                    sh = (m2.o_dec_w1.rows, m2.o_dec_w1.cols);
                    pp.push(m2.dec_w1.as_mut_ptr()); gp.push(m2.g_dec_w1.as_ptr());
                    mp.push(m2.o_dec_w1.m.as_mut_ptr()); vp.push(m2.o_dec_w1.v.as_mut_ptr());
                } else if m2.o_dec_w1.use_normuon {
                    m2.o_dec_w1.step(&mut m2.dec_w1, &m2.g_dec_w1, lr, wd, s, eff);
                }
            }
            if !skip_bridge && self.o_w_up.use_normuon && (self.o_w_up.rows, self.o_w_up.cols) == sh {
                pp.push(self.w_up.as_mut_ptr()); gp.push(self.g_w_up.as_ptr());
                mp.push(self.o_w_up.m.as_mut_ptr()); vp.push(self.o_w_up.v.as_mut_ptr());
            } else if !skip_bridge && self.o_w_up.use_normuon {
                self.o_w_up.step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            sh = (0, 0);
            for ((o, b), g) in self.o_enc.iter_mut().zip(self.enc_blocks.iter_mut()).zip(self.g_enc.iter())
                .chain(self.o_dec.iter_mut().zip(self.dec_blocks.iter_mut()).zip(self.g_dec.iter()))
            {
                if o.w2.use_normuon {
                    if b.monarch_g > 0 {
                        let d_g = b.dim / b.monarch_g;
                        let h_g = b.monarch_hg;
                        sh = (d_g, h_g);
                        let stride_w = d_g * h_g;
                        for gi in 0..b.monarch_g {
                            unsafe {
                                pp.push(b.w2.as_mut_ptr().add(gi * stride_w));
                                gp.push(g.w2.as_ptr().add(gi * stride_w));
                                mp.push(o.w2.m.as_mut_ptr().add(gi * stride_w));
                                vp.push(o.w2.v.as_mut_ptr().add(gi * d_g));
                            }
                        }
                    } else {
                        sh = (o.w2.rows, o.w2.cols);
                        pp.push(b.w2.as_mut_ptr()); gp.push(g.w2.as_ptr());
                        mp.push(o.w2.m.as_mut_ptr()); vp.push(o.w2.v.as_mut_ptr());
                    }
                }
            }
            if let Some(m2) = &mut self.micro2 {
                if m2.o_dec_w2.use_normuon && (sh == (0, 0) || (m2.o_dec_w2.rows, m2.o_dec_w2.cols) == sh) {
                    sh = (m2.o_dec_w2.rows, m2.o_dec_w2.cols);
                    pp.push(m2.dec_w2.as_mut_ptr()); gp.push(m2.g_dec_w2.as_ptr());
                    mp.push(m2.o_dec_w2.m.as_mut_ptr()); vp.push(m2.o_dec_w2.v.as_mut_ptr());
                } else if m2.o_dec_w2.use_normuon {
                    m2.o_dec_w2.step(&mut m2.dec_w2, &m2.g_dec_w2, lr, wd, s, eff);
                }
            }
            if !(skip_bridge && p_dec == 1) && self.o_w_down.use_normuon && (self.o_w_down.rows, self.o_w_down.cols) == sh {
                pp.push(self.w_down.as_mut_ptr()); gp.push(self.g_w_down.as_ptr());
                mp.push(self.o_w_down.m.as_mut_ptr()); vp.push(self.o_w_down.v.as_mut_ptr());
            } else if !(skip_bridge && p_dec == 1) && self.o_w_down.use_normuon {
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
        if let Some(s2) = &mut self.stage2 {
            s2.step_opt(lr, wd, s, eff, self.cfg.use_normuon);
        }
        gnorm
    }

    pub fn eval_logits(&mut self, tokens: &[usize]) -> Buf {
        if self.micro2.is_some() {
            return self.eval_logits_micro2(tokens);
        }
        let l = tokens.len();
        let dl = self.d_local;
        let dt = self.d_trunk;
        let m_max = compute_m_max(l, self.v10.target_chunk_bytes);
        let skip_bridge = self.v10.skip_bridge_proj && dl == dt;
        let use_pool2 = self.v10.phase_enc_k == 2;
        let p_dec = self.v10.phase_dec_k.max(1);
        let use_mod = self.v10.causal_mod_mid && self.trunk_blocks.len() >= 3;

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
        let (sel_idx, p_sel, chunk_of_tok, chunk_pos, phasor_pos, pool_dst, span_start, span_end, _dec_start, _dec_end, seq_offs, span_h0, span_h1, _) =
            self.run_surprisal_lif_router(tokens, &surp_cpu, 1, l, m_max);

        let c_bnd = backend::gather_rows(&x_enc, &sel_idx, dl);
        let c_up = if use_pool2 {
            let mut s = Buf::zeros((2 * m_max + 1) * dl);
            backend::scatter_add_rows(&x_enc, &pool_dst, &mut s, dl);
            let cpn = backend::rmsnorm(&s, &self.pool_norm, 2 * m_max, dl, 1e-6);
            let up_b = backend::linear(&c_bnd, &self.w_up, m_max, dl, dt);
            let up_p = backend::linear(&cpn, &self.w_pool_up, m_max, 2 * dl, dt);
            backend::axpy(&up_b, &up_p, 1.0)
        } else {
            let c_pool_sum = if self.v10.use_phasor {
                backend::phasor_pack_fwd(&x_enc, &self.phasor_omega, &span_start, &span_end, m_max, dl)
            } else {
                let mut s = Buf::zeros((m_max + 1) * dl);
                backend::scatter_add_rows(&x_enc, &pool_dst, &mut s, dl);
                s
            };
            let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, m_max, dl, 1e-6);
            let c_byte = backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, m_max, dl);
            if skip_bridge { c_byte } else { backend::linear(&c_byte, &self.w_up, m_max, dl, dt) }
        };
        let s0 = backend::gather_rows(&self.span_tables[0], &span_h0, self.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &span_h1, self.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, m_max, self.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, m_max, 2 * self.span_hd, dt);
        let mut c = backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, m_max, dt);

        if use_mod {
            let n_tr = self.trunk_blocks.len();
            let (c_after_0, _, v0) = Self::fwd_trunk(&mut self.trunk_blocks[0], &c, 1, m_max, None, false);
            let r_mod = self.run_same_width_mod_router(&surp_cpu, &sel_idx, &p_sel, 1, l, m_max, false);
            let m2 = r_mod.m2;
            let cm_bnd = backend::gather_rows(&c_after_0, &r_mod.sel_idx, dt);
            let mut cm_pool_sum = Buf::zeros((m2 + 1) * dt);
            backend::scatter_add_rows(&c_after_0, &r_mod.pool_dst, &mut cm_pool_sum, dt);
            let cm_pool_norm = backend::rmsnorm(&cm_pool_sum, &self.mod_pool_norm, m2, dt, 1e-6);
            let mut cm = backend::vec_scale_add_fwd(&cm_bnd, &cm_pool_norm, &self.mod_pool_scale, m2, dt);
            let mut vm_first: Option<Buf> = None;
            for idx in 1..(n_tr - 1) {
                let (ncm, _, vrm) = Self::fwd_trunk(&mut self.trunk_blocks[idx], &cm, 1, m2, if idx > 1 { vm_first.as_ref() } else { None }, false);
                cm = ncm;
                if idx == 1 { vm_first = Some(vrm); }
            }
            let pm_buf = Buf::from_slice(&r_mod.p_sel);
            let cm_bar = backend::hnet_ema_fwd(&cm, &pm_buf, &r_mod.seq_offs, 1, dt);
            let cm_full = backend::gather_rows(&cm_bar, &r_mod.chunk_of_mid, dt);
            let c_pre_last = backend::vec_scale_add_fwd(&c_after_0, &cm_full, &self.mod_coarse_scale, m_max, dt);
            let (c_last, _, _) = Self::fwd_trunk(&mut self.trunk_blocks[n_tr - 1], &c_pre_last, 1, m_max, Some(&v0), false);
            c = c_last;
        } else {
            let mut v_first: Option<Buf> = None;
            for (i, b) in self.trunk_blocks.iter_mut().enumerate() {
                let (nc, _, vr) = Self::fwd_trunk(b, &c, 1, m_max, if i > 0 { v_first.as_ref() } else { None }, false);
                c = nc;
                if i == 0 { v_first = Some(vr); }
            }
        }
        if let Some(s2) = &mut self.stage2 {
            let c_mid = c;
            let r2 = s2.run_router(&surp_cpu, &sel_idx, &p_sel, 1, l, m_max, false);
            let m2 = r2.m2;
            let dc2_dim = s2.d_coarse;
            let c2_bnd = backend::gather_rows(&c_mid, &r2.sel_idx, dt);
            let mut c2_pool_sum = Buf::zeros((m2 + 1) * dt);
            backend::scatter_add_rows(&c_mid, &r2.pool_dst, &mut c2_pool_sum, dt);
            let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &s2.pool_norm2, m2, dt, 1e-6);
            let c2_in_mid = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, &s2.pool_scale2, m2, dt);
            let mut c2 = backend::linear(&c2_in_mid, &s2.w_up2, m2, dt, dc2_dim);
            let mut v_first2: Option<Buf> = None;
            for (i, b) in s2.coarse_blocks.iter_mut().enumerate() {
                let (nc2, _, vr) = Self::fwd_trunk(b, &c2, 1, m2, if i > 0 { v_first2.as_ref() } else { None }, false);
                c2 = nc2;
                if i == 0 { v_first2 = Some(vr); }
            }
            let p2_buf = Buf::from_slice(&r2.p_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2, &p2_buf, &r2.seq_offs, 1, dc2_dim);
            let c2_bar_mid = backend::linear(&c2_bar, &s2.w_down2, m2, dc2_dim, dt);
            let c2_full = backend::gather_rows(&c2_bar_mid, &r2.chunk_of_mid, dt);
            let mut c_md = backend::vec_scale_add_fwd(&c_mid, &c2_full, &s2.coarse_scale2, m_max, dt);
            for b in s2.mid_dec_blocks.iter_mut() {
                let (nc, _, _) = Self::fwd_trunk(b, &c_md, 1, m_max, None, false);
                c_md = nc;
            }
            c = c_md;
        }
        let p_sel_buf = Buf::from_slice(&p_sel);
        let c_bar = backend::hnet_ema_fwd(&c, &p_sel_buf, &seq_offs, 1, dt);
        let c_bar_b = if skip_bridge && p_dec == 1 {
            c_bar
        } else {
            backend::linear(&c_bar, &self.w_down, m_max, dt, p_dec * dl)
        };
        let c_full = if p_dec > 1 {
            let phase_tok: Vec<i32> = chunk_of_tok.iter().zip(chunk_pos.iter())
                .map(|(&s, &p)| s * (p_dec as i32) + (p.min(p_dec - 1) as i32))
                .collect();
            backend::gather_rows(&c_bar_b, &phase_tok, dl)
        } else if self.v10.use_phasor {
            backend::phasor_unbind_fwd(&c_bar_b, &self.phasor_omega, &chunk_of_tok, &phasor_pos, l, dl)
        } else {
            backend::gather_rows(&c_bar_b, &chunk_of_tok, dl)
        };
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
        backend::linear(&h_f, &self.lm_head, l, dl, 256)
    }

    pub fn eval_loss(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let logits = self.eval_logits(tokens);
        let (loss, _) = backend::cross_entropy(&logits, targets, l, 256);
        loss
    }

    /// Generate guaranteed-valid UTF-8 continuation bytes using the 8-state `UTF8_DFA` transition mask.
    pub fn generate_utf8(
        &mut self,
        prompt: &str,
        max_new_bytes: usize,
        temperature: f32,
        top_k: usize,
        do_sample: bool,
        rng: &mut Rng,
    ) -> String {
        assert!(!prompt.is_empty(), "prompt must not be empty");
        let dfa = &crate::omni_hnet::UTF8_DFA;
        let prompt_bytes = prompt.as_bytes();
        let mut st = dfa.state_after_bytes(prompt_bytes);
        let mut ctx: Vec<usize> = prompt_bytes.iter().map(|&b| b as usize).collect();
        let mut gen_toks: Vec<usize> = Vec::with_capacity(max_new_bytes);
        for _ in 0..max_new_bytes {
            let l = ctx.len();
            let logits = self.eval_logits(&ctx);
            let last_row = backend::gather_rows(&logits, &[(l - 1) as i32], 256).to_vec();
            let (sym, next_st) = dfa.select_next(st, &last_row, false, temperature, top_k, do_sample, rng);
            st = next_st;
            ctx.push(sym);
            gen_toks.push(sym);
        }
        let (_, tail) = dfa.decode_tokens_strict(&gen_toks);
        format!("{}{}", prompt, tail)
    }

    /// Strict causality & finite-difference gradient verification for PhaseBridge (P_enc=2, P_dec=4) + Same-Width CausalMoD.
    pub fn verify_phase_and_mod_causality() {
        let mut cfg = crate::mes_paper_bench::make_cfg(256, 256, 4, 4, 0);
        cfg.adaptive_head = 0;
        let v10 = HNetV10Cfg::v9_phase_mod(128, 3.3, 2, 4, 2, 2);
        let mut tr = Self::new_v10(cfg, 77, v10);
        tr.tau_pi = 5.5;
        tr.tau_pi_mod = 11.0;

        // 1. Strict causality on L=256 (mutate byte 100 -> zero leak into t <= 99)
        let l = 256usize;
        let bytes_a: Vec<usize> = (0..=l).map(|i| (i * 41 + 19) % 256).collect();
        let mut bytes_b = bytes_a.clone();
        bytes_b[100] = (bytes_b[100] + 97) % 256;
        let la = tr.eval_logits(&bytes_a[..l]).to_vec();
        let lb = tr.eval_logits(&bytes_b[..l]).to_vec();
        let max_pre: f32 = la[..100 * 256].iter().zip(lb[..100 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_post: f32 = la[100 * 256..101 * 256].iter().zip(lb[100 * 256..101 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_pre < 1e-4, "Phase+MoD CAUSALITY LEAK! max_pre={:.3e}", max_pre);
        assert!(max_post > 1e-4, "Phase+MoD sanity fail: mutating byte 100 did not affect t=100 (max_post={:.3e})", max_post);

        // 2. Finite-difference gradient check (hold tau_pi fixed and disable AUX_LOSS side-term comparison via total objective)
        let x = &bytes_a[..l];
        let y = &bytes_a[1..=l];
        let saved_tau = tr.tau_pi;
        let saved_tau_m = tr.tau_pi_mod;
        tr.zero_grad();
        let _loss0 = tr.forward_backward_batched_accum(x, y, 1, l, 1.0);
        tr.tau_pi = saved_tau;
        tr.tau_pi_mod = saved_tau_m;

        // Helper for exact total loss (main + AUX_LOSS_WEIGHT * aux) at fixed tau_pi
        let total_obj = |tr: &mut Self| -> f32 {
            let main_l = tr.eval_loss(x, y);
            let dl = tr.d_local;
            let mut xe = backend::embed_lookup(&tr.tok_emb, x, dl);
            let eg_idx4 = hash_byte_engram_flat(x, 1, l, tr.engram_n_slots);
            let eraw = backend::engram4_gather(&tr.engram_tables, &eg_idx4, l, tr.engram_hd);
            for b in &tr.enc_blocks {
                let (nx, _) = Self::fwd_local(b, &eraw, &xe, 1, l);
                xe = nx;
            }
            let h_aux = backend::rmsnorm(&xe, &tr.aux_norm, l, dl, 1e-6);
            let aux_logits = backend::linear(&h_aux, &tr.w_aux, l, dl, 256);
            let (aux_l, _) = backend::cross_entropy(&aux_logits, y, l, 256);
            main_l + AUX_LOSS_WEIGHT * aux_l
        };

        let eps = 1e-3f32;
        // Check w_down (4-phase sub-slot projection), w_pool_up (2-bin ordered pool), and mod_coarse_scale
        let wd_v = tr.w_down.to_vec();
        let g_wd = tr.g_w_down.to_vec();
        for &idx in &[0usize, 263, 1029] {
            let mut p = wd_v.clone(); p[idx] += eps; tr.w_down = Buf::from_slice(&p);
            let lp = total_obj(&mut tr);
            let mut m = wd_v.clone(); m[idx] -= eps; tr.w_down = Buf::from_slice(&m);
            let lm = total_obj(&mut tr);
            let num = (lp - lm) / (2.0 * eps);
            assert!((num - g_wd[idx]).abs() < 2e-2, "w_down gradcheck[{}]: num={} ana={}", idx, num, g_wd[idx]);
        }
        tr.w_down = Buf::from_slice(&wd_v);

        let eps_bf = 1e-2f32;
        let wp_v = tr.w_pool_up.to_vec();
        let g_wp = tr.g_w_pool_up.to_vec();
        for &idx in &[0usize, 137, 777] {
            let mut p = wp_v.clone(); p[idx] += eps_bf; tr.w_pool_up = Buf::from_slice(&p);
            let lp = total_obj(&mut tr);
            let mut m = wp_v.clone(); m[idx] -= eps_bf; tr.w_pool_up = Buf::from_slice(&m);
            let lm = total_obj(&mut tr);
            let num = (lp - lm) / (2.0 * eps_bf);
            assert!((num - g_wp[idx]).abs() < 5e-2, "w_pool_up gradcheck[{}]: num={} ana={}", idx, num, g_wp[idx]);
        }
        tr.w_pool_up = Buf::from_slice(&wp_v);

        let ms_v = tr.mod_coarse_scale.to_vec();
        let g_ms = tr.g_mod_coarse_scale.to_vec();
        for &idx in &[0usize, 19, 127] {
            let mut p = ms_v.clone(); p[idx] += eps_bf; tr.mod_coarse_scale = Buf::from_slice(&p);
            let lp = total_obj(&mut tr);
            let mut m = ms_v.clone(); m[idx] -= eps_bf; tr.mod_coarse_scale = Buf::from_slice(&m);
            let lm = total_obj(&mut tr);
            let num = (lp - lm) / (2.0 * eps_bf);
            assert!((num - g_ms[idx]).abs() < 5e-2, "mod_coarse_scale gradcheck[{}]: num={} ana={}", idx, num, g_ms[idx]);
        }
        tr.mod_coarse_scale = Buf::from_slice(&ms_v);

        println!(
            "  [HNetFastCheck] PhaseBridge(2->4) + SameWidth-CausalMoD(4L) PASS! (max_pre={:.1e}, max_post={:.3e}, gradcheck OK)",
            max_pre, max_post
        );
        Self::verify_asym_dtpr_causality_and_gradcheck();
    }

    /// Strict causality & finite-difference analytical gradcheck for Asymmetric Outer (0-FFN Enc + 2L Dec) + Hybrid SWA + DTPR-H (Static & Dyn QAKS-R1Only).
    pub fn verify_asym_dtpr_causality_and_gradcheck() {
        let l = 256usize;
        let bytes_a: Vec<usize> = (0..=l).map(|i| (i * 53 + 29) % 256).collect();
        let mut bytes_b = bytes_a.clone();
        bytes_b[100] = (bytes_b[100] + 113) % 256;
        let x = &bytes_a[..l];
        let y = &bytes_a[1..=l];

        for &mode in &[1u8, 2u8] {
            let mut cfg = crate::mes_paper_bench::make_cfg(256, 256, 4, 3, 64);
            cfg.adaptive_head = 0;
            let v10 = HNetV10Cfg::v9_unet_asym(128, true, 2, mode);
            let mut tr = Self::new_v10(cfg, 91 + mode as u64, v10);
            tr.tau_pi = 5.5;

            let la = tr.eval_logits(&bytes_a[..l]).to_vec();
            let lb = tr.eval_logits(&bytes_b[..l]).to_vec();
            let max_pre: f32 = la[..100 * 256].iter().zip(lb[..100 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_post: f32 = la[100 * 256..101 * 256].iter().zip(lb[100 * 256..101 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_pre < 1e-4, "Asym+DTPR(mode={}) CAUSALITY LEAK! max_pre={:.3e}", mode, max_pre);
            assert!(max_post > 1e-4, "Asym+DTPR(mode={}) sanity fail: max_post={:.3e}", mode, max_post);

            let saved_tau = tr.tau_pi;
            tr.zero_grad();
            let _loss0 = tr.forward_backward_batched_accum(x, y, 1, l, 1.0);
            tr.tau_pi = saved_tau;

            let total_obj = |tr: &mut Self| -> f32 {
                let main_l = tr.eval_loss(x, y);
                let dl = tr.d_local;
                let mut xe = backend::embed_lookup(&tr.tok_emb, x, dl);
                let eg_idx4 = hash_byte_engram_flat(x, 1, l, tr.engram_n_slots);
                let eraw = backend::engram4_gather(&tr.engram_tables, &eg_idx4, l, tr.engram_hd);
                for b in &tr.enc_blocks {
                    let (nx, _) = Self::fwd_local(b, &eraw, &xe, 1, l);
                    xe = nx;
                }
                let h_aux = backend::rmsnorm(&xe, &tr.aux_norm, l, dl, 1e-6);
                let aux_logits = backend::linear(&h_aux, &tr.w_aux, l, dl, 256);
                let (aux_l, _) = backend::cross_entropy(&aux_logits, y, l, 256);
                main_l + AUX_LOSS_WEIGHT * aux_l
            };

            let eps = 2e-3f32;
            // Check DTPR-H out_proj_w & qaks param on trunk_blocks[1], plus 0-FFN enc canon_w
            let ow_v = tr.trunk_blocks[1].out_proj_w.to_vec();
            let g_ow = tr.g_trunk[1].out_proj_w.to_vec();
            for &idx in &[0usize, 131, 777] {
                let mut p = ow_v.clone(); p[idx] += eps; tr.trunk_blocks[1].out_proj_w = Buf::from_slice(&p);
                let lp = total_obj(&mut tr);
                let mut m = ow_v.clone(); m[idx] -= eps; tr.trunk_blocks[1].out_proj_w = Buf::from_slice(&m);
                let lm = total_obj(&mut tr);
                let num = (lp - lm) / (2.0 * eps);
                assert!((num - g_ow[idx]).abs() < 3e-2, "DTPR(mode={}) out_proj_w[{}]: num={} ana={}", mode, idx, num, g_ow[idx]);
            }
            tr.trunk_blocks[1].out_proj_w = Buf::from_slice(&ow_v);

            if mode == 1 {
                let th_v = tr.trunk_blocks[1].q_norm.to_vec();
                let g_th = tr.g_trunk[1].q_norm.to_vec();
                for &idx in &[0usize, 3, 7] {
                    let mut p = th_v.clone(); p[idx] += eps; tr.trunk_blocks[1].q_norm = Buf::from_slice(&p);
                    let lp = total_obj(&mut tr);
                    let mut m = th_v.clone(); m[idx] -= eps; tr.trunk_blocks[1].q_norm = Buf::from_slice(&m);
                    let lm = total_obj(&mut tr);
                    let num = (lp - lm) / (2.0 * eps);
                    assert!((num - g_th[idx]).abs() < 3e-2, "DTPR static theta[{}]: num={} ana={}", idx, num, g_th[idx]);
                }
                tr.trunk_blocks[1].q_norm = Buf::from_slice(&th_v);
            } else {
                let gw_v = tr.trunk_blocks[1].gate_w.to_vec();
                let g_gw = tr.g_trunk[1].gate_w.to_vec();
                for &idx in &[0usize, 19, 257] {
                    let mut p = gw_v.clone(); p[idx] += eps; tr.trunk_blocks[1].gate_w = Buf::from_slice(&p);
                    let lp = total_obj(&mut tr);
                    let mut m = gw_v.clone(); m[idx] -= eps; tr.trunk_blocks[1].gate_w = Buf::from_slice(&m);
                    let lm = total_obj(&mut tr);
                    let num = (lp - lm) / (2.0 * eps);
                    assert!((num - g_gw[idx]).abs() < 3e-2, "DTPR dyn gate_w[{}]: num={} ana={}", idx, num, g_gw[idx]);
                }
                tr.trunk_blocks[1].gate_w = Buf::from_slice(&gw_v);
            }

            let cw_v = tr.dec_blocks[1].canon_w.to_vec();
            let g_cw = tr.g_dec[1].canon_w.to_vec();
            for &idx in &[0usize, 17, 130] {
                let mut p = cw_v.clone(); p[idx] += eps; tr.dec_blocks[1].canon_w = Buf::from_slice(&p);
                let lp = total_obj(&mut tr);
                let mut m = cw_v.clone(); m[idx] -= eps; tr.dec_blocks[1].canon_w = Buf::from_slice(&m);
                let lm = total_obj(&mut tr);
                let num = (lp - lm) / (2.0 * eps);
                assert!((num - g_cw[idx]).abs() < 3e-2, "2L dec[1] canon_w[{}]: num={} ana={}", idx, num, g_cw[idx]);
            }
            tr.dec_blocks[1].canon_w = Buf::from_slice(&cw_v);

            // Verify 0-FFN encoder analytical gradient with router held in clamped constant regime (tau_pi=96.0 -> p_sel=0.05, dp_sel=0)
            tr.tau_pi = 96.0;
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(x, y, 1, l, 1.0);
            tr.tau_pi = 96.0;
            let ecw_v = tr.enc_blocks[0].canon_w.to_vec();
            let g_ecw = tr.g_enc[0].canon_w.to_vec();
            for &idx in &[0usize, 17, 130] {
                let mut p = ecw_v.clone(); p[idx] += eps; tr.enc_blocks[0].canon_w = Buf::from_slice(&p);
                let lp = total_obj(&mut tr);
                let mut m = ecw_v.clone(); m[idx] -= eps; tr.enc_blocks[0].canon_w = Buf::from_slice(&m);
                let lm = total_obj(&mut tr);
                let num = (lp - lm) / (2.0 * eps);
                assert!((num - g_ecw[idx]).abs() < 2e-2, "0-FFN enc canon_w[{}]: num={} ana={}", idx, num, g_ecw[idx]);
            }
            tr.enc_blocks[0].canon_w = Buf::from_slice(&ecw_v);

            // Also smoke-test 2 optimizer steps
            for _ in 0..2 {
                tr.zero_grad();
                let l_st = tr.forward_backward_batched_accum(x, y, 1, l, 1.0);
                let gn = tr.step_opt(1e-3, 0.05, 1.0, 1.0);
                assert!(l_st.is_finite() && gn.is_finite(), "Asym+DTPR(mode={}) NaN/Inf in step_opt", mode);
            }
            println!(
                "  [HNetFastCheck] AsymOuter(0-FFN Enc / 2L Dec) + SWA+DTPR-H(mode={}) PASS! (max_pre={:.1e}, max_post={:.3e}, gradcheck OK)",
                mode, max_pre, max_post
            );
        }

        // Causality & step check for AsymSWA (0-FFN 0-Attn Enc / FA2-SWA(32) Dec)
        let mut cfg_s = crate::mes_paper_bench::make_cfg(256, 256, 4, 3, 0);
        cfg_s.adaptive_head = 0;
        let mut tr_s = Self::new_v10(cfg_s, 99, HNetV10Cfg::v9_unet_asym_swa(128, true, 32, 0));
        tr_s.tau_pi = 5.5;
        let las = tr_s.eval_logits(&bytes_a[..l]).to_vec();
        let lbs = tr_s.eval_logits(&bytes_b[..l]).to_vec();
        let max_pre_s: f32 = las[..100 * 256].iter().zip(lbs[..100 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_post_s: f32 = las[100 * 256..101 * 256].iter().zip(lbs[100 * 256..101 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_pre_s < 1e-4, "AsymSWA CAUSALITY LEAK! max_pre={:.3e}", max_pre_s);
        assert!(max_post_s > 1e-4, "AsymSWA sanity fail: max_post={:.3e}", max_post_s);
        tr_s.zero_grad();
        let ls0 = tr_s.forward_backward_batched_accum(x, y, 1, l, 1.0);
        let gns = tr_s.step_opt(1e-3, 0.05, 1.0, 1.0);
        assert!(ls0.is_finite() && gns.is_finite(), "AsymSWA NaN/Inf");
        println!(
            "  [HNetFastCheck] AsymSWA(0-FFN Enc / FA2-SWA32 Dec) PASS! (max_pre={:.1e}, max_post={:.3e})",
            max_pre_s, max_post_s
        );

        // Causality & finite-difference analytical gradcheck for J-Shaped MicroX2 (1B -> 4.3B -> 24B + DTPR-H)
        let mut cfg_m2 = crate::mes_paper_bench::make_cfg(256, 256, 4, 3, 0);
        cfg_m2.adaptive_head = 0;
        let mut tr_m2 = Self::new_v10(cfg_m2, 107, HNetV10Cfg::v9_micro_x2(128, 4.3, 24.0, 1));
        tr_m2.tau_pi = 6.0;
        tr_m2.micro2.as_mut().unwrap().tau_pi2 = 18.0;
        let lam2 = tr_m2.eval_logits(&bytes_a[..l]).to_vec();
        let lbm2 = tr_m2.eval_logits(&bytes_b[..l]).to_vec();
        let max_pre_m2: f32 = lam2[..100 * 256].iter().zip(lbm2[..100 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_post_m2: f32 = lam2[100 * 256..101 * 256].iter().zip(lbm2[100 * 256..101 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_pre_m2 < 1e-4, "MicroX2 CAUSALITY LEAK! max_pre={:.3e}", max_pre_m2);
        assert!(max_post_m2 > 1e-4, "MicroX2 sanity fail: max_post={:.3e}", max_post_m2);

        let saved_t1 = tr_m2.tau_pi;
        let saved_t2 = tr_m2.micro2.as_ref().unwrap().tau_pi2;
        tr_m2.zero_grad();
        let _ = tr_m2.forward_backward_batched_accum(x, y, 1, l, 1.0);
        tr_m2.tau_pi = saved_t1;
        tr_m2.micro2.as_mut().unwrap().tau_pi2 = saved_t2;

        let total_obj_m2 = |tr: &mut Self| -> f32 {
            let main_l = tr.eval_loss(x, y);
            let dl = tr.d_local;
            let mut xe = backend::embed_lookup(&tr.tok_emb, x, dl);
            let eg_idx4 = hash_byte_engram_flat(x, 1, l, tr.engram_n_slots);
            let eraw = backend::engram4_gather(&tr.engram_tables, &eg_idx4, l, tr.engram_hd);
            for b in &tr.enc_blocks {
                let (nx, _) = Self::fwd_local(b, &eraw, &xe, 1, l);
                xe = nx;
            }
            let h_aux = backend::rmsnorm(&xe, &tr.aux_norm, l, dl, 1e-6);
            let aux_logits = backend::linear(&h_aux, &tr.w_aux, l, dl, 256);
            let (aux_l, _) = backend::cross_entropy(&aux_logits, y, l, 256);
            main_l + AUX_LOSS_WEIGHT * aux_l
        };

        let eps = 2e-3f32;
        let ec2_v = tr_m2.micro2.as_ref().unwrap().enc_canon.to_vec();
        let g_ec2 = tr_m2.micro2.as_ref().unwrap().g_enc_canon.to_vec();
        for &idx in &[0usize, 19, 141] {
            let mut p = ec2_v.clone(); p[idx] += eps; tr_m2.micro2.as_mut().unwrap().enc_canon = Buf::from_slice(&p);
            let lp = total_obj_m2(&mut tr_m2);
            let mut m = ec2_v.clone(); m[idx] -= eps; tr_m2.micro2.as_mut().unwrap().enc_canon = Buf::from_slice(&m);
            let lm = total_obj_m2(&mut tr_m2);
            let num = (lp - lm) / (2.0 * eps);
            assert!((num - g_ec2[idx]).abs() < 3e-2, "MicroX2 enc_canon[{}]: num={} ana={}", idx, num, g_ec2[idx]);
        }
        tr_m2.micro2.as_mut().unwrap().enc_canon = Buf::from_slice(&ec2_v);

        let dw1_v = tr_m2.micro2.as_ref().unwrap().dec_w1.to_vec();
        let g_dw1 = tr_m2.micro2.as_ref().unwrap().g_dec_w1.to_vec();
        for &idx in &[0usize, 257, 1031] {
            let mut p = dw1_v.clone(); p[idx] += eps; tr_m2.micro2.as_mut().unwrap().dec_w1 = Buf::from_slice(&p);
            let lp = total_obj_m2(&mut tr_m2);
            let mut m = dw1_v.clone(); m[idx] -= eps; tr_m2.micro2.as_mut().unwrap().dec_w1 = Buf::from_slice(&m);
            let lm = total_obj_m2(&mut tr_m2);
            let num = (lp - lm) / (2.0 * eps);
            assert!((num - g_dw1[idx]).abs() < 3e-2, "MicroX2 dec_w1[{}]: num={} ana={}", idx, num, g_dw1[idx]);
        }
        tr_m2.micro2.as_mut().unwrap().dec_w1 = Buf::from_slice(&dw1_v);

        for _ in 0..2 {
            tr_m2.zero_grad();
            let lm_st = tr_m2.forward_backward_batched_accum(x, y, 1, l, 1.0);
            let gnm = tr_m2.step_opt(1e-3, 0.05, 1.0, 1.0);
            assert!(lm_st.is_finite() && gnm.is_finite(), "MicroX2 NaN/Inf in step_opt");
        }
        println!(
            "  [HNetFastCheck] MicroX2(1B->4.3B->24B J-Shaped + DTPR-H) PASS! (max_pre={:.1e}, max_post={:.3e}, gradcheck OK)",
            max_pre_m2, max_post_m2
        );

        // Causality & finite-difference analytical gradcheck for MicroX2+ (s2_mode=1: Word-SWA32 + 2Bin/4Phase, s2_mode=2: Word-DTPR-H + 2Bin/4Phase)
        for &(s2m, tag) in &[(1u8, "Word-SWA32"), (2u8, "Word-DTPR-H")] {
            let mut cfg_p = crate::mes_paper_bench::make_cfg(256, 256, 4, 3, 0);
            cfg_p.adaptive_head = 0;
            // Use FP32 FFN for tight finite-difference gradcheck
            let mut tr_p = Self::new_v10(cfg_p, 131 + s2m as u64, HNetV10Cfg::v9_micro_x2_plus(128, 4.0, 24.0, 1, s2m));
            tr_p.tau_pi = 6.0;
            tr_p.micro2.as_mut().unwrap().tau_pi2 = 18.0;
            let lap = tr_p.eval_logits(&bytes_a[..l]).to_vec();
            let lbp = tr_p.eval_logits(&bytes_b[..l]).to_vec();
            let max_pre_p: f32 = lap[..100 * 256].iter().zip(lbp[..100 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_post_p: f32 = lap[100 * 256..101 * 256].iter().zip(lbp[100 * 256..101 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_pre_p < 1e-4, "MicroX2+({}) CAUSALITY LEAK! max_pre={:.3e}", tag, max_pre_p);
            assert!(max_post_p > 1e-4, "MicroX2+({}) sanity fail: max_post={:.3e}", tag, max_post_p);

            let st1 = tr_p.tau_pi;
            let st2 = tr_p.micro2.as_ref().unwrap().tau_pi2;
            tr_p.zero_grad();
            let _ = tr_p.forward_backward_batched_accum(x, y, 1, l, 1.0);
            tr_p.tau_pi = st1;
            tr_p.micro2.as_mut().unwrap().tau_pi2 = st2;

            // Check w_pool2_up (Ordered 2-Bin Clause Pack), 4-phase w_down, and word_block.qkv_w
            let wp2_v = tr_p.micro2.as_ref().unwrap().w_pool2_up.to_vec();
            let g_wp2 = tr_p.micro2.as_ref().unwrap().g_w_pool2_up.to_vec();
            for &idx in &[0usize, 137, 521] {
                let mut p = wp2_v.clone(); p[idx] += eps; tr_p.micro2.as_mut().unwrap().w_pool2_up = Buf::from_slice(&p);
                let lp = total_obj_m2(&mut tr_p);
                let mut m = wp2_v.clone(); m[idx] -= eps; tr_p.micro2.as_mut().unwrap().w_pool2_up = Buf::from_slice(&m);
                let lm = total_obj_m2(&mut tr_p);
                let num = (lp - lm) / (2.0 * eps);
                assert!((num - g_wp2[idx]).abs() < 3e-2, "MicroX2+({}) w_pool2_up[{}]: num={} ana={}", tag, idx, num, g_wp2[idx]);
            }
            tr_p.micro2.as_mut().unwrap().w_pool2_up = Buf::from_slice(&wp2_v);

            let wd4_v = tr_p.w_down.to_vec();
            let g_wd4 = tr_p.g_w_down.to_vec();
            for &idx in &[0usize, 311, 2053] {
                let mut p = wd4_v.clone(); p[idx] += eps; tr_p.w_down = Buf::from_slice(&p);
                let lp = total_obj_m2(&mut tr_p);
                let mut m = wd4_v.clone(); m[idx] -= eps; tr_p.w_down = Buf::from_slice(&m);
                let lm = total_obj_m2(&mut tr_p);
                let num = (lp - lm) / (2.0 * eps);
                assert!((num - g_wd4[idx]).abs() < 3e-2, "MicroX2+({}) w_down4[{}]: num={} ana={}", tag, idx, num, g_wd4[idx]);
            }
            tr_p.w_down = Buf::from_slice(&wd4_v);

            let wq_v = tr_p.micro2.as_ref().unwrap().word_block.as_ref().unwrap().qkv_w.to_vec();
            let g_wq = tr_p.micro2.as_ref().unwrap().g_word_block.as_ref().unwrap().qkv_w.to_vec();
            for &idx in &[0usize, 129, 773] {
                let mut p = wq_v.clone(); p[idx] += eps;
                tr_p.micro2.as_mut().unwrap().word_block.as_mut().unwrap().qkv_w = Buf::from_slice(&p);
                let lp = total_obj_m2(&mut tr_p);
                let mut m = wq_v.clone(); m[idx] -= eps;
                tr_p.micro2.as_mut().unwrap().word_block.as_mut().unwrap().qkv_w = Buf::from_slice(&m);
                let lm = total_obj_m2(&mut tr_p);
                let num = (lp - lm) / (2.0 * eps);
                assert!((num - g_wq[idx]).abs() < 3e-2, "MicroX2+({}) word_qkv[{}]: num={} ana={}", tag, idx, num, g_wq[idx]);
            }
            tr_p.micro2.as_mut().unwrap().word_block.as_mut().unwrap().qkv_w = Buf::from_slice(&wq_v);

            for _ in 0..2 {
                tr_p.zero_grad();
                let l_st = tr_p.forward_backward_batched_accum(x, y, 1, l, 1.0);
                let gn_st = tr_p.step_opt(1e-3, 0.05, 1.0, 1.0);
                assert!(l_st.is_finite() && gn_st.is_finite(), "MicroX2+({}) NaN/Inf in step_opt", tag);
            }
            println!(
                "  [HNetFastCheck] MicroX2+({}, 2Bin-Pack + 4Phase-Unpack + 24B Trunk) PASS! (max_pre={:.1e}, max_post={:.3e}, gradcheck OK)",
                tag, max_pre_p, max_post_p
            );
        }
    }

    fn forward_backward_micro2(
        &mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let dl = self.d_local;
        let dt = self.d_trunk;
        let m_max = compute_m_max(seq_len, self.v10.target_chunk_bytes);
        let total_m1 = batch * m_max;
        let skip_bridge = self.v10.skip_bridge_proj && dl == dt;

        // 1. Byte 0-FFN Micro-Encoder 1 + Surprisal-LIF Stage 1 (T -> M1 words)
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, batch, seq_len, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, rows, self.engram_hd);
        let mut enc_tapes = Vec::with_capacity(self.enc_blocks.len());
        for b in &self.enc_blocks {
            let (nx, tape) = Self::fwd_local(b, &eraw, &x, batch, seq_len);
            x = nx;
            enc_tapes.push(tape);
        }
        let x_enc = x;

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, rows, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, rows, dl, 256);
        let surp_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, batch, seq_len);

        let (sel_idx, p_sel, chunk_of_tok, chunk_pos, _phasor_pos, pool_dst, _span_start, _span_end, _dec_start, _dec_end, seq_offs, span_h0, span_h1, uncapped_rate) =
            self.run_surprisal_lif_router(tokens, &surp_cpu, batch, seq_len, m_max);

        let cap_rate = 0.95f32 * (m_max as f32) / (seq_len.max(1) as f32);
        let target_rate = if self.v10.target_chunk_bytes > 0.0 {
            (1.0f32 / self.v10.target_chunk_bytes).min(cap_rate)
        } else {
            cap_rate
        };
        let err = uncapped_rate - target_rate;
        self.tau_pi = (self.tau_pi * (1.0 + 0.15 * err) + 0.8 * err).clamp(1.0, 192.0);
        self.last_mean_chunk_len = 1.0 / uncapped_rate.max(1e-3);

        let c_bnd = backend::gather_rows(&x_enc, &sel_idx, dl);
        let mut c_pool_sum = Buf::zeros((total_m1 + 1) * dl);
        backend::scatter_add_rows(&x_enc, &pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, total_m1, dl, 1e-6);
        let cb = backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, total_m1, dl);

        // 2. Word 0-FFN Micro-Encoder 2 (Canon-4 over words) + 2-Head Span-Engram + Stage-2 Clause LIF (M1 -> M2 ~24B)
        let s2_mode = self.micro2.as_ref().unwrap().s2_mode;
        let p_dec = self.v10.phase_dec_k.max(1);
        let use_pool2_s2 = s2_mode > 0 && !skip_bridge;

        let (r2, hw1, w_enc, s_raw, s_proj, w_span, c2_bnd, c2_pool_sum, c2_pool_norm, c2_dl, mut c) = {
            let m2 = self.micro2.as_mut().unwrap();
            let hw1 = backend::rmsnorm(&cb, &m2.enc_norm, total_m1, dl, 1e-6);
            let cw4 = backend::canon4_fwd_batched(&hw1, &m2.enc_canon, batch, m_max, dl);
            let w_enc = backend::axpy(&cb, &cw4, 1.0);

            let s0 = backend::gather_rows(&self.span_tables[0], &span_h0, self.span_hd);
            let s1 = backend::gather_rows(&self.span_tables[1], &span_h1, self.span_hd);
            let s_raw = backend::concat_halves(&s0, &s1, total_m1, self.span_hd);
            let s_proj = backend::linear(&s_raw, &self.w_span_proj, total_m1, 2 * self.span_hd, dl);
            let w_span = backend::ctx_gate_add_fwd(&w_enc, &w_enc, &s_proj, &self.span_gate, total_m1, dl);

            let r2 = m2.run_router(&surp_cpu, &sel_idx, &p_sel, batch, seq_len, m_max, true);
            let total_m2 = batch * r2.m2;
            let c2_bnd = backend::gather_rows(&w_span, &r2.sel_idx, dl);
            if use_pool2_s2 {
                let mut c2_pool_sum = Buf::zeros((2 * total_m2 + 1) * dl);
                backend::scatter_add_rows(&w_span, &r2.pool2_dst, &mut c2_pool_sum, dl);
                let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &m2.pool_norm, 2 * total_m2, dl, 1e-6);
                let up_b = backend::linear(&c2_bnd, &self.w_up, total_m2, dl, dt);
                let up_p = backend::linear(&c2_pool_norm, &m2.w_pool2_up, total_m2, 2 * dl, dt);
                let c_init = backend::axpy(&up_b, &up_p, 1.0);
                (r2, hw1, w_enc, s_raw, s_proj, w_span, c2_bnd, c2_pool_sum, c2_pool_norm, Buf::zeros(1), c_init)
            } else {
                let mut c2_pool_sum = Buf::zeros((total_m2 + 1) * dl);
                backend::scatter_add_rows(&w_span, &r2.pool_dst, &mut c2_pool_sum, dl);
                let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &m2.pool_norm, total_m2, dl, 1e-6);
                let c2_dl = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, &m2.pool_scale, total_m2, dl);
                let c_init = if skip_bridge {
                    clone_buf(&c2_dl)
                } else {
                    backend::linear(&c2_dl, &self.w_up, total_m2, dl, dt)
                };
                (r2, hw1, w_enc, s_raw, s_proj, w_span, c2_bnd, c2_pool_sum, c2_pool_norm, c2_dl, c_init)
            }
        };

        let total_m2 = batch * r2.m2;

        // 3. Clause Trunk (runs on M2 = 64 slots at T=1024, M2 = 192 slots at T=4096!)
        let mut trunk_tapes = Vec::with_capacity(self.trunk_blocks.len());
        let mut v_first: Option<Buf> = None;
        for (l, b) in self.trunk_blocks.iter_mut().enumerate() {
            let (nc, tape, vr) = Self::fwd_trunk(b, &c, batch, r2.m2, if l > 0 { v_first.as_ref() } else { None }, true);
            c = nc;
            trunk_tapes.push(tape);
            if l == 0 { v_first = Some(vr); }
        }
        let c_out = c;

        // 4. Clause -> Word De-Chunk (+ optional 4-Phase Unpack) + Word Decoder (Canon-4 + FFN or Stateful SWA32 / DTPR-H)
        let p2_buf = Buf::from_slice(&r2.p_sel);
        let c2_bar = backend::hnet_ema_fwd(&c_out, &p2_buf, &r2.seq_offs, batch, dt);
        let phase2_mid: Vec<i32> = if p_dec > 1 {
            r2.chunk_of_mid.iter().zip(r2.pos_in_s2.iter())
                .map(|(&s, &p)| s * (p_dec as i32) + (p.min(p_dec - 1) as i32))
                .collect()
        } else {
            Vec::new()
        };
        let c2_bar_dl = if skip_bridge && p_dec == 1 {
            clone_buf(&c2_bar)
        } else {
            backend::linear(&c2_bar, &self.w_down, total_m2, dt, p_dec * dl)
        };
        let c2_at_w = if p_dec > 1 {
            backend::gather_rows(&c2_bar_dl, &phase2_mid, dl)
        } else {
            backend::gather_rows(&c2_bar_dl, &r2.chunk_of_mid, dl)
        };

        let (w_dec_in, hw_d1, w_d1, hw_d2, w_ffn_u, w_ffn_a, w_ffn_bf16, wb_tape, w_dec_out) = {
            let m2 = self.micro2.as_mut().unwrap();
            let w_dec0 = backend::vec_scale_add_fwd(&w_span, &c2_at_w, &m2.coarse_scale, total_m1, dl);
            let w_pos = backend::embed_lookup(&m2.word_pos_emb, &r2.pos_in_s2, dl);
            let w_dec_in = backend::axpy(&w_dec0, &w_pos, 1.0);
            let hw_d1 = backend::rmsnorm(&w_dec_in, &m2.dec_norm1, total_m1, dl, 1e-6);
            let cw_d4 = backend::canon4_fwd_batched(&hw_d1, &m2.dec_canon, batch, m_max, dl);
            let w_d1 = backend::axpy(&w_dec_in, &cw_d4, 1.0);
            if let Some(ref mut wb) = m2.word_block {
                let (wo, wtape, _) = Self::fwd_trunk(wb, &w_d1, batch, m_max, None, true);
                (w_dec_in, hw_d1, w_d1, Buf::zeros(1), Buf::zeros(1), None, false, Some(wtape), wo)
            } else {
                let hw_d2 = backend::rmsnorm(&w_d1, &m2.dec_norm2, total_m1, dl, 1e-6);
                let (w_dec_out, u, a, bf) = if backend::is_fast_gemm() && (total_m1 * dl * 2 * dl) >= 4_000_000 && (total_m1 * 2 * dl) % 2 == 0 {
                    let mut wo = clone_buf(&w_d1);
                    let u_bf = backend::ffn_relu2_fwd_bf16(&hw_d2, &m2.dec_w1, &m2.dec_w2, &mut wo, total_m1, dl, 2 * dl);
                    (wo, u_bf, None, true)
                } else {
                    let u = backend::linear(&hw_d2, &m2.dec_w1, total_m1, dl, 2 * dl);
                    let a = backend::relu2(&u);
                    let out = backend::linear(&a, &m2.dec_w2, total_m1, 2 * dl, dl);
                    (backend::axpy(&w_d1, &out, 1.0), u, Some(a), false)
                };
                (w_dec_in, hw_d1, w_d1, hw_d2, u, a, bf, None, w_dec_out)
            }
        };

        let p1_buf = Buf::from_slice(&p_sel);
        let w_bar = backend::hnet_ema_fwd(&w_dec_out, &p1_buf, &seq_offs, batch, dl);
        let c_full = backend::gather_rows(&w_bar, &chunk_of_tok, dl);
        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &chunk_pos, dl);
        let mut x_dec = backend::axpy(&x_dec0, &pos_emb, 1.0);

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

        // === Backward ===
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
        let mut d_wbar = Buf::zeros(total_m1 * dl);
        backend::scatter_add_rows(&dc_full, &chunk_of_tok, &mut d_wbar, dl);
        let (dw_dec_out, _) = backend::hnet_ema_bwd(&w_dec_out, &w_bar, &p1_buf, &seq_offs, &d_wbar, batch, total_m1, dl);

        let (dw_dec_in, dc2_at_w) = {
            let m2 = self.micro2.as_mut().unwrap();
            let dw_d1 = if let (Some(ref wb), Some(ref mut gwb), Some(ref wt)) = (&m2.word_block, &mut m2.g_word_block, &wb_tape) {
                Self::bwd_trunk(wb, wt, &dw_dec_out, gwb, None, None, None)
            } else {
                let dhw_d2 = if w_ffn_bf16 {
                    backend::ffn_relu2_bwd_bf16(&dw_dec_out, &hw_d2, &w_ffn_u, &m2.dec_w1, &m2.dec_w2, &mut m2.g_dec_w1, &mut m2.g_dec_w2, total_m1, dl, 2 * dl)
                } else {
                    let da = backend::linear_backward(&dw_dec_out, w_ffn_a.as_ref().unwrap(), &m2.dec_w2, &mut m2.g_dec_w2, total_m1, 2 * dl, dl);
                    let du = backend::relu2_backward(&w_ffn_u, &da);
                    backend::linear_backward(&du, &hw_d2, &m2.dec_w1, &mut m2.g_dec_w1, total_m1, dl, 2 * dl)
                };
                let dw_d1_norm = backend::rmsnorm_backward(&w_d1, &m2.dec_norm2, &dhw_d2, &mut m2.g_dec_norm2, total_m1, dl, 1e-6);
                backend::axpy(&dw_dec_out, &dw_d1_norm, 1.0)
            };
            let dhw_d1 = backend::canon4_bwd_batched(&hw_d1, &m2.dec_canon, &dw_d1, &mut m2.g_dec_canon, batch, m_max, dl);
            let dw_in_norm = backend::rmsnorm_backward(&w_dec_in, &m2.dec_norm1, &dhw_d1, &mut m2.g_dec_norm1, total_m1, dl, 1e-6);
            let dw_dec_in = backend::axpy(&dw_d1, &dw_in_norm, 1.0);
            backend::embed_backward(&dw_dec_in, &r2.pos_in_s2, &mut m2.g_word_pos_emb, dl);
            let dc2_at_w = backend::vec_scale_bwd(&c2_at_w, &m2.coarse_scale, &dw_dec_in, &mut m2.g_coarse_scale, total_m1, dl);
            (dw_dec_in, dc2_at_w)
        };

        let mut d_c2bar_dl = Buf::zeros(total_m2 * p_dec * dl);
        if p_dec > 1 {
            backend::scatter_add_rows(&dc2_at_w, &phase2_mid, &mut d_c2bar_dl, dl);
        } else {
            backend::scatter_add_rows(&dc2_at_w, &r2.chunk_of_mid, &mut d_c2bar_dl, dl);
        }
        let d_c2bar = if skip_bridge && p_dec == 1 {
            d_c2bar_dl
        } else {
            backend::linear_backward(&d_c2bar_dl, &c2_bar, &self.w_down, &mut self.g_w_down, total_m2, dt, p_dec * dl)
        };
        let (mut dc, _) = backend::hnet_ema_bwd(&c_out, &c2_bar, &p2_buf, &r2.seq_offs, &d_c2bar, batch, total_m2, dt);

        let mut dv_first_acc = Buf::zeros(total_m2 * dt);
        for i in (0..self.trunk_blocks.len()).rev() {
            dc = if i > 0 {
                Self::bwd_trunk(&self.trunk_blocks[i], &trunk_tapes[i], &dc, &mut self.g_trunk[i], v_first.as_ref(), Some(&mut dv_first_acc), None)
            } else {
                Self::bwd_trunk(&self.trunk_blocks[i], &trunk_tapes[i], &dc, &mut self.g_trunk[i], None, None, Some(&dv_first_acc))
            };
        }

        let dw_span = if use_pool2_s2 {
            let dc2_bnd = backend::linear_backward(&dc, &c2_bnd, &self.w_up, &mut self.g_w_up, total_m2, dl, dt);
            let m2 = self.micro2.as_mut().unwrap();
            let dc2_pool_norm = backend::linear_backward(&dc, &c2_pool_norm, &m2.w_pool2_up, &mut m2.g_w_pool2_up, total_m2, 2 * dl, dt);
            let dc2_pool_sum = backend::rmsnorm_backward(&c2_pool_sum, &m2.pool_norm, &dc2_pool_norm, &mut m2.g_pool_norm, 2 * total_m2, dl, 1e-6);
            let mut dc2_pool_pad = Buf::zeros((2 * total_m2 + 1) * dl);
            dc2_pool_pad.copy_range_from(0, &dc2_pool_sum, 0, 2 * total_m2 * dl);
            let dw_pool = backend::gather_rows(&dc2_pool_pad, &r2.pool2_dst, dl);
            let mut dws = backend::axpy(&dw_dec_in, &dw_pool, 1.0);
            backend::scatter_add_rows(&dc2_bnd, &r2.sel_idx, &mut dws, dl);
            dws
        } else {
            let dc2_dl = if skip_bridge {
                dc
            } else {
                backend::linear_backward(&dc, &c2_dl, &self.w_up, &mut self.g_w_up, total_m2, dl, dt)
            };
            let m2 = self.micro2.as_mut().unwrap();
            let dc2_pool_norm = backend::vec_scale_bwd(&c2_pool_norm, &m2.pool_scale, &dc2_dl, &mut m2.g_pool_scale, total_m2, dl);
            let dc2_pool_sum = backend::rmsnorm_backward(&c2_pool_sum, &m2.pool_norm, &dc2_pool_norm, &mut m2.g_pool_norm, total_m2, dl, 1e-6);
            let mut dc2_pool_pad = Buf::zeros((total_m2 + 1) * dl);
            dc2_pool_pad.copy_range_from(0, &dc2_pool_sum, 0, total_m2 * dl);
            let dw_pool = backend::gather_rows(&dc2_pool_pad, &r2.pool_dst, dl);
            let mut dws = backend::axpy(&dw_dec_in, &dw_pool, 1.0);
            backend::scatter_add_rows(&dc2_dl, &r2.sel_idx, &mut dws, dl);
            dws
        };

        let (dw_enc_ctx, ds_proj) = backend::ctx_gate_bwd(&w_enc, &s_proj, &self.span_gate, &dw_span, &mut self.g_span_gate, total_m1, dl);
        let ds_raw = backend::linear_backward(&ds_proj, &s_raw, &self.w_span_proj, &mut self.g_w_span_proj, total_m1, 2 * self.span_hd, dl);
        let (ds0, ds1) = backend::split_halves(&ds_raw, total_m1, self.span_hd);
        backend::scatter_add_rows(&ds0, &span_h0, &mut self.g_span_tables[0], self.span_hd);
        backend::scatter_add_rows(&ds1, &span_h1, &mut self.g_span_tables[1], self.span_hd);
        let dw_enc = backend::axpy(&dw_span, &dw_enc_ctx, 1.0);

        let dc_byte = {
            let m2 = self.micro2.as_mut().unwrap();
            let dhw1 = backend::canon4_bwd_batched(&hw1, &m2.enc_canon, &dw_enc, &mut m2.g_enc_canon, batch, m_max, dl);
            let dcb_norm = backend::rmsnorm_backward(&cb, &m2.enc_norm, &dhw1, &mut m2.g_enc_norm, total_m1, dl, 1e-6);
            backend::axpy(&dw_enc, &dcb_norm, 1.0)
        };

        let dc_pool_norm = backend::vec_scale_bwd(&c_pool_norm, &self.pool_scale, &dc_byte, &mut self.g_pool_scale, total_m1, dl);
        let dc_pool_sum = backend::rmsnorm_backward(&c_pool_sum, &self.pool_norm, &dc_pool_norm, &mut self.g_pool_norm, total_m1, dl, 1e-6);
        let mut dc_pool_pad = Buf::zeros((total_m1 + 1) * dl);
        dc_pool_pad.copy_range_from(0, &dc_pool_sum, 0, total_m1 * dl);
        let dx_pool = backend::gather_rows(&dc_pool_pad, &pool_dst, dl);
        let mut dx_enc = backend::axpy(&dx, &dx_pool, 1.0);
        backend::scatter_add_rows(&dc_byte, &sel_idx, &mut dx_enc, dl);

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

    fn eval_logits_micro2(&mut self, tokens: &[usize]) -> Buf {
        let l = tokens.len();
        let dl = self.d_local;
        let dt = self.d_trunk;
        let m_max = compute_m_max(l, self.v10.target_chunk_bytes);
        let skip_bridge = self.v10.skip_bridge_proj && dl == dt;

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
        let (sel_idx, p_sel, chunk_of_tok, chunk_pos, _phasor_pos, pool_dst, _span_start, _span_end, _dec_start, _dec_end, seq_offs, span_h0, span_h1, _) =
            self.run_surprisal_lif_router(tokens, &surp_cpu, 1, l, m_max);

        let c_bnd = backend::gather_rows(&x_enc, &sel_idx, dl);
        let mut c_pool_sum = Buf::zeros((m_max + 1) * dl);
        backend::scatter_add_rows(&x_enc, &pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, m_max, dl, 1e-6);
        let cb = backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, m_max, dl);

        let s2_mode = self.micro2.as_ref().unwrap().s2_mode;
        let p_dec = self.v10.phase_dec_k.max(1);
        let use_pool2_s2 = s2_mode > 0 && !skip_bridge;

        let (r2, w_span, mut c) = {
            let m2 = self.micro2.as_mut().unwrap();
            let hw1 = backend::rmsnorm(&cb, &m2.enc_norm, m_max, dl, 1e-6);
            let cw4 = backend::canon4_fwd_batched(&hw1, &m2.enc_canon, 1, m_max, dl);
            let w_enc = backend::axpy(&cb, &cw4, 1.0);

            let s0 = backend::gather_rows(&self.span_tables[0], &span_h0, self.span_hd);
            let s1 = backend::gather_rows(&self.span_tables[1], &span_h1, self.span_hd);
            let s_raw = backend::concat_halves(&s0, &s1, m_max, self.span_hd);
            let s_proj = backend::linear(&s_raw, &self.w_span_proj, m_max, 2 * self.span_hd, dl);
            let w_span = backend::ctx_gate_add_fwd(&w_enc, &w_enc, &s_proj, &self.span_gate, m_max, dl);

            let r2 = m2.run_router(&surp_cpu, &sel_idx, &p_sel, 1, l, m_max, false);
            let c2_bnd = backend::gather_rows(&w_span, &r2.sel_idx, dl);
            let c_init = if use_pool2_s2 {
                let mut c2_pool_sum = Buf::zeros((2 * r2.m2 + 1) * dl);
                backend::scatter_add_rows(&w_span, &r2.pool2_dst, &mut c2_pool_sum, dl);
                let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &m2.pool_norm, 2 * r2.m2, dl, 1e-6);
                let up_b = backend::linear(&c2_bnd, &self.w_up, r2.m2, dl, dt);
                let up_p = backend::linear(&c2_pool_norm, &m2.w_pool2_up, r2.m2, 2 * dl, dt);
                backend::axpy(&up_b, &up_p, 1.0)
            } else {
                let mut c2_pool_sum = Buf::zeros((r2.m2 + 1) * dl);
                backend::scatter_add_rows(&w_span, &r2.pool_dst, &mut c2_pool_sum, dl);
                let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, &m2.pool_norm, r2.m2, dl, 1e-6);
                let c2_dl = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, &m2.pool_scale, r2.m2, dl);
                if skip_bridge { c2_dl } else { backend::linear(&c2_dl, &self.w_up, r2.m2, dl, dt) }
            };
            (r2, w_span, c_init)
        };

        let mut v_first: Option<Buf> = None;
        for (i, b) in self.trunk_blocks.iter_mut().enumerate() {
            let (nc, _, vr) = Self::fwd_trunk(b, &c, 1, r2.m2, if i > 0 { v_first.as_ref() } else { None }, false);
            c = nc;
            if i == 0 { v_first = Some(vr); }
        }

        let p2_buf = Buf::from_slice(&r2.p_sel);
        let c2_bar = backend::hnet_ema_fwd(&c, &p2_buf, &r2.seq_offs, 1, dt);
        let c2_bar_dl = if skip_bridge && p_dec == 1 { c2_bar } else { backend::linear(&c2_bar, &self.w_down, r2.m2, dt, p_dec * dl) };
        let c2_at_w = if p_dec > 1 {
            let phase2_mid: Vec<i32> = r2.chunk_of_mid.iter().zip(r2.pos_in_s2.iter())
                .map(|(&s, &p)| s * (p_dec as i32) + (p.min(p_dec - 1) as i32))
                .collect();
            backend::gather_rows(&c2_bar_dl, &phase2_mid, dl)
        } else {
            backend::gather_rows(&c2_bar_dl, &r2.chunk_of_mid, dl)
        };

        let w_dec_out = {
            let m2 = self.micro2.as_mut().unwrap();
            let w_dec0 = backend::vec_scale_add_fwd(&w_span, &c2_at_w, &m2.coarse_scale, m_max, dl);
            let w_pos = backend::embed_lookup(&m2.word_pos_emb, &r2.pos_in_s2, dl);
            let w_dec_in = backend::axpy(&w_dec0, &w_pos, 1.0);
            let hw_d1 = backend::rmsnorm(&w_dec_in, &m2.dec_norm1, m_max, dl, 1e-6);
            let cw_d4 = backend::canon4_fwd_batched(&hw_d1, &m2.dec_canon, 1, m_max, dl);
            let w_d1 = backend::axpy(&w_dec_in, &cw_d4, 1.0);
            if let Some(ref mut wb) = m2.word_block {
                let (wo, _, _) = Self::fwd_trunk(wb, &w_d1, 1, m_max, None, false);
                wo
            } else {
                let hw_d2 = backend::rmsnorm(&w_d1, &m2.dec_norm2, m_max, dl, 1e-6);
                if backend::is_fast_gemm() && (m_max * dl * 2 * dl) >= 4_000_000 && (m_max * 2 * dl) % 2 == 0 {
                    let mut wo = clone_buf(&w_d1);
                    let _ = backend::ffn_relu2_fwd_bf16(&hw_d2, &m2.dec_w1, &m2.dec_w2, &mut wo, m_max, dl, 2 * dl);
                    wo
                } else {
                    let u = backend::linear(&hw_d2, &m2.dec_w1, m_max, dl, 2 * dl);
                    let a = backend::relu2(&u);
                    let out = backend::linear(&a, &m2.dec_w2, m_max, 2 * dl, dl);
                    backend::axpy(&w_d1, &out, 1.0)
                }
            }
        };

        let p1_buf = Buf::from_slice(&p_sel);
        let w_bar = backend::hnet_ema_fwd(&w_dec_out, &p1_buf, &seq_offs, 1, dl);
        let c_full = backend::gather_rows(&w_bar, &chunk_of_tok, dl);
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
        backend::linear(&h_f, &self.lm_head, l, dl, 256)
    }
}

// =============================================================================
// 4. PixelHNetTrainer (v11): Fused Engram-Conditional Pixel (K=3 / K=4)
//    Zero T=1024 Local Enc/Dec, zero LIF router, zero aux_head, zero EMA.
//    Cross-boundary 4-head Byte-Engram at patch input & conditional byte head.
// =============================================================================

pub struct PixelHNetTrainer {
    #[allow(dead_code)]
    pub cfg: ModelConfig,
    pub patch_k: usize,
    pub d_b: usize,
    pub d_h: usize,
    pub d_trunk: usize,
    pub engram_n_slots: usize,
    pub engram_hd: usize,

    // Parameters
    byte_emb: Buf,              // [257, d_b] (index 256 = BOS)
    engram_tables: Vec<Buf>,    // 4 x [engram_n_slots, engram_hd]
    patch_proj: Buf,            // [d_trunk, K * (d_b + 4 * engram_hd)]
    trunk_blocks: Vec<MesTrunkBlock>,
    final_norm: Buf,            // [d_trunk]
    head_proj: Buf,             // [K * d_h, d_trunk]
    eg_head_proj: Buf,          // [d_h, 4 * engram_hd]
    cond_emb: Buf,              // [(K*(K-1)/2) * 256, d_h]
    w_mix: Buf,                 // [d_h, d_h]
    head_norm: Buf,             // [d_h]
    w_lm: Buf,                  // [256, d_h]

    // Gradients
    g_byte_emb: Buf,
    g_engram_tables: Vec<Buf>,
    g_patch_proj: Buf,
    g_trunk: Vec<MesTrunkGrads>,
    g_final_norm: Buf,
    g_head_proj: Buf,
    g_eg_head_proj: Buf,
    g_cond_emb: Buf,
    g_w_mix: Buf,
    g_head_norm: Buf,
    g_w_lm: Buf,

    // Optimizer states
    o_byte_emb: Opt1D,
    o_engram: Vec<Opt1D>,
    o_patch_proj: Opt2D,
    o_trunk: Vec<MesTrunkOpt>,
    o_final_norm: Opt1D,
    o_head_proj: Opt2D,
    o_eg_head_proj: Opt2D,
    o_cond_emb: Opt1D,
    o_w_mix: Opt2D,
    o_head_norm: Opt1D,
    o_w_lm: Opt2D,

    step: usize,
}

impl PixelHNetTrainer {
    pub fn new(cfg: ModelConfig, seed: u64, patch_k: usize, monarch_g: usize, monarch_hg: usize) -> Self {
        assert!(patch_k >= 2 && patch_k <= 6, "patch_k must be 2..=6");
        let mut rng = Rng::new(seed);
        let dt = cfg.dim;
        let nh = cfg.n_heads;
        let d_b = 64usize;
        let d_h = 256usize;
        let engram_n_slots = 131_072usize;
        let engram_hd = 32usize;
        let d_e = 4 * engram_hd;
        let pack_in = patch_k * (d_b + d_e);
        let n_cond_slots = patch_k * (patch_k - 1) / 2;
        let use_nm = cfg.use_normuon;

        let byte_emb = rng.normal_buf(257 * d_b, 0.02);
        let engram_tables: Vec<Buf> = (0..4).map(|_| rng.normal_buf(engram_n_slots * engram_hd, 0.01)).collect();
        let patch_proj = rng.normal_buf(dt * pack_in, (2.0 / pack_in as f32).sqrt() * 0.5);

        let mut trunk_blocks = Vec::with_capacity(cfg.n_layers);
        let mut g_trunk = Vec::with_capacity(cfg.n_layers);
        let mut o_trunk = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let use_mes = (i % 4) == 3 || i == cfg.n_layers - 1;
            let b = MesTrunkBlock::new(dt, nh, 64, use_mes, 0, 256, 0.70, monarch_g, monarch_hg, false, 0, 3, &mut rng);
            g_trunk.push(MesTrunkGrads::new(&b));
            o_trunk.push(MesTrunkOpt::new(&b, use_nm));
            trunk_blocks.push(b);
        }

        let final_norm = Buf::from_slice(&vec![1.0; dt]);
        let head_proj = rng.normal_buf(patch_k * d_h * dt, (2.0 / dt as f32).sqrt() * 0.5);
        let eg_head_proj = rng.normal_buf(d_h * d_e, (2.0 / d_e as f32).sqrt() * 0.5);
        let cond_emb = rng.normal_buf(n_cond_slots * 256 * d_h, 0.02);
        let w_mix = rng.normal_buf(d_h * d_h, (2.0 / d_h as f32).sqrt() * 0.25);
        let head_norm = Buf::from_slice(&vec![1.0; d_h]);
        let w_lm = rng.normal_buf(256 * d_h, 0.02);

        let g_engram_tables = (0..4).map(|_| Buf::zeros(engram_n_slots * engram_hd)).collect();
        let o_engram = (0..4).map(|_| Opt1D::new(engram_n_slots * engram_hd)).collect();

        Self {
            cfg, patch_k, d_b, d_h, d_trunk: dt, engram_n_slots, engram_hd,
            byte_emb, engram_tables, patch_proj, trunk_blocks,
            final_norm, head_proj, eg_head_proj, cond_emb, w_mix, head_norm, w_lm,
            g_byte_emb: Buf::zeros(257 * d_b),
            g_engram_tables,
            g_patch_proj: Buf::zeros(dt * pack_in),
            g_trunk,
            g_final_norm: Buf::zeros(dt),
            g_head_proj: Buf::zeros(patch_k * d_h * dt),
            g_eg_head_proj: Buf::zeros(d_h * d_e),
            g_cond_emb: Buf::zeros(n_cond_slots * 256 * d_h),
            g_w_mix: Buf::zeros(d_h * d_h),
            g_head_norm: Buf::zeros(d_h),
            g_w_lm: Buf::zeros(256 * d_h),
            o_byte_emb: Opt1D::new(257 * d_b),
            o_engram,
            o_patch_proj: Opt2D::new(dt, pack_in, use_nm),
            o_trunk,
            o_final_norm: Opt1D::new(dt),
            o_head_proj: Opt2D::new(patch_k * d_h, dt, use_nm),
            o_eg_head_proj: Opt2D::new(d_h, d_e, use_nm),
            o_cond_emb: Opt1D::new(n_cond_slots * 256 * d_h),
            o_w_mix: Opt2D::new(d_h, d_h, use_nm),
            o_head_norm: Opt1D::new(d_h),
            o_w_lm: Opt2D::new(256, d_h, false),
            step: 0,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut n = self.byte_emb.len()
            + self.engram_tables.iter().map(|t| t.len()).sum::<usize>()
            + self.patch_proj.len()
            + self.final_norm.len()
            + self.head_proj.len()
            + self.eg_head_proj.len()
            + self.cond_emb.len()
            + self.w_mix.len()
            + self.head_norm.len()
            + self.w_lm.len();
        for b in &self.trunk_blocks { n += b.num_params(); }
        n
    }

    pub fn zero_grad(&mut self) {
        self.g_byte_emb.zero_fill();
        for g in &mut self.g_engram_tables { g.zero_fill(); }
        self.g_patch_proj.zero_fill();
        for g in &mut self.g_trunk { g.zero_fill(); }
        self.g_final_norm.zero_fill();
        self.g_head_proj.zero_fill();
        self.g_eg_head_proj.zero_fill();
        self.g_cond_emb.zero_fill();
        self.g_w_mix.zero_fill();
        self.g_head_norm.zero_fill();
        self.g_w_lm.zero_fill();
    }

    #[inline]
    fn patch_dims(&self, seq_len: usize) -> (usize, usize) {
        let m_act = (seq_len + self.patch_k - 1) / self.patch_k;
        let m_pad = ((m_act + 63) / 64) * 64;
        (m_act, m_pad.max(64))
    }

    pub fn forward_backward_batched_accum(
        &mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32,
    ) -> f32 {
        let bt = batch * seq_len;
        let k = self.patch_k;
        let (m_act, m_pad) = self.patch_dims(seq_len);
        let bm = batch * m_pad;
        let dt = self.d_trunk;
        let d_b = self.d_b;
        let d_e = 4 * self.engram_hd;
        let pack_in = k * (d_b + d_e);
        let d_h = self.d_h;

        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let tgt_i32: Vec<i32> = targets.iter().map(|&t| t as i32).collect();

        // 1. Strictly causal 4-head Byte-Engram at every byte position
        let eg_idx4 = hash_byte_engram_flat(tokens, batch, seq_len, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, bt, self.engram_hd);

        // 2. Fused Patch Pack (zero T=1024 Local Encoder!)
        let pack_x = backend::pixel_pack_fwd(&tok_i32, &self.byte_emb, &eraw, batch, seq_len, m_pad, m_act, k, d_b, d_e);
        let mut c = backend::linear(&pack_x, &self.patch_proj, bm, pack_in, dt);

        // 3. Main Trunk (M = 256 or 384)
        let mut trunk_tapes = Vec::with_capacity(self.trunk_blocks.len());
        let mut v_first: Option<Buf> = None;
        for (i, b) in self.trunk_blocks.iter_mut().enumerate() {
            let (nc, t, vr) = GaloisHNetTrainer::fwd_trunk(b, &c, batch, m_pad, if i > 0 { v_first.as_ref() } else { None }, true);
            c = nc;
            if i == 0 { v_first = Some(vr); }
            trunk_tapes.push(t);
        }

        // 4. Fused Engram-Conditional Byte Head
        let h_norm = backend::rmsnorm(&c, &self.final_norm, bm, dt, 1e-6);
        let z_slot = backend::linear(&h_norm, &self.head_proj, bm, dt, k * d_h);
        let e_cond = backend::linear(&eraw, &self.eg_head_proj, bt, d_e, d_h);
        let u_k = backend::pixel_cond_fwd(&z_slot, &e_cond, &self.cond_emb, &tgt_i32, batch, seq_len, m_pad, k, d_h);
        let a_k = backend::relu2(&u_k);
        let mix = backend::linear(&a_k, &self.w_mix, bt, d_h, d_h);
        let s_k = backend::axpy(&u_k, &mix, 1.0);
        let s_n = backend::rmsnorm(&s_k, &self.head_norm, bt, d_h, 1e-6);
        let logits = backend::linear(&s_n, &self.w_lm, bt, d_h, 256);
        let (loss, mut dlogits) = backend::cross_entropy(&logits, targets, bt, 256);
        if (loss_scale - 1.0).abs() > 1e-6 {
            let z0 = Buf::zeros(dlogits.len());
            dlogits = backend::axpy(&z0, &dlogits, loss_scale);
        }

        // 5. Backward: Conditional Byte Head
        let ds_n = backend::linear_backward(&dlogits, &s_n, &self.w_lm, &mut self.g_w_lm, bt, d_h, 256);
        let ds_k = backend::rmsnorm_backward(&s_k, &self.head_norm, &ds_n, &mut self.g_head_norm, bt, d_h, 1e-6);
        let da_k = backend::linear_backward(&ds_k, &a_k, &self.w_mix, &mut self.g_w_mix, bt, d_h, d_h);
        let du_mix = backend::relu2_backward(&u_k, &da_k);
        let du_k = backend::axpy(&ds_k, &du_mix, 1.0);

        let (dz_slot, de_cond) = backend::pixel_cond_bwd(
            &du_k, &z_slot, &e_cond, &self.cond_emb, &tgt_i32, &mut self.g_cond_emb,
            batch, seq_len, m_pad, k, d_h,
        );
        let mut d_eraw = backend::linear_backward(&de_cond, &eraw, &self.eg_head_proj, &mut self.g_eg_head_proj, bt, d_e, d_h);
        let dh_norm = backend::linear_backward(&dz_slot, &h_norm, &self.head_proj, &mut self.g_head_proj, bm, dt, k * d_h);
        let mut dc = backend::rmsnorm_backward(&c, &self.final_norm, &dh_norm, &mut self.g_final_norm, bm, dt, 1e-6);

        // 6. Backward: Main Trunk
        let mut dv_first_acc = Buf::zeros(bm * dt);
        for i in (0..self.trunk_blocks.len()).rev() {
            dc = if i > 0 {
                GaloisHNetTrainer::bwd_trunk(
                    &self.trunk_blocks[i], &trunk_tapes[i], &dc, &mut self.g_trunk[i],
                    v_first.as_ref(), Some(&mut dv_first_acc), None,
                )
            } else {
                GaloisHNetTrainer::bwd_trunk(
                    &self.trunk_blocks[i], &trunk_tapes[i], &dc, &mut self.g_trunk[i],
                    None, None, Some(&dv_first_acc),
                )
            };
        }

        // 7. Backward: Patch Pack + Byte-Engram scatter
        let d_pack = backend::linear_backward(&dc, &pack_x, &self.patch_proj, &mut self.g_patch_proj, bm, pack_in, dt);
        backend::pixel_pack_bwd(&d_pack, &tok_i32, &mut self.g_byte_emb, &mut d_eraw, batch, seq_len, m_pad, m_act, k, d_b, d_e);
        backend::engram4_scatter_add(&mut self.g_engram_tables, &eg_idx4, &d_eraw, bt, self.engram_hd);

        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step += 1;
        let s = self.step;

        let mut all_g: Vec<&Buf> = Vec::with_capacity(140);
        all_g.push(&self.g_byte_emb);
        for g in &self.g_engram_tables { all_g.push(g); }
        all_g.push(&self.g_patch_proj);
        for (b, g) in self.trunk_blocks.iter().zip(self.g_trunk.iter()) {
            all_g.extend([
                &g.norm1, &g.qkv_w, &g.q_norm, &g.k_norm, &g.v_res_alpha,
                &g.ks_w, &g.gate_w, &g.out_proj_w, &g.norm2, &g.w1, &g.w2,
            ]);
            if b.use_mes { all_g.push(&g.beta_w); }
        }
        all_g.extend([
            &self.g_final_norm, &self.g_head_proj, &self.g_eg_head_proj,
            &self.g_cond_emb, &self.g_w_mix, &self.g_head_norm, &self.g_w_lm,
        ]);

        let gnorm = backend::global_grad_norm(&all_g, grad_scale);
        let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm { max_grad_norm / gnorm } else { 1.0 };
        let eff = grad_scale * clip;

        self.o_byte_emb.step(&mut self.byte_emb, &self.g_byte_emb, lr * 2.0, 0.0, s, eff);
        for i in 0..self.engram_tables.len() {
            self.o_engram[i].step(&mut self.engram_tables[i], &self.g_engram_tables[i], lr * 3.5, 0.005, s, eff);
        }
        self.o_patch_proj.step(&mut self.patch_proj, &self.g_patch_proj, lr, wd, s, eff);

        let use_batched_nm = self.cfg.use_normuon && backend::is_fast_gemm() && self.trunk_blocks.len() > 1;
        for i in 0..self.trunk_blocks.len() {
            self.o_trunk[i].step(&mut self.trunk_blocks[i], &self.g_trunk[i], lr, wd, s, eff, use_batched_nm);
        }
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
                    if b.monarch_g > 0 {
                        let d_g = b.dim / b.monarch_g;
                        let h_g = b.monarch_hg;
                        sh = (h_g, d_g);
                        let stride_w = h_g * d_g;
                        for gi in 0..b.monarch_g {
                            unsafe {
                                pp.push(b.w1.as_mut_ptr().add(gi * stride_w));
                                gp.push(g.w1.as_ptr().add(gi * stride_w));
                                mp.push(o.w1.m.as_mut_ptr().add(gi * stride_w));
                                vp.push(o.w1.v.as_mut_ptr().add(gi * h_g));
                            }
                        }
                    } else {
                        sh = (o.w1.rows, o.w1.cols);
                        pp.push(b.w1.as_mut_ptr()); gp.push(g.w1.as_ptr());
                        mp.push(o.w1.m.as_mut_ptr()); vp.push(o.w1.v.as_mut_ptr());
                    }
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.w2.use_normuon {
                    if b.monarch_g > 0 {
                        let d_g = b.dim / b.monarch_g;
                        let h_g = b.monarch_hg;
                        sh = (d_g, h_g);
                        let stride_w = d_g * h_g;
                        for gi in 0..b.monarch_g {
                            unsafe {
                                pp.push(b.w2.as_mut_ptr().add(gi * stride_w));
                                gp.push(g.w2.as_ptr().add(gi * stride_w));
                                mp.push(o.w2.m.as_mut_ptr().add(gi * stride_w));
                                vp.push(o.w2.v.as_mut_ptr().add(gi * d_g));
                            }
                        }
                    } else {
                        sh = (o.w2.rows, o.w2.cols);
                        pp.push(b.w2.as_mut_ptr()); gp.push(g.w2.as_ptr());
                        mp.push(o.w2.m.as_mut_ptr()); vp.push(o.w2.v.as_mut_ptr());
                    }
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }
        }

        self.o_final_norm.step(&mut self.final_norm, &self.g_final_norm, lr, 0.0, s, eff);
        self.o_head_proj.step(&mut self.head_proj, &self.g_head_proj, lr, wd, s, eff);
        self.o_eg_head_proj.step(&mut self.eg_head_proj, &self.g_eg_head_proj, lr, wd, s, eff);
        self.o_cond_emb.step(&mut self.cond_emb, &self.g_cond_emb, lr * 2.0, 0.0, s, eff);
        self.o_w_mix.step(&mut self.w_mix, &self.g_w_mix, lr, wd, s, eff);
        self.o_head_norm.step(&mut self.head_norm, &self.g_head_norm, lr, 0.0, s, eff);
        self.o_w_lm.step(&mut self.w_lm, &self.g_w_lm, lr * 2.0, wd, s, eff);
        gnorm
    }

    pub fn eval_loss(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let k = self.patch_k;
        let (m_act, m_pad) = self.patch_dims(l);
        let dt = self.d_trunk;
        let d_b = self.d_b;
        let d_e = 4 * self.engram_hd;
        let pack_in = k * (d_b + d_e);
        let d_h = self.d_h;

        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let tgt_i32: Vec<i32> = targets.iter().map(|&t| t as i32).collect();

        let eg_idx4 = hash_byte_engram_flat(tokens, 1, l, self.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, l, self.engram_hd);
        let pack_x = backend::pixel_pack_fwd(&tok_i32, &self.byte_emb, &eraw, 1, l, m_pad, m_act, k, d_b, d_e);
        let mut c = backend::linear(&pack_x, &self.patch_proj, m_pad, pack_in, dt);

        let mut v_first: Option<Buf> = None;
        for (i, b) in self.trunk_blocks.iter_mut().enumerate() {
            let (nc, _, vr) = GaloisHNetTrainer::fwd_trunk(b, &c, 1, m_pad, if i > 0 { v_first.as_ref() } else { None }, false);
            c = nc;
            if i == 0 { v_first = Some(vr); }
        }

        let h_norm = backend::rmsnorm(&c, &self.final_norm, m_pad, dt, 1e-6);
        let z_slot = backend::linear(&h_norm, &self.head_proj, m_pad, dt, k * d_h);
        let e_cond = backend::linear(&eraw, &self.eg_head_proj, l, d_e, d_h);
        let u_k = backend::pixel_cond_fwd(&z_slot, &e_cond, &self.cond_emb, &tgt_i32, 1, l, m_pad, k, d_h);
        let a_k = backend::relu2(&u_k);
        let mix = backend::linear(&a_k, &self.w_mix, l, d_h, d_h);
        let s_k = backend::axpy(&u_k, &mix, 1.0);
        let s_n = backend::rmsnorm(&s_k, &self.head_norm, l, d_h, 1e-6);
        let logits = backend::linear(&s_n, &self.w_lm, l, d_h, 256);
        let (loss, _) = backend::cross_entropy(&logits, targets, l, 256);
        loss
    }

    /// Finite-difference gradcheck for pixel_pack & pixel_cond kernels + strict causality check.
    pub fn verify_kernels_and_causality() {
        let mut rng = Rng::new(12345);
        let batch = 2usize;
        let seq_len = 13usize; // non-multiple of K=4 and K=3 to test tail masking
        for &k in &[3usize, 4usize] {
            let m_act = (seq_len + k - 1) / k;
            let m_pad = 64usize;
            let d_b = 64usize;
            let d_e = 128usize;
            let d_h = 128usize;
            let n_slots = k * (k - 1) / 2;

            let tok_i32: Vec<i32> = (0..batch * seq_len).map(|i| ((i * 29 + 7) % 256) as i32).collect();
            let tgt_i32: Vec<i32> = (0..batch * seq_len).map(|i| ((i * 31 + 11) % 256) as i32).collect();

            // 1. Gradcheck pixel_pack_fwd/bwd
            let be_v: Vec<f32> = rng.normal_buf(257 * d_b, 0.3).to_vec();
            let er_v: Vec<f32> = rng.normal_buf(batch * seq_len * d_e, 0.3).to_vec();
            let dp_v: Vec<f32> = rng.normal_buf(batch * m_pad * k * (d_b + d_e), 0.3).to_vec();
            let be = Buf::from_slice(&be_v);
            let er = Buf::from_slice(&er_v);
            let dp = Buf::from_slice(&dp_v);
            let mut g_be = Buf::zeros(be_v.len());
            let mut g_er = Buf::zeros(er_v.len());
            backend::pixel_pack_bwd(&dp, &tok_i32, &mut g_be, &mut g_er, batch, seq_len, m_pad, m_act, k, d_b, d_e);
            let g_be_ana = g_be.to_vec();
            let g_er_ana = g_er.to_vec();

            let eps = 1e-3f32;
            for &idx in &[0usize, 256 * d_b + 5, (tok_i32[3] as usize) * d_b + 17] {
                let mut bp = be_v.clone(); bp[idx] += eps;
                let mut bm = be_v.clone(); bm[idx] -= eps;
                let yp = backend::pixel_pack_fwd(&tok_i32, &Buf::from_slice(&bp), &er, batch, seq_len, m_pad, m_act, k, d_b, d_e).to_vec();
                let ym = backend::pixel_pack_fwd(&tok_i32, &Buf::from_slice(&bm), &er, batch, seq_len, m_pad, m_act, k, d_b, d_e).to_vec();
                let num: f32 = yp.iter().zip(ym.iter()).zip(dp_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
                assert!((num - g_be_ana[idx]).abs() < 1e-3, "K={} pack g_be[{}]: num={} ana={}", k, idx, num, g_be_ana[idx]);
            }
            for &idx in &[0usize, 3 * d_e + 11, (seq_len + 2) * d_e + 99] {
                let mut ep = er_v.clone(); ep[idx] += eps;
                let mut em = er_v.clone(); em[idx] -= eps;
                let yp = backend::pixel_pack_fwd(&tok_i32, &be, &Buf::from_slice(&ep), batch, seq_len, m_pad, m_act, k, d_b, d_e).to_vec();
                let ym = backend::pixel_pack_fwd(&tok_i32, &be, &Buf::from_slice(&em), batch, seq_len, m_pad, m_act, k, d_b, d_e).to_vec();
                let num: f32 = yp.iter().zip(ym.iter()).zip(dp_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
                assert!((num - g_er_ana[idx]).abs() < 1e-3, "K={} pack g_er[{}]: num={} ana={}", k, idx, num, g_er_ana[idx]);
            }

            // 2. Gradcheck pixel_cond_fwd/bwd
            let z_v: Vec<f32> = rng.normal_buf(batch * m_pad * k * d_h, 0.4).to_vec();
            let ec_v: Vec<f32> = rng.normal_buf(batch * seq_len * d_h, 0.4).to_vec();
            let ce_v: Vec<f32> = rng.normal_buf(n_slots * 256 * d_h, 0.4).to_vec();
            let du_v: Vec<f32> = rng.normal_buf(batch * seq_len * d_h, 0.4).to_vec();
            let z = Buf::from_slice(&z_v);
            let ec = Buf::from_slice(&ec_v);
            let ce = Buf::from_slice(&ce_v);
            let du = Buf::from_slice(&du_v);
            let mut g_ce = Buf::zeros(ce_v.len());
            let (dz, dec) = backend::pixel_cond_bwd(&du, &z, &ec, &ce, &tgt_i32, &mut g_ce, batch, seq_len, m_pad, k, d_h);
            let dz_ana = dz.to_vec();
            let dec_ana = dec.to_vec();
            let g_ce_ana = g_ce.to_vec();

            for &idx in &[0usize, d_h + 7, (m_pad * k + 2) * d_h + 19] {
                let mut zp = z_v.clone(); zp[idx] += eps;
                let mut zm = z_v.clone(); zm[idx] -= eps;
                let yp = backend::pixel_cond_fwd(&Buf::from_slice(&zp), &ec, &ce, &tgt_i32, batch, seq_len, m_pad, k, d_h).to_vec();
                let ym = backend::pixel_cond_fwd(&Buf::from_slice(&zm), &ec, &ce, &tgt_i32, batch, seq_len, m_pad, k, d_h).to_vec();
                let num: f32 = yp.iter().zip(ym.iter()).zip(du_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
                assert!((num - dz_ana[idx]).abs() < 1e-3, "K={} cond dz[{}]: num={} ana={}", k, idx, num, dz_ana[idx]);
            }
            for &idx in &[0usize, 5 * d_h + 23, (seq_len + 4) * d_h + 100] {
                let mut ep = ec_v.clone(); ep[idx] += eps;
                let mut em = ec_v.clone(); em[idx] -= eps;
                let yp = backend::pixel_cond_fwd(&z, &Buf::from_slice(&ep), &ce, &tgt_i32, batch, seq_len, m_pad, k, d_h).to_vec();
                let ym = backend::pixel_cond_fwd(&z, &Buf::from_slice(&em), &ce, &tgt_i32, batch, seq_len, m_pad, k, d_h).to_vec();
                let num: f32 = yp.iter().zip(ym.iter()).zip(du_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
                assert!((num - dec_ana[idx]).abs() < 1e-3, "K={} cond dec[{}]: num={} ana={}", k, idx, num, dec_ana[idx]);
            }
            let pb0 = tgt_i32[0] as usize;
            for &idx in &[pb0 * d_h + 13, ((n_slots - 1) * 256 + tgt_i32[k - 2] as usize) * d_h + 55] {
                let mut cp = ce_v.clone(); cp[idx] += eps;
                let mut cm = ce_v.clone(); cm[idx] -= eps;
                let yp = backend::pixel_cond_fwd(&z, &ec, &Buf::from_slice(&cp), &tgt_i32, batch, seq_len, m_pad, k, d_h).to_vec();
                let ym = backend::pixel_cond_fwd(&z, &ec, &Buf::from_slice(&cm), &tgt_i32, batch, seq_len, m_pad, k, d_h).to_vec();
                let num: f32 = yp.iter().zip(ym.iter()).zip(du_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
                assert!((num - g_ce_ana[idx]).abs() < 1e-3, "K={} cond g_ce[{}]: num={} ana={}", k, idx, num, g_ce_ana[idx]);
            }
            println!("  [PixelCheck] K={} pixel_pack & pixel_cond finite-diff gradcheck PASS!", k);
        }

        // 3. Strict end-to-end causality check: mutating bytes[100] in full L=256 sequence
        //    MUST NOT change loss on prefix 0..99 (and MUST NOT leak backward across patches)
        for &k in &[3usize, 4usize] {
            let mut cfg = crate::mes_paper_bench::make_cfg(256, 512, 8, 2, 0);
            cfg.adaptive_head = 0;
            let mut tr = PixelHNetTrainer::new(cfg, 99, k, 0, 0);
            let l = 256usize;
            let bytes_a: Vec<usize> = (0..=l).map(|i| (i * 37 + 13) % 256).collect();
            let mut bytes_b = bytes_a.clone();
            // Mutate future byte at index 100 (which is targets[99] and tokens[100])
            bytes_b[100] = (bytes_b[100] + 123) % 256;
            // Compute logits on full L=256 for both sequences and verify logits[0..99] match!
            let run_logits = |tr: &mut PixelHNetTrainer, toks: &[usize], tgts: &[usize]| -> Vec<f32> {
                let (m_act, m_pad) = tr.patch_dims(l);
                let dt = tr.d_trunk;
                let d_e = 4 * tr.engram_hd;
                let pack_in = k * (tr.d_b + d_e);
                let tok_i32: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
                let tgt_i32: Vec<i32> = tgts.iter().map(|&t| t as i32).collect();
                let eg_idx4 = hash_byte_engram_flat(toks, 1, l, tr.engram_n_slots);
                let eraw = backend::engram4_gather(&tr.engram_tables, &eg_idx4, l, tr.engram_hd);
                let pack_x = backend::pixel_pack_fwd(&tok_i32, &tr.byte_emb, &eraw, 1, l, m_pad, m_act, k, tr.d_b, d_e);
                let mut c = backend::linear(&pack_x, &tr.patch_proj, m_pad, pack_in, dt);
                let mut v_first: Option<Buf> = None;
                for (i, b) in tr.trunk_blocks.iter_mut().enumerate() {
                    let (nc, _, vr) = GaloisHNetTrainer::fwd_trunk(b, &c, 1, m_pad, if i > 0 { v_first.as_ref() } else { None }, false);
                    c = nc;
                    if i == 0 { v_first = Some(vr); }
                }
                let h_norm = backend::rmsnorm(&c, &tr.final_norm, m_pad, dt, 1e-6);
                let z_slot = backend::linear(&h_norm, &tr.head_proj, m_pad, dt, k * tr.d_h);
                let e_cond = backend::linear(&eraw, &tr.eg_head_proj, l, d_e, tr.d_h);
                let u_k = backend::pixel_cond_fwd(&z_slot, &e_cond, &tr.cond_emb, &tgt_i32, 1, l, m_pad, k, tr.d_h);
                let a_k = backend::relu2(&u_k);
                let mix = backend::linear(&a_k, &tr.w_mix, l, tr.d_h, tr.d_h);
                let s_k = backend::axpy(&u_k, &mix, 1.0);
                let s_n = backend::rmsnorm(&s_k, &tr.head_norm, l, tr.d_h, 1e-6);
                backend::linear(&s_n, &tr.w_lm, l, tr.d_h, 256).to_vec()
            };
            let la = run_logits(&mut tr, &bytes_a[..l], &bytes_a[1..=l]);
            let lb = run_logits(&mut tr, &bytes_b[..l], &bytes_b[1..=l]);
            let max_pre: f32 = la[..100 * 256].iter().zip(lb[..100 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_post: f32 = la[100 * 256..101 * 256].iter().zip(lb[100 * 256..101 * 256].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_pre < 1e-4, "K={} CAUSALITY LEAK! max_pre={} (mutating byte 100 leaked into t<=99)", k, max_pre);
            assert!(max_post > 1e-3, "K={} sanity fail: mutating byte 100 did not affect t=100 (max_post={})", k, max_post);
            // Also check full forward_backward_batched_accum produces finite loss & grad norm
            tr.zero_grad();
            let fl = tr.forward_backward_batched_accum(&bytes_a[..l], &bytes_a[1..=l], 1, l, 1.0);
            let gn = tr.step_opt(1e-3, 0.05, 1.0, 1.0);
            assert!(fl.is_finite() && fl > 0.0 && gn.is_finite() && gn > 0.0, "K={} smoke failed: fl={} gn={}", k, fl, gn);
            println!("  [PixelCheck] K={} strict causality (max_pre={:.1e}, max_post={:.3}) + smoke PASS! (loss={:.4}, gnorm={:.4})", k, max_pre, max_post, fl, gn);
        }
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

    #[test]
    fn test_v10_phasor_gradcheck_and_smoke() {
        // 1. Analytical vs finite-difference gradcheck for Phasor Pack & Unbind
        let mut rng = Rng::new(123);
        let rows = 16usize;
        let total_slots = 4usize;
        let dim = 64usize;
        let half = dim / 2;
        let x_v: Vec<f32> = rng.normal_buf(rows * dim, 0.5).to_vec();
        let om_v: Vec<f32> = (0..half).map(|j| 0.3 + 0.07 * (j as f32)).collect();
        let dout_pack_v: Vec<f32> = rng.normal_buf(total_slots * dim, 0.5).to_vec();
        let span_start = vec![0i32, 0, 4, 9];
        let span_end   = vec![0i32, 4, 9, 14];

        let x = Buf::from_slice(&x_v);
        let om = Buf::from_slice(&om_v);
        let dout_p = Buf::from_slice(&dout_pack_v);
        let mut dx = Buf::zeros(rows * dim);
        let mut dom = Buf::zeros(half);
        backend::phasor_pack_bwd(&x, &om, &span_start, &span_end, &dout_p, &mut dx, &mut dom, total_slots, dim);
        let dx_ana = dx.to_vec();
        let dom_ana = dom.to_vec();

        let eps = 1e-3f32;
        for &idx in &[0usize, 1, 5 * dim + 6, 11 * dim + 13] {
            let mut xp = x_v.clone(); xp[idx] += eps;
            let mut xm = x_v.clone(); xm[idx] -= eps;
            let yp = backend::phasor_pack_fwd(&Buf::from_slice(&xp), &om, &span_start, &span_end, total_slots, dim).to_vec();
            let ym = backend::phasor_pack_fwd(&Buf::from_slice(&xm), &om, &span_start, &span_end, total_slots, dim).to_vec();
            let num: f32 = yp.iter().zip(ym.iter()).zip(dout_pack_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
            assert!((num - dx_ana[idx]).abs() < 5e-3, "pack dx[{}]: num={} ana={}", idx, num, dx_ana[idx]);
        }
        for &j in &[0usize, 5, 17] {
            let mut op = om_v.clone(); op[j] += eps;
            let mut om2 = om_v.clone(); om2[j] -= eps;
            let yp = backend::phasor_pack_fwd(&x, &Buf::from_slice(&op), &span_start, &span_end, total_slots, dim).to_vec();
            let ym = backend::phasor_pack_fwd(&x, &Buf::from_slice(&om2), &span_start, &span_end, total_slots, dim).to_vec();
            let num: f32 = yp.iter().zip(ym.iter()).zip(dout_pack_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
            assert!((num - dom_ana[j]).abs() < 1e-2, "pack dom[{}]: num={} ana={}", j, num, dom_ana[j]);
        }

        // Unbind gradcheck
        let c_v: Vec<f32> = rng.normal_buf(total_slots * dim, 0.5).to_vec();
        let dout_u_v: Vec<f32> = rng.normal_buf(rows * dim, 0.5).to_vec();
        let dec_start = vec![0i32, 4, 9, 14];
        let dec_end   = vec![4i32, 9, 14, 16];
        let mut cot = vec![0i32; rows];
        let mut cpos = vec![0i32; rows];
        for s in 0..total_slots {
            for t in dec_start[s]..dec_end[s] {
                cot[t as usize] = s as i32;
                cpos[t as usize] = t - dec_start[s];
            }
        }
        let c_buf = Buf::from_slice(&c_v);
        let dout_u = Buf::from_slice(&dout_u_v);
        let mut dom_u = Buf::zeros(half);
        let dc_ana = backend::phasor_unbind_bwd(&c_buf, &om, &dec_start, &dec_end, &dout_u, &mut dom_u, total_slots, dim).to_vec();
        let dom_u_ana = dom_u.to_vec();
        for &idx in &[0usize, 1, 2 * dim + 7] {
            let mut cp = c_v.clone(); cp[idx] += eps;
            let mut cm = c_v.clone(); cm[idx] -= eps;
            let yp = backend::phasor_unbind_fwd(&Buf::from_slice(&cp), &om, &cot, &cpos, rows, dim).to_vec();
            let ym = backend::phasor_unbind_fwd(&Buf::from_slice(&cm), &om, &cot, &cpos, rows, dim).to_vec();
            let num: f32 = yp.iter().zip(ym.iter()).zip(dout_u_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
            assert!((num - dc_ana[idx]).abs() < 5e-3, "unbind dc[{}]: num={} ana={}", idx, num, dc_ana[idx]);
        }
        for &j in &[0usize, 7, 20] {
            let mut op = om_v.clone(); op[j] += eps;
            let mut om2 = om_v.clone(); om2[j] -= eps;
            let yp = backend::phasor_unbind_fwd(&c_buf, &Buf::from_slice(&op), &cot, &cpos, rows, dim).to_vec();
            let ym = backend::phasor_unbind_fwd(&c_buf, &Buf::from_slice(&om2), &cot, &cpos, rows, dim).to_vec();
            let num: f32 = yp.iter().zip(ym.iter()).zip(dout_u_v.iter()).map(|((&a, &b), &g)| (a - b) * g).sum::<f32>() / (2.0 * eps);
            assert!((num - dom_u_ana[j]).abs() < 1e-2, "unbind dom[{}]: num={} ana={}", j, num, dom_u_ana[j]);
        }
        eprintln!("Phasor Pack & Unbind gradcheck PASS!");

        // 2. End-to-end smoke test for Combined v10 (Phasor + Hadamard-Monarch FFN)
        let cfg = crate::mes_paper_bench::make_cfg(256, 512, 8, 4, 0);
        let mut tr = GaloisHNetTrainer::new_v10(cfg, 42, HNetV10Cfg::combined(5.3));
        let batch = 2;
        let seq_len = 256;
        let x_tok: Vec<usize> = (0..batch * seq_len).map(|i| (i * 37 + 13) % 256).collect();
        let y_tok: Vec<usize> = (0..batch * seq_len).map(|i| ((i + 1) * 37 + 13) % 256).collect();
        for s in 0..5 {
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&x_tok, &y_tok, batch, seq_len, 1.0);
            let gnorm = tr.step_opt(1e-3, 0.05, 1.0, 1.0);
            eprintln!("v10 step={} loss={:.4} gnorm={:.4} tau={:.3} chunk={:.2}", s, loss, gnorm, tr.tau_pi, tr.last_mean_chunk_len);
            assert!(loss.is_finite() && loss > 0.0, "v10 loss invalid at step {}: {}", s, loss);
            assert!(gnorm.is_finite() && gnorm > 0.0, "v10 gnorm invalid at step {}: {}", s, gnorm);
        }
        let val = tr.eval_loss(&x_tok[..seq_len], &y_tok[..seq_len]);
        eprintln!("v10 val_loss={:.4} params={:.2}M", val, tr.num_params() as f64 / 1e6);
        assert!(val.is_finite() && val > 0.0, "v10 val_loss invalid: {}", val);
    }

    #[test]
    fn test_v10_monarch_pp_gradcheck_and_smoke() {
        // 1. Finite-difference gradcheck for monarch_linear_fwd/bwd_bf16 (BF16 tolerance)
        let mut rng = Rng::new(777);
        let rows = 8usize;
        let d = 512usize;
        let g = 8usize;
        let d_g = d / g;
        let x_v: Vec<f32> = rng.normal_buf(rows * d, 0.3).to_vec();
        let w_v: Vec<f32> = rng.normal_buf(g * d_g * d_g, 0.15).to_vec();
        let res_v: Vec<f32> = rng.normal_buf(rows * d, 0.2).to_vec();
        let dout_v: Vec<f32> = rng.normal_buf(rows * d, 0.3).to_vec();

        let x = Buf::from_slice(&x_v);
        let w = Buf::from_slice(&w_v);
        let dout = Buf::from_slice(&dout_v);
        let mut x_out = Buf::from_slice(&res_v);
        let z_bf = backend::monarch_linear_fwd_bf16(&x, &w, &mut x_out, rows, d, g);
        let mut gw = Buf::zeros(w_v.len());
        let dx_ana = backend::monarch_linear_bwd_bf16(&dout, &z_bf, &w, &mut gw, rows, d, g).to_vec();
        let gw_ana = gw.to_vec();

        let eps = 5e-3f32;
        for &idx in &[0usize, 13, 3 * d + 200, 7 * d + 511] {
            let mut xp = x_v.clone(); xp[idx] += eps;
            let mut xm = x_v.clone(); xm[idx] -= eps;
            let mut yp = Buf::from_slice(&res_v);
            let mut ym = Buf::from_slice(&res_v);
            backend::monarch_linear_fwd_bf16(&Buf::from_slice(&xp), &w, &mut yp, rows, d, g);
            backend::monarch_linear_fwd_bf16(&Buf::from_slice(&xm), &w, &mut ym, rows, d, g);
            let num: f32 = yp.to_vec().iter().zip(ym.to_vec().iter()).zip(dout_v.iter())
                .map(|((&a, &b), &gg)| (a - b) * gg).sum::<f32>() / (2.0 * eps);
            assert!((num - dx_ana[idx]).abs() < 3e-2, "monarch_linear dx[{}]: num={} ana={}", idx, num, dx_ana[idx]);
        }
        for &idx in &[0usize, 65, 2 * d_g * d_g + 17, 7 * d_g * d_g + 4000] {
            let mut wp = w_v.clone(); wp[idx] += eps;
            let mut wm = w_v.clone(); wm[idx] -= eps;
            let mut yp = Buf::from_slice(&res_v);
            let mut ym = Buf::from_slice(&res_v);
            backend::monarch_linear_fwd_bf16(&x, &Buf::from_slice(&wp), &mut yp, rows, d, g);
            backend::monarch_linear_fwd_bf16(&x, &Buf::from_slice(&wm), &mut ym, rows, d, g);
            let num: f32 = yp.to_vec().iter().zip(ym.to_vec().iter()).zip(dout_v.iter())
                .map(|((&a, &b), &gg)| (a - b) * gg).sum::<f32>() / (2.0 * eps);
            assert!((num - gw_ana[idx]).abs() < 3e-2, "monarch_linear gw[{}]: num={} ana={}", idx, num, gw_ana[idx]);
        }
        eprintln!("Monarch Linear (out_proj) gradcheck PASS!");

        // 2. End-to-end smoke test for Monarch8++
        let cfg = crate::mes_paper_bench::make_cfg(256, 512, 8, 7, 0);
        let mut tr = GaloisHNetTrainer::new_v10(cfg, 42, HNetV10Cfg::monarch_pp());
        let batch = 2;
        let seq_len = 256;
        let x_tok: Vec<usize> = (0..batch * seq_len).map(|i| (i * 37 + 13) % 256).collect();
        let y_tok: Vec<usize> = (0..batch * seq_len).map(|i| ((i + 1) * 37 + 13) % 256).collect();
        for s in 0..5 {
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&x_tok, &y_tok, batch, seq_len, 1.0);
            let gnorm = tr.step_opt(1e-3, 0.05, 1.0, 1.0);
            eprintln!("m8pp step={} loss={:.4} gnorm={:.4}", s, loss, gnorm);
            assert!(loss.is_finite() && loss > 0.0);
            assert!(gnorm.is_finite() && gnorm > 0.0);
        }
        let val = tr.eval_loss(&x_tok[..seq_len], &y_tok[..seq_len]);
        eprintln!("m8pp val_loss={:.4} params={:.2}M", val, tr.num_params() as f64 / 1e6);
        assert!(val.is_finite() && val > 0.0);
    }
}
