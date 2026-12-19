#[allow(unused_imports)]
use super::*;

pub const EOS_TOKEN: usize = 256;
pub const IN_VOCAB: usize = 257;
pub const VOCAB_PAD: usize = 272; // 16-aligned (17 * 16) for Blackwell Tensor Cores

pub(crate) const CKPT_MAGIC: &[u8; 8] = b"GALFLAG1";
pub(crate) const CKPT_VERSION: u32 = 1;
pub(crate) const CKPT_VERSION_V2: u32 = 2;
pub(crate) const CKPT_VERSION_V3: u32 = 3;
pub(crate) const LN2_F32: f32 = std::f32::consts::LN_2;
pub(crate) const AUX_LOSS_WEIGHT: f32 = 0.03;
pub(crate) const MAX_S1_CHUNK: usize = 64;
pub(crate) const MAX_S2_CHUNK: usize = 16;
pub(crate) const MAX_S2_RUN: usize = 8;
pub(crate) const MDL_UNIF_CAP_BITS: f32 = 5.6;

pub(crate) fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

#[inline]
pub(crate) fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = bits & 0x7f80_0000;
    if exp == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

#[inline]
pub(crate) fn bf16_round(v: f32) -> f32 {
    f32::from_bits((f32_to_bf16_bits(v) as u32) << 16)
}

// =============================================================================
// 1. 8-State RFC-3629 UTF-8 DFA + Codepoint-Aligned EOS=256 (`VOCAB_PAD = 272`)
// =============================================================================

pub struct Utf8Dfa257 {
    pub(crate) table: [[i8; 257]; 8],
}

impl Utf8Dfa257 {
    pub const fn new() -> Self {
        let mut t = [[-1i8; 257]; 8];
        let mut b = 0usize;
        while b < 128 {
            t[0][b] = 0;
            b += 1;
        }
        t[0][EOS_TOKEN] = 0;

        b = 0xC2;
        while b < 0xE0 {
            t[0][b] = 1;
            b += 1;
        }
        b = 0xE0;
        while b < 0xF0 {
            t[0][b] = 2;
            b += 1;
        }
        b = 0xF0;
        while b < 0xF5 {
            t[0][b] = 3;
            b += 1;
        }

        let mut rem = 1usize;
        while rem <= 3 {
            let mut c = 0x80usize;
            while c < 0xC0 {
                t[rem][c] = (rem - 1) as i8;
                c += 1;
            }
            rem += 1;
        }

        // State 4: after 0xE0 -> 0xA0..=0xBF -> 1 (reject 3-byte overlongs)
        t[0][0xE0] = 4;
        b = 0xA0;
        while b < 0xC0 {
            t[4][b] = 1;
            b += 1;
        }
        // State 5: after 0xED -> 0x80..=0x9F -> 1 (reject UTF-16 surrogates)
        t[0][0xED] = 5;
        b = 0x80;
        while b < 0xA0 {
            t[5][b] = 1;
            b += 1;
        }
        // State 6: after 0xF0 -> 0x90..=0xBF -> 2 (reject 4-byte overlongs)
        t[0][0xF0] = 6;
        b = 0x90;
        while b < 0xC0 {
            t[6][b] = 2;
            b += 1;
        }
        // State 7: after 0xF4 -> 0x80..=0x8F -> 2 (reject > U+10FFFF)
        t[0][0xF4] = 7;
        b = 0x80;
        while b < 0x90 {
            t[7][b] = 2;
            b += 1;
        }
        Self { table: t }
    }

    /// Stream transition with automatic resynchronization on arbitrary binary noise.
    #[inline]
    pub fn step_stream(&self, state: u8, sym: usize) -> u8 {
        if sym >= 257 {
            return 0;
        }
        let ns = self.table[(state & 7) as usize][sym];
        if ns >= 0 {
            ns as u8
        } else {
            let retry = self.table[0][sym];
            if retry >= 0 {
                retry as u8
            } else {
                0
            }
        }
    }

    #[inline]
    pub fn mask_logits_272(&self, state: u8, logits: &mut [f32], allow_eos: bool) {
        let row = &self.table[(state & 7) as usize];
        for b in 0..256 {
            if row[b] < 0 {
                logits[b] = f32::NEG_INFINITY;
            }
        }
        if !allow_eos || row[EOS_TOKEN] < 0 {
            logits[EOS_TOKEN] = f32::NEG_INFINITY;
        }
        for pad in 257..logits.len() {
            logits[pad] = f32::NEG_INFINITY;
        }
    }
}

pub static UTF8_DFA_257: Utf8Dfa257 = Utf8Dfa257::new();

// =============================================================================
// 2. Configuration & Scalable Model Tiers (`tiny`, `105m`, `255m`, `500m`, 2-Stage `1b`, `3.5b`)
// =============================================================================

#[derive(Clone, Debug)]
pub struct FlagshipConfig {
    pub tier_name: String,
    pub d_local: usize,
    pub local_heads: usize,
    pub enc_swa: usize,
    pub dec_swa: usize,
    pub n_dec: usize,
    pub dechunk_slots: usize,
    pub engram_slots: usize,
    pub engram_hd: usize,
    pub span_slots: usize,
    pub span_hd: usize,
    // Optional Stage-1 Asymmetric Mid-Scale Word/Phrase Bridge (`d_mid == 0` => 1-Stage GALFLAG1 v1)
    pub d_mid: usize,
    pub mid_heads: usize,
    pub mid_ffn_d: usize,
    pub mid_swa_win: usize,
    pub mid_chunk_kv: usize,
    pub dechunk2_slots: usize,
    pub mid_enc_is_moe: Vec<bool>,
    pub mid_dec_is_moe: Vec<bool>,
    pub h2_bits: f32,
    pub toll2_bits: f32,
    // Stage-2 Deep Core O(1) MES-MoE Trunk (or Stage-1 Trunk when `d_mid == 0`)
    pub d_trunk: usize,
    pub trunk_heads: usize,
    pub ffn_d: usize,
    pub swa_trunk_win: usize,
    pub chunk_kv: usize,
    pub cap_kv: usize,
    pub tau_kv: f32,
    pub layer_is_moe: Vec<bool>,
    pub h1_bits: f32,
    pub toll_bits: f32,
    pub use_toll: bool,
    // Galois-1 Unified Non-Abelian Spin(4) Integration:
    // `spin_swa`: replaces static RoPE on Mid & Core SWA layers with 5-tap Conv + Scale-Equivariant Spin-Gauge RoPE
    // `mem_kind`: 0 = NoPE MES-MoE, 1 = Spin-MES-MoE (Spin-MES-KV x2 + QAKS DTPR-H x2), 2 = Pure Spin-MES-KV (+Shared KS, No DTPR-H)
    pub spin_swa: bool,
    pub mem_kind: u8,
}

impl FlagshipConfig {
    #[inline]
    pub fn is_multiscale(&self) -> bool {
        self.d_mid > 0
    }

    #[inline]
    pub fn d_stage1(&self) -> usize {
        if self.d_mid > 0 {
            self.d_mid
        } else {
            self.d_trunk
        }
    }

    #[inline]
    pub fn is_galois1(&self) -> bool {
        self.spin_swa || self.mem_kind != 0
    }

    pub(crate) fn analytic_block_params(
        is_moe: bool,
        d: usize,
        nh: usize,
        ffn_d: usize,
        spin_swa: bool,
        mem_kind: u8,
    ) -> usize {
        let hd = d / nh;
        let spin_p = |h_dim: usize| -> usize { (6 + 2 * h_dim) * d };
        if !is_moe {
            let sp = if spin_swa { spin_p(hd) } else { 0 };
            return 4 * d + 3 * d * d + 2 * hd + sp + d * d + 2 * d * ffn_d;
        }
        let hd_kv = if d >= 256 && d % 64 == 0 { 64 } else { 32 };
        let h_kv = d / hd_kv;
        if mem_kind == 2 {
            // Pure Spin-MES-KV + Shared Key-Shift (no DTPR-H, o_in_d = d)
            return 4 * d
                + 3 * d * d
                + 2 * hd_kv
                + 4 * h_kv * d
                + spin_p(hd_kv)
                + d * d
                + 2 * d * ffn_d;
        }
        let d_tpr = d / 2;
        let h_tpr = d_tpr / 16;
        let o_in_d = d + d_tpr;
        let sp_kv = if mem_kind == 1 { spin_p(hd_kv) } else { 0 };
        4 * d
            + 3 * d * d
            + 2 * hd_kv
            + 3 * h_kv * d
            + sp_kv
            + 5 * d_tpr * d
            + 4 * h_tpr * d
            + d
            + 1
            + d / 2
            + d_tpr / 2
            + d * o_in_d
            + 2 * d * ffn_d
    }

    pub(crate) fn analytic_trunk_mid_params(
        &self,
        spin_swa: bool,
        mem_kind: u8,
        trunk_ffn_d: usize,
    ) -> usize {
        let mut tot = 0usize;
        if self.d_mid > 0 {
            for &m in self.mid_enc_is_moe.iter().chain(self.mid_dec_is_moe.iter()) {
                tot += Self::analytic_block_params(
                    m,
                    self.d_mid,
                    self.mid_heads,
                    self.mid_ffn_d,
                    spin_swa,
                    mem_kind,
                );
            }
        }
        for &m in &self.layer_is_moe {
            tot += Self::analytic_block_params(
                m,
                self.d_trunk,
                self.trunk_heads,
                trunk_ffn_d,
                spin_swa,
                mem_kind,
            );
        }
        tot
    }

    /// Adjusts `ffn_d` (16-aligned for Blackwell Tensor Cores) so `(spin_swa, mem_kind)` matches baseline `(false, 0)` total parameters!
    pub fn with_galois1_isoparam(mut self, spin_swa: bool, mem_kind: u8) -> Self {
        let base_tot = self.analytic_trunk_mid_params(false, 0, self.ffn_d);
        let new_zero_ffn = self.analytic_trunk_mid_params(spin_swa, mem_kind, 0);
        let per_ffn_unit = self.layer_is_moe.len().max(1) * 2 * self.d_trunk;
        let raw_ffn = if base_tot > new_zero_ffn {
            (base_tot - new_zero_ffn) / per_ffn_unit
        } else {
            256
        };
        self.ffn_d = ((raw_ffn + 8) / 16 * 16).max(128);
        self.spin_swa = spin_swa;
        self.mem_kind = mem_kind;
        let suffix = match (spin_swa, mem_kind) {
            (false, 0) => "",
            (true, 0) => "_spinswa",
            (false, 1) => "_spinmoe",
            (true, 1) => "_g1",
            (false, 2) => "_spinkv",
            (true, 2) => "_g1kv",
            _ => "_g1",
        };
        if !suffix.is_empty() && !self.tier_name.ends_with(suffix) {
            self.tier_name = format!("{}{}", self.tier_name, suffix);
        }
        self
    }

    pub fn from_tier(tier: &str) -> Self {
        let low = tier.to_ascii_lowercase();
        match low.as_str() {
            "galois1_3m" | "g1_3m" => return Self::from_tier("3m").with_galois1_isoparam(true, 1),
            "galois1_kv_3m" | "g1_kv_3m" => {
                return Self::from_tier("3m").with_galois1_isoparam(true, 2)
            }
            "galois1_swa_3m" | "g1_swa_3m" => {
                return Self::from_tier("3m").with_galois1_isoparam(true, 0)
            }
            "galois1_12m" | "g1_12m" => {
                return Self::from_tier("12m").with_galois1_isoparam(true, 1)
            }
            "galois1_tiny" | "g1_tiny" => {
                return Self::from_tier("2stage_tiny").with_galois1_isoparam(true, 1)
            }
            "galois1_kv_tiny" | "g1_kv_tiny" => {
                return Self::from_tier("2stage_tiny").with_galois1_isoparam(true, 2)
            }
            "galois1_255m" | "g1_255m" | "galois1" => {
                return Self::from_tier("255m_2s").with_galois1_isoparam(true, 1)
            }
            "galois1_kv_255m" | "g1_kv_255m" => {
                return Self::from_tier("255m_2s").with_galois1_isoparam(true, 2)
            }
            "galois1_1b" | "g1_1b" => return Self::from_tier("1b").with_galois1_isoparam(true, 1),
            "galois1_kv_1b" | "g1_kv_1b" => {
                return Self::from_tier("1b").with_galois1_isoparam(true, 2)
            }
            _ => {}
        }
        match low.as_str() {
            "3m" | "3m_2s" | "micro_3m" => Self {
                tier_name: "3m".into(),
                d_local: 128,
                local_heads: 4,
                enc_swa: 48,
                dec_swa: 48,
                n_dec: 2,
                dechunk_slots: 4,
                engram_slots: 2048,
                engram_hd: 16,
                span_slots: 2048,
                span_hd: 16,
                d_mid: 128,
                mid_heads: 4,
                mid_ffn_d: 256,
                mid_swa_win: 64,
                mid_chunk_kv: 16,
                dechunk2_slots: 4,
                mid_enc_is_moe: vec![false],
                mid_dec_is_moe: vec![false, true],
                h2_bits: 3.6,
                toll2_bits: 0.24,
                d_trunk: 192,
                trunk_heads: 6,
                ffn_d: 480,
                swa_trunk_win: 128,
                chunk_kv: 16,
                cap_kv: 32,
                tau_kv: 0.85,
                layer_is_moe: vec![false, true, false, true],
                h1_bits: 4.0,
                toll_bits: 0.24,
                use_toll: true,
                spin_swa: false,
                mem_kind: 0,
            },
            "12m" | "12m_2s" => Self {
                tier_name: "12m".into(),
                d_local: 192,
                local_heads: 6,
                enc_swa: 64,
                dec_swa: 64,
                n_dec: 2,
                dechunk_slots: 4,
                engram_slots: 4096,
                engram_hd: 24,
                span_slots: 4096,
                span_hd: 24,
                d_mid: 256,
                mid_heads: 8,
                mid_ffn_d: 512,
                mid_swa_win: 96,
                mid_chunk_kv: 16,
                dechunk2_slots: 4,
                mid_enc_is_moe: vec![false],
                mid_dec_is_moe: vec![false, true],
                h2_bits: 3.6,
                toll2_bits: 0.24,
                d_trunk: 384,
                trunk_heads: 12,
                ffn_d: 624,
                swa_trunk_win: 192,
                chunk_kv: 16,
                cap_kv: 48,
                tau_kv: 0.85,
                layer_is_moe: vec![false, true, false, true, false, true],
                h1_bits: 4.0,
                toll_bits: 0.24,
                use_toll: true,
                spin_swa: false,
                mem_kind: 0,
            },
            "tiny" | "42m" | "verify" => Self {
                tier_name: "tiny".into(),
                d_local: 384,
                local_heads: 6,
                enc_swa: 64,
                dec_swa: 64,
                n_dec: 2,
                dechunk_slots: 4,
                engram_slots: 65536,
                engram_hd: 32,
                span_slots: 65536,
                span_hd: 64,
                d_mid: 0,
                mid_heads: 0,
                mid_ffn_d: 0,
                mid_swa_win: 0,
                mid_chunk_kv: 0,
                dechunk2_slots: 0,
                mid_enc_is_moe: Vec::new(),
                mid_dec_is_moe: Vec::new(),
                h2_bits: 0.0,
                toll2_bits: 0.0,
                d_trunk: 768,
                trunk_heads: 12,
                ffn_d: 2304,
                swa_trunk_win: 256,
                chunk_kv: 64,
                cap_kv: 64,
                tau_kv: 0.85,
                layer_is_moe: vec![false, true, false],
                h1_bits: 3.8,
                toll_bits: 0.22,
                use_toll: true,
                spin_swa: false,
                mem_kind: 0,
            },
            "2stage_tiny" => Self {
                tier_name: "2stage_tiny".into(),
                d_local: 256,
                local_heads: 4,
                enc_swa: 64,
                dec_swa: 64,
                n_dec: 3,
                dechunk_slots: 4,
                engram_slots: 65536,
                engram_hd: 32,
                span_slots: 65536,
                span_hd: 64,
                d_mid: 512,
                mid_heads: 8,
                mid_ffn_d: 1280,
                mid_swa_win: 128,
                mid_chunk_kv: 32,
                dechunk2_slots: 4,
                mid_enc_is_moe: vec![false],
                mid_dec_is_moe: vec![false, true, false],
                h2_bits: 3.6,
                toll2_bits: 0.24,
                d_trunk: 768,
                trunk_heads: 12,
                ffn_d: 2048,
                swa_trunk_win: 256,
                chunk_kv: 16,
                cap_kv: 64,
                tau_kv: 0.85,
                layer_is_moe: vec![false, true, false, true],
                h1_bits: 4.0,
                toll_bits: 0.24,
                use_toll: true,
                spin_swa: false,
                mem_kind: 0,
            },
            "105m" | "100m" => {
                // 13 Trunk layers @ d_trk = 768 (9 SWA + 4 MesMoe) -> ~107M params
                let mut is_moe = vec![false; 13];
                for &idx in &[2usize, 5, 8, 11] {
                    is_moe[idx] = true;
                }
                Self {
                    tier_name: "105m".into(),
                    d_local: 384,
                    local_heads: 6,
                    enc_swa: 64,
                    dec_swa: 64,
                    n_dec: 2,
                    dechunk_slots: 4,
                    engram_slots: 65536,
                    engram_hd: 32,
                    span_slots: 65536,
                    span_hd: 64,
                    d_mid: 0,
                    mid_heads: 0,
                    mid_ffn_d: 0,
                    mid_swa_win: 0,
                    mid_chunk_kv: 0,
                    dechunk2_slots: 0,
                    mid_enc_is_moe: Vec::new(),
                    mid_dec_is_moe: Vec::new(),
                    h2_bits: 0.0,
                    toll2_bits: 0.0,
                    d_trunk: 768,
                    trunk_heads: 12,
                    ffn_d: 2304,
                    swa_trunk_win: 256,
                    chunk_kv: 64,
                    cap_kv: 64,
                    tau_kv: 0.85,
                    layer_is_moe: is_moe,
                    h1_bits: 4.0,
                    toll_bits: 0.24,
                    use_toll: true,
                    spin_swa: false,
                    mem_kind: 0,
                }
            }
            "255m_2s" | "255m-2s" | "260m" | "2s" | "2stage" => {
                // Iso-Parameter Asymmetric 2-Stage Multiscale `255m_2s` (`~254.5M` params vs 1-Stage `255m` `252.73M`):
                // Stage 0 (100% bytes, d=384): 1 Enc + 3 Thick Dec LocalBlocks (4-Slot Dechunk1 -> ~3.8B chunks)
                // Stage 1 (~26% bytes, d=512): 2 Mid-Enc SWA(128) + 3 Thick Mid-Dec (2 SWA + 1 MesMoe, 4-Slot Dechunk2)
                // Stage 2 (~6.5% bytes, d=1024): 18 Core Trunk blocks (13 SWA(256) + 5 MesMoe) -> 4x4=16 hierarchical slots!
                let mut is_moe = vec![false; 18];
                for &idx in &[2usize, 6, 10, 14, 17] {
                    is_moe[idx] = true;
                }
                Self {
                    tier_name: "255m_2s".into(),
                    d_local: 384,
                    local_heads: 6,
                    enc_swa: 64,
                    dec_swa: 64,
                    n_dec: 3,
                    dechunk_slots: 4,
                    engram_slots: 65536,
                    engram_hd: 32,
                    span_slots: 65536,
                    span_hd: 64,
                    d_mid: 512,
                    mid_heads: 8,
                    mid_ffn_d: 1536,
                    mid_swa_win: 128,
                    mid_chunk_kv: 32,
                    dechunk2_slots: 4,
                    mid_enc_is_moe: vec![false, false],
                    mid_dec_is_moe: vec![false, true, false],
                    h2_bits: 4.8,
                    toll2_bits: 0.30,
                    d_trunk: 1024,
                    trunk_heads: 16,
                    ffn_d: 3072,
                    swa_trunk_win: 256,
                    chunk_kv: 16,
                    cap_kv: 64,
                    tau_kv: 0.85,
                    layer_is_moe: is_moe,
                    h1_bits: 3.4,
                    toll_bits: 0.24,
                    use_toll: true,
                    spin_swa: false,
                    mem_kind: 0,
                }
            }
            "500m" | "510m" => {
                // 19 Trunk layers @ d_trk = 1536 (14 SWA + 5 MesMoe, 22 layers total w/ Shell) -> ~500.5M params
                let mut is_moe = vec![false; 19];
                for &idx in &[3usize, 7, 11, 15, 18] {
                    is_moe[idx] = true;
                }
                Self {
                    tier_name: "500m".into(),
                    d_local: 384,
                    local_heads: 6,
                    enc_swa: 64,
                    dec_swa: 64,
                    n_dec: 2,
                    dechunk_slots: 4,
                    engram_slots: 65536,
                    engram_hd: 32,
                    span_slots: 65536,
                    span_hd: 64,
                    d_mid: 0,
                    mid_heads: 0,
                    mid_ffn_d: 0,
                    mid_swa_win: 0,
                    mid_chunk_kv: 0,
                    dechunk2_slots: 0,
                    mid_enc_is_moe: Vec::new(),
                    mid_dec_is_moe: Vec::new(),
                    h2_bits: 0.0,
                    toll2_bits: 0.0,
                    d_trunk: 1536,
                    trunk_heads: 24,
                    ffn_d: 4480,
                    swa_trunk_win: 256,
                    chunk_kv: 64,
                    cap_kv: 64,
                    tau_kv: 0.85,
                    layer_is_moe: is_moe,
                    h1_bits: 4.6,
                    toll_bits: 0.28,
                    use_toll: true,
                    spin_swa: false,
                    mem_kind: 0,
                }
            }
            "1b" | "1.0b" | "1000m" => {
                // Asymmetric 2-Stage Multiscale 1.0B (`~1,005M` params, single RTX 5060 Ti 16GB trainable!):
                // Stage 0 (100% bytes, d=384): 1 Enc + 3 Thick Dec LocalBlocks
                // Stage 1 (~26% bytes, d=768): 2 Mid-Enc SWA(128) + 4 Thick Mid-Dec (3 SWA + 1 MesMoe)
                // Stage 2 (~6.5% bytes, d=1792): 28 Core Trunk blocks (20 SWA(256) + 8 MesMoe) -> ~93.5% Core skip!
                let mut is_moe = vec![false; 28];
                for &idx in &[3usize, 6, 10, 13, 17, 20, 24, 27] {
                    is_moe[idx] = true;
                }
                Self {
                    tier_name: "1b".into(),
                    d_local: 384,
                    local_heads: 6,
                    enc_swa: 64,
                    dec_swa: 64,
                    n_dec: 3,
                    dechunk_slots: 4,
                    engram_slots: 65536,
                    engram_hd: 32,
                    span_slots: 65536,
                    span_hd: 64,
                    d_mid: 768,
                    mid_heads: 12,
                    mid_ffn_d: 2048,
                    mid_swa_win: 128,
                    mid_chunk_kv: 32,
                    dechunk2_slots: 4,
                    mid_enc_is_moe: vec![false, false],
                    mid_dec_is_moe: vec![false, true, false, false],
                    h2_bits: 3.6,
                    toll2_bits: 0.24,
                    d_trunk: 1792,
                    trunk_heads: 28,
                    ffn_d: 4864,
                    swa_trunk_win: 256,
                    chunk_kv: 16,
                    cap_kv: 64,
                    tau_kv: 0.85,
                    layer_is_moe: is_moe,
                    h1_bits: 4.2,
                    toll_bits: 0.25,
                    use_toll: true,
                    spin_swa: false,
                    mem_kind: 0,
                }
            }
            "3.5b" | "3b" | "3500m" => {
                // Asymmetric 2-Stage Multiscale 3.5B (`~3,543M` params, Modal A100/H100/H200/B200 Flagship!):
                // Stage 0 (100% bytes, d=384): 1 Enc + 4 Thick Dec LocalBlocks
                // Stage 1 (~26% bytes, d=1024): 2 Mid-Enc SWA(128) + 4 Thick Mid-Dec (3 SWA + 1 MesMoe)
                // Stage 2 (~6.5% bytes, d=3072): 36 Core Trunk blocks (27 SWA(256) + 9 MesMoe) -> ~93.5% Core skip!
                let mut is_moe = vec![false; 36];
                for &idx in &[3usize, 7, 11, 15, 19, 23, 27, 31, 35] {
                    is_moe[idx] = true;
                }
                Self {
                    tier_name: "3.5b".into(),
                    d_local: 384,
                    local_heads: 6,
                    enc_swa: 64,
                    dec_swa: 64,
                    n_dec: 4,
                    dechunk_slots: 4,
                    engram_slots: 65536,
                    engram_hd: 32,
                    span_slots: 65536,
                    span_hd: 64,
                    d_mid: 1024,
                    mid_heads: 16,
                    mid_ffn_d: 2816,
                    mid_swa_win: 128,
                    mid_chunk_kv: 32,
                    dechunk2_slots: 4,
                    mid_enc_is_moe: vec![false, false],
                    mid_dec_is_moe: vec![false, true, false, false],
                    h2_bits: 3.7,
                    toll2_bits: 0.24,
                    d_trunk: 3072,
                    trunk_heads: 48,
                    ffn_d: 8192,
                    swa_trunk_win: 256,
                    chunk_kv: 16,
                    cap_kv: 64,
                    tau_kv: 0.85,
                    layer_is_moe: is_moe,
                    h1_bits: 4.3,
                    toll_bits: 0.25,
                    use_toll: true,
                    spin_swa: false,
                    mem_kind: 0,
                }
            }
            _ => {
                // Default Flagship `255m`: 20 Trunk layers @ d_trk = 1024 (14 SWA + 6 MesMoe, 23 layers total w/ Shell) -> ~254.4M params
                let mut is_moe = vec![false; 20];
                for &idx in &[2usize, 5, 8, 11, 14, 17] {
                    is_moe[idx] = true;
                }
                Self {
                    tier_name: "255m".into(),
                    d_local: 384,
                    local_heads: 6,
                    enc_swa: 64,
                    dec_swa: 64,
                    n_dec: 2,
                    dechunk_slots: 4,
                    engram_slots: 65536,
                    engram_hd: 32,
                    span_slots: 65536,
                    span_hd: 64,
                    d_mid: 0,
                    mid_heads: 0,
                    mid_ffn_d: 0,
                    mid_swa_win: 0,
                    mid_chunk_kv: 0,
                    dechunk2_slots: 0,
                    mid_enc_is_moe: Vec::new(),
                    mid_dec_is_moe: Vec::new(),
                    h2_bits: 0.0,
                    toll2_bits: 0.0,
                    d_trunk: 1024,
                    trunk_heads: 16,
                    ffn_d: 3072,
                    swa_trunk_win: 256,
                    chunk_kv: 64,
                    cap_kv: 64,
                    tau_kv: 0.85,
                    layer_is_moe: is_moe,
                    h1_bits: 4.2,
                    toll_bits: 0.25,
                    use_toll: true,
                    spin_swa: false,
                    mem_kind: 0,
                }
            }
        }
    }

    pub fn small_gradcheck() -> Self {
        Self {
            tier_name: "gradcheck".into(),
            d_local: 64,
            local_heads: 2,
            enc_swa: 16,
            dec_swa: 16,
            n_dec: 2,
            dechunk_slots: 4,
            engram_slots: 256,
            engram_hd: 8,
            span_slots: 256,
            span_hd: 16,
            d_mid: 0,
            mid_heads: 0,
            mid_ffn_d: 0,
            mid_swa_win: 0,
            mid_chunk_kv: 0,
            dechunk2_slots: 0,
            mid_enc_is_moe: Vec::new(),
            mid_dec_is_moe: Vec::new(),
            h2_bits: 0.0,
            toll2_bits: 0.0,
            d_trunk: 128,
            trunk_heads: 4,
            ffn_d: 256,
            swa_trunk_win: 32,
            chunk_kv: 16,
            cap_kv: 16,
            tau_kv: 0.85,
            layer_is_moe: vec![false, true],
            h1_bits: 2.6,
            toll_bits: 0.20,
            use_toll: false, // deterministic iso-surprisal threshold during FD gradcheck
            spin_swa: false,
            mem_kind: 0,
        }
    }

    pub fn small_gradcheck_2stage() -> Self {
        Self {
            tier_name: "gradcheck_2stage".into(),
            d_local: 64,
            local_heads: 2,
            enc_swa: 16,
            dec_swa: 16,
            n_dec: 2,
            dechunk_slots: 4,
            engram_slots: 256,
            engram_hd: 8,
            span_slots: 256,
            span_hd: 16,
            d_mid: 128,
            mid_heads: 4,
            mid_ffn_d: 256,
            mid_swa_win: 16,
            mid_chunk_kv: 16,
            dechunk2_slots: 4,
            mid_enc_is_moe: vec![false],
            mid_dec_is_moe: vec![false, true],
            h2_bits: 12.0,
            toll2_bits: 0.20,
            d_trunk: 256,
            trunk_heads: 4,
            ffn_d: 512,
            swa_trunk_win: 16,
            chunk_kv: 16,
            cap_kv: 16,
            tau_kv: 0.85,
            layer_is_moe: vec![false, true],
            h1_bits: 2.6,
            toll_bits: 0.20,
            use_toll: false, // deterministic iso-surprisal threshold during FD gradcheck
            spin_swa: false,
            mem_kind: 0,
        }
    }

    /// Strict O(1) runtime KV + recurrent state footprint in bytes (independent of sequence length!).
    pub fn constant_state_bytes(&self) -> usize {
        let enc_b = (3 * self.d_local + 2 * self.enc_swa * self.d_local) * 2;
        let dec_b = self.n_dec * (3 * self.d_local + 2 * self.dec_swa * self.d_local) * 2;
        let spin_state_b = |d: usize| -> usize {
            // 4-tap conv5 rolling history [4 * d] + Spin(4) unit-quaternion Wilson frame [(d/4) * 8] floats
            (4 * d + 2 * d) * 4
        };
        let layer_bytes = |is_moe: bool, d: usize, swa_w: usize, ckv: usize, cap: usize| -> usize {
            if !is_moe {
                2 * swa_w * d * 2 + if self.spin_swa { spin_state_b(d) } else { 0 }
            } else {
                let hd_kv = if d >= 256 && d % 64 == 0 { 64 } else { 32 };
                let h_kv = d / hd_kv;
                let d_tpr = d / 2;
                let h_tpr = d_tpr / 16;
                let kv_b = (2 * ckv * d + 2 * cap * d) * 2 + 2 * h_kv * cap * 4;
                let sp_b = if self.mem_kind >= 1 {
                    spin_state_b(d)
                } else {
                    0
                };
                let ks_b = if self.mem_kind == 2 { d * 4 } else { 0 };
                let tpr_b = if self.mem_kind == 2 {
                    0
                } else {
                    h_tpr * 16 * 16 * 16 * 2
                };
                kv_b + sp_b + ks_b + tpr_b
            }
        };
        let mut mid_b = 0usize;
        if self.d_mid > 0 {
            for &m in self.mid_enc_is_moe.iter().chain(self.mid_dec_is_moe.iter()) {
                mid_b += layer_bytes(
                    m,
                    self.d_mid,
                    self.mid_swa_win,
                    self.mid_chunk_kv.max(16),
                    self.cap_kv,
                );
            }
        }
        let mut trunk_b = 0usize;
        for &is_moe in &self.layer_is_moe {
            trunk_b += layer_bytes(
                is_moe,
                self.d_trunk,
                self.swa_trunk_win,
                self.chunk_kv,
                self.cap_kv,
            );
        }
        enc_b + dec_b + mid_b + trunk_b
    }
}
